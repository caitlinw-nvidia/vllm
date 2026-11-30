// Device primitives of the MiniMax-M3 MXFP8 W8A8 GEMV (sm_103a): the vLLM/FlashInfer
// cute-dsl activation quantizer, E8M0 decoding, the warp-level FP8 tensor-core pieces
// (ldmatrix, mma.sync m16n8k32 E4M3), and the asynchronous machinery of GEMV-1 (TMA
// tensor and 1-D bulk copies completing on mbarriers, the evict-first L2 policy,
// cluster barriers and st.async into a cluster peer's shared memory).
//
// The activation quantizer is the rule vLLM uses for MXFP8 linears on SM100
// (`backend="cute-dsl"`, FlashInfer v0.7.0.post1
// `flashinfer/quantization/kernels/mxfp8_quantize.py` and
// `quantization_cute_dsl_utils.py`), restated operation by operation so the codes and
// scales are bitwise FlashInfer's:
//
//   amax   = max |x| over 32 consecutive BF16 values (exact in fp32)
//   e      = float_to_ue8m0_fast(amax * fp32(1/448))   (ceil to a power of two; see Ue8m0)
//   inv    = ue8m0_to_inv_scale_fast(e)                  (2^(127 - e), 0 when e == 0)
//   code   = E4M3 RN satfinite of clamp(x * inv, -448, 448)
//
// The scale of a block is the power of two 2^(e - 127) (E8M0 byte e). GEMV-1 holds a
// block as 8 consecutive values in each of the 4 lanes of an aligned lane quad
// (QuantizeGroup8); the maximum is order-independent, so the result equals the
// one-value-per-lane form bit for bit.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace mm3 {

constexpr float kFp8Max = 448.0f;
// FlashInfer's INV_FLOAT8_E4M3_MAX (Python 1.0 / 448.0) narrowed to fp32.
constexpr float kInvFp8Max = static_cast<float>(1.0 / 448.0);

__device__ __forceinline__ void GridDependencyWait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void LaunchDependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// float_to_ue8m0_fast: biased exponent, +1 when the mantissa is non-zero (ceiling),
// no bump for subnormals at or below half the smallest normal, clamp to 254, and 0
// for zero or negative input.
__device__ __forceinline__ uint32_t Ue8m0(float value) {
  if (value <= 0.0f) return 0u;
  const uint32_t bits = __float_as_uint(value);
  const uint32_t exponent = (bits >> 23) & 0xffu;
  const uint32_t mantissa = bits & 0x7fffffu;
  uint32_t bump = mantissa != 0u ? 1u : 0u;
  if (exponent == 0u && mantissa <= 0x400000u) bump = 0u;
  const uint32_t result = exponent + bump;
  return result > 254u ? 254u : result;
}

// ue8m0_to_inv_scale_fast: the float with biased exponent max(254 - e, 0) and a zero
// mantissa (2^(127 - e)), or 0 for e == 0.
__device__ __forceinline__ float InverseScale(uint32_t e) {
  if (e == 0u) return 0.0f;
  const int exponent = 254 - static_cast<int>(e);
  return __uint_as_float(static_cast<uint32_t>(exponent > 0 ? exponent : 0) << 23);
}

// The value 2^(e - 127) of an E8M0 byte (0 decodes to the subnormal 2^-127).
__device__ __forceinline__ float E8m0ToFloat(uint32_t e) {
  return __uint_as_float(e == 0u ? 0x00400000u : (e << 23));
}

// E4M3 RN satfinite codes of clamp(a * inverse) (low byte) and clamp(b * inverse).
__device__ __forceinline__ uint32_t QuantizeE4m3x2(float a, float b, float inverse) {
  const float2 scaled = make_float2(fmaxf(fminf(__fmul_rn(a, inverse), kFp8Max), -kFp8Max),
                                    fmaxf(fminf(__fmul_rn(b, inverse), kFp8Max), -kFp8Max));
  return static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3));
}

// The two BF16 values of a packed word as floats (low half first).
__device__ __forceinline__ float2 Bf16x2ToFloat2(uint32_t word) {
  return make_float2(__uint_as_float(word << 16), __uint_as_float(word & 0xffff0000u));
}

// Quantize 8 consecutive BF16 values (one 16-byte load) of a 32-value block whose other
// 24 values sit in the other lanes of this lane's aligned quad (lanes 4q .. 4q + 3; every
// lane of the warp must call it). Returns the 8 E4M3 codes in memory order and sets
// `scale_byte` (the block's E8M0 byte) on all four lanes.
__device__ __forceinline__ uint2 QuantizeGroup8(uint4 packed, uint32_t& scale_byte) {
  const float2 v01 = Bf16x2ToFloat2(packed.x);
  const float2 v23 = Bf16x2ToFloat2(packed.y);
  const float2 v45 = Bf16x2ToFloat2(packed.z);
  const float2 v67 = Bf16x2ToFloat2(packed.w);
  float amax = fabsf(v01.x);
  amax = fmaxf(amax, fabsf(v01.y));
  amax = fmaxf(amax, fabsf(v23.x));
  amax = fmaxf(amax, fabsf(v23.y));
  amax = fmaxf(amax, fabsf(v45.x));
  amax = fmaxf(amax, fabsf(v45.y));
  amax = fmaxf(amax, fabsf(v67.x));
  amax = fmaxf(amax, fabsf(v67.y));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  scale_byte = Ue8m0(__fmul_rn(amax, kInvFp8Max));
  const float inverse = InverseScale(scale_byte);
  const uint32_t c01 = QuantizeE4m3x2(v01.x, v01.y, inverse);
  const uint32_t c23 = QuantizeE4m3x2(v23.x, v23.y, inverse);
  const uint32_t c45 = QuantizeE4m3x2(v45.x, v45.y, inverse);
  const uint32_t c67 = QuantizeE4m3x2(v67.x, v67.y, inverse);
  return make_uint2(c01 | (c23 << 16), c45 | (c67 << 16));
}

// 16 bytes of a graph-written tensor through L2 (ld.global.cg: coherent, never the
// non-coherent path that could be hoisted above the grid-dependency wait).
__device__ __forceinline__ uint4 LoadCoherent16(const void* address) {
  uint4 value;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(address)
               : "memory");
  return value;
}

__device__ __forceinline__ uint32_t SharedAddress(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

// The 64-bit `createpolicy.fractional.L2::evict_first` policy over the whole access:
// every weight byte is read once per decode cycle, and a cycle streams far more weight
// than L2 holds, so weight lines are made the first eviction candidates.
__device__ __forceinline__ uint64_t EvictFirstPolicy() {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ void InitBarrier(uint64_t* barrier, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(SharedAddress(barrier)),
               "r"(count)
               : "memory");
}

// Make the initialized mbarriers visible to the async proxy and the cluster.
__device__ __forceinline__ void FenceBarrierInit() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// One arrival that also expects `bytes` of transactions in the current phase.
__device__ __forceinline__ void ArriveExpectTx(uint64_t* barrier, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(
                   SharedAddress(barrier)),
               "r"(bytes)
               : "memory");
}

// Wait for phase `parity` of a CTA-local mbarrier (bulk copies of this CTA).
__device__ __forceinline__ void WaitBarrier(uint64_t* barrier, uint32_t parity) {
  const uint32_t address = SharedAddress(barrier);
  uint32_t done = 0;
  while (!done) {
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
        "selp.u32 %0, 1, 0, p; }"
        : "=r"(done)
        : "r"(address), "r"(parity)
        : "memory");
  }
}

// Wait for phase `parity` of an mbarrier that cluster peers complete with st.async.
__device__ __forceinline__ void WaitClusterBarrier(uint64_t* barrier, uint32_t parity) {
  const uint32_t address = SharedAddress(barrier);
  uint32_t done = 0;
  while (!done) {
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], "
        "%2; selp.u32 %0, 1, 0, p; }"
        : "=r"(done)
        : "r"(address), "r"(parity)
        : "memory");
  }
}

// 1-D bulk copy global -> this CTA's shared memory, completing `bytes` transactions on
// `barrier` (16-byte aligned addresses, size a multiple of 16).
template <bool kEvictFirst>
__device__ __forceinline__ void BulkCopy(void* destination, const void* source, uint32_t bytes,
                                         uint64_t* barrier, uint64_t policy) {
  if constexpr (kEvictFirst) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1], %2, [%3], %4;" ::"r"(SharedAddress(destination)),
        "l"(source), "r"(bytes), "r"(SharedAddress(barrier)), "l"(policy)
        : "memory");
  } else {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, "
        "[%3];" ::"r"(SharedAddress(destination)),
        "l"(source), "r"(bytes), "r"(SharedAddress(barrier))
        : "memory");
  }
}

// Arrive on the cluster barrier without release semantics: the only shared state peers
// touch is the mbarriers, which FenceBarrierInit already published to the cluster.
__device__ __forceinline__ void ClusterArriveRelaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

// Fetch a TMA descriptor (a __grid_constant__ kernel parameter) ahead of its first use.
__device__ __forceinline__ void PrefetchTensorMap(const void* map) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(map)) : "memory");
}

// TMA tile copy of a 2-D map's box at {c0, c1} into this CTA's shared memory.
template <bool kEvictFirst>
__device__ __forceinline__ void TensorCopy2d(void* destination, const void* map, int c0, int c1,
                                             uint64_t* barrier, uint64_t policy) {
  if constexpr (kEvictFirst) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
        "L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(SharedAddress(destination)),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(SharedAddress(barrier)),
        "l"(policy)
        : "memory");
  } else {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];" ::"r"(SharedAddress(destination)),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(SharedAddress(barrier))
        : "memory");
  }
}

// TMA tile copy of a 3-D map's box at {c0, c1, c2} into this CTA's shared memory.
template <bool kEvictFirst>
__device__ __forceinline__ void TensorCopy3d(void* destination, const void* map, int c0, int c1,
                                             int c2, uint64_t* barrier, uint64_t policy) {
  if constexpr (kEvictFirst) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
        "L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;" ::"r"(SharedAddress(destination)),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2),
        "r"(SharedAddress(barrier)), "l"(policy)
        : "memory");
  } else {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4}], [%5];" ::"r"(SharedAddress(destination)),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2),
        "r"(SharedAddress(barrier))
        : "memory");
  }
}

__device__ __forceinline__ void ClusterWait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// shared::cluster address of this CTA's shared `address` in cluster CTA `rank`.
__device__ __forceinline__ uint32_t MapShared(uint32_t address, uint32_t rank) {
  uint32_t out;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(address), "r"(rank));
  return out;
}

// Store one 32-bit value into a cluster peer's shared memory, completing 4 transaction
// bytes on the peer's mbarrier (both shared::cluster addresses from MapShared).
__device__ __forceinline__ void StoreAsync(uint32_t remote, float value, uint32_t remote_barrier) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(remote),
      "r"(__float_as_uint(value)), "r"(remote_barrier)
      : "memory");
}

// Four 8x8 b16 matrices: lane L passes the row address of matrix L / 8, row L % 8, and
// receives in register m the 32-bit word (L % 4) of row L / 4 of matrix m.
__device__ __forceinline__ void LoadMatrixX4(const void* row, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(SharedAddress(row)));
}

// d = A (16 x 32 E4M3, row) * B (32 x 8 E4M3, col), from a zero accumulator. A pure
// register operation (not volatile), so the scheduler can keep several in flight: one
// costs ~380 cycles of latency on sm_103a, and a warp's serial chain of them was the
// GEMV's tail.
__device__ __forceinline__ void MmaE4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                        uint32_t b1) {
  asm(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.0f));
}

}  // namespace mm3
