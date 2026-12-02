// Lamport mailbox primitives shared by the MiniMax-M3 exchange kernels (SM103a).
//
// A Lamport exchange lets the data be its own ready flag: a producer stores its record
// straight into every peer's mailbox with relaxed system-scope stores, and a consumer
// polls its own mailbox until the record is no longer "empty". This header holds what
// every such kernel of the example shares: the peer-base table passed by value, the
// record encoding, coherent loads and stores, and the PDL entry.
//
// Empty is all-zero bytes (K3's convention, docs/m1-design.md §4.6)
// -------------------------------------------------------------------
// The fabric arena is zero-filled at creation and a consumer clears a slot by storing
// zero, so "empty" must be a value no producer ever writes. A BF16 value h is stored
// as its negation after canonicalizing -0 to +0:
//
//   encode(h) = ((h & 0x7fff) == 0) ? 0x8000 : h ^ 0x8000      decode(e) = e ^ 0x8000
//
// so every stored 16-bit half is non-zero, and readiness is tested per half: a reader
// is correct even if a 16-byte store became visible in pieces. The only value change is
// -0 -> +0, which no sum observes because every sum starts from +0.0f (and
// +0 + (-0) == +0 + (+0) == +0 in round-to-nearest).
//
// The argmax gather of kernels/lm_head uses 64-bit tagged records instead (a zero tag
// never occurs), with its own helpers there.
#pragma once

#include <cstdint>

namespace mm3 {

// Every rank's base address of one mailbox slice (the slice offset already added),
// indexed by the rank's position in the exchange. Passed to kernels by value and indexed
// only with compile-time constants (fully unrolled loops): any runtime index, even a
// predicated select over all entries, makes nvcc copy the table to a stack frame. The
// kernel's own mailbox base therefore comes as a separate scalar parameter.
template <int kWorld>
struct PeerBases {
  unsigned long long base[kWorld];
};

#ifdef __CUDACC__
}  // namespace mm3

#include <cuda_bf16.h>

namespace mm3 {

__device__ __forceinline__ void GridDependencyWait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void LaunchDependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ uint4 LoadRelaxedSys(unsigned long long address) {
  uint4 value;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(address)
               : "memory");
  return value;
}

__device__ __forceinline__ void StoreRelaxedSys(unsigned long long address, uint4 value) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(address),
               "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w)
               : "memory");
}

// Coherent (L2) loads of graph-written activations and state: never the read-only
// non-coherent path, which may be hoisted above a dependency wait or serve stale data
// across replays.
__device__ __forceinline__ uint4 LoadCoherent16(const void* address) {
  return __ldcg(reinterpret_cast<const uint4*>(address));
}

__device__ __forceinline__ float LoadCoherentF32(const float* address) {
  return __ldcg(address);
}

__device__ __forceinline__ int LoadCoherentI32(const int* address) { return __ldcg(address); }

// Encode two packed BF16 halves for the mailbox (see the file comment).
__device__ __forceinline__ uint32_t EncodePair(uint32_t pair) {
  uint32_t encoded = pair ^ 0x80008000U;
  if ((pair & 0x00007fffU) == 0) encoded = (encoded & 0xffff0000U) | 0x00008000U;
  if ((pair & 0x7fff0000U) == 0) encoded = (encoded & 0x0000ffffU) | 0x80000000U;
  return encoded;
}

__device__ __forceinline__ uint32_t DecodePair(uint32_t encoded) {
  return encoded ^ 0x80008000U;
}

__device__ __forceinline__ uint4 EncodeRecord(uint4 value) {
  return make_uint4(EncodePair(value.x), EncodePair(value.y), EncodePair(value.z),
                    EncodePair(value.w));
}

__device__ __forceinline__ uint4 DecodeRecord(uint4 value) {
  return make_uint4(DecodePair(value.x), DecodePair(value.y), DecodePair(value.z),
                    DecodePair(value.w));
}

__device__ __forceinline__ bool PairReady(uint32_t encoded) {
  return (encoded & 0x0000ffffU) != 0 && (encoded & 0xffff0000U) != 0;
}

__device__ __forceinline__ bool RecordReady(uint4 value) {
  return PairReady(value.x) && PairReady(value.y) && PairReady(value.z) &&
         PairReady(value.w);
}

// fp32 of the eight BF16 values of a record (low half first).
__device__ __forceinline__ void UnpackBf16(uint4 value, float (&out)[8]) {
  const uint32_t words[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i] = __uint_as_float(words[i] << 16);
    out[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000U);
  }
}

// Round eight fp32 values to BF16 (round to nearest even) and pack them.
__device__ __forceinline__ uint4 PackBf16(const float (&in)[8]) {
  uint32_t words[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(in[2 * i]));
    const uint32_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(in[2 * i + 1]));
    words[i] = lo | (hi << 16);
  }
  return make_uint4(words[0], words[1], words[2], words[3]);
}

#endif  // __CUDACC__

}  // namespace mm3
