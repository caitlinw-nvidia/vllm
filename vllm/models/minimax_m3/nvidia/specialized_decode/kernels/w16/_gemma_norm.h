// Gemma RMSNorm of one hidden row spread over an 8-CTA thread-block cluster (SM103a).
//
// The all-reduce consumer (kernels/lamport) and the prologue (kernels/step_control)
// both normalize rows of 6144 values that one cluster of kNormCluster CTAs owns: CTA c
// of the row's cluster, thread t holds the 8 values of record c * threads + t. The row's
// sum of squares needs every thread of the cluster. The reduction follows the M0
// communication probe's measured best form (docs/m0-comm-probe.md, "Norm reduction"):
//
//   1. every thread squares and adds its 8 values in order (fp32, no FMA contraction);
//   2. each warp sums its lanes with an xor butterfly (offsets 16, 8, 4, 2, 1; every
//      lane ends with the same bits because each pairwise add is commutative);
//   3. lane L < 8 of every warp stores the warp's partial into slot [c][warp] of
//      cluster CTA L with st.async, which completes 4 transaction bytes on that CTA's
//      mbarrier; each CTA waits on its own mbarrier until all 8 x warps partials landed;
//   4. every CTA adds the slots in the fixed order c = 0..7, warp = 0..warps-1,
//      starting from +0.
//
// The total is therefore bitwise identical in every CTA of the cluster, on every rank,
// for identical inputs, and a test can reproduce it with fp32 tensor operations in the
// same order. No cluster barrier is needed after step 3: a CTA only exits after its own
// mbarrier completed, i.e. after every remote store into its shared memory landed.
//
// The output is vLLM's Gemma RMSNorm (VL/vllm/ir/ops/layernorm.py:44-62) with the
// documented order: rstd = rsqrtf(total / width + 1e-6), y = bf16((h * rstd) * g) with
// g = 1 + w precomputed in fp32 (docs/m1-design.md §4.6).
#pragma once

#include <cstdint>

namespace mm3 {

constexpr int kNormCluster = 8;
constexpr float kNormEpsilon = 1e-6F;

template <int kWarps>
struct NormShared {
  float slot[kNormCluster][kWarps];
  alignas(8) unsigned long long barrier;
};

__device__ __forceinline__ uint32_t SharedAddress(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ uint32_t ClusterCtaRank() {
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}

// shared::cluster address of the same shared variable in cluster CTA `rank`.
__device__ __forceinline__ uint32_t MapShared(uint32_t address, uint32_t rank) {
  uint32_t out;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(address), "r"(rank));
  return out;
}

// Initialize this CTA's mbarrier and arrive on the cluster barrier. Call it before the
// grid-dependency wait, by every thread: the matching wait in NormSumSquares makes sure
// every CTA of the cluster started and initialized its mbarrier before any remote store.
template <int kWarps>
__device__ __forceinline__ void NormBegin(NormShared<kWarps>& shared) {
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(SharedAddress(&shared.barrier)),
                 "r"(1)
                 : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

// This thread's sum of squares of its eight values, in order.
__device__ __forceinline__ float SumSquares8(const float (&h)[8]) {
  float sum = 0.0F;
#pragma unroll
  for (int e = 0; e < 8; ++e) sum = __fadd_rn(sum, __fmul_rn(h[e], h[e]));
  return sum;
}

// The cluster's sum of every thread's `partial`, identical in every CTA. Every thread
// of every CTA calls it once per launch.
template <int kWarps>
__device__ __forceinline__ float NormSumSquares(NormShared<kWarps>& shared, float partial) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    partial = __fadd_rn(partial, __shfl_xor_sync(0xffffffffU, partial, offset));
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const uint32_t cta = ClusterCtaRank();
  const uint32_t barrier = SharedAddress(&shared.barrier);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier),
                 "r"(static_cast<uint32_t>(kNormCluster * kWarps * 4))
                 : "memory");
  }
  if (lane < kNormCluster) {
    const uint32_t target = static_cast<uint32_t>(lane);
    asm volatile(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(
            MapShared(SharedAddress(&shared.slot[cta][warp]), target)),
        "r"(__float_as_uint(partial)), "r"(MapShared(barrier, target))
        : "memory");
  }
  uint32_t done = 0;
  while (!done) {
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; "
        "selp.u32 %0, 1, 0, p; }"
        : "=r"(done)
        : "r"(barrier), "r"(0)
        : "memory");
  }
  float total = 0.0F;
#pragma unroll
  for (int c = 0; c < kNormCluster; ++c) {
#pragma unroll
    for (int w = 0; w < kWarps; ++w) total = __fadd_rn(total, shared.slot[c][w]);
  }
  return total;
}

// rstd of a row of `width` values whose sum of squares is `total`.
__device__ __forceinline__ float NormRstd(float total, int width) {
  return rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(width)), kNormEpsilon));
}

// bf16((h * rstd) * g) for eight values.
__device__ __forceinline__ void Normalize8(const float (&h)[8], float rstd, const float (&g)[8],
                                           float (&out)[8]) {
#pragma unroll
  for (int e = 0; e < 8; ++e) out[e] = __fmul_rn(__fmul_rn(h[e], rstd), g[e]);
}

}  // namespace mm3
