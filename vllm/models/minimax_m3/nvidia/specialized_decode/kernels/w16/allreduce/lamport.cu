// Lamport all-reduce + residual add + Gemma RMSNorm for MiniMax-M3 decode (SM103a).
//
// See kernel.py for the operator contracts and the protocol. Build constants come from
// the ExchangeShape defines: MM3_WORLD ranks, MM3_WIDTH values per row, MM3_ROWS rows,
// MM3_BUFFERS mailbox buffers.
//
// Geometry: grid (8, rows), one 8-CTA thread-block cluster per row, width / 64 threads
// per CTA (96 at width 6144). Thread t of cluster CTA c owns record j = c * threads + t
// of its row: the eight values [8 j, 8 j + 8).
//
// One launch, per thread:
//   before the grid wait  cluster mbarrier setup with a relaxed cluster arrive (a release
//                         arrive lowers to a GPU-scope memory drain in every thread), then
//                         the loads of the norm weight and the DIRECT inputs (residual;
//                         MoE weights and shared expert). The weight and residual stay in
//                         flight across the publish; the MoE inputs, which form the own
//                         record, overlap the grid wait. (An __ldg of the weight was sunk
//                         by nvcc to its use after the norm reduction.)
//   grid wait             the chained input is complete
//   own record            dense: the partial; MoE: bf16(sum_k w_k * y_k + shared), with the
//                         loads of `shared` and the first kPreloadTopK experts' y_k all
//                         issued before any of them is used (one L2 round trip after the
//                         wait, not one per expert)
//   publish               encoded record into slot [buffer][rank][row][j] of every peer
//   poll + clear          own mailbox slots [buffer][s][row][j] of every peer s, all
//                         pending sources per round trip, until every half is non-zero;
//                         each slot is zeroed in the round its record is seen, so the
//                         clears overlap the flight of the slower sources instead of
//                         following the last arrival (see arena.py for why this is safe)
//   sum                   fp32, +0 then ranks 0..world-1 in order (own record decoded
//                         like the peers'), optional fp32 tap of the sum
//   residual              h = sum + residual, residual' = bf16(h)
//   norm                  cluster sum of squares of h (gemma_norm.h), normed =
//                         bf16((h * rstd) * gamma)
//
// Every fp32 operation uses an explicit rounding intrinsic (__fadd_rn, __fmul_rn), so no
// FMA contraction changes the results and a test reproduces them with fp32 tensors.
#include <cuda_bf16.h>

#include <cstdint>

#include "_gemma_norm.h"
#include "_lamport.h"

#if !defined(MM3_WORLD) || !defined(MM3_WIDTH) || !defined(MM3_ROWS) || !defined(MM3_BUFFERS)
#error "build kernels/lamport through kernel.py (ExchangeShape defines)"
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1030
#error "MiniMax-M3 kernels target SM103a (GB300)"
#endif

namespace {

constexpr int kWorld = MM3_WORLD;
constexpr int kWidth = MM3_WIDTH;
constexpr int kRows = MM3_ROWS;
constexpr int kBuffers = MM3_BUFFERS;
constexpr int kRecords = kWidth / 8;
constexpr int kThreads = kRecords / mm3::kNormCluster;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxTopK = 8;
// Experts whose y_k loads issue together right after the grid wait (MiniMax-M3's top_k).
// Experts past it (a larger top_k) keep the guarded load at their use.
constexpr int kPreloadTopK = 4;
static_assert(kPreloadTopK <= kMaxTopK, "the preloaded experts are among the summed ones");
static_assert(kWidth % (mm3::kNormCluster * 8 * 32) == 0, "whole warps per cluster CTA");
static_assert(kThreads <= 1024, "at most 1024 threads per CTA");
static_assert(kWorld >= 2 && kWorld <= 16, "the Lamport exchange serves 2..16 ranks");
static_assert(kBuffers >= 2, "two buffers separate consecutive exchanges");

using Peers = mm3::PeerBases<kWorld>;

// Diagnostic build (MM3_HOP_STAMPS, graph/trace.py): thread 0 of every CTA records
// %globaltimer at entry, wait return, published, last arrival, reduced and stored, and
// stores the six words into the `_tap` operators' `sum` result (read back as int64,
// CTA c at words [6 c, 6 c + 6)) instead of the fp32 sum. Release builds never define it,
// so the macros expand to nothing there and their code is unchanged.
#ifndef MM3_HOP_STAMPS
#define MM3_HOP_STAMPS 0
#endif
#if MM3_HOP_STAMPS
__device__ __forceinline__ unsigned long long GlobalTimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
  return t;
}
#define MM3_STAMPS_DECLARE unsigned long long stamp[6] = {0, 0, 0, 0, 0, 0};
#define MM3_STAMP(i) \
  if (threadIdx.x == 0) stamp[i] = GlobalTimer();
#define MM3_STAMPS_STORE(cta)                                                          \
  if (threadIdx.x == 0 && sum_out != nullptr) {                                         \
    stamp[5] = GlobalTimer();                                                           \
    unsigned long long* words = reinterpret_cast<unsigned long long*>(sum_out) + (cta) * 6; \
    for (int i = 0; i < 6; ++i) words[i] = stamp[i];                                     \
  }
#define MM3_SUM_TAP false
#else
#define MM3_STAMPS_DECLARE
#define MM3_STAMP(i)
#define MM3_STAMPS_STORE(cta)
#define MM3_SUM_TAP true
#endif

// Byte offset of slot [buffer][source][row][record] in a mailbox.
__device__ __forceinline__ unsigned long long SlotOffset(int buffer, int source, int row,
                                                         int record) {
  return (((static_cast<unsigned long long>(buffer) * kWorld + source) * kRows + row) *
              kRecords +
          record) *
         16ULL;
}

// 16 bytes of a weight through the read-only (non-coherent) path, issued where it is
// written: as `asm volatile` with a memory clobber it cannot be sunk past the grid wait.
// With __ldg, nvcc moved the norm-weight loads (cold after the weight stream) to their
// use after the cluster reduction, onto the critical path.
__device__ __forceinline__ float4 LoadWeight16(const float* address) {
  float4 v;
  asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(address)
               : "memory");
  return v;
}

// The eight norm-weight values of `record` (two 16-byte loads).
__device__ __forceinline__ void LoadGamma(const float* gamma, int record, float (&g)[8]) {
  // The norm weight is never written by a graph node: the read-only path is safe.
  const float4 a = LoadWeight16(gamma + 8 * record);
  const float4 b = LoadWeight16(gamma + 8 * record + 4);
  g[0] = a.x; g[1] = a.y; g[2] = a.z; g[3] = a.w;
  g[4] = b.x; g[5] = b.y; g[6] = b.z; g[7] = b.w;
}

// mm3::NormBegin with a relaxed cluster arrive. fence.mbarrier_init.release.cluster
// already orders the mbarrier initialization before the arrive (the PTX-documented
// pairing), so the arrive need not be a release, which would lower to a GPU-scope memory
// drain in every thread. A copy, not a change to gemma_norm.h, so that the prologue of
// kernels/step_control (which includes that header) keeps its pinned binaries.
template <int kNormWarps>
__device__ __forceinline__ void NormBeginRelaxed(mm3::NormShared<kNormWarps>& shared) {
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(
                     mm3::SharedAddress(&shared.barrier)),
                 "r"(1)
                 : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

template <bool kMoe>
__device__ __forceinline__ void AllReduceGemma(
    const __nv_bfloat16* input, const float* route_weights, const __nv_bfloat16* shared,
    int top_k, const __nv_bfloat16* residual, const float* gamma,
    __nv_bfloat16* residual_out, __nv_bfloat16* normed, float* sum_out, const Peers& peers,
    unsigned long long local, int rank, int buffer) {
  __shared__ mm3::NormShared<kWarps> norm;
  const int row = static_cast<int>(blockIdx.y);
  const int record = static_cast<int>(mm3::ClusterCtaRank()) * kThreads +
                     static_cast<int>(threadIdx.x);
  const long long element = static_cast<long long>(row) * kWidth + record * 8;
  MM3_STAMPS_DECLARE
  MM3_STAMP(0)

  // ---- before the grid wait: cluster setup, then weights and DIRECT inputs (complete at
  // launch; their loads stay in flight, nothing below waits for them before the publish)
  NormBeginRelaxed(norm);
  float g[8];
  LoadGamma(gamma, record, g);
  const uint4 residual_record = mm3::LoadCoherent16(residual + element);
  float route[kMaxTopK];
  if constexpr (kMoe) {
#pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
      route[k] = k < top_k ? mm3::LoadCoherentF32(route_weights + row * top_k + k) : 0.0F;
    }
  }

  mm3::GridDependencyWait();
  mm3::LaunchDependents();
  MM3_STAMP(1)
  // `shared` after the wait: in the `_ffn` operators it is the chained producer's (moe_ffn
  // returns y and shared), whose stores only the wait makes visible.
  uint4 shared_record = make_uint4(0, 0, 0, 0);
  // Every load of the own record is in flight before the first is used. A top_k-guarded
  // load would be waited on before the next guard's load (one L2 round trip per expert);
  // here the first kPreloadTopK loads are unconditional, the index clamped to top_k - 1
  // (a load past top_k reads a valid row and is discarded), and summed below in the same
  // order as before.
  uint4 y_record[kPreloadTopK];
#pragma unroll
  for (int k = 0; k < kPreloadTopK; ++k) y_record[k] = make_uint4(0, 0, 0, 0);
  if constexpr (kMoe) {
    shared_record = mm3::LoadCoherent16(shared + element);
    if (top_k > 0) {
#pragma unroll
      for (int k = 0; k < kPreloadTopK; ++k) {
        const int slot = k < top_k ? k : top_k - 1;
        y_record[k] = mm3::LoadCoherent16(
            input + (static_cast<long long>(row) * top_k + slot) * kWidth + record * 8);
      }
    }
  }

  // ---- this rank's record of the partial
  uint4 own;
  if constexpr (kMoe) {
    // bf16(sum_k w_k * y_k + shared): fp32, slot order k = 0..top_k-1 from +0, each
    // product rounded before its add (docs/m1-design.md §4.3 F8).
    float acc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
      if (k < top_k) {
        float y[8];
        mm3::UnpackBf16(k < kPreloadTopK
                            ? y_record[k < kPreloadTopK ? k : 0]
                            : mm3::LoadCoherent16(
                                  input + (static_cast<long long>(row) * top_k + k) * kWidth +
                                  record * 8),
                        y);
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = __fadd_rn(acc[e], __fmul_rn(route[k], y[e]));
      }
    }
    float s[8];
    mm3::UnpackBf16(shared_record, s);
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = __fadd_rn(acc[e], s[e]);
    own = mm3::PackBf16(acc);
  } else {
    own = mm3::LoadCoherent16(input + element);
  }
  const uint4 encoded = mm3::EncodeRecord(own);

  // ---- publish into every peer's slot [buffer][rank][row][record]
  const unsigned long long published = SlotOffset(buffer, rank, row, record);
#pragma unroll
  for (int target = 0; target < kWorld; ++target) {
    if (target != rank) mm3::StoreRelaxedSys(peers.base[target] + published, encoded);
  }
  MM3_STAMP(2)

  // ---- poll every pending source per round trip; zero each slot in the round it is seen
  uint4 records[kWorld];
  uint32_t pending = ((1U << kWorld) - 1U) & ~(1U << rank);
#pragma unroll
  for (int source = 0; source < kWorld; ++source) records[source] = encoded;
  while (pending != 0U) {
#pragma unroll
    for (int source = 0; source < kWorld; ++source) {
      if ((pending >> source) & 1U) {
        records[source] = mm3::LoadRelaxedSys(local + SlotOffset(buffer, source, row, record));
      }
    }
#pragma unroll
    for (int source = 0; source < kWorld; ++source) {
      if (((pending >> source) & 1U) && mm3::RecordReady(records[source])) {
        pending &= ~(1U << source);
        mm3::StoreRelaxedSys(local + SlotOffset(buffer, source, row, record),
                             make_uint4(0, 0, 0, 0));
      }
    }
  }

  MM3_STAMP(3)

  // ---- fp32 sum in rank order, residual, norm
  float sum[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (int source = 0; source < kWorld; ++source) {
    float values[8];
    mm3::UnpackBf16(mm3::DecodeRecord(records[source]), values);
#pragma unroll
    for (int e = 0; e < 8; ++e) sum[e] = __fadd_rn(sum[e], values[e]);
  }
  if (MM3_SUM_TAP && sum_out != nullptr) {
    float4* tap = reinterpret_cast<float4*>(sum_out + element);
    tap[0] = make_float4(sum[0], sum[1], sum[2], sum[3]);
    tap[1] = make_float4(sum[4], sum[5], sum[6], sum[7]);
  }
  float h[8];
  mm3::UnpackBf16(residual_record, h);
#pragma unroll
  for (int e = 0; e < 8; ++e) h[e] = __fadd_rn(sum[e], h[e]);
  *reinterpret_cast<uint4*>(residual_out + element) = mm3::PackBf16(h);
  const float total = mm3::NormSumSquares(norm, mm3::SumSquares8(h));
  MM3_STAMP(4)
  const float rstd = mm3::NormRstd(total, kWidth);
  float y[8];
  mm3::Normalize8(h, rstd, g, y);
  *reinterpret_cast<uint4*>(normed + element) = mm3::PackBf16(y);
  MM3_STAMPS_STORE(row * mm3::kNormCluster + static_cast<int>(mm3::ClusterCtaRank()))
}

}  // namespace

// The chained and DIRECT activations are deliberately not const __restrict__, so nvcc
// never routes them through the non-coherent read-only path (kernels/lamport/lamport.h
// loads them with ld.global.cg); the arena is reached only with relaxed system-scope
// accesses. Only the norm weight takes the read-only path (LoadWeight16). `local` is
// peers.base[rank], this rank's own mailbox (passed separately so the peer table is never
// indexed at run time).

// residual', normed (, sum) = AR(partial) + residual, Gemma norm. Grid (8, rows),
// cluster (8, 1, 1), width / 64 threads.
extern "C" __global__ void __launch_bounds__(kThreads)
    mm3_allreduce_gemma(const __nv_bfloat16* partial, const __nv_bfloat16* residual,
                        const float* gamma, __nv_bfloat16* residual_out,
                        __nv_bfloat16* normed, float* sum_out, const Peers peers,
                        unsigned long long local, int rank, int buffer) {
  AllReduceGemma<false>(partial, nullptr, nullptr, 0, residual, gamma, residual_out, normed,
                        sum_out, peers, local, rank, buffer);
}

// The same boundary after the routed experts: this rank's partial is
// bf16(sum_k weights[r, k] * y[r * top_k + k] + shared[r]).
extern "C" __global__ void __launch_bounds__(kThreads)
    mm3_allreduce_moe_gemma(const __nv_bfloat16* y, const float* route_weights,
                            const __nv_bfloat16* shared, const __nv_bfloat16* residual,
                            const float* gamma, __nv_bfloat16* residual_out,
                            __nv_bfloat16* normed, float* sum_out, const Peers peers,
                            unsigned long long local, int rank, int buffer, int top_k) {
  AllReduceGemma<true>(y, route_weights, shared, top_k, residual, gamma, residual_out, normed,
                       sum_out, peers, local, rank, buffer);
}
