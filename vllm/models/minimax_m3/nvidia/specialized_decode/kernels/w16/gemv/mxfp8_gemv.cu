// MXFP8 W8A8 GEMV of MiniMax-M3 decode (sm_103a), GEMV-1: y[rows, N] = x[rows, K] . W[N, K]^T.
//
// Problem
// -------
// Every MiniMax-M3 linear except the router, the routed experts, the embedding and the
// LM head is MXFP8: E4M3 weights W [N, K] (checkpoint row-major) with one E8M0 scale per
// row and 32 consecutive K values (`weight_scale_inv` [N, K/32]). vLLM multiplies them
// W8A8 on SM100: the BF16 activation is quantized to MXFP8 per 32 values with the
// cute-dsl rule (mx.h) and both operands are dequantized by their block scales. At
// decode width (1 or 4 rows) the GEMV streams its weight bytes once; the arithmetic per
// byte is tiny, so the time is the HBM burst plus the latency chain around it.
//
// Design (GEMV-1, docs/m3-plan.md §4.1 line 4)
// --------------------------------------------
// The grid is (N / 16) tiles x SPLIT CTAs; the SPLIT CTAs of a tile form one thread-block
// cluster and CTA s (its cluster rank) owns K slice s, SLICE = K / SPLIT columns
// (shape.py's GemvPlan picks SPLIT, CHUNKS and WARPS from N and K only).
// 1. Weights and scales (never written by the graph): thread 0 initializes one mbarrier
//    per copy stage (CHUNKS stages of SLICE / CHUNKS columns, about 256 bytes per row) and
//    one for the split-K partials, then issues one TMA tensor copy per stage (a
//    [segments][16 rows][128 B] box of a 3-D map of w, 128-byte swizzle) and one copy of
//    the tile's E8M0 scales (with stage 0), all with the L2 evict_first policy unless
//    MM3_EVICT_FIRST is 0. A handful of large copies: per-row 1-D copies cost about 26 ns
//    each to issue and made the issue itself the critical path. When thread 0 issues
//    them is the launch scalar `stage_before_wait`: 1 (GRID_WAIT registrations) before
//    the grid-dependency wait, so the weights stream under the predecessor; 0 (DIRECT)
//    right behind the CTA's first activation requests, because requests queue at the SM
//    in issue order and activation loads issued behind the weights came back up to
//    1.9 us late.
// 2. After griddepcontrol.wait the CTA loads its slice of x with coherent 16-byte loads
//    (batches of up to 4 per thread, issued together) and quantizes it: each lane holds
//    8 values of a 32-value block and the block's other 24 sit in its lane quad (mx.h
//    QuantizeGroup8, bitwise the cute-dsl rule). Codes and fp32 scales go to shared
//    memory.
// 3. Per stage, every warp waits for that stage's mbarrier and, for each 32-column block
//    b = warp, warp + WARPS, ... of the stage: ldmatrix x4 of the 16 x 32 weight block
//    (A), the activation codes as the 8-column B operand (columns >= rows are zero), one
//    mma.sync m16n8k32 E4M3 from zero. On sm_103a that MMA is a conversion plus two FP16
//    HMMA.16816 with ~380 cycles of latency, so a warp issues its MMAs as stages land and
//    folds each result up to 8 MMAs later, in issue order, as
//    acc = fma(d, w_scale * x_scale, acc) (the two power-of-two scales multiply exactly).
// 4. The warps' partial sums are added in warp order through shared memory. With
//    SPLIT > 1, every non-leader CTA st.asyncs its 16 x rows partials into the leader's
//    (rank 0) slots, completing transaction bytes on the leader's mbarrier; the leader
//    adds the slots in rank order and rounds once to BF16. No CTA reads another CTA's
//    shared memory, and the leader exits only after every remote store into it landed.
//
// Every output element is a fixed sequence of fp32 operations that depends only on its
// own row of x and its weight row (the plan does not depend on rows), so the 4-row
// build equals the 1-row build row by row and replays are bitwise deterministic.
//
// Build constants: MM3_N, MM3_K, MM3_ROWS (GemvShape) and MM3_SPLIT, MM3_CHUNKS,
// MM3_WARPS, MM3_MIN_BLOCKS, MM3_SHARED_BYTES (kernel.py, from GemvPlan), MM3_EVICT_FIRST,
// MM3_TRACE.

#include <cuda.h>
#include <cuda_bf16.h>

#include <cstdint>

#include "gemv/mx.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1030
#error "MiniMax-M3 kernels target sm_103a"
#endif
#if !defined(MM3_N) || !defined(MM3_K) || !defined(MM3_ROWS) || !defined(MM3_SPLIT) ||     \
    !defined(MM3_CHUNKS) || !defined(MM3_WARPS) || !defined(MM3_MIN_BLOCKS) ||              \
    !defined(MM3_SHARED_BYTES) || !defined(MM3_EVICT_FIRST) || !defined(MM3_TRACE)
#error "build with the GemvShape and GemvPlan defines"
#endif

namespace {

constexpr int kN = MM3_N;
constexpr int kK = MM3_K;
constexpr int kRows = MM3_ROWS;
constexpr int kSplit = MM3_SPLIT;
constexpr int kChunks = MM3_CHUNKS;
constexpr int kWarps = MM3_WARPS;
constexpr bool kEvictFirst = MM3_EVICT_FIRST != 0;
constexpr int kThreads = 32 * kWarps;
constexpr int kTileRows = 16;
constexpr int kBlocks = kK / 32;
constexpr int kSlice = kK / kSplit;          // K columns of this CTA
constexpr int kSliceBlocks = kSlice / 32;
constexpr int kChunkBytes = kSlice / kChunks;  // weight bytes per row per stage
constexpr int kChunkBlocks = kChunkBytes / 32;
// Swizzled stages (slices of whole 128-byte segments): one 3-D TMA box of
// [segments][16 rows][128 B] per stage with the 128-byte swizzle, so ldmatrix's eight rows
// hit eight distinct bank groups. Otherwise (K = 64 or 192, no split) one 2-D box
// [16 rows][K].
constexpr bool kSwizzled = kChunkBytes % 128 == 0;
constexpr int kSegments = kChunkBytes / 128;   // 128-byte segments per row per stage
constexpr int kChunkStride = kTileRows * kChunkBytes;
// Weight scales: one contiguous [16, K/32] bulk copy without a split, else a 2-D box.
constexpr int kScaleStride = kSplit == 1 ? kBlocks : kSliceBlocks;
constexpr int kScaleCopyBytes = kTileRows * kScaleStride;
constexpr int kCodeStride = kSlice + 16;
constexpr int kGroupsPerRow = kSlice / 8;      // 16-byte activation groups per row
constexpr int kGroups = kRows * kGroupsPerRow;
constexpr int kPasses = (kGroups + kThreads - 1) / kThreads;
constexpr int kBatch = kPasses < 4 ? kPasses : 4;  // activation loads in flight per thread
constexpr int kOutputs = kTileRows * kRows;
constexpr int kPerStage = (kChunkBlocks + kWarps - 1) / kWarps;  // a warp's blocks per stage
constexpr int kItems = kChunks * kPerStage;                       // its MMA slots in all
constexpr int kLag = kItems < 8 ? kItems : 8;                     // results held unfolded

static_assert(kK % 64 == 0, "K must be a multiple of 64");
static_assert(kN % kTileRows == 0, "N must be a multiple of 16");
static_assert(kRows >= 1 && kRows <= 4, "1 to 4 rows");
static_assert(kSplit >= 1 && kSplit <= 8 && kK % kSplit == 0 && kSlice % 64 == 0,
              "split must leave whole 64-column slices in a portable cluster");
static_assert(kSplit == 1 || (kBlocks % 16 == 0 && kSliceBlocks % 16 == 0),
              "split scale boxes need 16-byte rows");
static_assert(kSlice % kChunks == 0 && kChunkBytes % 32 == 0, "stages hold whole blocks");
static_assert(kSwizzled || (kChunks == 1 && kK <= 256), "unswizzled boxes are one row of K <= 256");
static_assert(kOutputs <= kThreads, "one output per thread in the reduction");

constexpr int Align(int value, int alignment) { return (value + alignment - 1) / alignment * alignment; }

// Shared memory (shape.py GemvPlan.shared_memory states the same layout). The dynamic
// shared memory is declared 1024-byte aligned (the 128-byte swizzle atom); the kernel traps
// if it is not.
constexpr int kWeightOffset = 0;
constexpr int kScaleOffset = Align(kWeightOffset + kChunks * kChunkStride, 128);  // TMA box
constexpr int kCodeOffset = Align(kScaleOffset + kTileRows * kScaleStride, 16);
constexpr int kXScaleOffset = Align(kCodeOffset + kRows * kCodeStride, 16);
constexpr int kPartialOffset = Align(kXScaleOffset + kRows * kSliceBlocks * 4, 16);
constexpr int kSlotOffset = kPartialOffset + kWarps * 32 * 4 * 4;
constexpr int kBarrierOffset = Align(kSlotOffset + (kSplit > 1 ? kSplit * kOutputs * 4 : 0), 8);
constexpr int kSharedBytes = kBarrierOffset + (kChunks + 1) * 8;
static_assert(kSharedBytes == MM3_SHARED_BYTES, "shape.py and kernel.cu disagree on the layout");

// Diagnostic phase trace (MM3_TRACE builds only, scripts/microbenchmarks/gemv_bench.py
// --trace): thread 0 of every CTA records clock64 at each phase boundary, plus the
// globaltimer at entry and exit and its SM id; mm3_mxfp8_gemv_trace copies the table out.
constexpr int kGridCtas = kN / kTileRows * kSplit;
constexpr int kTraceSlots = 16;
#if MM3_TRACE
__device__ unsigned long long g_trace[kGridCtas * kTraceSlots];
__device__ __forceinline__ void Stamp(int slot) {
  if (threadIdx.x == 0) g_trace[blockIdx.x * kTraceSlots + slot] = clock64();
}
__device__ __forceinline__ void StampTimer(int slot) {
  if (threadIdx.x == 0) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    g_trace[blockIdx.x * kTraceSlots + slot] = now;
  }
}
__device__ __forceinline__ void StampSm() {
  if (threadIdx.x == 0) {
    unsigned int sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    g_trace[blockIdx.x * kTraceSlots + 15] = sm;
  }
}
#else
__device__ __forceinline__ void Stamp(int) {}
__device__ __forceinline__ void StampTimer(int) {}
__device__ __forceinline__ void StampSm() {}
#endif

}  // namespace

// Byte offset of (row r, 16-byte chunk h of 128-byte segment `segment`) inside a stage.
__device__ __forceinline__ int StageOffset(int r, int segment, int h) {
  if constexpr (kSwizzled) return segment * kTileRows * 128 + r * 128 + ((h ^ (r & 7)) << 4);
  return r * kChunkBytes + segment * 128 + (h << 4);
}

// Grid (N / 16) * SPLIT, cluster (SPLIT, 1, 1) when SPLIT > 1, block 32 * WARPS, dynamic
// shared memory MM3_SHARED_BYTES (kernel.cpp states them).
// w_map: TMA map of w [N, K] E4M3 (3-D {128, N, K / 128} swizzled, or 2-D {K, N});
// s_map: TMA map of s [N, K/32] (2-D, SPLIT > 1 only); x [rows, K] bf16 (chained);
// w_scales: s itself (contiguous [16, K/32] tile copies when SPLIT == 1) | y [rows, N] bf16;
// stage_before_wait: 0 for the DIRECT entry, 1 for the GRID_WAIT entry (step 1), uniform.
// The activation is not const __restrict__ and is read with ld.global.cg, so its loads
// stay coherent; weights and scales are read only by TMA and bulk copies. (The body stays
// in the __global__ function: as an inlined device-function template, ptxas no longer
// overlapped the stages' MMAs and the span grew by 0.2-0.4 us.)
extern "C" __global__ void __launch_bounds__(kThreads, MM3_MIN_BLOCKS)
    mm3_mxfp8_gemv(const __grid_constant__ CUtensorMap w_map,
                   const __grid_constant__ CUtensorMap s_map, const __nv_bfloat16* x,
                   const uint8_t* __restrict__ w_scales, __nv_bfloat16* __restrict__ y,
                   int stage_before_wait) {
  extern __shared__ __align__(1024) uint8_t smem[];
  if constexpr (kSwizzled) {
    if ((mm3::SharedAddress(smem) & 1023u) != 0u) __trap();  // TMA swizzle atom alignment
  }
  uint8_t* weights = smem + kWeightOffset;
  uint8_t* scales = smem + kScaleOffset;
  uint8_t* codes = smem + kCodeOffset;
  float* x_scales = reinterpret_cast<float*>(smem + kXScaleOffset);
  float* partial = reinterpret_cast<float*>(smem + kPartialOffset);
  float* slots = reinterpret_cast<float*>(smem + kSlotOffset);
  uint64_t* barriers = reinterpret_cast<uint64_t*>(smem + kBarrierOffset);
  uint64_t* reduction = barriers + kChunks;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tile = static_cast<int>(blockIdx.x) / kSplit;
  const int split = static_cast<int>(blockIdx.x) % kSplit;  // == %cluster_ctarank
  StampTimer(12);
  Stamp(0);
  StampSm();

  // 1. One thread initializes the mbarriers and issues every weight and scale copy (a few
  // TMA instructions). With stage_before_wait (the GRID_WAIT entry) it issues them before
  // the grid-dependency wait, so the weights stream while the predecessor runs. Without it
  // (the DIRECT entry, whose wait returns at once) it issues them just after every warp
  // has requested its first activation batch: requests queue at the SM in issue order, and
  // activation loads issued behind the weights came back 0.7-1.9 us late.
  const auto issue_copies = [&]() {
    const uint64_t policy = kEvictFirst ? mm3::EvictFirstPolicy() : 0;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      mm3::ArriveExpectTx(barriers + c, kChunkStride + (c == 0 ? kScaleCopyBytes : 0));
    }
    if constexpr (kSplit == 1) {
      mm3::BulkCopy<kEvictFirst>(scales,
                                 w_scales + static_cast<int64_t>(tile) * kTileRows * kBlocks,
                                 kScaleCopyBytes, barriers, policy);
    } else {
      mm3::TensorCopy2d<kEvictFirst>(scales, &s_map, split * kSliceBlocks, tile * kTileRows,
                                     barriers, policy);
    }
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      if constexpr (kSwizzled) {
        mm3::TensorCopy3d<kEvictFirst>(weights + c * kChunkStride, &w_map, 0, tile * kTileRows,
                                       (split * kSlice + c * kChunkBytes) / 128, barriers + c,
                                       policy);
      } else {
        mm3::TensorCopy2d<kEvictFirst>(weights, &w_map, 0, tile * kTileRows, barriers, policy);
      }
    }
  };
  const auto setup = [&]() {
    mm3::PrefetchTensorMap(&w_map);
    if constexpr (kSplit > 1) mm3::PrefetchTensorMap(&s_map);
#pragma unroll
    for (int c = 0; c <= kChunks; ++c) mm3::InitBarrier(barriers + c, 1);
    mm3::FenceBarrierInit();
    issue_copies();
  };
  if (stage_before_wait != 0 && threadIdx.x == 0) setup();

  // 2. The activation slice: coherent loads after the wait, quantized in lane quads.
  mm3::GridDependencyWait();
  mm3::LaunchDependents();
  Stamp(3);
  {
    // Batches of up to 4 coherent 16-byte loads per thread, all issued before use.
    const __nv_bfloat16* x_slice = x + static_cast<int64_t>(split) * kSlice;
#pragma unroll 1
    for (int base = 0; base < kPasses; base += kBatch) {
      uint4 packed[kBatch];
#pragma unroll
      for (int q = 0; q < kBatch; ++q) {
        const int i = static_cast<int>(threadIdx.x) + (base + q) * kThreads;
        packed[q] = make_uint4(0u, 0u, 0u, 0u);
        if (base + q < kPasses && i < kGroups) {
          packed[q] = mm3::LoadCoherent16(x_slice + static_cast<int64_t>(i / kGroupsPerRow) * kK +
                                          (i % kGroupsPerRow) * 8);
        }
      }
      if (base == 0) {
        // DIRECT builds: the weights go out right behind thread 0's first activation
        // batch (the other warps' batches leave at the same time).
        if (stage_before_wait == 0 && threadIdx.x == 0) setup();
        __syncthreads();  // the mbarriers are initialized before anyone waits on them
        if constexpr (kSplit > 1) mm3::ClusterArriveRelaxed();
        Stamp(1);
      }
#pragma unroll
      for (int q = 0; q < kBatch; ++q) {
        // A lane quad is either all inside [0, kGroups) or all outside it (both are
        // multiples of 4), so idle quads never mix into a real block.
        const int i = static_cast<int>(threadIdx.x) + (base + q) * kThreads;
        uint32_t scale_byte;
        const uint2 quantized = mm3::QuantizeGroup8(packed[q], scale_byte);
        if (base + q < kPasses && i < kGroups) {
          const int row = i / kGroupsPerRow;
          const int group = i % kGroupsPerRow;
          *reinterpret_cast<uint2*>(codes + row * kCodeStride + group * 8) = quantized;
          if ((lane & 3) == 0) {
            x_scales[row * kSliceBlocks + group / 4] = mm3::E8m0ToFloat(scale_byte);
          }
        }
      }
    }
  }
  Stamp(4);
  __syncthreads();
  Stamp(5);

  // 3. Tensor-core products, stage by stage as the copies land. A warp's MMAs are issued
  // as soon as their stage lands, and each result is folded into the accumulator kLag
  // MMAs later (or at the end), in issue order: warps issue in order and one MMA's
  // latency is ~380 cycles, so folding right after each MMA serialized the warp.
  const int g = lane >> 2;  // weight rows g, g + 8; activation row (B column) g
  const int t = lane & 3;   // activation rows 2t, 2t + 1 of the accumulator
  const int matrix_row = (lane & 7) + 8 * ((lane >> 3) & 1);
  const int matrix_half = lane >> 4;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (warp < kChunkBlocks) {
    float d[kLag][4];
    // Fold MMA `item` (stage item / kPerStage, the warp's q-th block of it) into acc.
    const auto fold = [&](int item) {
      const int local = warp + (item % kPerStage) * kWarps;
      if (local >= kChunkBlocks) return;  // this warp has no such block (warp-uniform)
      const int block = (item / kPerStage) * kChunkBlocks + local;  // block of the slice
      const float w_lo = mm3::E8m0ToFloat(scales[g * kScaleStride + block]);
      const float w_hi = mm3::E8m0ToFloat(scales[(g + 8) * kScaleStride + block]);
      const float x0 = 2 * t < kRows ? x_scales[(2 * t) * kSliceBlocks + block] : 0.0f;
      const float x1 = 2 * t + 1 < kRows ? x_scales[(2 * t + 1) * kSliceBlocks + block] : 0.0f;
      const float(&r)[4] = d[item % kLag];
      acc[0] = fmaf(r[0], w_lo * x0, acc[0]);
      acc[1] = fmaf(r[1], w_lo * x1, acc[1]);
      acc[2] = fmaf(r[2], w_hi * x0, acc[2]);
      acc[3] = fmaf(r[3], w_hi * x1, acc[3]);
    };
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      mm3::WaitBarrier(barriers + c, 0);
      if (c == 0) Stamp(6);
      if (c == kChunks - 1) Stamp(7);
      const uint8_t* stage = weights + c * kChunkStride;
#pragma unroll
      for (int q = 0; q < kPerStage; ++q) {
        const int item = c * kPerStage + q;
        if (item >= kLag) fold(item - kLag);
        const int local = warp + q * kWarps;
        if (local < kChunkBlocks) {
          const int block = c * kChunkBlocks + local;  // block of the slice
          uint32_t a[4];
          const int column = local * 32 + matrix_half * 16;  // byte of the stage row
          mm3::LoadMatrixX4(stage + StageOffset(matrix_row, column / 128, (column % 128) / 16), a);
          uint32_t b0 = 0u;
          uint32_t b1 = 0u;
          if (g < kRows) {
            const uint8_t* row_codes = codes + g * kCodeStride + 32 * block + 4 * t;
            b0 = *reinterpret_cast<const uint32_t*>(row_codes);
            b1 = *reinterpret_cast<const uint32_t*>(row_codes + 16);
          }
          mm3::MmaE4m3(d[item % kLag], a, b0, b1);
        }
      }
    }
#pragma unroll
    for (int item = kItems > kLag ? kItems - kLag : 0; item < kItems; ++item) fold(item);
  }

  Stamp(8);
  // 4. Warp-order reduction; thread (m, j) owns weight row m and activation row j.
#pragma unroll
  for (int i = 0; i < 4; ++i) partial[(warp * 32 + lane) * 4 + i] = acc[i];
  __syncthreads();
  const int m = static_cast<int>(threadIdx.x) % kTileRows;
  const int j = static_cast<int>(threadIdx.x) / kTileRows;
  float sum = 0.0f;
  if (static_cast<int>(threadIdx.x) < kOutputs) {
    const int source = ((m % 8) * 4 + j / 2) * 4 + (m / 8) * 2 + (j & 1);
    sum = partial[source];
#pragma unroll
    for (int contributor = 1; contributor < kWarps; ++contributor) {
      sum += partial[contributor * 32 * 4 + source];
    }
  }
  Stamp(9);
  const int64_t out = static_cast<int64_t>(j) * kN + tile * kTileRows + m;  // valid for j < rows
  if constexpr (kSplit == 1) {
    if (static_cast<int>(threadIdx.x) < kOutputs) y[out] = __float2bfloat16_rn(sum);
    Stamp(11);
    StampTimer(13);
  } else {
    // Every CTA of the cluster has initialized its mbarriers (arrived before step 1).
    mm3::ClusterWait();
    if (split == 0) {
      if (threadIdx.x == 0) {
        mm3::ArriveExpectTx(reduction, static_cast<uint32_t>((kSplit - 1) * kOutputs * 4));
      }
      if (static_cast<int>(threadIdx.x) < kOutputs) {
        mm3::WaitClusterBarrier(reduction, 0);
        Stamp(10);
#pragma unroll
        for (int s = 1; s < kSplit; ++s) sum += slots[s * kOutputs + threadIdx.x];
        y[out] = __float2bfloat16_rn(sum);
        Stamp(11);
        StampTimer(13);
      }
    } else if (static_cast<int>(threadIdx.x) < kOutputs) {
      mm3::StoreAsync(mm3::MapShared(mm3::SharedAddress(slots + split * kOutputs + threadIdx.x), 0),
                      sum, mm3::MapShared(mm3::SharedAddress(reduction), 0));
      Stamp(11);
      StampTimer(13);
    }
  }
}


#if MM3_TRACE
// Diagnostic entry: copy the phase trace [CTAs, 16] out (grid 1, block 256).
extern "C" __global__ void mm3_mxfp8_gemv_trace(unsigned long long* __restrict__ out) {
  for (int i = static_cast<int>(threadIdx.x); i < kGridCtas * kTraceSlots; i += blockDim.x) {
    out[i] = g_trace[i];
  }
}
#endif

// Diagnostic entry (tests): the GEMV's activation quantizer alone over the whole of x,
// with the same lane-quad code path (QuantizeGroup8). Grid 1, block 32 * WARPS.
// x [rows, K] bf16 | codes [rows, K] E4M3, scales [rows, K/32] E8M0.
extern "C" __global__ void __launch_bounds__(kThreads, 1)
    mm3_mxfp8_quantize(const __nv_bfloat16* x, uint8_t* __restrict__ codes,
                       uint8_t* __restrict__ scales) {
  mm3::GridDependencyWait();
  mm3::LaunchDependents();
  const int lane = static_cast<int>(threadIdx.x) & 31;
  constexpr int kAllGroups = kRows * kK / 8;
#pragma unroll 1
  for (int base = 0; base < kAllGroups; base += kThreads) {
    const int i = base + static_cast<int>(threadIdx.x);
    const uint4 packed = i < kAllGroups ? mm3::LoadCoherent16(x + static_cast<int64_t>(i) * 8)
                                        : make_uint4(0u, 0u, 0u, 0u);
    uint32_t scale_byte;
    const uint2 quantized = mm3::QuantizeGroup8(packed, scale_byte);
    if (i < kAllGroups) {
      *reinterpret_cast<uint2*>(codes + static_cast<int64_t>(i) * 8) = quantized;
      if ((lane & 3) == 0) scales[i / 4] = static_cast<uint8_t>(scale_byte);
    }
  }
}
