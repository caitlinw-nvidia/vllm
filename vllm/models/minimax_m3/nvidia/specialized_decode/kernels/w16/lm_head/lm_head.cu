// Vocabulary-shard BF16 LM head: logits only, or with the cross-rank greedy argmax fused
// in (SM103a).
//
// See kernel.py for the operator contracts. Build constants (HeadShape defines):
// MM3_HIDDEN, MM3_VOCAB_VALID, MM3_VOCAB_PADDED, MM3_ROWS, MM3_WORLD, MM3_KEY_ROUNDING.
//
// Entries: mm3_lm_head_logits (the GEMV and -inf pad logits only, mm3.lm_head_logits)
// and mm3_lm_head_argmax (the same GEMV, then the argmax gather, mm3.lm_head_argmax).
// Both run the same GEMV body, so their logits are bitwise equal.
//
// Work decomposition (adapted from D4/kernels/lm_head, greedy path): the rank's padded
// shard [vocab_padded, hidden] is cut into 16-row tiles; CTA c owns `tiles_per_cta`
// consecutive tiles. Each of the 16 compute warps owns a hidden/16-wide k slice of every
// tile and multiplies it with BF16 m16n8k16 MMAs (fp32 accumulation) against the
// activations of that slice, which every thread holds in registers for the whole launch.
// The 16 warps' partial tiles are summed in shared memory in a fixed warp order, so the
// logits are deterministic. A 17th (producer) warp streams the weights into a ring of
// shared-memory stages with 1-D bulk copies completing on mbarriers, independently of
// the grid-dependency wait (the weights are not written by any graph node).
//
// Logits of the pad rows [vocab_valid, vocab_padded) are written as -inf and never
// enter the argmax.
//
// Argmax: every lane that stores a valid logit folds a 50-bit candidate key into its
// row's shared maximum,
//     key = ordered fp32 bits of the key score (32) | (2^18 - 1 - global index) (18),
// so the maximum key is the largest score with the lowest global index on ties (the
// torch.argmax rule), negative logits included. The key score is the fp32 logit
// (key_rounding fp32, the target head; +0 orders above -0) or the logit rounded to BF16
// with -0 mapped to +0 (key_rounding bf16, the draft heads: vLLM takes the argmax of the
// BF16 head output, where BF16 ties at |logit| 16-32 are common). The logits output is
// the fp32 logit in both builds. Each CTA writes its per-row maximum to
// the workspace and counts itself in `state[1]`; the last CTA to arrive reduces the CTA
// keys, stores one tagged 64-bit record per row into every rank's top1 mailbox
// [parity][row][source], polls its own mailbox until every source's record carries this
// launch's tag, and writes the global winner's index. Every rank reduces the same world
// records, so `tokens` is identical on every rank. No CTA ever waits for another CTA of
// its own grid; only the last CTA waits, for the other ranks.
//
// Records: (key << 14) | tag, tag = 1 + launch % 16383 from the per-instance launch
// counter state[0] (zero-initialized once, advanced by the kernel). The tag is never 0,
// so the zero-filled arena reads as "not yet written", and the two launches sharing a
// parity slot have different tags, so a fast rank can never be mistaken for the current
// launch's record nor overwrite one a slow rank has not read (it cannot finish launch
// n + 1 without this rank's launch n + 1 record, published after this rank read launch n).
#include <cuda_bf16.h>

#include <cstdint>

#include "_lamport.h"

#if !defined(MM3_HIDDEN) || !defined(MM3_VOCAB_VALID) || !defined(MM3_VOCAB_PADDED) || \
    !defined(MM3_ROWS) || !defined(MM3_WORLD) || !defined(MM3_KEY_ROUNDING)
#error "build kernels/lm_head through kernel.py (HeadShape defines)"
#endif
// MM3_KEY_ROUNDING is the identifier fp32 or bf16 (HeadShape.key_rounding).
#define MM3_KEY_ROUNDING_fp32 0
#define MM3_KEY_ROUNDING_bf16 1
#define MM3_PASTE_(a, b) a##b
#define MM3_PASTE(a, b) MM3_PASTE_(a, b)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1030
#error "MiniMax-M3 kernels target SM103a (GB300)"
#endif

namespace {

constexpr int kHidden = MM3_HIDDEN;
constexpr int kVocabValid = MM3_VOCAB_VALID;
constexpr int kVocabPadded = MM3_VOCAB_PADDED;
constexpr int kRows = MM3_ROWS;
constexpr int kWorld = MM3_WORLD;
constexpr int kWarps = 16;                   // compute warps
constexpr int kThreads = (kWarps + 1) * 32;  // + the producer warp
constexpr int kComputeThreads = kWarps * 32;
constexpr int kSliceK = kHidden / kWarps;
constexpr int kSliceBytes = kSliceK * 2;
constexpr int kChunks = kSliceK / 32;
constexpr int kMaxStages = 16;
constexpr int kRowPad = 64;
constexpr int kPartialBytes = kWarps * 32 * 16;  // one tile's warp partials (float4)
constexpr uint32_t kTagBits = 14;
constexpr uint32_t kTagMask = (1U << kTagBits) - 1U;
constexpr uint32_t kIndexBits = 18;
constexpr uint32_t kIndexMask = (1U << kIndexBits) - 1U;
constexpr bool kBf16Key = MM3_PASTE(MM3_KEY_ROUNDING_, MM3_KEY_ROUNDING) != 0;
static_assert(kHidden % (kWarps * 32) == 0 && kChunks <= 16, "whole 32-wide chunks per warp");
static_assert(kVocabPadded % 16 == 0 && kVocabValid <= kVocabPadded, "16-row tiles");
static_assert(kRows >= 1 && kRows <= 8, "MMA n = 8 token columns");
static_assert(kWorld >= 1 && kWorld <= 32, "one lane per source rank");
static_assert(static_cast<long long>(kWorld) * kVocabValid <= (1LL << kIndexBits),
              "global index fits the record");

using Peers = mm3::PeerBases<kWorld>;

__device__ __forceinline__ uint32_t SharedAddress(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void BarrierInit(uint64_t* barrier, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(SharedAddress(barrier)),
               "r"(count));
}

__device__ __forceinline__ void BarrierArrive(uint64_t* barrier) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(
                   SharedAddress(barrier))
               : "memory");
}

__device__ __forceinline__ void BarrierExpectBytes(uint64_t* barrier, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(
                   SharedAddress(barrier)),
               "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void BarrierWait(uint64_t* barrier, uint32_t parity) {
  const uint32_t address = SharedAddress(barrier);
  uint32_t done = 0;
  do {
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(done)
        : "r"(address), "r"(parity)
        : "memory");
  } while (!done);
}

// 1-D bulk copy global -> shared completing on `barrier`; the weights are read once per
// launch, so they are marked first to be evicted from L2.
__device__ __forceinline__ void BulkCopy(void* shared, const void* global, uint32_t bytes,
                                         uint64_t* barrier, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4;" ::"r"(SharedAddress(shared)),
      "l"(global), "r"(bytes), "r"(SharedAddress(barrier)), "l"(policy)
      : "memory");
}

__device__ __forceinline__ uint64_t EvictFirstPolicy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

// Barrier of the 16 compute warps only (the producer warp never takes part).
__device__ __forceinline__ void ComputeBarrier() {
  asm volatile("bar.sync 1, %0;" ::"n"(kComputeThreads) : "memory");
}

__device__ __forceinline__ void Mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One 32-wide k chunk. mma.m16n8k16 sums over k, so any bijection between fragment
// columns and physical k positions gives the same dot products as long as A and B use
// the same one: lane (g = lane / 4, t = lane % 4) holds 8 contiguous values of weight
// rows g and g + 8 (`lo`, `hi`) at k = base + 8 t and the same 8 values of token g's
// activations (`x`); values 0-3 feed the first MMA and 4-7 the second.
__device__ __forceinline__ void MmaChunk(float (&c)[4], const uint4& lo, const uint4& hi,
                                         const uint4& x) {
  Mma16816(c, lo.x, hi.x, lo.y, hi.y, x.x, x.y);
  Mma16816(c, lo.z, hi.z, lo.w, hi.w, x.z, x.w);
}

__device__ __forceinline__ uint32_t OrderedBits(float value) {
  const uint32_t bits = __float_as_uint(value);
  return (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
}

// The score a candidate key orders by (see the file comment).
__device__ __forceinline__ float KeyScore(float logit) {
  if constexpr (kBf16Key) {
    return __fadd_rn(__bfloat162float(__float2bfloat16_rn(logit)), 0.0f);  // -0 -> +0
  } else {
    return logit;
  }
}

// 50-bit key (score bits, inverted global index); larger is better.
__device__ __forceinline__ unsigned long long CandidateKey(float score, int32_t index) {
  return (static_cast<unsigned long long>(OrderedBits(score)) << kIndexBits) |
         static_cast<unsigned long long>(kIndexMask - static_cast<uint32_t>(index));
}

__device__ __forceinline__ int32_t KeyIndex(unsigned long long key) {
  return static_cast<int32_t>(kIndexMask - static_cast<uint32_t>(key & kIndexMask));
}

// Never zero; launches n and n + 2 (one parity slot) always differ.
__device__ __forceinline__ uint32_t EpochTag(uint32_t launch) { return 1U + launch % kTagMask; }

__device__ __forceinline__ unsigned long long WarpMaxU64(unsigned long long value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned long long other = __shfl_xor_sync(0xffffffffU, value, offset);
    value = other > value ? other : value;
  }
  return value;
}

__device__ __forceinline__ void StoreRecord(unsigned long long address,
                                            unsigned long long value) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(address), "l"(value) : "memory");
}

__device__ __forceinline__ unsigned long long LoadRecord(unsigned long long address) {
  unsigned long long value;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
  return value;
}

// Byte offset of record [parity][row][source] in a top1 mailbox.
__device__ __forceinline__ unsigned long long RecordOffset(int parity, int row, int source) {
  return ((static_cast<unsigned long long>(parity) * kRows + row) * kWorld + source) * 8ULL;
}

}  // namespace

namespace {

// The vocabulary GEMV of one CTA, shared by both entries: the producer warp streams the
// CTA's weight tiles through the stage ring, the compute warps write the fp32 logits
// (-inf for pad rows) and, with kArgmax, fold each valid logit's candidate key into
// best[row]. x is read with ld.global.cg after the grid-dependency wait.
//
// Dynamic shared memory: partials [2][kWarps][32] float4 | stages [stages][16][row_stride].
template <bool kArgmax>
__device__ __forceinline__ void HeadGemv(const __nv_bfloat16* x,
                                         const __nv_bfloat16* __restrict__ weight,
                                         float* logits, unsigned long long* best,
                                         uint4* shared_raw, uint64_t* full, uint64_t* empty,
                                         int vocab_offset, int tiles_per_cta, int stage_warps,
                                         int stages) {
  float4* partial = reinterpret_cast<float4*>(shared_raw);
  unsigned char* stage_base = reinterpret_cast<unsigned char*>(shared_raw) + 2 * kPartialBytes;
  const int row_bytes = stage_warps * kSliceBytes;
  const int row_stride = row_bytes + kRowPad;
  const int stage_bytes = 16 * row_stride;
  const int groups = kWarps / stage_warps;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  constexpr int kTiles = kVocabPadded / 16;
  const int tile_begin = static_cast<int>(blockIdx.x) * tiles_per_cta;
  const int tile_count = max(0, min(tiles_per_cta, kTiles - tile_begin));
  const int items = tile_count * groups;

  if (threadIdx.x == 0) {
    for (int s = 0; s < stages; ++s) {
      BarrierInit(&full[s], 1);
      BarrierInit(&empty[s], kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp == kWarps) {
    // Producer: item i -> stage i % stages, refilled once all compute warps released it.
    const uint64_t policy = EvictFirstPolicy();
    for (int item = 0; item < items; ++item) {
      const int slot = item % stages;
      const int round = item / stages;
      if (round > 0) BarrierWait(&empty[slot], (round - 1) & 1);
      if (lane == 0) BarrierExpectBytes(&full[slot], 16U * row_bytes);
      __syncwarp();
      if (lane < 16) {
        const int tile = tile_begin + item / groups;
        const int group = item % groups;
        const unsigned char* source = reinterpret_cast<const unsigned char*>(weight) +
                                      (static_cast<long long>(tile) * 16 + lane) * (kHidden * 2) +
                                      group * row_bytes;
        BulkCopy(stage_base + slot * stage_bytes + lane * row_stride, source,
                 static_cast<uint32_t>(row_bytes), &full[slot], policy);
      }
    }
    mm3::LaunchDependents();
    return;
  }
  mm3::GridDependencyWait();
  // B fragments: token (lane >> 2), k = slice * warp + 8 * (lane & 3) + 32 * chunk.
  // Token columns >= rows read row 0; those MMA columns are never stored.
  const int token = (lane >> 2) < kRows ? (lane >> 2) : 0;
  const __nv_bfloat16* x_row =
      x + static_cast<long long>(token) * kHidden + warp * kSliceK + (lane & 3) * 8;
  uint4 activation[kChunks];
#pragma unroll
  for (int chunk = 0; chunk < kChunks; ++chunk) {
    activation[chunk] = mm3::LoadCoherent16(x_row + chunk * 32);
  }
  if (kArgmax && threadIdx.x < kRows) best[threadIdx.x] = 0ULL;
  ComputeBarrier();
  mm3::LaunchDependents();

  const int group = warp / stage_warps;
  const int fragment = (warp % stage_warps) * kSliceBytes + (lane & 3) * 16;
  const int lo_offset = (lane >> 2) * row_stride + fragment;
  const int hi_offset = lo_offset + 8 * row_stride;
  const float* partial_values = reinterpret_cast<const float*>(partial);
  for (int local = 0; local < tile_count; ++local) {
    float c[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int g = 0; g < groups; ++g) {
      const int item = local * groups + g;
      const int slot = item % stages;
      BarrierWait(&full[slot], (item / stages) & 1);
      if (g == group) {
        const unsigned char* stage = stage_base + slot * stage_bytes;
#pragma unroll
        for (int chunk = 0; chunk < kChunks; ++chunk) {
          const uint4 lo = *reinterpret_cast<const uint4*>(stage + lo_offset + chunk * 64);
          const uint4 hi = *reinterpret_cast<const uint4*>(stage + hi_offset + chunk * 64);
          MmaChunk(c, lo, hi, activation[chunk]);
        }
      }
      __syncwarp();
      if (lane == 0) BarrierArrive(&empty[slot]);
    }
    const int buffer = local & 1;
    partial[(buffer * kWarps + warp) * 32 + lane] = make_float4(c[0], c[1], c[2], c[3]);
    ComputeBarrier();

    // Fixed-order warp sum of this tile: warp w, lane n -> token row n, vocabulary row w.
    if (lane < kRows) {
      const int n = lane;
      const int r = warp;
      const int source_lane = (r & 7) * 4 + (n >> 1);
      const int source_index = (r >> 3) * 2 + (n & 1);
      float sum = 0.0F;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        sum = __fadd_rn(
            sum, partial_values[((buffer * kWarps + w) * 32 + source_lane) * 4 + source_index]);
      }
      const int vocab_row = (tile_begin + local) * 16 + r;
      if (vocab_row < kVocabValid) {
        logits[static_cast<long long>(n) * kVocabPadded + vocab_row] = sum;
        if (kArgmax) atomicMax(&best[n], CandidateKey(KeyScore(sum), vocab_offset + vocab_row));
      } else {
        logits[static_cast<long long>(n) * kVocabPadded + vocab_row] = -INFINITY;
      }
    }
  }
}

}  // namespace

// x is written by an earlier graph node: it is not const __restrict__ and is read with
// ld.global.cg, so nothing reads it through the non-coherent path. The weights are read
// only by the bulk copies.
//
// Grid: ceil(tiles / tiles_per_cta) CTAs of 544 threads; dynamic shared memory holds the
// double-buffered partials and `stages` stages of 16 rows x (stage_warps x slice) bytes.
extern "C" __global__ __launch_bounds__(kThreads, 1) void mm3_lm_head_logits(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ weight, float* logits,
    int tiles_per_cta, int stage_warps, int stages) {
  extern __shared__ uint4 shared_raw[];
  __shared__ uint64_t full[kMaxStages];
  __shared__ uint64_t empty[kMaxStages];
  HeadGemv<false>(x, weight, logits, nullptr, shared_raw, full, empty, 0, tiles_per_cta,
                  stage_warps, stages);
}

// `local` is peers.base[rank], this rank's own top1 mailbox. state and the workspace are
// written by this kernel (and x by an earlier node): none is const __restrict__.
extern "C" __global__ __launch_bounds__(kThreads, 1) void mm3_lm_head_argmax(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ weight, uint32_t* state,
    float* logits, int32_t* tokens, unsigned long long* partials, const Peers peers,
    unsigned long long local, int rank, int vocab_offset, int tiles_per_cta, int stage_warps,
    int stages) {
  extern __shared__ uint4 shared_raw[];
  __shared__ uint64_t full[kMaxStages];
  __shared__ uint64_t empty[kMaxStages];
  __shared__ unsigned long long best[kRows];
  __shared__ int last_cta;
  HeadGemv<true>(x, weight, logits, best, shared_raw, full, empty, vocab_offset, tiles_per_cta,
                 stage_warps, stages);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;

  __syncthreads();
  if (threadIdx.x < kRows) {
    partials[static_cast<long long>(blockIdx.x) * kRows + threadIdx.x] = best[threadIdx.x];
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t previous = atomicAdd(&state[1], 1U);
    last_cta = previous == gridDim.x - 1;
  }
  __syncthreads();
  if (!last_cta) return;
  __threadfence();
  const uint32_t launch = *reinterpret_cast<volatile uint32_t*>(&state[0]);
  const uint32_t tag = EpochTag(launch);
  const int parity = static_cast<int>(launch & 1U);
  if (warp < kRows) {
    unsigned long long key = 0;
    for (int cta = lane; cta < static_cast<int>(gridDim.x); cta += 32) {
      const unsigned long long value = __ldcg(&partials[static_cast<long long>(cta) * kRows + warp]);
      key = value > key ? value : key;
    }
    key = WarpMaxU64(key);
    const unsigned long long record = (key << kTagBits) | tag;
    if (lane == 0) {
      // Static peer indices only (lamport.h PeerBases); the own copy goes through `local`.
#pragma unroll
      for (int target = 0; target < kWorld; ++target) {
        StoreRecord(peers.base[target] + RecordOffset(parity, warp, rank), record);
      }
    }
    unsigned long long winner = 0;
    if (lane < kWorld) {
      const unsigned long long own = local + RecordOffset(parity, warp, lane);
      unsigned long long value = LoadRecord(own);
      while ((value & kTagMask) != tag) value = LoadRecord(own);
      winner = value >> kTagBits;
    }
    winner = WarpMaxU64(winner);
    if (lane == 0) tokens[warp] = KeyIndex(winner);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    state[1] = 0U;
    state[0] = launch + 1U;
  }
}
