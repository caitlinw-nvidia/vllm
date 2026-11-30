// MiniMax-M3.1 DSpark Markov sampling, tensor-parallel form: one draft step per launch on one rank's vocabulary rows,
// then the ranks' arg-max exchange (tp.py explains the operator; DSparkMarkovTpShape's fields arrive as MM3_* defines).
//
// Step i on rank r (kernel.cu's arithmetic, on the rank's rows j = 0 .. V_r - 1, global ids v = r V_r + j):
//   e   = markov_w1[prev]                                           BF16 [rank] (w1 whole on every rank)
//   z_j = bf16(bf16(base[i][j]) + float(bf16(markov_w2[j] . e)))     (the bias in kernel.cu's fp32 FMA order)
//   draft_logits[i][j] = z_j
//   c_j = T == 0 ? z_j : z_j / T + g_v                                (g_v: kernel.cu's Gumbel noise at global id v)
//   key_j = ordered(c_j) << 18 | (2^18 - 1 - v)                      larger is better: the larger score, then the
//                                                                    lower global id; -0 counts as +0 and a NaN
//                                                                    orders below every number (kernel.cu's Better)
//   token = the global id of the largest key over every rank        (identical on every rank)
// so a rank's draft_logits are the replicated form's columns of its rows bit for bit, and the token is the replicated
// form's token. Rotl, Mix, Uniform, Gumbel and the bias loop are kernel.cu's text (test_tp_build.py compares them).
//
// Work: one row a thread, kThreads rows a CTA, kCtas CTAs. Before griddepcontrol.wait a launch reads only what is
// final when it starts (assumption A1 below): prev, the Markov tables, control and sampling. It gathers e and computes
// its row's bias and noise there, so a launch behind a programmatic edge (step 0 behind the draft head) overlaps that
// work with the head. Every access to base, draft_logits, state, token and the mailbox follows the wait.
//
// The protocol (reviewer rule 9: tp.py "The protocol" argues it, test_tp_protocol.py is its CPU checker with injected
// defects, the runtime assertions R1-R5 below and the tests' StallWatch are its runtime hooks).
// Words. state = [s, arrivals, 0, 0, slot[0 .. kCtas - 1]] (int32; a slot is one 64-bit record), zero at allocation:
// s counts the launches on this state instance. The mailbox slice of every rank holds [parity 2][source kWorld] 64-bit
// records and then the rank's own exchange counter x (one 64-bit word no peer writes), all zero at creation: x counts
// the launches on this slice. Every capture of a graph has its own arenas, and so its own slice and x, while captures
// may share one state (AF-SP4's lo and hi cycles, the draft-only graph): the slots are tagged from s, the exchange from
// x. A tag is t(n) = 1 + n % 16383 (never 0); a record is key << 14 | tag.
//   1. Every CTA: its best key -> slot[c] = record(key, t(s)) -> __threadfence (release) ->
//      atomicInc(arrivals, kCtas - 1). The CTA whose atomicInc returns kCtas - 1 is the launch's last; that atomicInc
//      wraps arrivals back to 0.
//   2. The last CTA: __threadfence (acquire) -> reads every slot (each must carry t(s)) -> the rank key; reads x ->
//      stores record(rank key, t(x)) into slot [x & 1][rank] of every rank's mailbox, its own included
//      (st.relaxed.sys) -> polls its own mailbox's slots [x & 1][0 .. kWorld - 1] until each carries t(x) -> the
//      largest key -> token,
//      then state[0] = s + 1 and x = x + 1.
// No CTA waits for another CTA of its grid (only the last CTA waits, for other ranks), so the grid needs no
// co-residency. The kernel never triggers its dependents early: they launch at its completion.
// Assumptions:
//   A1 every input but base is final when a launch starts (DIRECT edges or host writes before the replay; the Markov
//      tables are never written by a graph).
//   A2 on each rank, the launches that share a state instance, and the launches that share a slice, are totally
//      ordered by completion edges (state is a read-write extern and the arena a sequenced resource within a graph;
//      replays of the rank's graphs do not overlap), and every rank runs the same launches on each slice in the same
//      order (rank symmetry: the same graphs replayed in the same order, as the server's replay decisions are made on
//      every rank alike).
//   A3 only this kernel family uses the slice; state and the slice start zero, and are never written by the host.
// Invariants (every rank, every launch, with s and x the launch's counters):
//   I1 reset before use: at a launch's start arrivals == 0 and every slot holds t(s - 1) or 0 (every launch on the
//      state rewrites every slot), so the only slots that carry t(s) are the ones this launch wrote.
//   I2 count: every CTA arrives exactly once (thread 0, after its block reduction; no return precedes it), so exactly
//      one atomicInc returns kCtas - 1, and it is the last arrival.
//   I3 local visibility: each CTA's slot store is ordered before its arrival (release fence) and the last CTA's reads
//      after its own arrival (acquire fence, through the counter's RMW chain): the last CTA reads every slot of the
//      launch. Every CTA reads state[0] before its arrival and only the last CTA writes it, after every arrival; x is
//      read and written by the last CTA only.
//   I4 a mailbox record is never overwritten unread: rank q writes slot [p][q] of rank r's slice only in its launches
//      on that slice with x of parity p, and writes the record of x + 2 only after its launch x + 1 on the slice
//      completed, which needed r's record of x + 1, which r stores only after its launch x completed (A2). So while r
//      polls launch x, the slot holds 0, t(x - 2) or t(x), and t(x - 2) != t(x) (the tag period 16383 is above 2).
//   I5 progress: a launch starts once the rank's earlier launches on its state and slice completed (A2); its last CTA
//      stores its record before it polls and waits only for the other ranks' records of the same x on the same slice,
//      which their launch x stores. By induction on x (and A2's identical sequences) every launch completes.
//   I6 agreement: every rank reduces the same kWorld records (its own read back from its own mailbox), so every rank
//      writes the same token.
// Runtime assertions (each __trap: the context fails instead of writing a wrong token or hanging silently):
//   R1 an arrival that returns kCtas or more (arrivals not reset: I1 or A3 broken);
//   R2 the last CTA finds a slot without t(s): an arrival count left off zero made an early CTA "last" (I1 broken).
//      If every CTA had already stored its slot, the early CTA still reduces the launch's arg-max, exactly one CTA is
//      last and the count stays offset, as in kernel.cu; it never yields a wrong token;
//   R3 a polled record whose tag is none of 0, t(x - 2) and t(x): a rank out of step on the slice (A2) or a foreign
//      writer of it (A3) -- a hang otherwise;
//   R4 prev outside the vocabulary;
//   R5 (watchdog builds only, MM3_WATCHDOG) a poll that has not passed after 2^33 cycles: a rank that never stores.
// A slot, record or counter is one aligned 64-bit access, single-copy atomic, so no reader pairs a tag with a torn key.
// The noise's Horner steps are FMAs and logf is libdevice's, as kernel.cu's.

#include <cuda_bf16.h>

#include <cstdint>

#include "_lamport.h"

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
#error "MiniMax-M3.1 dspark_markov targets sm_103a"
#endif

#if !defined(MM3_ROWS) || !defined(MM3_VOCAB) || !defined(MM3_RANK) || !defined(MM3_WORLD) || !defined(MM3_WATCHDOG)
#error "build kernels/dspark_markov/tp.cu through tp.py (DSparkMarkovTpShape defines)"
#endif

namespace {

constexpr int kRows = MM3_ROWS;
constexpr int kVocab = MM3_VOCAB;
constexpr int kRank = MM3_RANK;
constexpr int kWorld = MM3_WORLD;
constexpr bool kWatchdog = MM3_WATCHDOG != 0;
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
constexpr int kCtas = (kVocab + kThreads - 1) / kThreads;
constexpr int kSlotsPerLane = (kCtas + 31) / 32;
constexpr int kHeaderWords = 4;
constexpr int kVocabTotal = kWorld * kVocab;
constexpr int kCommittedLen = 0;
constexpr int kTemperatureBits = 0;
constexpr int kSeedLo = 2;
constexpr int kSeedHi = 3;
constexpr uint32_t kDraftSalt = 1u << 30;
constexpr uint32_t kTagBits = 14;
constexpr uint32_t kTagMask = (1u << kTagBits) - 1u;
constexpr uint32_t kIndexBits = 18;
constexpr uint32_t kIndexMask = (1u << kIndexBits) - 1u;
constexpr long long kWatchdogCycles = 1LL << 33;

static_assert(kRank % 8 == 0, "the Markov rank is read 8 BF16 at a time");
static_assert(kRows >= 1 && kRows <= 8, "base has at most 8 rows");
static_assert(kWorld >= 2 && kWorld <= 32, "one lane of the last CTA's first warp polls each source rank");
static_assert(static_cast<long long>(kWorld) * kVocab <= (1LL << kIndexBits), "global ids fit the record");

using Peers = mm3::PeerBases<kWorld>;

__device__ __forceinline__ uint32_t Rotl(uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }

__device__ __forceinline__ uint32_t Mix(uint32_t h, uint32_t key) {
  key *= 0xCC9E2D51u;
  key = Rotl(key, 15);
  key *= 0x1B873593u;
  h ^= key;
  h = Rotl(h, 13);
  return h * 5u + 0xE6546B64u;
}

// murmur3_uniform32 (gumbel.py:103-131): hi16 * 2^-16 + (lo16 + 0.5) * 2^-32, both products exact.
__device__ __forceinline__ float Uniform(uint64_t seed, uint32_t position, uint32_t offset) {
  uint32_t h = 0;
  h = Mix(h, static_cast<uint32_t>(seed));
  h = Mix(h, static_cast<uint32_t>(seed >> 32));
  h = Mix(h, position);
  h = Mix(h, offset);
  h ^= 16u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  const float hi = static_cast<float>(h >> 16);
  const float lo = static_cast<float>(h & 0xFFFFu);
  return __fadd_rn(__fmul_rn(hi, 1.52587890625e-05f), __fmul_rn(__fadd_rn(lo, 0.5f), 2.3283064365386963e-10f));
}

// -log(-log(1 - u)) with log1p_neg_stable (gumbel.py:150-208, fp32 path).
__device__ __forceinline__ float Gumbel(float u) {
  float poly = 1.0f / 8.0f;
  poly = __fmaf_rn(u, poly, 1.0f / 7.0f);
  poly = __fmaf_rn(u, poly, 1.0f / 6.0f);
  poly = __fmaf_rn(u, poly, 1.0f / 5.0f);
  poly = __fmaf_rn(u, poly, 1.0f / 4.0f);
  poly = __fmaf_rn(u, poly, 1.0f / 3.0f);
  poly = __fmaf_rn(u, poly, 1.0f / 2.0f);
  poly = __fmaf_rn(u, poly, 1.0f);
  const float series = -__fmul_rn(u, poly);
  const float direct = logf(fmaxf(__fsub_rn(1.0f, u), 5.960464477539063e-08f));
  return -logf(-(u < 0.25f ? series : direct));
}

// The fp32 Markov bias of one vocabulary row w (BF16 [kRank]) against the gathered embedding e: kernel.cu's loop.
__device__ __forceinline__ float MarkovBias(const __nv_bfloat16* __restrict__ w, const float* e) {
  float bias = 0.0f;
  for (int j = 0; j < kRank; j += 8) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(w + j));
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 f = __bfloat1622float2(pairs[p]);
      bias = __fmaf_rn(f.x, e[j + 2 * p], bias);
      bias = __fmaf_rn(f.y, e[j + 2 * p + 1], bias);
    }
  }
  return bias;
}

__device__ __forceinline__ uint32_t OrderedBits(float value) {
  const uint32_t bits = __float_as_uint(value);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// The 50-bit key of (score, global id) (records.py): -0 + 0 is +0 and x + 0 is x for every other x; a NaN gets the
// ordered image 0, below -inf's 0x007FFFFF.
__device__ __forceinline__ unsigned long long CandidateKey(float score, uint32_t index) {
  const float canonical = __fadd_rn(score, 0.0f);
  const uint32_t ordered = canonical != canonical ? 0u : OrderedBits(canonical);
  return (static_cast<unsigned long long>(ordered) << kIndexBits) | (kIndexMask - index);
}

__device__ __forceinline__ int32_t KeyIndex(unsigned long long key) {
  return static_cast<int32_t>(kIndexMask - static_cast<uint32_t>(key & kIndexMask));
}

// Never zero; launches n and n + 2 (one parity slot) always differ.
__device__ __forceinline__ uint32_t EpochTag(uint32_t launch) { return 1u + launch % kTagMask; }

__device__ __forceinline__ unsigned long long WarpMaxU64(unsigned long long value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned long long other = __shfl_xor_sync(0xffffffffu, value, offset);
    value = other > value ? other : value;
  }
  return value;
}

__device__ __forceinline__ void StoreRecord(unsigned long long address, unsigned long long value) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(address), "l"(value) : "memory");
}

__device__ __forceinline__ unsigned long long LoadRecord(unsigned long long address) {
  unsigned long long value;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
  return value;
}

// Byte offset of record [parity][source] in a mailbox slice, and of the rank's exchange counter after the records.
__device__ __forceinline__ unsigned long long RecordOffset(uint32_t parity, int source) {
  return (static_cast<unsigned long long>(parity) * kWorld + static_cast<unsigned int>(source)) * 8ULL;
}
constexpr unsigned long long kCounterOffset = 2ULL * kWorld * 8ULL;

}  // namespace

// base [kRows][cols] fp32 (the draft head's logits of the rank's rows; columns >= kVocab are never read); prev int32
// [1]; markov_w1 [kWorld kVocab][kRank] BF16; markov_w2 [>= kVocab][kRank] BF16 (the rank's rows); control int32 [16];
// sampling int32 [8]; draft_logits [K][kVocab] BF16; state int32 [4 + 2 kCtas]; token int32 [1]. `local` is
// peers.base[rank], this rank's own mailbox slice (lamport.h: the peer table takes static indices only), whose
// exchange counter sits at kCounterOffset. base, prev, control, sampling and state are written by graph nodes or the
// host: none is const __restrict__, and each is read with a coherent load, so no load may be hoisted above the grid
// wait or return stale data across replays.
extern "C" __global__ void __launch_bounds__(kThreads) mm3d_dspark_markov_step_tp(
    const float* base, const int32_t* prev, const __nv_bfloat16* __restrict__ markov_w1,
    const __nv_bfloat16* __restrict__ markov_w2, const int32_t* control, const int32_t* sampling,
    __nv_bfloat16* draft_logits, int32_t* state, int32_t* token, const Peers peers, unsigned long long local,
    int32_t rank, int32_t step, int32_t cols) {
  __shared__ float e[kRank];
  __shared__ unsigned long long warp_best[kWarps];
  __shared__ int last;

  const int t = static_cast<int>(threadIdx.x);
  const int lane = t & 31;
  const int warp = t >> 5;

  // Before the grid wait: only inputs that are final at launch (A1).
  const int previous = __ldcg(prev);
  if (previous < 0 || previous >= kVocabTotal) __trap();  // R4
  for (int k = t; k < kRank; k += kThreads) {
    e[k] = __bfloat162float(markov_w1[static_cast<int64_t>(previous) * kRank + k]);
  }
  const int anchor_position = __ldcg(control + kCommittedLen);
  const float temperature = __int_as_float(__ldcg(sampling + kTemperatureBits));
  const uint64_t seed = (static_cast<uint64_t>(static_cast<uint32_t>(__ldcg(sampling + kSeedHi))) << 32) |
                        static_cast<uint32_t>(__ldcg(sampling + kSeedLo));
  const uint64_t keyed = seed ^ (static_cast<uint64_t>(step) << 32);
  const uint32_t position = static_cast<uint32_t>(anchor_position + step) + kDraftSalt;
  __syncthreads();

  const int j = static_cast<int>(blockIdx.x) * kThreads + t;
  const bool valid = j < kVocab;
  const uint32_t v = static_cast<uint32_t>(rank) * kVocab + static_cast<uint32_t>(j);
  float bias = 0.0f;
  float noise = 0.0f;
  if (valid) {
    bias = MarkovBias(markov_w2 + static_cast<int64_t>(j) * kRank, e);
    if (temperature != 0.0f) noise = Gumbel(Uniform(keyed, position, v));
  }
  const float b = __bfloat162float(__float2bfloat16_rn(bias));

  mm3::GridDependencyWait();
  const uint32_t launch = static_cast<uint32_t>(__ldcg(state));
  const uint32_t tag = EpochTag(launch);
  unsigned long long key = 0ULL;
  if (valid) {
    const float base16 = __bfloat162float(__float2bfloat16_rn(__ldcg(base + static_cast<int64_t>(step) * cols + j)));
    const __nv_bfloat16 z16 = __float2bfloat16_rn(__fadd_rn(base16, b));
    draft_logits[static_cast<int64_t>(step) * kVocab + j] = z16;
    float score = __bfloat162float(z16);
    if (temperature != 0.0f) {
      if (temperature != 1.0f) score = __fdiv_rn(score, temperature);
      score = __fadd_rn(score, noise);
    }
    key = CandidateKey(score, v);
  }
  key = WarpMaxU64(key);
  if (lane == 0) warp_best[warp] = key;
  __syncthreads();
  unsigned long long* const slots = reinterpret_cast<unsigned long long*>(state + kHeaderWords);
  if (t == 0) {
    unsigned long long best = warp_best[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) best = warp_best[w] > best ? warp_best[w] : best;
    slots[blockIdx.x] = (best << kTagBits) | tag;  // step 1: the CTA's slot
    __threadfence();                                // release
    const unsigned int old = atomicInc(reinterpret_cast<unsigned int*>(state + 1), kCtas - 1);
    if (old >= static_cast<unsigned int>(kCtas)) __trap();  // R1
    last = old == static_cast<unsigned int>(kCtas - 1);
  }
  __syncthreads();
  if (!last) return;
  __threadfence();  // acquire, by every thread of the last CTA
  if (warp != 0) return;

  // Step 2, the first warp of the last CTA: the rank key from every slot of this launch.
  unsigned long long rank_key = 0ULL;
#pragma unroll
  for (int k = 0; k < kSlotsPerLane; ++k) {
    const int c = lane + 32 * k;
    if (c < kCtas) {
      const unsigned long long slot = __ldcg(slots + c);
      if (static_cast<uint32_t>(slot & kTagMask) != tag) __trap();  // R2: tagged from s
      const unsigned long long candidate = slot >> kTagBits;
      rank_key = candidate > rank_key ? candidate : rank_key;
    }
  }
  rank_key = WarpMaxU64(rank_key);
  // The exchange is tagged from this slice's counter x (I4 holds per slice).
  const uint32_t exchange = static_cast<uint32_t>(LoadRecord(local + kCounterOffset));
  const uint32_t parity = exchange & 1u;
  const uint32_t exchange_tag = EpochTag(exchange);
  const unsigned long long record = (rank_key << kTagBits) | exchange_tag;
  if (lane == 0) {
#pragma unroll
    for (int target = 0; target < kWorld; ++target) {
      StoreRecord(peers.base[target] + RecordOffset(parity, rank), record);
    }
  }
  unsigned long long winner = 0ULL;
  if (lane < kWorld) {
    const unsigned long long at = local + RecordOffset(parity, lane);
    const uint32_t stale = EpochTag(exchange - 2u);
    [[maybe_unused]] long long start = 0;
    if constexpr (kWatchdog) start = clock64();
    unsigned long long value = LoadRecord(at);
    while (static_cast<uint32_t>(value & kTagMask) != exchange_tag) {
      const uint32_t seen = static_cast<uint32_t>(value & kTagMask);
      if (seen != 0u && seen != stale) __trap();  // R3
      if constexpr (kWatchdog) {
        if (clock64() - start > kWatchdogCycles) __trap();  // R5
      }
      value = LoadRecord(at);
    }
    winner = value >> kTagBits;
  }
  winner = WarpMaxU64(winner);
  if (lane == 0) {
    token[0] = KeyIndex(winner);
    state[0] = static_cast<int32_t>(launch + 1u);
    StoreRecord(local + kCounterOffset, static_cast<unsigned long long>(exchange + 1u));
  }
}
