// The EAGLE3 cycle's commit and draft tail (SM103a).
//
// See kernel.py for the operator contracts and reference.py for the semantics, which
// these kernels implement word for word. Build constants: MM3_ROWS (CycleControlShape)
// and the word indices of reference.word_defines() (MM3_CW_*, MM3_SW_*, MM3_CNT_*,
// MM3_RS_*, MM3_RF_*, MM3_MODE_*).
//
// mm3_cycle_commit  one warp; lane 0 decides A and r (vLLM's acceptance, vllm_random.h)
//                   and advances control, token_log, argmax_log and counters; it writes
//                   the results draft_in [R], sel [1] and pos1..pos3 [16] (word 0 the
//                   base position of draft pass 1..3, words 1..15 zero; every build).
// mm3_draft_tail    one warp; lane 0 writes tok1..tok3 at COMMITTED_LEN + 1..3, skipping
//                   positions below FORCED_END.
//
// Both kernels are a few dozen scalar loads and stores; every rank runs them on
// identical inputs (rowstats and the state are rank-identical), so all ranks commit
// identically without communicating. State is read with coherent (L2) loads: it is
// written by earlier graph nodes, the previous replay or the host.
#include <cstdint>

#include "control/vllm_random.h"
#include "_lamport.h"

#if !defined(MM3_ROWS) || !defined(MM3_CW_COMMITTED_LEN) || !defined(MM3_RS_FLAGS)
#error "build kernels/cycle_control through kernel.py (CycleControlShape + word defines)"
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1030
#error "MiniMax-M3 kernels target SM103a (GB300)"
#endif

namespace {

constexpr int kRows = MM3_ROWS;
constexpr int kDrafts = kRows - 1;
constexpr int kTailTokens = 3;
static_assert(kRows >= 1 && kRows <= 4, "verify rows K + 1 with K <= 3");
static_assert(MM3_CNT_HIST + kDrafts < MM3_CNT_FORCED, "histogram words fit before FORCED");

__device__ __forceinline__ int32_t Load(const int32_t* address) {
  return mm3::LoadCoherentI32(address);
}

__device__ __forceinline__ int32_t RowStat(const int32_t* rowstats, int row, int word) {
  return Load(rowstats + row * MM3_ROWSTAT_WORDS + word);
}

// values[index] through selects over compile-time indices: a runtime index into a
// register array would put it in a stack frame.
__device__ __forceinline__ int32_t Pick(const int32_t (&values)[kRows], int index) {
  int32_t value = values[0];
#pragma unroll
  for (int k = 1; k < kRows; ++k) value = index == k ? values[k] : value;
  return value;
}

}  // namespace

// rowstats is the chained input (token_sample's result); accept_rates and sampling are
// host-written words; control, token_log, argmax_log and counters are the decode state
// this kernel advances. capacity is the shorter of the two logs.
extern "C" __global__ void __launch_bounds__(32)
    mm3_cycle_commit(const int32_t* rowstats, int32_t* control, int32_t* token_log,
                     int32_t* argmax_log, const int32_t* sampling, const float* accept_rates,
                     int32_t* counters, int32_t* draft_in, int32_t* sel, int32_t* pos1,
                     int32_t* pos2, int32_t* pos3, int capacity) {
  mm3::GridDependencyWait();
  mm3::LaunchDependents();
  if (threadIdx.x != 0) return;

  const int p = Load(control + MM3_CW_COMMITTED_LEN);
  const int forced_end = Load(control + MM3_CW_FORCED_END);
  if (p < 0 || p >= capacity - kRows) __trap();  // no signed overflow near INT32_MAX
  int32_t argmax[kRows];
  int32_t flags[kRows];
  int fallback_rows = 0;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    argmax[r] = RowStat(rowstats, r, MM3_RS_ARGMAX);
    flags[r] = RowStat(rowstats, r, MM3_RS_FLAGS);
    if (flags[r] & MM3_RF_UNSUPPORTED) __trap();
    fallback_rows += (flags[r] & MM3_RF_FALLBACK) ? 1 : 0;
  }
  const int mode = Load(sampling + MM3_SW_MODE);
  if (mode != MM3_MODE_REAL && mode != MM3_MODE_SYNTHETIC) __trap();
  if (mode == MM3_MODE_SYNTHETIC && kDrafts == 0) __trap();
  const float temperature = __int_as_float(Load(sampling + MM3_SW_TEMPERATURE_BITS));
  if (!(temperature >= 0.0f)) __trap();
  const bool greedy = temperature == 0.0f;
  // Drafts d1..dK and, for a forced cycle, the committed tokens, before any write.
  int32_t next[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j) next[j] = Load(token_log + p + j + 1);

  const bool forced = p + 1 < forced_end;
  bool excluded = false;
  int accepted = 0;
  int32_t token;
  if (forced) {
    accepted = min(kDrafts, forced_end - p - 2);
    token = Pick(next, accepted);
  } else if (kDrafts == 0) {
    token = greedy ? argmax[0] : RowStat(rowstats, 0, MM3_RS_WINNER_FULL);
  } else {
    const uint64_t seed =
        static_cast<uint64_t>(static_cast<uint32_t>(Load(sampling + MM3_SW_SEED_LO))) |
        (static_cast<uint64_t>(static_cast<uint32_t>(Load(sampling + MM3_SW_SEED_HI))) << 32);
    while (accepted < kDrafts) {
      const float u = mm3v::Rand32(seed, static_cast<int64_t>(p) + accepted);
      bool ok;
      if (mode == MM3_MODE_SYNTHETIC) {
        ok = u < mm3::LoadCoherentF32(accept_rates + accepted);
      } else if (greedy) {
        ok = Pick(next, accepted) == Pick(argmax, accepted);
      } else {
        ok = u < __int_as_float(RowStat(rowstats, accepted, MM3_RS_P_DRAFT));
      }
      if (!ok) break;
      ++accepted;
    }
    if (greedy) {
      token = Pick(argmax, accepted);
    } else if (accepted < kDrafts) {
      token = RowStat(rowstats, accepted, MM3_RS_WINNER_EXCL);
      excluded = true;
    } else {
      token = RowStat(rowstats, kDrafts, MM3_RS_WINNER_FULL);
    }
  }

#pragma unroll
  for (int j = 0; j < kRows; ++j) draft_in[j] = j < accepted ? next[j] : token;
  sel[0] = accepted;
  token_log[p + accepted + 1] = token;
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    if (i <= accepted) argmax_log[p + i + 1] = argmax[i];
  }
  control[MM3_CW_COMMITTED_LEN] = p + accepted + 1;
  control[MM3_CW_NEXT_TOKEN] = token;
  control[MM3_CW_ACCEPTED_DRAFTS] = accepted;
  control[MM3_CW_CYCLE] =
      static_cast<int32_t>(static_cast<uint32_t>(Load(control + MM3_CW_CYCLE)) + 1U);  // wraps
  control[MM3_CW_VERIFY_BASE] = p;
  int32_t* const positions[MM3_DRAFT_PASSES] = {pos1, pos2, pos3};
#pragma unroll
  for (int k = 0; k < MM3_DRAFT_PASSES; ++k) {
    // p + A + k as a wrapping int32 (it is only a value; the logs bound p far below).
    const uint32_t base =
        k == 0 ? static_cast<uint32_t>(p) : static_cast<uint32_t>(p) + accepted + k;
    positions[k][0] = static_cast<int32_t>(base);
#pragma unroll
    for (int w = 1; w < MM3_POSITION_WORDS; ++w) positions[k][w] = 0;
  }
  if (forced) {
    counters[MM3_CNT_FORCED] = Load(counters + MM3_CNT_FORCED) + 1;
  } else {
    counters[MM3_CNT_CYCLES] = Load(counters + MM3_CNT_CYCLES) + 1;
    counters[MM3_CNT_ACCEPTED] = Load(counters + MM3_CNT_ACCEPTED) + accepted;
    counters[MM3_CNT_HIST + accepted] = Load(counters + MM3_CNT_HIST + accepted) + 1;
    counters[MM3_CNT_FALLBACK_ROWS] = Load(counters + MM3_CNT_FALLBACK_ROWS) + fallback_rows;
    if (excluded && (Pick(flags, accepted) & MM3_RF_EMPTY_RESIDUAL)) {
      counters[MM3_CNT_EMPTY_RESIDUAL] = Load(counters + MM3_CNT_EMPTY_RESIDUAL) + 1;
    }
  }
}

// tok3 is the chained input (the last draft head's token); tok1, tok2 and control are
// read after the dependency wait like every other input.
extern "C" __global__ void __launch_bounds__(32)
    mm3_draft_tail(const int32_t* tok3, const int32_t* tok1, const int32_t* tok2,
                   const int32_t* control, int32_t* token_log, int capacity) {
  mm3::GridDependencyWait();
  mm3::LaunchDependents();
  if (threadIdx.x != 0) return;
  const int base = Load(control + MM3_CW_COMMITTED_LEN);
  const int forced_end = Load(control + MM3_CW_FORCED_END);
  if (base < 0 || base >= capacity - kTailTokens) __trap();
  const int32_t tokens[kTailTokens] = {Load(tok1), Load(tok2), Load(tok3)};
#pragma unroll
  for (int k = 1; k <= kTailTokens; ++k) {
    if (base + k >= forced_end) token_log[base + k] = tokens[k - 1];
  }
}
