// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The two vLLM glue kernels of the W16 in-graph verify (SM103a): the step's LM head
// (lm_head/lm_head.cu), token sampler (sampler/token_sampler.cu) and cycle commit
// (control/cycle_control.cu) run inside the W16 FULL graph; these kernels hand them the
// step's drafts and hand their result back in the layout of vLLM's SamplerOutput.
//
//   w16_verify_drafts   token_log[p + r] = input_ids[r] for r = 1 .. MM3_ROWS - 1, with
//                       p = positions[0]. vLLM's step input rows 1..K are the drafts being
//                       verified; row r's logits judge the token at p + r + 1, which the
//                       sampler and the commit read from token_log (as the original draft tail
//                       left them). The sampler reads token_log before its grid-dependency
//                       wait, so this kernel is the first W16 launch of the step, hundreds of
//                       launches ahead of the sampler.
//   w16_verify_outputs  vLLM's SamplerOutput words from the commit's results:
//                       out as int64 [MM3_ROWS]: sampled[j] = draft_in[j] for j <= A, else -1
//                       (the accepted drafts, then the committed token); out words
//                       MM3_NUM_SAMPLED_WORD and MM3_NUM_REJECTED_WORD (int32, each 16-byte
//                       aligned): num_sampled = A + 1 and num_rejected = MM3_ROWS - 1 - A;
//                       every other word 0; A = sel[0] (clamped to 0 .. K).
//
// Both read their inputs after the grid-dependency wait and trigger their dependents after
// their writes, so they keep the step's PDL chain. Neither can trap: an out-of-range
// position writes nothing (the commit then traps on the same position, as originally).
//
// Build constants: MM3_ROWS (verify rows, 4), MM3_PACKED_WORDS (int32 words of `out`) and the
// two counts' word offsets MM3_NUM_SAMPLED_WORD, MM3_NUM_REJECTED_WORD. Grid 1, block 32.
#include <cstdint>

#include "_lamport.h"

#if !defined(MM3_ROWS) || !defined(MM3_PACKED_WORDS) || !defined(MM3_NUM_SAMPLED_WORD) || \
    !defined(MM3_NUM_REJECTED_WORD)
#error "build step/verify through step/verify.py (the shape defines)"
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1030
#error "MiniMax-M3 kernels target SM103a (GB300)"
#endif

static_assert(MM3_ROWS >= 2 && MM3_ROWS <= 32, "one draft row per lane");
static_assert(MM3_NUM_SAMPLED_WORD >= 2 * MM3_ROWS && MM3_NUM_SAMPLED_WORD % 4 == 0,
              "num_sampled after the sampled ids, 16-byte aligned");
static_assert(MM3_NUM_REJECTED_WORD > MM3_NUM_SAMPLED_WORD && MM3_NUM_REJECTED_WORD % 4 == 0 &&
                  MM3_NUM_REJECTED_WORD < MM3_PACKED_WORDS,
              "num_rejected after num_sampled, 16-byte aligned, inside the packed words");

// positions: vLLM's int64 positions of the step's rows (the runner's persistent buffer);
// input_ids: its int32 token ids of the same rows; token_log: this rank's int32 [capacity].
extern "C" __global__ void __launch_bounds__(32)
    w16_verify_drafts(const long long* positions, const int32_t* input_ids, int32_t* token_log,
                      int capacity) {
  mm3::GridDependencyWait();
  const int row = static_cast<int>(threadIdx.x);
  if (blockIdx.x == 0 && row > 0 && row < MM3_ROWS) {
    const long long p = __ldcg(positions);
    const long long at = p + row;
    if (p >= 0 && at < static_cast<long long>(capacity)) {
      token_log[at] = __ldcg(input_ids + row);
    }
  }
  mm3::LaunchDependents();
}

// draft_in: cycle_commit's int32 [MM3_ROWS] (j < A: the accepted drafts; j >= A: the
// committed token); sel: its int32 [1] (A); out: int32 [MM3_PACKED_WORDS], 16-byte aligned.
extern "C" __global__ void __launch_bounds__(32)
    w16_verify_outputs(const int32_t* draft_in, const int32_t* sel, int32_t* out) {
  mm3::GridDependencyWait();
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int accepted = __ldcg(sel);
    accepted = accepted < 0 ? 0 : (accepted > MM3_ROWS - 1 ? MM3_ROWS - 1 : accepted);
    long long* sampled = reinterpret_cast<long long*>(out);
#pragma unroll
    for (int j = 0; j < MM3_ROWS; ++j) {
      sampled[j] = j <= accepted ? static_cast<long long>(__ldcg(draft_in + j)) : -1LL;
    }
#pragma unroll
    for (int w = 2 * MM3_ROWS; w < MM3_PACKED_WORDS; ++w) {
      out[w] = w == MM3_NUM_SAMPLED_WORD    ? accepted + 1
               : w == MM3_NUM_REJECTED_WORD ? MM3_ROWS - 1 - accepted
                                            : 0;
    }
  }
  mm3::LaunchDependents();
}
