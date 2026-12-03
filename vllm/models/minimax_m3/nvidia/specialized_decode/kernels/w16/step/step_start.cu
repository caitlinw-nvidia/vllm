// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Start of one W16 decode step in vLLM (SM103a): the two per-step device words that the
// kept W16 kernels read and that the original's dropped kernels used to advance.
//
//   control[MM3_CW_COMMITTED_LEN] = int32(positions[0])
//       The committed length: the position of verify row 0 (row r sits at position
//       control[0] + r). The attention fronts and backs read control word 0 only, and read
//       it before their grid-dependency wait. Originally the install and cycle_commit
//       (control/cycle_control.cu) write it; in vLLM the runner has written the step's
//       positions before the graph replays.
//
//   epoch[0] = (epoch[0] + 1 == 0xFFFFFFFE) ? 0 : epoch[0] + 1
//       The shared epoch word (words.token_sample.state[0]): the O-TAG words of
//       attention/back_route* and AF-SP4's sp4_scores are tagged with it, read after the
//       grid wait. The original token sampler advanced it once per replay with this wrap rule
//       (sampler/token_sampler.cu, `next_launch`); vLLM does not run that sampler, so this
//       kernel advances it once per step instead, on every rank, before any attention layer
//       of the step. It is constant while the step's layers run.
//
// Ordering. Everything happens after the grid-dependency wait: the previous step's kernels
// that read the epoch, and whatever wrote `positions`, are complete. The fronts and backs
// read control word 0 before their own wait, so this write must be complete when the
// layer-0 front launches, not merely when it waits: the step launches exactly one full
// kernel in between, step/input_norm.cu, which triggers its dependents only after its own
// grid wait, and that wait returns only after this grid completed and its stores are
// visible. Launching the layer-0 front directly after this kernel would race.
//
// Build constant: MM3_CW_COMMITTED_LEN (the ControlWord index, 0).
// Grid 1, block 32; thread 0 does the work.
#include <cstdint>

#include "_lamport.h"

#if !defined(MM3_CW_COMMITTED_LEN)
#error "build step/step_start through step/host.py (the control word define)"
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1030
#error "MiniMax-M3 kernels target SM103a (GB300)"
#endif

namespace {

// token_sampler's wrap: the launch counter takes the values 0 .. 0xFFFFFFFD.
constexpr uint32_t kEpochWrap = 0xFFFFFFFEU;

}  // namespace

// positions: vLLM's int64 positions of the step's rows (the runner's persistent input
// buffer, written before the replay); control: this rank's int32[16] control words;
// epoch: this rank's epoch word (word 0 of the int32 state shared by the lo and hi graphs).
extern "C" __global__ void __launch_bounds__(32)
    w16_step_start(const long long* positions, int32_t* control, uint32_t* epoch) {
  mm3::GridDependencyWait();
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const long long position = __ldcg(positions);
    control[MM3_CW_COMMITTED_LEN] = static_cast<int32_t>(position);
    uint32_t next = __ldcg(epoch) + 1U;
    if (next == kEpochWrap) next = 0U;
    epoch[0] = next;
  }
  mm3::LaunchDependents();
}
