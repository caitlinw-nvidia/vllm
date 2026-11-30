// Step control of the MiniMax-M3 decode step (SM103a): prologue, step tail, copies.
//
// See kernel.py for the operator contracts. Build constants: MM3_HIDDEN, MM3_ROWS
// (StepControlShape) and the ControlWord indices MM3_CW_* (model.ControlWord).
//
// mm3_prologue     grid (8, rows), one 8-CTA cluster per row, hidden / 64 threads: gathers
//                  token_log[COMMITTED_LEN + r], copies its embedding row to `residual`
//                  and applies layer 0's Gemma input norm with the all-reduce consumer's
//                  cluster reduction (lamport/gemma_norm.h), so a test reproduces it the
//                  same way.
// mm3_step_tail    one thread: the M1 state advance with the FORCED_END rule.
// mm3_copy_rows    grid-stride 32-bit word copy of `rows` rows (tap and inject).
#include <cuda_bf16.h>

#include <cstdint>

#include "_gemma_norm.h"
#include "_lamport.h"

#if !defined(MM3_HIDDEN) || !defined(MM3_ROWS) || !defined(MM3_CW_COMMITTED_LEN)
#error "build kernels/step_control through kernel.py (StepControlShape + ControlWord defines)"
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1030
#error "MiniMax-M3 kernels target SM103a (GB300)"
#endif

namespace {

constexpr int kHidden = MM3_HIDDEN;
constexpr int kRows = MM3_ROWS;
constexpr int kRecords = kHidden / 8;
constexpr int kThreads = kRecords / mm3::kNormCluster;
constexpr int kWarps = kThreads / 32;
static_assert(kHidden % (mm3::kNormCluster * 8 * 32) == 0, "whole warps per cluster CTA");
static_assert(kThreads <= 1024, "at most 1024 threads per CTA");

}  // namespace

// control, token_log: written by the install and the previous replay's step tail (read
// coherently); embedding and gamma are weights (read-only path).
extern "C" __global__ void __launch_bounds__(kThreads)
    mm3_prologue(const int32_t* control, const int32_t* token_log,
                 const __nv_bfloat16* __restrict__ embedding, const float* __restrict__ gamma,
                 __nv_bfloat16* residual, __nv_bfloat16* normed, int capacity, int vocab) {
  __shared__ mm3::NormShared<kWarps> norm;
  const int row = static_cast<int>(blockIdx.y);
  const int record = static_cast<int>(mm3::ClusterCtaRank()) * kThreads +
                     static_cast<int>(threadIdx.x);
  const float4 ga = __ldg(reinterpret_cast<const float4*>(gamma) + 2 * record);
  const float4 gb = __ldg(reinterpret_cast<const float4*>(gamma) + 2 * record + 1);
  const float g[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
  mm3::NormBegin(norm);
  mm3::GridDependencyWait();
  mm3::LaunchDependents();

  const int position = mm3::LoadCoherentI32(control + MM3_CW_COMMITTED_LEN) + row;
  if (position < 0 || position >= capacity) __trap();
  const int token = mm3::LoadCoherentI32(token_log + position);
  if (token < 0 || token >= vocab) __trap();
  const uint4 x = __ldg(reinterpret_cast<const uint4*>(
      embedding + static_cast<long long>(token) * kHidden + record * 8));
  const long long element = static_cast<long long>(row) * kHidden + record * 8;
  *reinterpret_cast<uint4*>(residual + element) = x;
  float h[8];
  mm3::UnpackBf16(x, h);
  const float total = mm3::NormSumSquares(norm, mm3::SumSquares8(h));
  const float rstd = mm3::NormRstd(total, kHidden);
  float y[8];
  mm3::Normalize8(h, rstd, g, y);
  *reinterpret_cast<uint4*>(normed + element) = mm3::PackBf16(y);
}

// Row r forwarded position p + r (p = COMMITTED_LEN) and the head chose tokens[r]:
//   argmax_log[p + r + 1] = tokens[r]
//   next = (p + r + 1 < FORCED_END) ? token_log[p + r + 1] : tokens[r]
//   token_log[p + r + 1] = next
// then NEXT_TOKEN = the last row's next, COMMITTED_LEN = p + rows, CYCLE += 1. With more
// than one row this commits every row, which is right for forced rows (a token-context
// install); M2's verify commit replaces it for drafted rows.
extern "C" __global__ void __launch_bounds__(32)
    mm3_step_tail(const int32_t* tokens, int32_t* control, int32_t* token_log,
                  int32_t* argmax_log, int capacity) {
  mm3::GridDependencyWait();
  mm3::LaunchDependents();
  if (threadIdx.x != 0) return;
  const int committed = mm3::LoadCoherentI32(control + MM3_CW_COMMITTED_LEN);
  const int forced_end = mm3::LoadCoherentI32(control + MM3_CW_FORCED_END);
  const int cycle = mm3::LoadCoherentI32(control + MM3_CW_CYCLE);
  if (committed < 0 || committed + kRows >= capacity) __trap();
  int next = 0;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int position = committed + r;
    const int token = mm3::LoadCoherentI32(tokens + r);
    argmax_log[position + 1] = token;
    next = position + 1 < forced_end ? mm3::LoadCoherentI32(token_log + position + 1) : token;
    token_log[position + 1] = next;
  }
  control[MM3_CW_NEXT_TOKEN] = next;
  control[MM3_CW_COMMITTED_LEN] = committed + kRows;
  control[MM3_CW_CYCLE] = cycle + 1;
}

// destination[r][w] = source[r * source_words + w] for w < copy_words (32-bit words).
// The source is a graph value or a host-written extern: read coherently.
extern "C" __global__ void __launch_bounds__(256)
    mm3_copy_rows(const uint32_t* source, uint32_t* destination, int rows, int source_words,
                  int copy_words) {
  mm3::GridDependencyWait();
  mm3::LaunchDependents();
  const int total = rows * copy_words;
  for (int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); index < total;
       index += static_cast<int>(gridDim.x * blockDim.x)) {
    const int row = index / copy_words;
    const int word = index - row * copy_words;
    destination[index] = __ldcg(source + static_cast<long long>(row) * source_words + word);
  }
}
