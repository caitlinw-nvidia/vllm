// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Layer 0's Gemma input norm of one W16 decode step in vLLM (SM103a).
//
// μLLM's step prologue (control/step_control.cu, mm3_prologue) gathers each row's token
// from its token log, copies the token's embedding row to `residual` and applies layer
// 0's Gemma input norm. In vLLM the model has already embedded the step's tokens, so this
// kernel is that prologue with the gather replaced by vLLM's embedding output `hidden`:
//
//   residual[r] = hidden[r]                                     (bitwise copy)
//   normed[r]   = bf16((h * rsqrtf(sum(h^2) / 6144 + 1e-6)) * gamma),  h = fp32(hidden[r])
//
// with gamma = 1 + input_layernorm.weight of layer 0 (fp32). The arithmetic is the
// prologue's statement for statement, through the same header (_gemma_norm.h: each
// thread's eight squares added in order, the warp xor butterfly, the 8-CTA cluster
// exchange added in the fixed order c = 0..7, warp = 0..warps-1, IEEE division and the
// rsqrtf of the sum), so `normed` equals what mm3_prologue writes for the same embedding
// rows, bit for bit, and equals the all-reduce consumer's norm (allreduce/lamport.cu) of
// the same values. The outputs are the layer-0 front's chained input (`normed`) and the
// layer-0 receive's DIRECT residual input (`residual`), both bf16 [rows, 6144].
//
// Differences from mm3_prologue: `hidden` is an activation written earlier in the CUDA
// graph, so it is read coherently after the grid wait (not through the read-only path);
// there is no control word, token log or embedding table, so nothing can trap.
//
// Ordering. Before the grid wait: the gain loads and the cluster mbarrier setup (weights
// and shared memory only). The kernel triggers its dependents right after its grid wait,
// as mm3_prologue does, so the layer-0 front (which reads control word 0 before its own
// wait) launches only after the step-start kernel before this one completed.
//
// Geometry: grid (8, rows), one 8-CTA thread-block cluster per row (cluster (8, 1, 1) set
// at launch, as μLLM launches the prologue), hidden / 64 = 96 threads per CTA; thread t
// of cluster CTA c owns the eight values [8 j, 8 j + 8) of its row, j = c * 96 + t.
//
// Build constant: MM3_HIDDEN (6144).
#include <cuda_bf16.h>

#include <cstdint>

#include "_gemma_norm.h"
#include "_lamport.h"

#if !defined(MM3_HIDDEN)
#error "build step/input_norm through step/host.py (the hidden-width define)"
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1030
#error "MiniMax-M3 kernels target SM103a (GB300)"
#endif

namespace {

constexpr int kHidden = MM3_HIDDEN;
constexpr int kRecords = kHidden / 8;
constexpr int kThreads = kRecords / mm3::kNormCluster;
constexpr int kWarps = kThreads / 32;
static_assert(kHidden % (mm3::kNormCluster * 8 * 32) == 0, "whole warps per cluster CTA");
static_assert(kThreads <= 1024, "at most 1024 threads per CTA");

}  // namespace

// hidden: vLLM's embedding output [rows, hidden] (graph-written, read coherently); gamma:
// the weight (read-only path); residual, normed: [rows, hidden] outputs, written after the
// grid wait.
extern "C" __global__ void __launch_bounds__(kThreads)
    w16_input_norm(const __nv_bfloat16* hidden, const float* __restrict__ gamma,
                   __nv_bfloat16* residual, __nv_bfloat16* normed) {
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

  const long long element = static_cast<long long>(row) * kHidden + record * 8;
  const uint4 x = mm3::LoadCoherent16(hidden + element);
  *reinterpret_cast<uint4*>(residual + element) = x;
  float h[8];
  mm3::UnpackBf16(x, h);
  const float total = mm3::NormSumSquares(norm, mm3::SumSquares8(h));
  const float rstd = mm3::NormRstd(total, kHidden);
  float y[8];
  mm3::Normalize8(h, rstd, g, y);
  *reinterpret_cast<uint4*>(normed + element) = mm3::PackBf16(y);
}
