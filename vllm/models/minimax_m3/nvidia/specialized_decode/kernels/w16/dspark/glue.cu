// MiniMax-M3.1 DSpark draft glue of the W16 cycle (kernel.py explains the operators; DSparkGlueShape's fields and
// the draft's constants arrive as MM3_* defines). The o_proj on xq is mm3b.proj_tc's build (kernel.py), not here.
//
//   mm3d_dspark_prologue  grid (R), hidden / 8 threads (768): the block's rows [bonus, mask x (R - 1)] with
//     bonus = control[NEXT_TOKEN] (the commit's next token, at the committed length): residual = the token's
//     embedding row (BF16, copied), normed = draft layer 0's Gemma input norm of it,
//     bf16((x * rsqrt(sum x^2 / H + 1e-6)) * (1 + w)), and anchor[0] = bonus. The sum of squares follows the
//     all-reduce consumer's documented order (lamport/gemma_norm.h): thread t holds values 8 t .. 8 t + 7 and adds
//     their squares from +0, each warp sums its lanes with the xor butterfly 16 .. 1, and the 24 warp sums are added
//     from +0 in warp order. That is mm3.prologue's 8-CTA cluster order (CTA c, warp w is warp 3 c + w here), and the
//     reference's ops.sum_squares, so normed is the reference's Gemma norm bit for bit. A bonus outside the
//     embedding traps (as mm3.prologue's token check does).
//   mm3d_dspark_tap  grid (R), 256 threads: fc_x[r][tap * H + j] = x[r][j], the raw residual (vLLM feeds its fc the
//     residual stream itself, docs/m31-dspark.md section 1); fc_x's other blocks are untouched.
//   mm3d_dspark_spread  grid (R), 256 threads: out[r][rank * H / W + j] = y[r][j] (its bits, -0 included) and +0
//     elsewhere, so the all-reduce's fp32 sum of the W ranks' rows is the replicated fc's BF16 output exactly
//     (x + 0 + ... + 0) and hidden_norm reads bf16(fc) as vLLM's ReplicatedLinear gives it.
//
// Ordering (the W16 cycle chains x and y, and reads control and fc_x as state): every kernel waits for its grid
// dependency (griddepcontrol.wait) before it reads any pointer argument; state and activations are read with
// coherent loads (ld.global.cg), the weights (embedding, gamma) through the read-only path. No kernel signals, polls
// or spins: a CTA's work depends only on data complete at its grid wait, so this file has no cross-CTA or cross-GPU
// protocol. test_source.py checks the wait-first rule on this source.

#include <cuda_bf16.h>

#include <cstdint>

#include "_gemma_norm.h"
#include "_lamport.h"

#if !defined(MM3_ROWS) || !defined(MM3_HIDDEN) || !defined(MM3_WORLD) || !defined(MM3_MASK_TOKEN) || \
    !defined(MM3_TAPS) || !defined(MM3_NEXT_TOKEN)
#error "build kernels/dspark_glue through kernel.py"
#endif
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
#error "MiniMax-M3.1 dspark_glue targets sm_103a"
#endif

namespace {

constexpr int kRows = MM3_ROWS;
constexpr int kHidden = MM3_HIDDEN;
constexpr int kWorld = MM3_WORLD;
constexpr int kMaskToken = MM3_MASK_TOKEN;
constexpr int kTaps = MM3_TAPS;
constexpr int kNextToken = MM3_NEXT_TOKEN;
// The prologue: one thread per 8 values of a row, one CTA per row.
constexpr int kNormThreads = kHidden / 8;
constexpr int kNormWarps = kNormThreads / 32;
// The copies: 16-byte vectors of BF16 rows.
constexpr int kCopyThreads = 256;
constexpr int kRowVectors = kHidden * 2 / 16;
constexpr int kSliceVectors = kHidden / kWorld * 2 / 16;

static_assert(kRows >= 1 && kRows <= 8, "one to eight rows");
static_assert(kHidden % 256 == 0 && kNormThreads <= 1024, "whole warps of 8 values, one CTA a row");
static_assert(kHidden % kWorld == 0 && (kHidden / kWorld) % 8 == 0, "whole 16-byte vectors per rank slice");
static_assert(kTaps >= 1, "at least one tap");

}  // namespace

// control int32 [16]; embedding [V][H] BF16; gamma [H] fp32 (1 + w); residual, normed [R][H] BF16; anchor int32 [1].
extern "C" __global__ void __launch_bounds__(kNormThreads) mm3d_dspark_prologue(
    const int32_t* control, const __nv_bfloat16* __restrict__ embedding, const float* __restrict__ gamma,
    __nv_bfloat16* residual, __nv_bfloat16* normed, int32_t* anchor, int32_t vocab) {
  __shared__ float warp_sums[kNormWarps];
  const int row = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  mm3::GridDependencyWait();
  const int bonus = mm3::LoadCoherentI32(control + kNextToken);
  if (bonus < 0 || bonus >= vocab) __trap();
  const int id = row == 0 ? bonus : kMaskToken;
  const uint4 x = __ldg(reinterpret_cast<const uint4*>(embedding + static_cast<int64_t>(id) * kHidden) + t);
  const int64_t element = static_cast<int64_t>(row) * kHidden + 8 * t;
  *reinterpret_cast<uint4*>(residual + element) = x;
  float h[8];
  mm3::UnpackBf16(x, h);
  float partial = mm3::SumSquares8(h);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    partial = __fadd_rn(partial, __shfl_xor_sync(0xffffffffU, partial, offset));
  }
  if ((t & 31) == 0) warp_sums[t >> 5] = partial;
  __syncthreads();
  float total = 0.0F;
#pragma unroll
  for (int w = 0; w < kNormWarps; ++w) total = __fadd_rn(total, warp_sums[w]);
  const float rstd = mm3::NormRstd(total, kHidden);
  const float4 ga = __ldg(reinterpret_cast<const float4*>(gamma) + 2 * t);
  const float4 gb = __ldg(reinterpret_cast<const float4*>(gamma) + 2 * t + 1);
  const float g[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
  float y[8];
  mm3::Normalize8(h, rstd, g, y);
  *reinterpret_cast<uint4*>(normed + element) = mm3::PackBf16(y);
  if (row == 0 && t == 0) anchor[0] = bonus;
}

// x [R][H] BF16 (chained); fc_x [R][kTaps * H] BF16 (state: only block `tap` of each row is written).
extern "C" __global__ void __launch_bounds__(kCopyThreads) mm3d_dspark_tap(const __nv_bfloat16* x,
                                                                          __nv_bfloat16* fc_x, int32_t tap) {
  const int row = static_cast<int>(blockIdx.x);
  mm3::GridDependencyWait();
  const uint4* source = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * kHidden);
  uint4* target = reinterpret_cast<uint4*>(fc_x + (static_cast<int64_t>(row) * kTaps + tap) * kHidden);
  for (int v = static_cast<int>(threadIdx.x); v < kRowVectors; v += kCopyThreads) {
    target[v] = mm3::LoadCoherent16(source + v);
  }
}

// y [R][H / W] BF16 (chained); out [R][H] BF16.
extern "C" __global__ void __launch_bounds__(kCopyThreads) mm3d_dspark_spread(const __nv_bfloat16* y,
                                                                             __nv_bfloat16* out, int32_t rank) {
  const int row = static_cast<int>(blockIdx.x);
  mm3::GridDependencyWait();
  const uint4* source = reinterpret_cast<const uint4*>(y + static_cast<int64_t>(row) * (kHidden / kWorld));
  uint4* target = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * kHidden);
  const int first = rank * kSliceVectors;
  for (int v = static_cast<int>(threadIdx.x); v < kRowVectors; v += kCopyThreads) {
    const int j = v - first;
    target[v] = j >= 0 && j < kSliceVectors ? mm3::LoadCoherent16(source + j) : make_uint4(0U, 0U, 0U, 0U);
  }
}
