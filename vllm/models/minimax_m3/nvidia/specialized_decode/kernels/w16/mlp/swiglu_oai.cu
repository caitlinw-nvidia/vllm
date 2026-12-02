// Clamped SwiGLU-OAI of the MiniMax-M3 shared expert and dense MLP (sm_103a).
//
// gu [rows, 2 * width] BF16 is the gate/up GEMV output, gate columns [0, width) then
// up columns [width, 2 * width) (vLLM's uninterleaved layout). Per element, in fp32
// from the BF16 inputs:
//
//   g = min(gate, 7);  u = clamp(up, -7, 7)
//   h = bf16((g * sigmoid(1.702 * g)) * (u + 1)),  sigmoid(t) = 1 / (1 + expf(-t))
//
// with one BF16 rounding at the end, the arithmetic and order of
// `g * torch.sigmoid(1.702 * g) * (u + 1)` evaluated by PyTorch on CUDA in fp32
// (IEEE division and libm expf; the device code is compiled without fast math).
// Every product is a separate rounded operation (__fmul_rn), so nvcc cannot contract
// it into an FMA.
//
// Build constants (shape record SwigluShape): MM3_WIDTH, MM3_ROWS.
// Grid (ceil(width / 128), rows), 128 threads: one thread per output element.
// The kernel waits on the grid dependency before its only (chained) input and reads
// it with coherent L2 loads.

#include <cuda_bf16.h>

#include <cstdint>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1030
#error "MiniMax-M3 kernels target sm_103a"
#endif
#if !defined(MM3_WIDTH) || !defined(MM3_ROWS)
#error "build with the SwigluShape defines"
#endif

namespace {

constexpr int kWidth = MM3_WIDTH;
constexpr int kThreads = 128;
constexpr float kLimit = 7.0f;
constexpr float kAlpha = 1.702f;

__device__ __forceinline__ void GridDependencyWait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void LaunchDependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ float SwigluOai(float gate, float up) {
  const float g = fminf(gate, kLimit);
  const float u = fmaxf(fminf(up, kLimit), -kLimit);
  const float sigmoid = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-__fmul_rn(kAlpha, g))));
  return __fmul_rn(__fmul_rn(g, sigmoid), __fadd_rn(u, 1.0f));
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
    mm3_swiglu_oai(const __nv_bfloat16* gu, __nv_bfloat16* __restrict__ h) {
  GridDependencyWait();
  LaunchDependents();
  const int row = static_cast<int>(blockIdx.y);
  const int column = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  if (column >= kWidth) return;
  const __nv_bfloat16* source = gu + static_cast<int64_t>(row) * 2 * kWidth;
  const float gate = __bfloat162float(__ldcg(source + column));
  const float up = __bfloat162float(__ldcg(source + kWidth + column));
  h[static_cast<int64_t>(row) * kWidth + column] = __float2bfloat16_rn(SwigluOai(gate, up));
}
