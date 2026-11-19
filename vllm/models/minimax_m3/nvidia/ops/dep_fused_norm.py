# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Fused residual add + Gemma RMSNorm + MXFP8 quantization for the input norm
of a MiniMax-M3.1 decoder layer at TP 1.

One kernel replaces `gemma_fused_add_rmsnorm` and the MXFP8 quantize of the
`qkv_proj` input (E4M3, UE8M0 per 32, F8_128x4 swizzled scales).

Norm math is FlashInfer's CuTe DSL `FusedAddRMSNormKernel` (what
`gemma_fused_add_rmsnorm` dispatches on sm_107): fp32 sum of the unrounded
`x + residual` in the reference's exact order; quantization math is
`mxfp8_e4m3_quantize`'s, so every output is bitwise equal to the stock chain.

The kernel is launched with PDL; the norm weight (a constant) is read before
`griddepcontrol.wait`.

The CUDA source is compiled once per (source, flags, arch) with
`torch.utils.cpp_extension.load_inline` into `$VLLM_CACHE_ROOT`. When that
build fails (for example no nvcc or CUDA headers in the image), `build()`
raises a RuntimeError, then raises it again without rebuilding, so a caller
can keep the stock chain at no further cost.
"""

import hashlib
import os

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


def _shadow_check() -> bool:
    # Debug: rerun the stock chain on copies (eager steps only) and log mismatches.
    return (
        envs.VLLM_MINIMAX_M3_DEP_FUSED_NORM_CHECK
        and not torch.cuda.is_current_stream_capturing()
    )


_CUDA_SRC = r"""
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace minimax_m3_dep_norm {

// FlashInfer CuTe DSL FusedAddRMSNormKernel for H = 6144 (cluster_n 1): 64 threads per row, thread t owns columns
// t*8 + v + b*512 (v < 8, b < 12); its reduction order is reproduced below.
constexpr int VEC = 8, TPR = 64, NB = 12, HID = VEC * TPR * NB;

struct Params {
  const __nv_bfloat16* x;  // GEMM output added to the residual
  int64_t ld_x;
  __nv_bfloat16* res;  // residual, updated in place
  int64_t ld_res;
  const __nv_bfloat16* w;
  float wbias, eps;
  uint8_t* mx_q;
  int64_t ld_mx_q;
  uint8_t* mx_sf;
  int mx_kt;  // ceil(hidden/32/4): 512-byte scale tiles per 128-row block
  int64_t rows;
  int variant;  // bits 0-1: mean/eps rounding, bit 2: unfused h*h sum (reference-norm codegen)
};

__device__ __forceinline__ void unpack8(const uint4& u, float* v) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 pack8(const float* v) {
  uint4 u;
  __nv_bfloat16* h = reinterpret_cast<__nv_bfloat16*>(&u);
#pragma unroll
  for (int i = 0; i < VEC; i++) h[i] = __float2bfloat16(v[i]);
  return u;
}

__device__ __forceinline__ float rsqrt_approx(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float div_approx(float a, float b) {
  float y;
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

// flashinfer float_to_ue8m0_fast: biased exponent rounded up, 0 for non-positive, clamp 254.
__device__ __forceinline__ uint32_t ue8m0_ceil(float x) {
  if (!(x > 0.f)) return 0u;
  uint32_t b = __float_as_uint(x), e = (b >> 23) & 255u, m = b & 0x7FFFFFu;
  uint32_t bump = m != 0u ? 1u : 0u;
  if (e == 0u && m <= 0x400000u) bump = 0u;
  uint32_t r = e + bump;
  return r > 254u ? 254u : r;
}

// flashinfer ue8m0_to_inv_scale_fast: 2^(127 - e), 0 for e == 0.
__device__ __forceinline__ float ue8m0_inv(uint32_t e) {
  if (e == 0u) return 0.f;
  int ne = 254 - static_cast<int>(e);
  ne = ne < 0 ? 0 : ne;
  return __uint_as_float(static_cast<uint32_t>(ne) << 23);
}

// Reference mean of squares + eps, then rsqrt.approx (FusedAddRMSNormKernel's codegen, selected by variant bits 0-1).
__device__ __forceinline__ float norm_rstd(float sum, const Params& p) {
  float ms;
  const int mv = p.variant & 3;
  if (mv == 0) ms = __fadd_rn(__fdiv_rn(sum, float(HID)), p.eps);
  else if (mv == 1) ms = __fmaf_rn(sum, 1.0f / float(HID), p.eps);
  else if (mv == 2) ms = __fadd_rn(__fmul_rn(sum, 1.0f / float(HID)), p.eps);
  else ms = __fadd_rn(div_approx(sum, float(HID)), p.eps);
  return rsqrt_approx(ms);
}

// MXFP8 of the 8 normed values h of this thread (columns c0..c0+7); a 32-element block is 4 lanes, ca the thread's
// max |h|. flashinfer mxfp8_quantize math, scales in the F8_128x4 swizzled layout.
__device__ __forceinline__ void store_mxfp8(const Params& p, int64_t row, int c0, int t, const float* h, float ca) {
  float m = fmaxf(ca, __shfl_xor_sync(0xffffffffu, ca, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  const uint32_t e = ue8m0_ceil(m * (1.0f / 448.0f));
  const float inv = ue8m0_inv(e);
  uint2 q;
  uint16_t* q16 = reinterpret_cast<uint16_t*>(&q);
#pragma unroll
  for (int i = 0; i < 4; i++)
    q16[i] = __nv_cvt_float2_to_fp8x2(make_float2(h[2 * i] * inv, h[2 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
  *reinterpret_cast<uint2*>(p.mx_q + row * p.ld_mx_q + c0) = q;
  if ((t & 3) == 0) {
    const int col = c0 / 32;
    const int64_t off = ((row / 128) * p.mx_kt + col / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + col % 4;
    p.mx_sf[off] = static_cast<uint8_t>(e);
  }
}

// PRE: 0 = every read after griddepcontrol.wait, 1 = the norm weight before it.
// One 768-thread CTA per row; thread k owns columns k*8..k*8+7 (= CuTe thread k%64, chunk k/64). Only the reference's
// per-thread ordered sum is serial: its 64 owners replay it from shared memory, so the result stays bitwise.
template <int PRE>
__global__ void __launch_bounds__(HID / VEC) add_norm_quant_kernel(const __grid_constant__ Params p) {
  const int k = threadIdx.x, lane = k & 31, warp = k >> 5, c0 = k * VEC;
  const int64_t row = blockIdx.x;
  __shared__ float hs[HID];
  __shared__ float red[HID / VEC / 32];
  __shared__ float stat;
  uint4 wv, rv, xv;
  if (PRE >= 1) wv = *reinterpret_cast<const uint4*>(p.w + c0);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  rv = *reinterpret_cast<const uint4*>(p.res + row * p.ld_res + c0);
  xv = *reinterpret_cast<const uint4*>(p.x + row * p.ld_x + c0);
  if (PRE < 1) wv = *reinterpret_cast<const uint4*>(p.w + c0);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  float h[VEC];
  {
    float a[VEC], c[VEC];
    unpack8(xv, a);
    unpack8(rv, c);
#pragma unroll
    for (int v = 0; v < VEC; v++) h[v] = __fadd_rn(a[v], c[v]);
    *reinterpret_cast<uint4*>(p.res + row * p.ld_res + c0) = pack8(h);
    *reinterpret_cast<float4*>(hs + c0) = make_float4(h[0], h[1], h[2], h[3]);
    *reinterpret_cast<float4*>(hs + c0 + 4) = make_float4(h[4], h[5], h[6], h[7]);
  }
  __syncthreads();
  if (warp < TPR / 32) {  // CuTe thread t = k: ordered sum over chunks b, values v; butterfly 1..16; 2-warp combine
    float sum = 0.f;
#pragma unroll
    for (int b = 0; b < NB; b++) {
#pragma unroll
      for (int v = 0; v < VEC; v++) {
        const float x = hs[b * VEC * TPR + k * VEC + v];
        sum = (p.variant & 4) ? __fadd_rn(sum, __fmul_rn(x, x)) : __fmaf_rn(x, x, sum);
      }
    }
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) sum = sum + __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) red[warp] = sum;
    asm volatile("bar.sync 1, 64;" ::: "memory");
    sum = lane < TPR / 32 ? red[lane] : 0.f;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) sum = sum + __shfl_xor_sync(0xffffffffu, sum, off);
    if (k == 0) stat = norm_rstd(sum, p);
  }
  __syncthreads();
  const float rstd = stat;
  float amax = 0.f;
  float wf[VEC];
  unpack8(wv, wf);
#pragma unroll
  for (int v = 0; v < VEC; v++) {
    const float y = __fmul_rn(__fmul_rn(h[v], rstd), __fadd_rn(wf[v], p.wbias));
    h[v] = __bfloat162float(__float2bfloat16(y));
    amax = fmaxf(amax, fabsf(h[v]));
  }
  store_mxfp8(p, row, c0, k, h, amax);
}

// Prefill rows: 64 threads per row (the CuTe reference's 64 threads, thread t owns columns b*512 + t*8 + v), but
// x + residual is read once: pass 1 writes the residual, sums in the reference order and parks the unrounded fp32 h of
// its own columns, the first KR column blocks in registers and the rest in shared memory ((12 - KR) x 2 KB per row);
// pass 2 reads them back. R rows per CTA with CTA-wide barriers (more resident rows than one 64-thread CTA per row).
// Bytes equal add_norm_quant_kernel's.
template <int R, int KR>
__global__ void __launch_bounds__(R * TPR) add_norm_quant_rows_smem_kernel(const __grid_constant__ Params p) {
  extern __shared__ float hrow[];  // [R][(NB - KR) * VEC * TPR]
  const int g = threadIdx.x / TPR, t = threadIdx.x % TPR, lane = t & 31, warp = t >> 5;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * R + g;
  constexpr int SW = (NB - KR) * VEC * TPR;  // smem floats per row
  float* hs = hrow + g * SW;
  float hreg[KR > 0 ? KR : 1][VEC];
  __shared__ float red[R][TPR / 32];
  __shared__ float stat[R];
  const bool live = row < p.rows;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float sum = 0.f;
  if (live) {
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const int c = b * VEC * TPR + t * VEC;
      float a[VEC], c2[VEC], h[VEC];
      unpack8(*reinterpret_cast<const uint4*>(p.x + row * p.ld_x + c), a);
      unpack8(*reinterpret_cast<const uint4*>(p.res + row * p.ld_res + c), c2);
#pragma unroll
      for (int v = 0; v < VEC; v++) h[v] = __fadd_rn(a[v], c2[v]);
      *reinterpret_cast<uint4*>(p.res + row * p.ld_res + c) = pack8(h);
      if (b < KR) {
#pragma unroll
        for (int v = 0; v < VEC; v++) hreg[b < KR ? b : 0][v] = h[v];
      } else {
        const int cs = (b - KR) * VEC * TPR + t * VEC;
        *reinterpret_cast<float4*>(hs + cs) = make_float4(h[0], h[1], h[2], h[3]);
        *reinterpret_cast<float4*>(hs + cs + 4) = make_float4(h[4], h[5], h[6], h[7]);
      }
#pragma unroll
      for (int v = 0; v < VEC; v++) sum = (p.variant & 4) ? __fadd_rn(sum, __fmul_rn(h[v], h[v])) : __fmaf_rn(h[v], h[v], sum);
    }
  }
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) sum = sum + __shfl_xor_sync(0xffffffffu, sum, off);
  if (lane == 0) red[g][warp] = sum;
  __syncthreads();
  sum = lane < TPR / 32 ? red[g][lane] : 0.f;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) sum = sum + __shfl_xor_sync(0xffffffffu, sum, off);
  if (t == 0) stat[g] = norm_rstd(sum, p);
  __syncthreads();
  if (!live) return;
  const float rstd = stat[g];
#pragma unroll
  for (int b = 0; b < NB; b++) {
    const int c0 = b * VEC * TPR + t * VEC;
    float h[VEC], wf[VEC];
    if (b < KR) {
#pragma unroll
      for (int v = 0; v < VEC; v++) h[v] = hreg[b < KR ? b : 0][v];
    } else {
      const int cs = (b - KR) * VEC * TPR + t * VEC;
      const float4 h0 = *reinterpret_cast<const float4*>(hs + cs), h1 = *reinterpret_cast<const float4*>(hs + cs + 4);
      h[0] = h0.x; h[1] = h0.y; h[2] = h0.z; h[3] = h0.w; h[4] = h1.x; h[5] = h1.y; h[6] = h1.z; h[7] = h1.w;
    }
    unpack8(*reinterpret_cast<const uint4*>(p.w + c0), wf);
    float ca = 0.f;
#pragma unroll
    for (int v = 0; v < VEC; v++) {
      const float y = __fmul_rn(__fmul_rn(h[v], rstd), __fadd_rn(wf[v], p.wbias));
      h[v] = __bfloat162float(__float2bfloat16(y));
      ca = fmaxf(ca, fabsf(h[v]));
    }
    store_mxfp8(p, row, c0, t, h, ca);
  }
}

template <int R, int KR>
void launch_rows_smem(cudaLaunchConfig_t& cfg, const Params& p) {
  static bool attr_set = false;
  cfg.dynamicSmemBytes = R * (NB - KR) * VEC * TPR * sizeof(float);
  if (!attr_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(add_norm_quant_rows_smem_kernel<R, KR>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(cfg.dynamicSmemBytes)));
    attr_set = true;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, add_norm_quant_rows_smem_kernel<R, KR>, p));
}

void add_norm_quant(torch::Tensor x, torch::Tensor res, torch::Tensor weight, double wbias, double eps,
                    torch::Tensor mx_q, torch::Tensor mx_sf, int64_t pre, int64_t variant, bool pdl,
                    int64_t smem_rows_min, int64_t smem_rows_per_cta) {
  const int64_t rows = x.size(0);
  TORCH_CHECK(x.size(1) == HID && res.size(1) == HID && weight.numel() == HID, "hidden size must be 6144");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && res.scalar_type() == at::kBFloat16 &&
                  weight.scalar_type() == at::kBFloat16, "bf16 x / residual / weight");
  TORCH_CHECK(x.stride(1) == 1 && res.stride(1) == 1 && weight.is_contiguous() && res.size(0) >= rows,
              "row-major x / residual");
  TORCH_CHECK(mx_q.element_size() == 1 && mx_q.size(0) >= rows && mx_q.size(1) == HID && mx_q.stride(1) == 1,
              "mx_q: fp8 [rows, 6144] row-major");
  TORCH_CHECK(mx_sf.element_size() == 1 && mx_sf.is_contiguous() &&
                  mx_sf.numel() >= (rows + 127) / 128 * 128 * (HID / 32),
              "mx_sf: flat 128x4-swizzled scales for the padded rows");
  TORCH_CHECK(pre >= 0 && pre <= 1 && variant >= 0 && variant <= 7, "pre / variant");
  if (rows == 0) return;
  Params p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ld_x = x.stride(0);
  p.res = reinterpret_cast<__nv_bfloat16*>(res.data_ptr());
  p.ld_res = res.stride(0);
  p.w = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
  p.wbias = static_cast<float>(wbias);
  p.eps = static_cast<float>(eps);
  p.mx_q = reinterpret_cast<uint8_t*>(mx_q.data_ptr());
  p.ld_mx_q = mx_q.stride(0);
  p.mx_sf = reinterpret_cast<uint8_t*>(mx_sf.data_ptr());
  p.mx_kt = (HID / 32 + 3) / 4;
  p.rows = rows;
  p.variant = static_cast<int>(variant);
  cudaLaunchConfig_t cfg{};
  // Prefill rows: the read-once multi-row kernel; below, one 768-thread CTA per row.
  const bool smem = rows >= smem_rows_min;
  const int64_t rpc = smem ? smem_rows_per_cta % 100 : 1;
  cfg.gridDim = dim3(static_cast<unsigned>((rows + rpc - 1) / rpc));
  cfg.blockDim = dim3(smem ? rpc * TPR : HID / VEC);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = c10::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (smem) {
    // smem_rows_per_cta = R + 100 * KR: R rows per CTA, the first KR column blocks of each row kept in registers
    if (smem_rows_per_cta == 602) launch_rows_smem<2, 6>(cfg, p);
    else if (smem_rows_per_cta == 604) launch_rows_smem<4, 6>(cfg, p);
    else TORCH_CHECK(false, "smem_rows_per_cta: 602 | 604 (R + 100 * KR)");
    return;
  }
  if (pre == 0) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, add_norm_quant_kernel<0>, p));
  else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, add_norm_quant_kernel<1>, p));
}

}  // namespace minimax_m3_dep_norm
"""

_CPP_SRC = r"""
#include <torch/library.h>
#include <torch/extension.h>
namespace minimax_m3_dep_norm {
void add_norm_quant(torch::Tensor x, torch::Tensor res, torch::Tensor weight, double wbias, double eps,
                    torch::Tensor mx_q, torch::Tensor mx_sf, int64_t pre, int64_t variant, bool pdl,
                    int64_t smem_rows_min, int64_t smem_rows_per_cta);
}
TORCH_LIBRARY(minimax_m3_dep_fused_norm, m) {
  m.def("add_norm_quant(Tensor x, Tensor(a!) res, Tensor weight, float wbias, float eps, Tensor(b!) mx_q, "
        "Tensor(c!) mx_sf, int pre, int variant, bool pdl, int smem_rows_min, int smem_rows_per_cta) -> ()");
  m.impl("add_norm_quant", c10::DispatchKey::CUDA, &minimax_m3_dep_norm::add_norm_quant);
}
"""

_EXT = None
# The failed JIT build, raised again by every later call.
_BUILD_ERROR: RuntimeError | None = None
HIDDEN_SIZE = 6144
# Mean/eps rounding + sum codegen that reproduces the reference norm bitwise.
NORM_VARIANT = 0
# From this many rows the read-once multi-row kernel runs, shape R + 100 * KR: 2 rows per CTA below
# NORM_SMEM_R4_MIN rows, 4 from there; 6 of 12 column blocks in registers. Graph-timed: faster at 2K to 16K rows.
NORM_SMEM_ROWS_MIN = 2048
NORM_SMEM_R4_MIN = 12288


def _arch_flags() -> list[list[str]]:
    major, minor = torch.cuda.get_device_capability()
    return [
        [f"-gencode=arch=compute_{major}{minor}a,code=sm_{major}{minor}a"],
        # PTX fallback for toolkits without the device's arch-specific target.
        ["-gencode=arch=compute_100,code=compute_100"],
    ]


def _ext():
    global _EXT, _BUILD_ERROR
    if _EXT is not None:
        return _EXT
    if _BUILD_ERROR is not None:
        raise _BUILD_ERROR
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    last = None
    for arch in _arch_flags():
        cflags = ["-O3", "-std=c++20", *arch]
        key = hashlib.sha256(
            (_CUDA_SRC + _CPP_SRC + " ".join(cflags) + str(torch.version.cuda)).encode()
        ).hexdigest()[:16]
        name = f"minimax_m3_dep_fused_norm_{key}"
        build_dir = os.path.join(
            envs.VLLM_CACHE_ROOT, "minimax_m3_dep_fused_norm", f"{key}-sm{major}{minor}"
        )
        try:
            os.makedirs(build_dir, exist_ok=True)
            _EXT = load_inline(
                name=name,
                cpp_sources=[_CPP_SRC],
                cuda_sources=[_CUDA_SRC],
                functions=None,
                extra_cuda_cflags=cflags,
                extra_cflags=["-O3", "-std=c++20"],
                build_directory=build_dir,
                verbose=False,
                is_python_module=False,
            )
            _EXT = torch.ops.minimax_m3_dep_fused_norm
            break
        except Exception as e:  # noqa: BLE001
            last = e
            logger.warning(
                "MiniMax-M3 fused input norm: build with %s failed: %s",
                arch,
                str(e)[-400:],
            )
    else:
        _BUILD_ERROR = RuntimeError("MiniMax-M3 fused input norm: JIT build failed")
        raise _BUILD_ERROR from last
    logger.info_once(
        "MiniMax-M3 fused add + RMSNorm + MXFP8 quantize kernel loaded (%s).",
        build_dir,
    )
    return _EXT


def build() -> None:
    """Compile/load the extension (call at init, outside CUDA graph capture)."""
    _ext()


def add_norm_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    mx: tuple[torch.Tensor, torch.Tensor],
    pre: int = 1,
    variant: int | None = None,
    pdl: bool = True,
) -> None:
    """Add, norm and MXFP8-quantize in one PDL-launched kernel.

    residual += x; h = gemma_rmsnorm(residual) (bf16), written as MXFP8
    `mx = (q [T, H] e4m3, sf flat 128x4-swizzled uint8)`, the
    `mxfp8_e4m3_quantize(h, is_sf_swizzled_layout=True)` layout. `pre=1` reads
    the norm weight before `griddepcontrol.wait`, `pre=0` after it.
    """
    q, sf = mx
    _ext().add_norm_quant(
        x,
        residual,
        weight,
        1.0,
        float(eps),
        q,
        sf,
        int(pre),
        NORM_VARIANT if variant is None else int(variant),
        bool(pdl),
        NORM_SMEM_ROWS_MIN,
        604 if x.shape[0] >= NORM_SMEM_R4_MIN else 602,
    )


def mxfp8_buffers(
    num_tokens: int, hidden: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP8 activation + flat F8_128x4 scale buffer (mxfp8_e4m3_quantize layout)."""
    q = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device=device)
    sf = torch.empty(
        ((num_tokens + 127) // 128) * 128 * ((hidden // 32 + 3) // 4 * 4),
        dtype=torch.uint8,
        device=device,
    )
    return q, sf


def _count_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    return int(
        (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum()
    )


def _sf_rows(sf: torch.Tensor, num_tokens: int, hidden: int) -> torch.Tensor:
    kt = (hidden // 32 + 3) // 4
    rows = torch.arange(num_tokens, device=sf.device)[:, None]
    cols = torch.arange(hidden // 32, device=sf.device)[None, :]
    off = (
        ((rows // 128) * kt + cols // 4) * 512
        + (rows % 32) * 16
        + ((rows % 128) // 32) * 4
        + cols % 4
    )
    return sf.view(torch.uint8)[off.reshape(-1)]


def norm_quant(
    tag: str,
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    mx: tuple[torch.Tensor, torch.Tensor],
    pre: int = 1,
) -> None:
    """`add_norm_quant` for the model's call sites; with
    VLLM_MINIMAX_M3_DEP_FUSED_NORM_CHECK=1 eager calls are compared bitwise
    with the stock gemma_fused_add_rmsnorm + mxfp8_e4m3_quantize."""
    ref = None
    if _shadow_check():
        ref = (x.clone(), residual.clone())
    add_norm_quant(x, residual, weight, eps, mx=mx, pre=pre)
    if ref is None:
        return
    from flashinfer.norm import gemma_fused_add_rmsnorm

    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    rx, rres = ref
    gemma_fused_add_rmsnorm(rx, rres, weight, eps)
    num_tokens, hidden = rx.shape
    q, sf = mxfp8_e4m3_quantize(rx, is_sf_swizzled_layout=True)
    diffs = {
        "res": _count_diff(residual[:num_tokens], rres[:num_tokens]),
        "mx_q": _count_diff(mx[0], q),
        "mx_sf": _count_diff(
            _sf_rows(mx[1], num_tokens, hidden), _sf_rows(sf, num_tokens, hidden)
        ),
    }
    if any(diffs.values()):
        logger.warning(
            "MiniMax-M3 fused input norm %s T=%d MISMATCH %s", tag, num_tokens, diffs
        )
    else:
        logger.info(
            "MiniMax-M3 fused input norm %s T=%d bitwise OK %s",
            tag,
            num_tokens,
            sorted(diffs),
        )
