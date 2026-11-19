# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in M-dispatch to cuBLASLt's MXFP8 GEMM inside the CuTe-DSL MXFP8 linear.

`VLLM_MXFP8_CUBLASLT_MIN_M=<n>` (default 0: off) makes
`FlashInferCutedslMxfp8LinearKernel.apply_weights` send its GEMM to cuBLASLt's
MXFP8 block-scaled GEMM (`torch._scaled_mm`) when the token count M >= n, and to
FlashInfer CuTe-DSL otherwise.

The kernel class is not swapped: the layer keeps
`FlashInferCutedslMxfp8LinearKernel` so the model's `isinstance` gates for the
fused NVFP4 QKV/indexer epilogue and the fused dense GEMM1 still hold, and those
fused paths (which never call `apply_weights`) are untouched. Every input that
reaches `apply_weights` is eligible: BF16 tensors (quantized with
`mxfp8_e4m3_quantize` first) and pre-quantized MXFP8 `QuantizedActivation`
inputs (for example from a fused norm), whose scales have the same layout.

The M comparison runs inside one custom op, at runtime. vLLM's torch.compile drops
dynamic-shape guards, so a Python `if M >= n` in the traced forward would bake
the trace-time branch into every batch size. CUDA graphs are captured per size, so
each captured size records its own branch.

cuBLASLt reads the CuTe-DSL layer in place: weight `[K, N]` column-major and the
1-D 128x4-swizzled E8M0 scale from `swizzle_mxfp8_scale`; the activation scale
from `mxfp8_e4m3_quantize(..., is_sf_swizzled_layout=True)` has the same layout.
"""

import contextlib

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_ENGAGED_LOGGED = False


# >0 while a green-context side stream runs MXFP8 linears: cuBLASLt rejects its
# small SM partition (CUBLAS_STATUS_NOT_SUPPORTED), so those stay on CuTe-DSL.
_SUPPRESS = [0]


@contextlib.contextmanager
def cublaslt_suppressed():
    _SUPPRESS[0] += 1
    try:
        yield
    finally:
        _SUPPRESS[0] -= 1


def cublaslt_active() -> bool:
    return _SUPPRESS[0] == 0


def cublaslt_min_m() -> int:
    """Smallest M routed to cuBLASLt; 0 means off."""
    return max(int(envs.VLLM_MXFP8_CUBLASLT_MIN_M), 0)


def cublaslt_layout_ok(weight: torch.Tensor, weight_scale: torch.Tensor) -> bool:
    """Whether cuBLASLt can read this CuTe-DSL layer's weight/scale in place."""
    if weight.ndim != 2:
        return False
    k, n = weight.shape
    return (
        k % 128 == 0
        and n % 16 == 0
        and weight.stride() == (1, k)
        and weight_scale.ndim == 1
    )


def _autotuning() -> bool:
    try:
        from vllm.utils.flashinfer import is_flashinfer_autotuning

        return is_flashinfer_autotuning()
    except ImportError:
        return False


def use_cublaslt(m: int, min_m: int) -> bool:
    """Runtime dispatch rule (pure; also used by tests). FlashInfer autotuning
    passes stay on CuTe-DSL so warmup still tunes every CuTe-DSL bucket."""
    return min_m > 0 and m >= min_m and not _autotuning()


def _mxfp8_m_dispatch_mm(
    input_mxfp8: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    min_m: int,
) -> torch.Tensor:
    m = input_mxfp8.shape[0]
    if use_cublaslt(m, min_m):
        global _ENGAGED_LOGGED
        if not _ENGAGED_LOGGED:
            _ENGAGED_LOGGED = True
            logger.info(
                "MXFP8 cuBLASLt GEMM engaged (VLLM_MXFP8_CUBLASLT_MIN_M=%d): "
                "first call M=%d N=%d K=%d.",
                min_m,
                m,
                weight.shape[1],
                weight.shape[0],
            )
        return torch._scaled_mm(
            input_mxfp8,
            weight,
            input_scale.view(torch.float8_e8m0fnu),
            weight_scale.view(torch.float8_e8m0fnu),
            out_dtype=out_dtype,
        )
    from vllm.utils import flashinfer as vllm_flashinfer

    return vllm_flashinfer.mm_mxfp8(
        input_mxfp8,
        weight,
        input_scale,
        weight_scale,
        out_dtype=out_dtype,
        backend="cute-dsl",
    )


def _mxfp8_m_dispatch_mm_fake(
    input_mxfp8: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    min_m: int,
) -> torch.Tensor:
    return torch.empty(
        (input_mxfp8.shape[0], weight.shape[1]),
        dtype=out_dtype,
        device=input_mxfp8.device,
    )


_OP_REGISTERED = False


def register_op() -> None:
    global _OP_REGISTERED
    if not _OP_REGISTERED:
        direct_register_custom_op(
            op_name="mxfp8_m_dispatch_mm",
            op_func=_mxfp8_m_dispatch_mm,
            fake_impl=_mxfp8_m_dispatch_mm_fake,
        )
        _OP_REGISTERED = True
