# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused residual add + Gemma RMSNorm + MXFP8 quantize kernel of
MiniMax-M3.1's TP=1 input norm writes the bytes of the stock chain:
gemma_fused_add_rmsnorm, then mxfp8_e4m3_quantize (swizzled scales). A failed
JIT build raises once and is not retried."""

import pytest
import torch

from vllm.platforms import current_platform

sm107 = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.is_device_capability(107)),
    reason="the fused input norm is enabled on SM107 only",
)

HIDDEN = 6144


def _inputs(num_tokens: int):
    torch.manual_seed(num_tokens)
    x = torch.randn(num_tokens, HIDDEN, device="cuda").bfloat16()
    residual = torch.randn(num_tokens, HIDDEN, device="cuda").bfloat16()
    weight = (torch.randn(HIDDEN, device="cuda") * 0.1).bfloat16()
    return x, residual, weight


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(-1).view(torch.uint8)


# 2050 and 4100 rows run the read-once multi-row kernel (from 2048 rows).
@sm107
@pytest.mark.parametrize("num_tokens", [1, 7, 128, 2050, 4100])
@pytest.mark.parametrize("pre", [0, 1])
def test_input_norm_mxfp8_matches_the_stock_chain(num_tokens, pre):
    from flashinfer.norm import gemma_fused_add_rmsnorm

    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.minimax_m3.nvidia.ops import dep_fused_norm

    x, residual, weight = _inputs(num_tokens)
    ref_x, ref_res = x.clone(), residual.clone()
    gemma_fused_add_rmsnorm(ref_x, ref_res, weight, 1e-6)
    ref_q, ref_sf = mxfp8_e4m3_quantize(ref_x, is_sf_swizzled_layout=True)

    q, sf = dep_fused_norm.mxfp8_buffers(num_tokens, HIDDEN, x.device)
    dep_fused_norm.add_norm_quant(x, residual, weight, 1e-6, mx=(q, sf), pre=pre)
    assert torch.equal(residual, ref_res)
    assert torch.equal(_bytes(q), _bytes(ref_q))
    # Compare the scale rows the activation covers (padding rows are unused).
    rows = dep_fused_norm._sf_rows
    assert torch.equal(rows(sf, num_tokens, HIDDEN), rows(ref_sf, num_tokens, HIDDEN))


@sm107
def test_shadow_check_logs_no_mismatch(monkeypatch):
    from vllm.models.minimax_m3.nvidia.ops import dep_fused_norm

    monkeypatch.setenv("VLLM_MINIMAX_M3_DEP_FUSED_NORM_CHECK", "1")
    mismatches = []
    monkeypatch.setattr(
        dep_fused_norm.logger, "warning", lambda *args: mismatches.append(args)
    )
    x, residual, weight = _inputs(33)
    q, sf = dep_fused_norm.mxfp8_buffers(33, HIDDEN, x.device)
    dep_fused_norm.norm_quant("test", x, residual, weight, 1e-6, mx=(q, sf))
    assert not mismatches


def test_a_failed_build_raises_once_and_is_not_retried(monkeypatch, tmp_path):
    """Where the JIT build fails (no nvcc or CUDA headers in the image, say),
    build() raises a RuntimeError, and later calls raise it again without
    rebuilding, so a caller can keep the stock chain at no further cost."""
    import torch.utils.cpp_extension as cpp_extension

    from vllm.models.minimax_m3.nvidia.ops import dep_fused_norm

    attempts: list[list[str]] = []

    def load_inline(**kwargs):
        attempts.append(kwargs["extra_cuda_cflags"])
        raise RuntimeError("Error building extension: nvcc: not found")

    monkeypatch.setattr(cpp_extension, "load_inline", load_inline)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 7))
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(dep_fused_norm, "_EXT", None)
    monkeypatch.setattr(dep_fused_norm, "_BUILD_ERROR", None)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="JIT build failed"):
            dep_fused_norm.build()
    # One attempt per target (the device's SASS, then the PTX fallback), once.
    assert len(attempts) == 2
