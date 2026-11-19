# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MXFP8_CUBLASLT_MIN_M: the CuTe-DSL MXFP8 linear sends GEMMs with
M >= the threshold to cuBLASLt's MXFP8 GEMM on the layer's own weights."""

import pytest
import torch

from vllm.model_executor.kernels.linear.mxfp8 import cublaslt
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    ("m", "min_m", "expected"),
    [(1, 0, False), (35, 36, False), (36, 36, True), (4096, 36, True)],
)
def test_cublaslt_dispatch_rule(monkeypatch, m, min_m, expected):
    monkeypatch.setattr(cublaslt, "_autotuning", lambda: False)
    assert cublaslt.use_cublaslt(m, min_m) is expected


def test_cublaslt_is_suppressed_inside_the_context():
    assert cublaslt.cublaslt_active()
    with cublaslt.cublaslt_suppressed():
        assert not cublaslt.cublaslt_active()
    assert cublaslt.cublaslt_active()


@pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ),
    reason="the CuTe-DSL MXFP8 linear needs an SM100-family GPU",
)
@pytest.mark.parametrize("m", [8, 64, 300])
@pytest.mark.parametrize("n", [1024, 1048])
@torch.inference_mode()
def test_cublaslt_matches_cutedsl(monkeypatch, m, n):
    from vllm.model_executor.kernels.linear import (
        FlashInferCutedslMxfp8LinearKernel,
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_BLOCK_SIZE,
        mxfp8_e4m3_quantize,
    )
    from vllm.utils.flashinfer import has_flashinfer_cutedsl

    if not has_flashinfer_cutedsl():
        pytest.skip("requires FlashInfer CuTe-DSL")
    k = 512
    torch.manual_seed(0)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.05
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")

    def run(min_m: int) -> torch.Tensor:
        monkeypatch.setenv("VLLM_MXFP8_CUBLASLT_MIN_M", str(min_m))
        kernel = FlashInferCutedslMxfp8LinearKernel(
            Mxfp8LinearLayerConfig(weight_shape=(n, k))
        )
        assert kernel.cublaslt_min_m == min_m
        weight_mxfp8, weight_scale = mxfp8_e4m3_quantize(weight)
        layer = torch.nn.Module()
        layer.params_dtype = torch.bfloat16
        layer.output_size_per_partition = n
        layer.weight = torch.nn.Parameter(weight_mxfp8, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(
            weight_scale.view(n, k // MXFP8_BLOCK_SIZE), requires_grad=False
        )
        kernel.process_weights_after_loading(layer)
        return kernel.apply_weights(layer, x)

    ref = run(0)  # CuTe-DSL
    out = run(1)  # cuBLASLt for every M
    assert out.shape == ref.shape == (m, n)
    error = (out.float() - ref.float()).pow(2).mean().sqrt()
    assert error / ref.float().pow(2).mean().sqrt() < 1e-2
