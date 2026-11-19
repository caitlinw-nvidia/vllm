# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The PDL-launched MXFP8 GEMM of MiniMax-M3.1's qkv projection writes the same
output as the CuTe-DSL MXFP8 linear it stands in for."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.is_device_capability(107)),
    reason="the PDL qkv GEMM is the SM107 CuTe-DSL MXFP8 kernel",
)


def _layer(n: int, k: int):
    from vllm.model_executor.kernels.linear import (
        FlashInferCutedslMxfp8LinearKernel,
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_BLOCK_SIZE,
        mxfp8_e4m3_quantize,
    )

    kernel = FlashInferCutedslMxfp8LinearKernel(
        Mxfp8LinearLayerConfig(weight_shape=(n, k))
    )
    weight = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.05
    weight_mxfp8, weight_scale = mxfp8_e4m3_quantize(weight)
    layer = torch.nn.Module()
    layer.params_dtype = torch.bfloat16
    layer.output_size_per_partition = n
    layer.bias = None
    layer.weight = torch.nn.Parameter(weight_mxfp8, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(
        weight_scale.view(n, k // MXFP8_BLOCK_SIZE), requires_grad=False
    )
    kernel.process_weights_after_loading(layer)
    layer.quant_method = SimpleNamespace(kernel=kernel)
    return layer, kernel


@pytest.mark.parametrize("m", [1, 16, 64, 512])
@pytest.mark.parametrize("prefetch", [0.25, 1.0])
@torch.inference_mode()
def test_pdl_qkv_gemm_matches_the_cutedsl_linear(m, prefetch):
    pytest.importorskip("cutlass")
    from vllm.models.minimax_m3.nvidia.ops.pdl_mxfp8_gemm import PdlQkvMxfp8Gemm

    torch.manual_seed(m)
    n, k = 4608, 6144
    layer, kernel = _layer(n, k)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    ref = kernel.apply_weights(layer, x)
    gemm = PdlQkvMxfp8Gemm(layer, prefetch)
    out = gemm(x)
    if out is None and gemm.last_tactic is None:
        pytest.skip("this FlashInfer does not expose the SM107 MXFP8 GEMM internals")
    assert out is not None, "the PDL GEMM fell back to the stock path"
    assert out.shape == ref.shape
    assert torch.equal(out, ref)
