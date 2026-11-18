# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_NVFP4_PER_TOKEN_QUANT_SKIP_ZERO_FILL=1: the per-token NVFP4 input
quantize writes into uninitialized buffers and produces the same bytes."""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils import flashinfer_utils as fu
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer

pytestmark = pytest.mark.skipif(
    not (current_platform.is_device_capability_family(100) and has_flashinfer()),
    reason="FlashInfer per-token NVFP4 quantization needs an SM100-family GPU",
)


@pytest.mark.parametrize("num_tokens", [1, 7, 128, 333])
@pytest.mark.parametrize("hidden_size", [1024, 6144])
def test_skip_zero_fill_matches_default(monkeypatch, num_tokens, hidden_size):
    torch.manual_seed(num_tokens)
    x = (
        torch.randn(num_tokens, hidden_size, device="cuda")
        * torch.logspace(-3, 2, num_tokens, device="cuda")[:, None]
    ).bfloat16()

    fu._nvfp4_per_token_quantize_into.cache_clear()
    monkeypatch.delenv("VLLM_NVFP4_PER_TOKEN_QUANT_SKIP_ZERO_FILL", raising=False)
    assert fu._nvfp4_per_token_quantize_into(x.device.index) is None
    ref = fu.quantize_nvfp4_per_token_input(x)

    fu._nvfp4_per_token_quantize_into.cache_clear()
    monkeypatch.setenv("VLLM_NVFP4_PER_TOKEN_QUANT_SKIP_ZERO_FILL", "1")
    try:
        if fu._nvfp4_per_token_quantize_into(x.device.index) is None:
            pytest.skip("this FlashInfer has no per-token NVFP4 out-variant")
        # Garbage in the caching allocator's next blocks must not show.
        torch.full((num_tokens, hidden_size), 0xFF, dtype=torch.uint8, device="cuda")
        out = fu.quantize_nvfp4_per_token_input(x)
    finally:
        fu._nvfp4_per_token_quantize_into.cache_clear()

    def as_bytes(t: torch.Tensor) -> torch.Tensor:
        return t.contiguous().view(-1).view(torch.uint8)

    for got, want in zip(out, ref):
        assert torch.equal(as_bytes(got), as_bytes(want))
