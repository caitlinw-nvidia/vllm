# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The PDL copy of the sigmoid topkGating used by MiniMax-M3.1's MegaMoE
router writes the same top-k ids and weights as `fused_topk_bias`."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.is_device_capability(107)),
    reason="the PDL router top-k runs on SM107 only",
)


@pytest.mark.parametrize("num_experts", [128, 256])
@pytest.mark.parametrize("num_tokens", [1, 7, 64, 513])
@pytest.mark.parametrize("with_padding", [False, True])
def test_pdl_topk_sigmoid_matches_fused_topk_bias(
    num_experts, num_tokens, with_padding
):
    from vllm.models.minimax_m3.nvidia.ops import pdl_topk

    torch.manual_seed(num_tokens)
    top_k, scaling = 8, 2.5
    logits = torch.randn(num_tokens, num_experts, device="cuda")
    logits[0, :4] = 0.0  # ties
    bias = torch.randn(num_experts, device="cuda") * 0.1
    assert pdl_topk.supports(logits, "sigmoid")
    is_padding = None
    if with_padding:
        is_padding = torch.zeros(num_tokens, dtype=torch.bool, device="cuda")
        is_padding[::3] = True

    weights, ids = pdl_topk.pdl_topk_sigmoid(
        logits, bias, top_k, True, scaling, is_padding
    )
    hidden_states = torch.empty(num_tokens, 1, device="cuda")
    ref_weights, ref_ids = fused_topk_bias(
        hidden_states=hidden_states,
        gating_output=logits,
        scoring_func="sigmoid",
        e_score_correction_bias=bias,
        topk=top_k,
        renormalize=True,
        routed_scaling_factor=scaling,
    )
    if is_padding is not None:
        # The PDL kernel takes the padding mask the router helper hands the
        # stock kernel; padded rows route nowhere.
        assert (ids[is_padding] == -1).all()
        keep = ~is_padding
        ids, weights = ids[keep], weights[keep]
        ref_ids, ref_weights = ref_ids[keep], ref_weights[keep]
    assert torch.equal(ids, ref_ids.to(ids.dtype))
    assert torch.equal(weights, ref_weights)
