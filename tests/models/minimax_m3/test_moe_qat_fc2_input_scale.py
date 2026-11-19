# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1's MoE on the FusedMoE path declares its QAT recipe's static
FC2 input scale (1/16), which the checkpoint ships as a 1.0 placeholder."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.minimax_m3.nvidia.mega_moe import MEGA_MOE_FC2_INPUT_SCALE
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="builds a CUDA FusedMoE layer"
)


def test_moe_declares_the_qat_fc2_input_scale(dist_init):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.minimax_m3.nvidia.model import MiniMaxM3MoE

    config = SimpleNamespace(
        hidden_size=512,
        intermediate_size=256,
        num_local_experts=8,
        num_experts_per_tok=2,
        scoring_func="sigmoid",
        routed_scaling_factor=2.0,
        hidden_act="swigluoai",
        swiglu_limit=7.0,
        swiglu_alpha=1.702,
    )
    with set_current_vllm_config(VllmConfig()), torch.device("cuda"):
        moe = MiniMaxM3MoE(
            config,
            layer_id=0,
            quant_config=None,
            prefix="layers.0.block_sparse_moe",
            use_mega_moe=False,
        )
    # The MegaMoE adapter's fixed FC2 input scale, on the FusedMoE config
    # where the TRT-LLM NVFP4 MoE's static-FC2-scale mode reads it.
    assert MEGA_MOE_FC2_INPUT_SCALE == 1 / 16
    assert moe.experts.moe_config.qat_fc2_input_scale == MEGA_MOE_FC2_INPUT_SCALE
