# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1 adapter for the DeepGEMM NVFP4 MegaMoE kernel.

The routed experts of an NVFP4 checkpoint load straight into the kernel layout,
and the replicated MXFP8 shared expert runs inside the same launch when the
installed DeepGEMM can fuse it. Opt in with
`--kernel-config '{"moe_backend": "deep_gemm_mega_moe"}'` and expert parallel.
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_NVFP4,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.models.utils import extract_layer_index

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import GateLinear

logger = init_logger(__name__)

# MiniMax-M3.1 QAT quantizes the FC2 input with a fixed global scale of 16;
# checkpoints carry a placeholder `w2.input_global_scale` of 1.0.
MEGA_MOE_FC2_INPUT_SCALE = 1.0 / 16.0


def use_mega_moe(vllm_config: VllmConfig) -> bool:
    """Whether MoE layers run the DeepGEMM NVFP4 MegaMoE kernel.

    Opt in with `--kernel-config '{"moe_backend": "deep_gemm_mega_moe"}'`. Only
    checkpoints with NVFP4 routed experts (MiniMax-M3.1) are supported.
    """
    if vllm_config.kernel_config.moe_backend != "deep_gemm_mega_moe":
        return False
    moe_quant_algo = getattr(vllm_config.quant_config, "moe_quant_algo", None)
    if moe_quant_algo != "NVFP4":
        raise NotImplementedError(
            "MiniMax M3 MegaMoE requires a checkpoint with NVFP4 routed experts "
            f"(moe_quant_algo: NVFP4), got moe_quant_algo={moe_quant_algo!r}. "
            "Pick a different moe backend for this checkpoint."
        )
    if not vllm_config.parallel_config.enable_expert_parallel:
        raise NotImplementedError(
            "MiniMax M3 MegaMoE requires expert parallel. Enable it with "
            "--enable-expert-parallel."
        )
    return True


def mega_moe_expert_params_mapping(
    num_experts: int,
) -> list[tuple[str, str, int, str]]:
    """Map `experts.{e}.w{1,2,3}.*` to the MegaMoE `w13_*`/`w2_*` params."""
    return [
        (
            "experts.w2_" if shard_id == "w2" else "experts.w13_",
            f"experts.{expert_id}.{shard_id}.",
            expert_id,
            shard_id,
        )
        for expert_id in range(num_experts)
        for shard_id in ("w1", "w2", "w3")
    ]


def redirect_fused_shared_experts(
    weights: Iterable[tuple[str, torch.Tensor]], model: nn.Module
) -> Iterable[tuple[str, torch.Tensor]]:
    """Send shared experts that MegaMoE fuses to `MiniMaxM3MegaMoEExperts`."""
    for name, weight in weights:
        if ".shared_experts." in name:
            layer = model.layers[extract_layer_index(name)]
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is not None and moe.experts.has_fused_shared_experts:
                name = name.replace(".shared_experts.", ".experts.shared_experts.")
                name = name.replace(".gate_proj.", ".w1.").replace(".up_proj.", ".w3.")
        yield name, weight


def set_mega_moe_eplb_parameters(
    model: nn.Module, layers: Iterable[nn.Module], vllm_config: VllmConfig
) -> None:
    """Fill in `model`'s MixtureOfExperts counts and register its MegaMoE layers
    with EPLB.

    Only the MegaMoE experts take redundant physical slots, so with EPLB off or
    another MoE backend no layer is registered and EPLB stays off.
    """
    config = model.config
    enable_eplb = vllm_config.parallel_config.enable_eplb
    mega_moe = use_mega_moe(vllm_config)
    if enable_eplb and not mega_moe:
        logger.warning_once(
            "MiniMax-M3 supports EPLB only with the deep_gemm_mega_moe MoE "
            "backend; EPLB stays off for this model."
        )
    model.moe_layers = [
        layer.block_sparse_moe.experts
        for layer in layers
        if enable_eplb and mega_moe and getattr(layer, "is_moe_layer", False)
    ]
    model.num_moe_layers = len(model.moe_layers)
    model.num_expert_groups = 1
    model.num_shared_experts = getattr(config, "n_shared_experts", 0) or 0
    model.num_logical_experts = config.num_local_experts
    model.num_routed_experts = config.num_local_experts
    model.num_physical_experts = model.num_logical_experts
    model.num_local_physical_experts = 0
    if model.moe_layers:
        model.num_physical_experts = model.moe_layers[0].num_experts
        model.num_local_physical_experts = model.moe_layers[0].num_local_experts
    model.num_redundant_experts = model.num_physical_experts - model.num_logical_experts


class MiniMaxM3MegaMoEExperts(DeepGemmMegaMoEExperts):
    """MiniMax-M3.1 routed experts, and the shared expert when the kernel can
    fuse it, as one DeepGEMM NVFP4 MegaMoE launch over the EP group.

    The physical experts (the logical ones plus EPLB's redundant replicas) are
    split evenly over the EP ranks; routing stays logical and staging maps ids
    to replicas. The SwiGLU-OAI activation clamps at `swiglu_limit` with
    `swiglu_alpha` and an up offset of 1, and the FC2 input is quantized with
    the QAT's fixed scale.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        *,
        top_k: int,
        shared_experts: nn.Module | None,
        prefix: str = "",
    ) -> None:
        ep_group = get_ep_group()
        # EPLB replicas are extra physical experts; routing stays logical.
        eplb_config = vllm_config.parallel_config.eplb_config
        num_redundant = eplb_config.num_redundant_experts or 0
        num_experts = config.num_local_experts + num_redundant
        if num_experts % ep_group.world_size != 0:
            raise ValueError(
                f"MiniMax M3 MegaMoE needs num_experts={num_experts} (incl. "
                f"{num_redundant} redundant) divisible by the EP size "
                f"{ep_group.world_size}."
            )
        num_local_experts = num_experts // ep_group.world_size
        super().__init__(
            vllm_config,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            experts_start_idx=ep_group.rank_in_group * num_local_experts,
            num_logical_experts=config.num_local_experts,
            top_k=top_k,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            activation=MegaMoEActivation(
                "swiglu",
                clamp=config.swiglu_limit,
                alpha=config.swiglu_alpha,
                beta=1.0,
            ),
            weight_format=MEGA_MOE_NVFP4,
            l2_input_scale=MEGA_MOE_FC2_INPUT_SCALE,
            shared_experts=shared_experts,
            prefix=prefix,
        )

    def route(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The sigmoid top-k of `router_logits` with the correction bias.

        On SM107 (128 or 256 experts) it runs the PDL copy of the top-k
        kernel, which reads the bias before waiting on the router GEMM and
        keeps the router -> experts PDL chain; VLLM_MINIMAX_M3_DEP_TOPK_PDL=0 keeps
        the stock kernel. The outputs are the same.
        """
        # The ops package imports CuTe DSL; keep it out of the model import.
        from vllm.models.minimax_m3.nvidia.ops import pdl_topk

        if envs.VLLM_MINIMAX_M3_DEP_TOPK_PDL and pdl_topk.supports(
            router_logits, "sigmoid"
        ):
            return pdl_topk.pdl_topk_sigmoid(
                router_logits,
                e_score_correction_bias,
                self.top_k,
                True,
                routed_scaling_factor,
                get_moe_padding_mask(router_logits.shape[0]),
            )
        return fused_topk_bias(
            hidden_states=hidden_states,
            gating_output=router_logits,
            scoring_func="sigmoid",
            e_score_correction_bias=e_score_correction_bias,
            topk=self.top_k,
            renormalize=True,
            routed_scaling_factor=routed_scaling_factor,
        )

    def route_and_forward(
        self,
        hidden_states: torch.Tensor,
        gate: "GateLinear",
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        shared_experts: nn.Module | None = None,
    ) -> torch.Tensor:
        """Route this rank's tokens with the sigmoid router (top-k by the
        bias-corrected score, renormalized and scaled) and run the experts.

        Staging the hidden states needs no routing, so with
        VLLM_MEGAMOE_STAGING_OVERLAP=1 it runs on the aux stream beside the
        router GEMM. With VLLM_MEGAMOE_FUSED_ROUTING=1 the router GEMM's
        split-K partials are reduced, routed and staged in one kernel.
        """
        with self.staging_hidden_states(hidden_states) as staged:
            routing = self.sigmoid_router_partials(
                gate,
                hidden_states,
                e_score_correction_bias,
                self.top_k,
                renormalize=True,
                routed_scaling_factor=routed_scaling_factor,
            )
            if routing is None:
                router_logits, _ = gate(hidden_states)
        if routing is not None:
            return self(
                hidden_states,
                None,
                None,
                shared_experts=shared_experts,
                hidden_states_staged=staged,
                routing=routing,
            )
        topk_weights, topk_ids = self.route(
            hidden_states,
            router_logits,
            e_score_correction_bias,
            routed_scaling_factor,
        )
        return self(
            hidden_states,
            topk_weights,
            topk_ids,
            shared_experts=shared_experts,
            hidden_states_staged=staged,
        )
