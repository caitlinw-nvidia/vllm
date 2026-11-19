# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-locality-domain MoE weight shards shared by the FlashInfer backends.

A backend that runs each MoE GEMM split across the device's locality domains
(see `vllm.distributed.localization`) cuts its weights into one shard per
domain at load time, registers the shards as `localized{i}_<name>`
Parameters so EPLB rearranges them, optionally releases the full-width
weights, and passes the shards to FlashInfer through its `localized_*`
keyword arguments.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.localization import LocalizedResources

logger = init_logger(__name__)

# FlashInfer's localized MoE takes exactly this many shards, one per domain.
NUM_LOCALIZED_DOMAINS = 2


def localized_moe_ineligibility(
    layer: torch.nn.Module,
    res: "LocalizedResources",
    *,
    per_token_activation: bool,
    static_fc2_input_scale: bool = False,
) -> str | None:
    """Return why this MoE layer cannot be localized, or None if it can.

    A per-token FC1 input is allowed only with a static FC2 input scale
    (mode Q); the localized MoE rejects per-token FC2 (mode F).
    """
    moe_config = layer.moe_config
    if res.num_split != NUM_LOCALIZED_DOMAINS:
        return f"{res.num_split} locality domains (need {NUM_LOCALIZED_DOMAINS})"
    if not (layer.activation.is_gated and moe_config.is_act_and_mul):
        return "the activation is not gated"
    if per_token_activation and not static_fc2_input_scale:
        return "per-token activation needs a static FC2 input scale (mode Q)"
    if moe_config.has_bias:
        return "expert bias is not supported"
    if moe_config.is_lora_enabled:
        return "LoRA is not supported"
    expert_map_manager = getattr(layer, "expert_map_manager", None)
    if getattr(expert_map_manager, "num_fused_shared_experts", 0):
        return "fused shared experts are not supported"
    return None


def log_not_localized(backend: str, reason: str) -> None:
    logger.warning_once(
        "[locality domains] %s MoE layer not localized (%s); running full width",
        backend,
        reason,
    )


def register_localized_shards(
    layer: torch.nn.Module,
    shards: list[dict[str, torch.Tensor]],
) -> list[dict[str, torch.nn.Parameter]]:
    """Register shard tensors as `localized{i}_<name>` Parameters.

    On a reload the layer already holds shards; the new values are copied into
    them so captured CUDA graphs and EPLB keep valid pointers.
    """
    existing = getattr(layer, "localized_shards", None)
    if existing:
        assert len(existing) == len(shards)
    registered: list[dict[str, torch.nn.Parameter]] = []
    for i, shard in enumerate(shards):
        params = {}
        for name, tensor in shard.items():
            if existing:
                param = existing[i][name]
                assert param.shape == tensor.shape and param.dtype == tensor.dtype
                param.data.copy_(tensor)
            else:
                param = torch.nn.Parameter(tensor, requires_grad=False)
            layer.register_parameter(f"localized{i}_{name}", param)
            params[name] = param
        registered.append(params)
    return registered


def release_full_weights(
    layer: torch.nn.Module, tensors: Mapping[str, torch.Tensor]
) -> None:
    """Free the storage of full-width weights whose data now lives in shards.

    The tensors keep their metadata. Their names are recorded in
    `layer.localized_freed_full_weight_names` so EPLB and weight reload
    skip them.
    """
    # Surface asynchronous sharding errors before releasing source storage.
    torch.accelerator.synchronize()
    freed = 0
    for tensor in tensors.values():
        storage = tensor.untyped_storage()
        nbytes = storage.nbytes()
        if nbytes:
            storage.resize_(0)
            freed += nbytes
    if freed:
        layer.localized_freed_full_weight_names = tuple(tensors)
        logger.info_once(
            "[locality domains] freeing full-width MoE weights per layer "
            "(%.2f GiB here); shards keep the data",
            freed / (1024**3),
        )


def _one_sm_count(res: "LocalizedResources") -> int:
    """Return the common SM count required by FlashInfer's scalar interface."""
    counts = res.split_sm_counts
    assert counts and len(set(counts)) == 1, (
        "localized_sm_count requires nonempty, equally sized partitions. "
        "Widen localized_sm_count to a list in FlashInfer before allowing this."
    )
    return counts[0]


def build_localized_moe_kwargs(
    layer: torch.nn.Module,
    res: "LocalizedResources | None",
    *,
    weight_keys: Mapping[str, str],
    per_domain_sm_count: bool,
    autotune_use_cuda_graph: bool,
    use_memset_stream: bool,
) -> dict[str, Any]:
    """Build the `localized_*` kwargs for a FlashInfer MoE call.

    `weight_keys` maps FlashInfer's shard keys to the layer's shard names.
    Returns an empty dict when the layer is not localized.
    """
    shards = getattr(layer, "localized_shards", None)
    if res is None or not shards:
        if res is not None:
            logger.warning_once(
                "[locality domains] localization enabled but this layer has "
                "no per-domain shards; falling back to the full-width MoE path"
            )
        return {}

    assert len(res.split_streams) == len(shards), (
        f"{len(res.split_streams)} split streams for {len(shards)} weight "
        "shards; these must be 1:1"
    )
    logger.info_once(
        "[locality domains] localized MoE wired: %d per-domain shards", len(shards)
    )
    kwargs: dict[str, Any] = {
        "localized_weights": [
            {fi_key: shard[name] for fi_key, name in weight_keys.items()}
            for shard in shards
        ],
        # Compute streams only; the auxiliary stream is reserved for memset.
        "localized_streams": res.split_streams,
        "localized_sm_count": (
            list(res.split_sm_counts) if per_domain_sm_count else _one_sm_count(res)
        ),
        # Retained full weights let autotuning compare both paths.
        "localized_allow_nonlocalized": not envs.VLLM_MOE_LOCALIZE_FREE_FULL_WEIGHTS,
        "autotune_use_cuda_graph": autotune_use_cuda_graph,
    }
    if use_memset_stream and envs.VLLM_MOE_LOCALIZE_MEMSET_OVERLAP:
        kwargs["localized_memset_stream"] = res.aux_stream
    return kwargs
