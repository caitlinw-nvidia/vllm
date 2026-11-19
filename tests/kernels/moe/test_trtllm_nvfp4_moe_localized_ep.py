# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Localized trtllm-gen NVFP4 MoE under expert parallelism (M3.1 DEP4 / DEP8).

Each EP rank holds 128 / ep_size full-width experts (I = 3072) at an expert offset;
the localized op must match the stock op on the same rank-local experts, in both the
static (mode F inputs) and mode Q (per-token FC1, static FC2) configurations.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.kernels.moe.test_trtllm_nvfp4_moe_localized import (
    LOCALIZED_KWARGS,
    TOPK,
    H,
    _checkpoint,
    _layer,
    _logical_w13,
    _rel_err,
)
from vllm.distributed import localization
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts import trtllm_nvfp4_moe
from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
    TrtLlmNvFp4ExpertsModular,
)
from vllm.model_executor.layers.quantization.utils import flashinfer_fp4_moe as fp4
from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
    prepare_static_weights_for_trtllm_fp4_moe,
)
from vllm.platforms import current_platform

NUM_EXPERTS = 128
I_FULL = 3072  # M3.1 expert intermediate size; EP keeps it whole


@pytest.fixture
def real_resources(monkeypatch):
    if not (torch.cuda.is_available() and current_platform.is_device_capability(107)):
        pytest.skip("Requires SM107")
    flashinfer = pytest.importorskip("flashinfer")
    import inspect

    for op in (
        flashinfer.fused_moe.trtllm_fp4_block_scale_moe,
        flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe,
    ):
        if not inspect.signature(op).parameters.keys() >= LOCALIZED_KWARGS:
            pytest.skip("FlashInfer's TRT-LLM MoE lacks the localized_* arguments")
    monkeypatch.setenv("VLLM_USE_LOCALITY_DOMAINS", "1")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    res = localization.maybe_init_localized_resources(device)
    if res is None:
        pytest.skip("No locality resources on this device")
    return res


def _ep_config(ep_size: int, ep_rank: int) -> FusedMoEConfig:
    par = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=ep_size,
        dp_rank=ep_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        sp_size=1,
        use_ep=True,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    cfg = FusedMoEConfig(
        num_experts=NUM_EXPERTS,
        experts_per_token=TOPK,
        hidden_dim=H,
        intermediate_size=I_FULL,
        num_local_experts=NUM_EXPERTS // ep_size,
        num_logical_experts=NUM_EXPERTS,
        activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        moe_parallel_config=par,
        in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.Renormalize,
        swiglu_limit=7.0,
        device="cuda",
        max_num_tokens=8192,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
    )
    cfg.intermediate_size_per_partition = I_FULL
    cfg.max_capture_size = 0
    return cfg


def _experts(monkeypatch, res, cfg, full, shards, mode_q: bool, g1, g2):
    e = cfg.num_local_experts
    monkeypatch.setattr(trtllm_nvfp4_moe, "get_localized_resources", lambda: res)
    monkeypatch.setattr(
        FusedMoEConfig, "should_defer_moe_finalize", lambda self, n: False
    )
    ones = torch.ones(e, device="cuda")
    quant = nvfp4_moe_quant_config(
        g1_alphas=g1,
        g2_alphas=g2,
        a1_gscale=ones,
        a2_gscale=ones,
        w1_scale=full[1],
        w2_scale=full[3],
        is_scale_swizzled=False,
    )
    experts = TrtLlmNvFp4ExpertsModular(
        moe_config=cfg,
        quant_config=quant,
        per_token_activation=mode_q,
        static_fc2_input_scale=mode_q,
    )
    layer = _layer()
    layer.w13_weight_scale_2, layer.w2_weight_scale_2 = g1, g2
    layer.w13_input_scale = layer.w2_input_scale = ones
    if shards is not None:
        layer.localized_shards = shards
    experts.process_weights_after_loading(layer)
    assert bool(experts._localized_kwargs) == (shards is not None)
    return experts


@pytest.mark.parametrize("mode_q", [False, True], ids=["static", "modeq"])
@pytest.mark.parametrize("ep_size,ep_rank", [(4, 0), (4, 3), (8, 5)])
@pytest.mark.parametrize("num_tokens", [1, 64, 384])
@torch.inference_mode()
def test_localized_ep_matches_stock(
    monkeypatch, real_resources, ep_size, ep_rank, num_tokens, mode_q
):
    import flashinfer

    res = real_resources
    cfg = _ep_config(ep_size, ep_rank)
    e = cfg.num_local_experts
    torch.manual_seed(num_tokens + 31 * ep_rank)
    ck = _checkpoint(I_FULL, e=e, device="cuda")
    for name in ("gate_scale", "up_scale", "w2_scale"):
        valid = torch.empty(getattr(ck, name).shape, device="cuda").uniform_(0.5, 2)
        setattr(ck, name, valid.to(torch.float8_e4m3fn).view(torch.uint8))
    w13, w13_scale = _logical_w13(ck)
    assert fp4._trtllm_localized_ineligibility(w13, ck.w2, res.num_split, mode_q) in (
        None,
        "the installed FlashInfer has no per_token_scale_gemm2",
    )
    full = prepare_static_weights_for_trtllm_fp4_moe(
        w13, ck.w2, w13_scale, ck.w2_scale, H, I_FULL, e, True
    )
    holder = _layer()
    fp4.shard_trtllm_nvfp4_moe_weights_per_domain(
        holder, res, w13, w13_scale, ck.w2, ck.w2_scale
    )
    x = torch.randn((num_tokens, H), device="cuda", dtype=torch.bfloat16)
    x_gs = (448.0 * 6.0 / x.abs().max().float()).reshape(1)
    x_fp4, x_sf = flashinfer.fp4_quantize(x, x_gs, 16, False, False)
    g1 = torch.full((e,), 1.0 / x_gs.item(), device="cuda") / H
    g2 = torch.full((e,), 1.0 / I_FULL, device="cuda")
    # Global expert ids: about a quarter of the routes land on this rank's experts.
    topk_ids = torch.rand((num_tokens, NUM_EXPERTS), device="cuda").topk(TOPK, dim=-1)[
        1
    ]
    topk_ids[:, 0] = ep_rank * e + torch.randint(0, e, (num_tokens,), device="cuda")
    topk_w = torch.full((num_tokens, TOPK), 1.0 / TOPK, device="cuda")

    def run(shards):
        ex = _experts(monkeypatch, res, cfg, full, shards, mode_q, g1, g2)
        out = torch.full((num_tokens, H), float("nan"), device="cuda").bfloat16()
        ex.apply(
            output=out,
            hidden_states=x if mode_q else x_fp4,
            w1=full[0],
            w2=full[2],
            topk_weights=topk_w,
            topk_ids=topk_ids.to(torch.int32).contiguous(),
            activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            global_num_experts=NUM_EXPERTS,
            expert_map=None,
            a1q_scale=None if mode_q else x_sf,
            a2_scale=None,
            workspace13=None,
            workspace2=None,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
        return out

    stock = run(None)
    local = run(holder.localized_shards)
    swapped = run(list(reversed(holder.localized_shards)))
    assert torch.isfinite(stock).all() and stock.abs().sum() > 0
    assert torch.isfinite(local).all()
    assert _rel_err(local, stock) < 0.05, SimpleNamespace(rel=_rel_err(local, stock))
    assert (local.view(torch.int16) != swapped.view(torch.int16)).float().mean() > 0.5
