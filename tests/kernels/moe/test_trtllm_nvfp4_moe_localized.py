# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Locality-domain localization of the TRT-LLM NVFP4 MoE.

Host tests replace FlashInfer and the locality resources with fakes. GPU tests
need FlashInfer on a Blackwell-family GPU; the `real_resources` tests also
need SM107, PyTorch's locality APIs and a FlashInfer whose TRT-LLM MoE ops take
the `localized_*` arguments.
"""

import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.envs as envs
from vllm.distributed import localization
from vllm.distributed.localization import LocalizedResources
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts import trtllm_nvfp4_moe
from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
    TRTLLM_LOCALIZED_WEIGHT_KEYS,
    TrtLlmNvFp4ExpertsModular,
    TrtLlmNvFp4ExpertsMonolithic,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.quantization.utils import flashinfer_fp4_moe as fp4
from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
    prepare_nvfp4_moe_layer_for_fi_or_cutlass,
    prepare_static_weights_for_trtllm_fp4_moe,
    reorder_w1w3_to_w3w1,
    split_nvfp4_moe_weights_per_domain,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer

H = 6144
# Rank-local intermediate sizes at MoE TP2 and TP4.
INTERMEDIATE = [pytest.param(1536, id="tp2"), pytest.param(768, id="tp4")]
E = 4
TOPK = 4

FI_WEIGHT_KWARGS = tuple(TRTLLM_LOCALIZED_WEIGHT_KEYS)
SHARD_NAMES = tuple(TRTLLM_LOCALIZED_WEIGHT_KEYS.values())
LOCALIZED_KWARGS = {
    "localized_weights",
    "localized_streams",
    "localized_sm_count",
    "localized_allow_nonlocalized",
    "autotune_use_cuda_graph",
}

requires_flashinfer_cuda = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and current_platform.has_device_capability(100)
        and has_flashinfer()
    ),
    reason="Requires FlashInfer on a Blackwell-family GPU",
)


def _checkpoint(i: int, e: int = E, device: str = "cpu") -> SimpleNamespace:
    """Random NVFP4 bytes in checkpoint order: w1 = gate, w3 = up."""
    g = torch.Generator().manual_seed(i)

    def rand(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g).to(device)

    return SimpleNamespace(
        gate=rand(e, i, H // 2),
        up=rand(e, i, H // 2),
        gate_scale=rand(e, i, H // 16),
        up_scale=rand(e, i, H // 16),
        w2=rand(e, H, i // 2),
        w2_scale=rand(e, H, i // 16),
    )


def _logical_w13(ck) -> tuple[torch.Tensor, torch.Tensor]:
    """w13 after vLLM's gate/up reorder: [up | gate]."""
    return reorder_w1w3_to_w3w1(
        torch.cat([ck.gate, ck.up], dim=1).contiguous(),
        torch.cat([ck.gate_scale, ck.up_scale], dim=1).contiguous(),
    )


def _fake_resources(num_split: int = 2, pools=None) -> LocalizedResources:
    """Compute domains only; the memset stream would be created on first use."""
    return LocalizedResources(
        num_split=num_split,
        contexts=[object() for _ in range(num_split)],
        streams=[SimpleNamespace(domain=p) for p in range(num_split)],
        pools=pools or [f"pool{p}" for p in range(num_split)],
        sm_per_resource=[100] * num_split,
        remainder=SimpleNamespace(sm_count=12),
        device_index=0,
    )


_UNSET = object()


class _Recorder:
    """A FlashInfer MoE op stand-in whose signature has the localized_*
    arguments."""

    def __init__(self, result=None):
        self.calls: list[dict] = []
        self.result = result

    def __call__(
        self,
        *,
        localized_weights=_UNSET,
        localized_streams=_UNSET,
        localized_sm_count=_UNSET,
        localized_allow_nonlocalized=_UNSET,
        autotune_use_cuda_graph=_UNSET,
        **kwargs,
    ):
        kwargs.update(
            (name, value)
            for name, value in (
                ("localized_weights", localized_weights),
                ("localized_streams", localized_streams),
                ("localized_sm_count", localized_sm_count),
                ("localized_allow_nonlocalized", localized_allow_nonlocalized),
                ("autotune_use_cuda_graph", autotune_use_cuda_graph),
            )
            if value is not _UNSET
        )
        self.calls.append(kwargs)
        return self.result


def _install_flashinfer(monkeypatch, *, localized_api: bool = True):
    """A fake `flashinfer` with recorder MoE ops."""
    module: Any = types.ModuleType("flashinfer")
    fused_moe: Any = types.ModuleType("flashinfer.fused_moe")
    fused_moe.trtllm_fp4_block_scale_routed_moe = _Recorder()
    fused_moe.trtllm_fp4_block_scale_moe = (
        _Recorder() if localized_api else (lambda **kwargs: None)
    )
    module.fused_moe = fused_moe
    monkeypatch.setitem(sys.modules, "flashinfer", module)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", fused_moe)
    return fused_moe


@pytest.mark.parametrize("num_partitions", [2, 4])
@pytest.mark.parametrize("i", INTERMEDIATE)
def test_split_pairs_up_gate_channels(i: int, num_partitions: int):
    ck = _checkpoint(i)
    w13, w13_scale = _logical_w13(ck)
    channels, rows = i // num_partitions, H // num_partitions
    parts = [
        split_nvfp4_moe_weights_per_domain(
            w13, w13_scale, ck.w2, ck.w2_scale, p, num_partitions
        )
        for p in range(num_partitions)
    ]
    for p, (fc1, fc1_scale, fc2, fc2_scale) in enumerate(parts):
        ch = slice(p * channels, (p + 1) * channels)
        assert fc1.shape == (E, 2 * channels, H // 2)
        assert torch.equal(fc1, torch.cat([ck.up[:, ch], ck.gate[:, ch]], dim=1))
        assert torch.equal(
            fc1_scale, torch.cat([ck.up_scale[:, ch], ck.gate_scale[:, ch]], dim=1)
        )
        # FC2 keeps the full K = I.
        assert fc2.shape == (E, rows, i // 2)
        assert torch.equal(fc2, ck.w2[:, p * rows : (p + 1) * rows])
        assert torch.equal(fc2_scale, ck.w2_scale[:, p * rows : (p + 1) * rows])
    up = torch.cat([fc1[:, :channels] for fc1, *_ in parts], dim=1)
    gate = torch.cat([fc1[:, channels:] for fc1, *_ in parts], dim=1)
    assert torch.equal(torch.cat([up, gate], dim=1), w13)


def test_shuffle_allocates_only_outputs_in_pool(monkeypatch):
    """The shuffled shard lands in the domain pool; scratch does not."""
    module: Any = types.ModuleType("flashinfer")
    module.nvfp4_block_scale_interleave = lambda t: t.reshape(-1)
    core: Any = types.ModuleType("flashinfer.fused_moe.core")

    def identity_indices(cache, t, tile, **kwargs):
        return torch.arange(t.size(0))

    core._maybe_get_cached_w3_w1_permute_indices = identity_indices
    core.get_w2_permute_indices_with_cache = identity_indices
    monkeypatch.setitem(sys.modules, "flashinfer", module)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe.core", core)

    active: list[Any] = [None]
    allocations: list[tuple[Any, tuple[int, ...]]] = []
    empty_like = torch.empty_like

    class _UsePool:
        def __init__(self, pool):
            self.pool = pool

        def __enter__(self):
            active[0] = self.pool

        def __exit__(self, *exc):
            active[0] = None

    def recording_empty_like(t, *args, **kwargs):
        allocations.append((active[0], tuple(t.shape)))
        return empty_like(t, *args, **kwargs)

    monkeypatch.setattr(torch.cuda, "use_mem_pool", _UsePool)
    monkeypatch.setattr(torch, "empty_like", recording_empty_like)
    w = torch.randint(0, 256, (E, 256, 64), dtype=torch.uint8)
    s = torch.randint(0, 256, (E, 256, 8), dtype=torch.uint8)
    out_w, out_s = fp4.shuffle_trtllm_fp4_moe_gemm(
        w, s, 256, 128, is_gemm1=False, mem_pool="pool1"
    )
    assert allocations == [
        ("pool1", (E, 256, 64)),
        ("pool1", (E, 256, 8)),
        (None, (256, 8)),
    ]
    assert torch.equal(out_w, w) and torch.equal(out_s.view(torch.uint8), s)


def _layer(**overrides) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.activation = overrides.get("activation", MoEActivation.SWIGLUOAI_UNINTERLEAVE)
    layer.moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=False, enable_eplb=False, ep_rank=0),
        has_bias=overrides.get("bias", False),
        is_lora_enabled=overrides.get("lora", False),
        is_act_and_mul=layer.activation.is_gated,
        hidden_dim=H,
        hidden_dim_unpadded=None,
        intermediate_size_per_partition=None,
    )
    if overrides.get("fused_shared"):
        layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=1)
    return layer


def _prepare_layer(layer, ck, per_token_activation: bool = False):
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend

    ones = torch.ones(ck.w2.size(0), device=ck.w2.device)
    return prepare_nvfp4_moe_layer_for_fi_or_cutlass(
        NvFp4MoeBackend.FLASHINFER_TRTLLM,
        layer,
        torch.cat([ck.gate, ck.up], dim=1),
        torch.cat([ck.gate_scale, ck.up_scale], dim=1).view(torch.float8_e4m3fn),
        *(ones, ones, ck.w2, ck.w2_scale.view(torch.float8_e4m3fn), ones, ones),
        is_act_and_mul=layer.activation.is_gated,
        per_token_activation=per_token_activation,
    )


@pytest.fixture
def host_prep(monkeypatch):
    """Fake resources and FlashInfer; the per-GEMM shuffle is the identity."""
    res = _fake_resources()
    monkeypatch.setattr(localization, "get_localized_resources", lambda: res)
    _install_flashinfer(monkeypatch)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    state = SimpleNamespace(res=res, shard_shuffles=[], stock_shuffles=[])

    def shard_shuffle(weights, scales, num_rows, k, *, mem_pool=None, **kwargs):
        state.shard_shuffles.append((mem_pool, num_rows, k))
        return weights.clone(), scales.clone()

    def stock_shuffle(w13, w2, s13, s2, **kwargs):
        state.stock_shuffles.append(kwargs)
        return w13, s13, w2, s2

    monkeypatch.setattr(fp4, "shuffle_trtllm_fp4_moe_gemm", shard_shuffle)
    monkeypatch.setattr(fp4, "prepare_static_weights_for_trtllm_fp4_moe", stock_shuffle)
    return state


@pytest.mark.parametrize("free_full", ["0", "1"])
def test_prepare_registers_shards_from_logical_weights(
    monkeypatch, host_prep, free_full: str
):
    monkeypatch.setenv("VLLM_MOE_LOCALIZE_FREE_FULL_WEIGHTS", free_full)
    i = 1536
    ck = _checkpoint(i)
    w2 = ck.w2.clone()  # Released with the full weights when freeing.
    layer = _layer()
    out = _prepare_layer(layer, ck)

    half_i, half_h = i // 2, H // 2
    shapes = {
        "w13_weight": (E, i, H // 2),
        "w13_weight_scale": (E, i, H // 16),
        "w2_weight": (E, half_h, i // 2),
        "w2_weight_scale": (E, half_h, i // 16),
    }
    assert len(layer.localized_shards) == 2
    for p, shard in enumerate(layer.localized_shards):
        assert set(shard) == set(SHARD_NAMES)
        for name in SHARD_NAMES:
            param = getattr(layer, f"localized{p}_{name}")
            assert isinstance(param, torch.nn.Parameter)
            assert shard[name] is param
            assert param.shape == shapes[name]
        ch = slice(p * half_i, (p + 1) * half_i)
        up_gate = torch.cat([ck.up[:, ch], ck.gate[:, ch]], dim=1)
        assert torch.equal(shard["w13_weight"], up_gate)
        rows = slice(p * half_h, (p + 1) * half_h)
        assert torch.equal(shard["w2_weight"], w2[:, rows])
    # FC1 then FC2 per partition, each shuffled with its own shape into its pool.
    assert host_prep.shard_shuffles == [
        ("pool0", i, H),
        ("pool0", half_h, i),
        ("pool1", i, H),
        ("pool1", half_h, i),
    ]

    full = [out[k] for k in (0, 1, 4, 5)]
    assert [tuple(t.shape) for t in full] == [
        (E, 2 * i, H // 2),
        (E, 2 * i, H // 16),
        (E, H, i // 2),
        (E, H, i // 16),
    ]
    if free_full == "1":
        assert not host_prep.stock_shuffles
        assert all(t.untyped_storage().nbytes() == 0 for t in full)
        assert set(layer.localized_freed_full_weight_names) == set(SHARD_NAMES)
    else:
        assert len(host_prep.stock_shuffles) == 1
        assert all(t.untyped_storage().nbytes() > 0 for t in full)
        assert not hasattr(layer, "localized_freed_full_weight_names")


@pytest.mark.parametrize(
    "case",
    [
        "per_token",
        "bias",
        "lora",
        "fused_shared",
        "not_gated",
        "unaligned",
        "no_fi_api",
        "three_domains",
    ],
)
def test_ineligible_layer_runs_full_width(monkeypatch, host_prep, case: str):
    """Ineligible layers get no shards and keep their full weights, even with
    FREE_FULL_WEIGHTS=1; the decision is made at load time."""
    monkeypatch.setenv("VLLM_MOE_LOCALIZE_FREE_FULL_WEIGHTS", "1")
    if case == "no_fi_api":
        _install_flashinfer(monkeypatch, localized_api=False)
    if case == "three_domains":
        res = _fake_resources(3)
        monkeypatch.setattr(localization, "get_localized_resources", lambda: res)
    i = 1536 + 128 if case == "unaligned" else 1536
    layer = _layer(
        bias=case == "bias",
        lora=case == "lora",
        fused_shared=case == "fused_shared",
        activation=(
            MoEActivation.RELU2_NO_MUL
            if case == "not_gated"
            else MoEActivation.SWIGLUOAI_UNINTERLEAVE
        ),
    )
    ck = _checkpoint(i)
    if case == "not_gated":
        ck.gate, ck.gate_scale = ck.gate[:, :0], ck.gate_scale[:, :0]
    out = _prepare_layer(layer, ck, per_token_activation=case == "per_token")
    assert not host_prep.shard_shuffles
    assert len(host_prep.stock_shuffles) == 1
    assert getattr(layer, "localized_shards", None) is None
    assert not dict(layer.named_parameters())
    assert all(out[k].untyped_storage().nbytes() > 0 for k in (0, 1, 4, 5))


def test_no_resources_is_stock(monkeypatch, host_prep):
    monkeypatch.setenv("VLLM_MOE_LOCALIZE_FREE_FULL_WEIGHTS", "1")
    monkeypatch.setattr(localization, "get_localized_resources", lambda: None)
    layer = _layer()
    _prepare_layer(layer, _checkpoint(1536))
    assert not host_prep.shard_shuffles and len(host_prep.stock_shuffles) == 1
    assert getattr(layer, "localized_shards", None) is None


def test_reload_rewrites_shards_in_place(monkeypatch, host_prep):
    """A checkpoint-format reload keeps every shard Parameter (graph pointers)
    and rewrites its contents."""
    monkeypatch.setenv("VLLM_MOE_LOCALIZE_FREE_FULL_WEIGHTS", "1")
    layer = _layer()
    _prepare_layer(layer, _checkpoint(1536))
    before = {n: p for n, p in layer.named_parameters()}
    ptrs = {n: p.data_ptr() for n, p in before.items()}
    # Layerwise reload drops the processed parameters before re-processing.
    for name in before:
        delattr(layer, name)

    ck = _checkpoint(1536)
    ck.up = ck.up.flip(0)
    up = ck.up.clone()
    _prepare_layer(layer, ck)
    after = dict(layer.named_parameters())
    assert after.keys() == before.keys()
    for name, param in after.items():
        assert param is before[name] and param.data_ptr() == ptrs[name]
    assert torch.equal(layer.localized_shards[0]["w13_weight"][:, :768], up[:, :768])
    assert set(layer.localized_freed_full_weight_names) == set(SHARD_NAMES)


def test_freed_full_weights_are_excluded_from_eplb():
    """EPLB rearranges the registered shards instead of released weights."""
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    layer = torch.nn.Module()
    layer.local_num_experts = E
    for name in SHARD_NAMES:
        t = torch.zeros((E, 8, 4), dtype=torch.uint8)
        setattr(layer, name, torch.nn.Parameter(t, requires_grad=False))
    shards = []
    for p in range(2):
        for name in SHARD_NAMES:
            shard = torch.nn.Parameter(torch.zeros((E, 4, 4)), requires_grad=False)
            layer.register_parameter(f"localized{p}_{name}", shard)
            shards.append(shard)

    kept = RoutedExperts.get_expert_weights(layer)
    assert len(kept) == len(SHARD_NAMES) + len(shards)

    for name in SHARD_NAMES:
        getattr(layer, name).untyped_storage().resize_(0)
    layer.localized_freed_full_weight_names = SHARD_NAMES
    kept = RoutedExperts.get_expert_weights(layer)
    assert [w.data_ptr() for w in kept] == [s.data_ptr() for s in shards]
    assert all(w.shape == (E, 16) for w in kept)


def _moe_config(e: int, routing: RoutingMethodType, **kwargs) -> FusedMoEConfig:
    """MiniMax-M3-shaped MoE config at MoE TP2."""
    return FusedMoEConfig(
        num_experts=e,
        experts_per_token=TOPK,
        hidden_dim=H,
        intermediate_size=1536,
        num_local_experts=e,
        num_logical_experts=e,
        activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        routing_method=routing,
        swiglu_limit=7.0,
        **({"device": "cpu"} | kwargs),
    )


def _shards(e: int = E, device: str = "cpu") -> list[dict[str, torch.Tensor]]:
    shapes = {
        "w13_weight": (e, 1536, H // 2),
        "w13_weight_scale": (e, 1536, H // 16),
        "w2_weight": (e, H // 2, 768),
        "w2_weight_scale": (e, H // 2, 96),
    }
    return [
        {k: torch.zeros(s, dtype=torch.uint8, device=device) for k, s in shapes.items()}
        for _ in range(2)
    ]


def _make_experts(
    monkeypatch,
    experts_cls,
    res=None,
    shards=None,
    freed=False,
    deferred=False,
    max_capture_size=0,
    **q,
):
    """Construct the experts and run their post-load hook on a fake layer."""
    e, device = q.get("e", E), q.get("device", "cpu")
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: device)
    monkeypatch.setattr(trtllm_nvfp4_moe, "get_localized_resources", lambda: res)
    # Deferred finalize needs TP > 1 to take effect.
    monkeypatch.setattr(
        FusedMoEConfig, "should_defer_moe_finalize", lambda self, n: deferred
    )
    moe_config = _moe_config(
        e,
        q.get("routing", RoutingMethodType.Renormalize),
        device=device,
        max_num_tokens=8192,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
    )
    moe_config.intermediate_size_per_partition = 1536
    moe_config.max_capture_size = max_capture_size
    ones = torch.ones(e, device=device)
    no_scale = torch.zeros(1, dtype=torch.uint8)
    quant_config = nvfp4_moe_quant_config(
        g1_alphas=q.get("g1_alphas", ones),
        g2_alphas=q.get("g2_alphas", ones),
        a1_gscale=ones,
        a2_gscale=ones,
        w1_scale=q.get("w1_scale", no_scale),
        w2_scale=q.get("w2_scale", no_scale),
        is_scale_swizzled=False,
    )
    experts = experts_cls(moe_config=moe_config, quant_config=quant_config)
    layer = _layer()
    layer.w13_weight_scale_2 = quant_config.g1_alphas
    layer.w2_weight_scale_2 = quant_config.g2_alphas
    layer.w13_input_scale = layer.w2_input_scale = ones
    if shards is not None:
        layer.localized_shards = shards
    if freed:
        layer.localized_freed_full_weight_names = SHARD_NAMES
    experts.process_weights_after_loading(layer)
    return experts


def _dispatch(monkeypatch, experts_cls, deferred, tokens=3, **make_kwargs):
    fused_moe = _install_flashinfer(monkeypatch)
    if experts_cls is TrtLlmNvFp4ExpertsModular:
        op = fused_moe.trtllm_fp4_block_scale_routed_moe
    else:
        op = fused_moe.trtllm_fp4_block_scale_moe
    # The stock op's return: [output], or the three deferred-finalize tensors.
    op.result = (
        [
            torch.zeros((tokens * TOPK, H), dtype=torch.bfloat16),
            torch.zeros((tokens, TOPK)),
            torch.arange(tokens * TOPK, dtype=torch.int32),
        ]
        if deferred
        else [torch.zeros((tokens, H), dtype=torch.bfloat16)]
    )
    monkeypatch.setattr(trtllm_nvfp4_moe, "activation_to_flashinfer_int", lambda a: 7)
    experts = _make_experts(monkeypatch, experts_cls, deferred=deferred, **make_kwargs)
    common = dict(
        hidden_states=torch.zeros((tokens, H // 2), dtype=torch.uint8),
        w1=torch.zeros((E, 3072, H // 2), dtype=torch.uint8),
        w2=torch.zeros((E, H, 768), dtype=torch.uint8),
        activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        global_num_experts=E,
        expert_map=None,
        a1q_scale=torch.zeros((tokens, H // 16), dtype=torch.uint8),
        apply_router_weight_on_input=False,
    )
    if experts_cls is TrtLlmNvFp4ExpertsModular:
        result = experts.apply(
            output=torch.empty((tokens, H), dtype=torch.bfloat16),
            topk_weights=torch.full((tokens, TOPK), 1.0 / TOPK),
            topk_ids=torch.zeros((tokens, TOPK), dtype=torch.int32),
            a2_scale=None,
            workspace13=None,
            workspace2=None,
            expert_tokens_meta=None,
            **common,
        )
    else:
        result = experts.apply(
            router_logits=torch.zeros((tokens, E)),
            e_score_correction_bias=torch.zeros(E),
            routed_scaling_factor=2.0,
            **common,
        )
    [call] = op.calls
    return experts, call, result


CASES = [
    (TrtLlmNvFp4ExpertsModular, False),
    (TrtLlmNvFp4ExpertsModular, True),
    (TrtLlmNvFp4ExpertsMonolithic, False),
    (TrtLlmNvFp4ExpertsMonolithic, True),
]


@pytest.mark.parametrize("memset_overlap", ["0", "1"])
@pytest.mark.parametrize("free_full", ["0", "1"])
@pytest.mark.parametrize("experts_cls,deferred", CASES)
def test_localized_kwargs_extend_the_stock_call(
    monkeypatch, experts_cls, deferred, free_full, memset_overlap
):
    """The localized call is the stock call plus the localized_* kwargs."""
    monkeypatch.setenv("VLLM_MOE_LOCALIZE_MEMSET_OVERLAP", memset_overlap)
    monkeypatch.setenv("VLLM_MOE_LOCALIZE_FREE_FULL_WEIGHTS", free_full)

    def no_remainder_context(res):
        raise AssertionError("TRT-LLM path created the remainder memset context")

    monkeypatch.setattr(localization, "_append_aux_resource", no_remainder_context)
    _, stock, _ = _dispatch(monkeypatch, experts_cls, deferred)
    res, shards = _fake_resources(), _shards()
    experts, call, result = _dispatch(
        monkeypatch,
        experts_cls,
        deferred,
        res=res,
        shards=shards,
        freed=free_full == "1",
        max_capture_size=512,
    )
    assert isinstance(result, UnfinalizedMoEOutput) == deferred
    # No memset stream: TRT-LLM finalize writes every output element.
    assert set(call) - set(stock) == LOCALIZED_KWARGS
    assert set(stock) - set(call) == set()
    for k, v in stock.items():
        if not isinstance(v, (torch.Tensor, tuple, list)) and v is not None:
            assert call[k] == v, k
    assert len(call["localized_weights"]) == len(shards)
    for got, shard in zip(call["localized_weights"], shards):
        assert set(got) == set(FI_WEIGHT_KWARGS)
        for fi_key, name in TRTLLM_LOCALIZED_WEIGHT_KEYS.items():
            assert got[fi_key] is shard[name]
    assert call["localized_streams"] == res.split_streams
    assert call["localized_sm_count"] == [100, 100]
    assert call["localized_allow_nonlocalized"] is (free_full == "0")
    assert call["autotune_use_cuda_graph"] is True
    assert res.num_resources == res.num_split


def test_layer_without_shards_runs_full_width(monkeypatch):
    _, call, _ = _dispatch(
        monkeypatch, TrtLlmNvFp4ExpertsModular, False, res=_fake_resources()
    )
    assert not LOCALIZED_KWARGS & set(call)


def test_localization_off_is_stock(monkeypatch):
    monkeypatch.delenv("VLLM_USE_LOCALITY_DOMAINS", raising=False)
    assert envs.VLLM_USE_LOCALITY_DOMAINS is False
    assert localization.maybe_init_localized_resources(torch.device("cpu")) is None
    for experts_cls, deferred in CASES:
        experts, call, _ = _dispatch(monkeypatch, experts_cls, deferred)
        assert experts._localized_kwargs == {}
        assert not LOCALIZED_KWARGS & set(call)
        assert not any(k.startswith("localized_") for k in call)


def test_localized_monolithic_refuses_routing_replay(monkeypatch):
    """Routed-experts capture is rejected when the capturer is bound at
    startup, since the localized kernel has no replay output."""
    stock = _make_experts(monkeypatch, TrtLlmNvFp4ExpertsMonolithic)
    assert stock.supports_routing_replay_capture()
    localized = _make_experts(
        monkeypatch,
        TrtLlmNvFp4ExpertsMonolithic,
        res=_fake_resources(),
        shards=_shards(),
    )
    assert not localized.supports_routing_replay_capture()


def test_released_full_weights_keep_problem_size(monkeypatch):
    """The modular problem size comes from w1's shape, which a released
    placeholder keeps."""
    experts = _make_experts(
        monkeypatch,
        TrtLlmNvFp4ExpertsModular,
        res=_fake_resources(),
        shards=_shards(),
        freed=True,
    )
    w1 = torch.empty((E, 2 * 1536, H // 2), dtype=torch.uint8)
    w1.untyped_storage().resize_(0)
    topk_ids = torch.zeros((3, TOPK), dtype=torch.int32)
    a1 = torch.empty((3, H // 2), dtype=torch.uint8)
    assert experts.moe_problem_size(a1, w1, w1, topk_ids)[2] == 2 * 1536


@requires_flashinfer_cuda
@pytest.mark.parametrize("i", INTERMEDIATE)
@torch.inference_mode()
def test_shard_shuffle_is_row_slice_of_full_shuffle(i: int):
    """Each shard's shuffle equals its rows of the full-tensor shuffle."""
    ck = _checkpoint(i, device="cuda")
    w13, w13_scale = _logical_w13(ck)
    full = prepare_static_weights_for_trtllm_fp4_moe(
        w13, ck.w2, w13_scale, ck.w2_scale, H, i, E, True
    )
    layer = torch.nn.Module()
    fp4.shard_trtllm_nvfp4_moe_weights_per_domain(
        layer, _fake_resources(pools=[None, None]), w13, w13_scale, ck.w2, ck.w2_scale
    )
    for full_t, name, rows in zip(
        full, SHARD_NAMES, (i, i, H // 2, H // 2), strict=True
    ):
        full_bytes = full_t.view(torch.uint8)
        for p, shard in enumerate(layer.localized_shards):
            expected = full_bytes[:, p * rows : (p + 1) * rows]
            assert torch.equal(shard[name].view(torch.uint8), expected)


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


M3_ROUTED_SCALE = 2.0


def _real_problem(res, num_tokens: int) -> SimpleNamespace:
    """M3 TP2 shapes at 128 experts: stock weights, their shards on a layer
    and NVFP4 input with M3-style router inputs."""
    import flashinfer

    e, i = 128, 1536
    torch.manual_seed(num_tokens)
    ck = _checkpoint(i, e=e, device="cuda")
    for name in ("gate_scale", "up_scale", "w2_scale"):
        valid = torch.empty(getattr(ck, name).shape, device="cuda").uniform_(0.5, 2)
        setattr(ck, name, valid.to(torch.float8_e4m3fn).view(torch.uint8))
    w13, w13_scale = _logical_w13(ck)
    full = prepare_static_weights_for_trtllm_fp4_moe(
        w13, ck.w2, w13_scale, ck.w2_scale, H, i, e, True
    )
    layer = _layer()
    fp4.shard_trtllm_nvfp4_moe_weights_per_domain(
        layer, res, w13, w13_scale, ck.w2, ck.w2_scale
    )
    x = torch.randn((num_tokens, H), device="cuda", dtype=torch.bfloat16)
    x_gs = (448.0 * 6.0 / x.abs().max().float()).reshape(1)
    x_fp4, x_sf = flashinfer.fp4_quantize(x, x_gs, 16, False, False)
    return SimpleNamespace(
        e=e,
        num_tokens=num_tokens,
        full=full,
        shards=layer.localized_shards,
        x_fp4=x_fp4,
        x_sf=x_sf,
        quant=dict(
            e=e,
            device="cuda",
            g1_alphas=torch.full((e,), 1.0 / x_gs.item(), device="cuda") / H,
            g2_alphas=torch.full((e,), 1.0 / i, device="cuda"),
            w1_scale=full[1],
            w2_scale=full[3],
        ),
        router_logits=torch.randn((num_tokens, e), device="cuda"),
        bias=0.1 * torch.randn(e, device="cuda"),
    )


def _run_experts(monkeypatch, p, experts_cls, res, shards=None, **inputs):
    routing = (
        RoutingMethodType.MiniMax2
        if experts_cls is TrtLlmNvFp4ExpertsMonolithic
        else RoutingMethodType.Renormalize
    )
    experts = _make_experts(
        monkeypatch, experts_cls, res=res, shards=shards, routing=routing, **p.quant
    )
    assert bool(experts._localized_kwargs) == (shards is not None)
    common = dict(
        hidden_states=p.x_fp4,
        w1=p.full[0],
        w2=p.full[2],
        activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        global_num_experts=p.e,
        expert_map=None,
        a1q_scale=p.x_sf,
        apply_router_weight_on_input=False,
    )
    if experts_cls is TrtLlmNvFp4ExpertsMonolithic:
        return experts.apply(
            router_logits=p.router_logits,
            e_score_correction_bias=p.bias,
            routed_scaling_factor=M3_ROUTED_SCALE,
            **common,
        )
    out = torch.full((p.num_tokens, H), float("nan"), device="cuda").bfloat16()
    experts.apply(
        output=out,
        topk_weights=inputs["topk_weights"],
        topk_ids=inputs["topk_ids"].to(torch.int32).contiguous(),
        a2_scale=None,
        workspace13=None,
        workspace2=None,
        expert_tokens_meta=None,
        **common,
    )
    return out


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    diff = (actual.float() - expected.float()).norm()
    return (diff / expected.float().norm()).item()


@pytest.mark.parametrize(
    "experts_cls", [TrtLlmNvFp4ExpertsModular, TrtLlmNvFp4ExpertsMonolithic]
)
@pytest.mark.parametrize("num_tokens", [1, 64, 257])
@torch.inference_mode()
def test_real_localized_experts_match_stock(
    monkeypatch, real_resources, experts_cls, num_tokens
):
    """The experts on PyTorch-created streams and pools agree with the stock
    full-width op; swapping the two partitions' shards must not."""
    p = _real_problem(real_resources, num_tokens)
    topk_ids = torch.rand((num_tokens, p.e), device="cuda").topk(TOPK, dim=-1)[1]
    routes = dict(
        topk_weights=torch.full((num_tokens, TOPK), 1.0 / TOPK, device="cuda"),
        topk_ids=topk_ids,
    )
    stock, local, swapped = (
        _run_experts(monkeypatch, p, experts_cls, real_resources, s, **routes)
        for s in (None, p.shards, list(reversed(p.shards)))
    )
    assert torch.isfinite(stock).all() and stock.abs().sum() > 0
    assert torch.isfinite(local).all()
    assert _rel_err(local, stock) < 0.05
    assert (local.view(torch.int16) != swapped.view(torch.int16)).float().mean() > 0.5


@pytest.mark.parametrize("per_token", [False, True])
def test_ct_method_forwards_per_token_activation(monkeypatch, per_token):
    """Admission reads per_token_activation from the kernel format conversion; a
    compressed-tensors per-token layer that hides it would be sharded and then
    rejected by FlashInfer's localized op at the first forward."""
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_w4a4_nvfp4 as ct,
    )

    method = object.__new__(ct.CompressedTensorsW4A4Nvfp4MoEMethod)
    method.per_token_activation = per_token
    method.moe = SimpleNamespace(is_act_and_mul=True)
    method.nvfp4_backend = NvFp4MoeBackend.FLASHINFER_TRTLLM
    method.use_a16 = False
    method.static_fc2_input_scale = False
    method.experts_cls = object
    monkeypatch.setattr(method, "get_fused_moe_quant_config", lambda layer: None)
    converted: list[dict] = []

    def convert(**kw):
        converted.append(kw)
        names = ("w13", "w13_scale", "w13_scale_2", "a13_scale")
        names += ("w2", "w2_scale", "w2_scale_2", "a2_scale")
        return tuple(kw[k] for k in names)

    monkeypatch.setattr(ct, "convert_to_nvfp4_moe_kernel_format", convert)
    monkeypatch.setattr(
        ct,
        "make_nvfp4_moe_kernel",
        lambda **kw: SimpleNamespace(
            fused_experts=SimpleNamespace(
                keep_constants=lambda layer: None,
                process_weights_after_loading=lambda layer: None,
            )
        ),
    )
    layer = torch.nn.Module()
    params = {
        "w13_weight_packed": torch.zeros(E, 64, 16, dtype=torch.uint8),
        "w2_weight_packed": torch.zeros(E, 32, 16, dtype=torch.uint8),
        "w13_weight_scale": torch.zeros(E, 64, 2, dtype=torch.uint8),
        "w2_weight_scale": torch.zeros(E, 32, 2, dtype=torch.uint8),
        "w13_weight_global_scale": torch.full((E, 2), 1000.0),
        "w2_weight_global_scale": torch.full((E,), 2000.0),
        "w13_input_global_scale": torch.ones(E, 2),
        "w2_input_global_scale": torch.ones(E),
    }
    for name, t in params.items():
        layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))
    layer._expert_routing_tables = lambda: None

    method.process_weights_after_loading(layer)
    [kw] = converted
    assert kw["per_token_activation"] is per_token


def test_capability_check_needs_every_op(monkeypatch):
    """Both TRT-LLM ops receive the localized kwargs, so both must accept them."""
    ops = ("trtllm_fp4_block_scale_moe", "trtllm_fp4_block_scale_routed_moe")
    fused_moe = _install_flashinfer(monkeypatch)
    assert fp4.flashinfer_ops_accept("localized_weights", *ops)
    fused_moe.trtllm_fp4_block_scale_routed_moe = lambda **kwargs: None
    assert not fp4.flashinfer_ops_accept("localized_weights", *ops)
    assert not fp4.flashinfer_ops_accept(
        "localized_weights", "cute_dsl_fused_moe_nvfp4"
    )
