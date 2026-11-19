# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the per-locality-domain MoE weight helpers shared by the
FlashInfer CuTeDSL and TRT-LLM NVFP4 backends."""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed import localization
from vllm.distributed.localization import LocalizedResources
from vllm.model_executor.layers.fused_moe import localized_weights as lw
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization.utils import flashinfer_fp4_moe as fp4

E = 2


def _resources(sm_counts=(100, 100)) -> LocalizedResources:
    n = len(sm_counts)
    return LocalizedResources(
        num_split=n,
        contexts=[object() for _ in range(n + 1)],
        streams=[SimpleNamespace(domain=p) for p in range(n + 1)],
        pools=[None] * (n + 1),
        sm_per_resource=[*sm_counts, 12],
    )


def _layer(**overrides) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.activation = MoEActivation.SILU
    layer.moe_config = SimpleNamespace(
        is_act_and_mul=True,
        has_bias=overrides.get("bias", False),
        is_lora_enabled=overrides.get("lora", False),
    )
    return layer


def _shard_tensors(fill: float) -> list[dict[str, torch.Tensor]]:
    return [
        {"w13_weight": torch.full((E, 4), fill), "w2_weight": torch.full((E, 2), fill)}
        for _ in range(2)
    ]


def test_register_creates_parameters_then_reload_copies_in_place():
    layer = _layer()
    layer.localized_shards = lw.register_localized_shards(layer, _shard_tensors(1.0))
    params = dict(layer.named_parameters())
    assert set(params) == {
        "localized0_w13_weight",
        "localized0_w2_weight",
        "localized1_w13_weight",
        "localized1_w2_weight",
    }
    ptrs = {n: p.data_ptr() for n, p in params.items()}

    # A layerwise reload drops the parameters and re-runs the preparation.
    for name in params:
        delattr(layer, name)
    shards = lw.register_localized_shards(layer, _shard_tensors(2.0))
    for name, param in layer.named_parameters():
        assert param is params[name] and param.data_ptr() == ptrs[name]
        assert torch.equal(param, torch.full_like(param, 2.0))
    assert shards[1]["w2_weight"] is params["localized1_w2_weight"]


def test_release_records_only_freed_weights(monkeypatch):
    synced = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: synced.append(1))
    layer = _layer()
    w13, w2 = torch.ones(E, 4), torch.ones(E, 2)
    lw.release_full_weights(layer, {"w13_weight": w13, "w2_weight": w2})
    assert synced == [1]
    assert w13.untyped_storage().nbytes() == w2.untyped_storage().nbytes() == 0
    assert w13.shape == (E, 4)
    assert layer.localized_freed_full_weight_names == ("w13_weight", "w2_weight")

    other = _layer()
    lw.release_full_weights(other, {"w13_weight": w13})
    assert not hasattr(other, "localized_freed_full_weight_names")


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({}, None),
        ({"bias": True}, "bias"),
        ({"lora": True}, "LoRA"),
        ({"per_token": True}, "per-token"),
        ({"fused_shared": True}, "fused shared"),
        ({"not_gated": True}, "not gated"),
        ({"domains": 3}, "3 locality domains"),
    ],
)
def test_ineligibility_reasons(kwargs, reason):
    layer = _layer(**kwargs)
    if kwargs.get("fused_shared"):
        layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=1)
    if kwargs.get("not_gated"):
        layer.activation = MoEActivation.RELU2_NO_MUL
        layer.moe_config.is_act_and_mul = False
    res = _resources((100,) * kwargs.get("domains", 2))
    got = lw.localized_moe_ineligibility(
        layer, res, per_token_activation=kwargs.get("per_token", False)
    )
    if reason is None:
        assert got is None
    else:
        assert got is not None and reason in got


@pytest.mark.parametrize("per_domain", [False, True])
@pytest.mark.parametrize("memset", [False, True])
def test_build_kwargs(monkeypatch, per_domain, memset):
    monkeypatch.setenv("VLLM_MOE_LOCALIZE_MEMSET_OVERLAP", "1")
    monkeypatch.setenv("VLLM_MOE_LOCALIZE_FREE_FULL_WEIGHTS", "0")
    layer = _layer()
    layer.localized_shards = _shard_tensors(1.0)
    res = _resources()
    kwargs = lw.build_localized_moe_kwargs(
        layer,
        res,
        weight_keys={"gemm1_weights": "w13_weight", "gemm2_weights": "w2_weight"},
        per_domain_sm_count=per_domain,
        autotune_use_cuda_graph=True,
        use_memset_stream=memset,
    )
    assert (
        kwargs["localized_weights"][1]["gemm2_weights"]
        is (layer.localized_shards[1]["w2_weight"])
    )
    assert kwargs["localized_streams"] == res.split_streams
    assert kwargs["localized_sm_count"] == ([100, 100] if per_domain else 100)
    assert kwargs["localized_allow_nonlocalized"] is True
    assert kwargs["autotune_use_cuda_graph"] is True
    assert ("localized_memset_stream" in kwargs) == memset
    if memset:
        assert kwargs["localized_memset_stream"] is res.aux_stream


def test_build_kwargs_empty_without_resources_or_shards():
    layer = _layer()
    common = dict(
        weight_keys={},
        per_domain_sm_count=True,
        autotune_use_cuda_graph=False,
        use_memset_stream=False,
    )
    assert lw.build_localized_moe_kwargs(layer, None, **common) == {}
    assert lw.build_localized_moe_kwargs(layer, _resources(), **common) == {}


def test_scalar_sm_count_rejects_unequal_domains():
    layer = _layer()
    layer.localized_shards = _shard_tensors(1.0)
    with pytest.raises(AssertionError, match="equally sized partitions"):
        lw.build_localized_moe_kwargs(
            layer,
            _resources((60, 68)),
            weight_keys={},
            per_domain_sm_count=False,
            autotune_use_cuda_graph=False,
            use_memset_stream=False,
        )


def test_cutedsl_unsupported_stack_is_not_sharded(monkeypatch):
    """The CuTeDSL backend checks its own torch/FlashInfer APIs before it shards
    a layer (the resources' init does not, since the TRT-LLM backend needs
    neither): an unsupported stack keeps the layer full width, with nothing
    sharded or released."""
    monkeypatch.setattr(localization, "get_localized_resources", _resources)
    monkeypatch.setattr(
        localization, "localized_moe_unsupported_reason", lambda: "no localized API"
    )
    monkeypatch.setenv("VLLM_FLASHINFER_CUTEDSL_MOE_LOCALIZE_FREE_FULL_WEIGHTS", "1")
    monkeypatch.setattr(fp4, "swizzle_blockscale", lambda s: s)
    layer = _layer()
    layer.moe_config = SimpleNamespace(
        is_act_and_mul=True,
        has_bias=False,
        is_lora_enabled=False,
        moe_parallel_config=SimpleNamespace(enable_eplb=False),
        intermediate_size_per_partition=256,
        hidden_dim=512,
        hidden_dim_unpadded=None,
    )
    w13 = torch.randint(0, 256, (E, 512, 256), dtype=torch.uint8)
    w13_scale = torch.randint(0, 256, (E, 512, 32), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, 512, 128), dtype=torch.uint8)
    w2_scale = torch.randint(0, 256, (E, 512, 16), dtype=torch.uint8)
    ones = torch.ones(E)
    out = fp4.prepare_nvfp4_moe_layer_for_flashinfer_cutedsl(
        layer, w13, w13_scale, ones, ones, w2, w2_scale, ones, ones
    )
    assert getattr(layer, "localized_shards", None) is None
    assert not dict(layer.named_parameters())
    assert out[0].untyped_storage().nbytes() > 0


@pytest.mark.parametrize("memset", [False, True])
def test_memset_stream_created_only_when_requested(monkeypatch, memset):
    monkeypatch.setenv("VLLM_MOE_LOCALIZE_MEMSET_OVERLAP", "1")
    created = []

    def remainder_stream(remainder):
        created.append(remainder)
        return SimpleNamespace(remainder=remainder), object(), "test", 12

    monkeypatch.setattr(localization, "_reserved_remainder_stream", remainder_stream)
    remainder = object()
    res = LocalizedResources(
        num_split=2,
        contexts=[object(), object()],
        streams=[SimpleNamespace(domain=p) for p in range(2)],
        pools=[None, None],
        sm_per_resource=[100, 100],
        remainder=remainder,
        device_index=0,
    )
    layer = _layer()
    layer.localized_shards = _shard_tensors(1.0)
    kwargs = lw.build_localized_moe_kwargs(
        layer,
        res,
        weight_keys={"gemm1_weights": "w13_weight"},
        per_domain_sm_count=True,
        autotune_use_cuda_graph=False,
        use_memset_stream=memset,
    )
    # TRT-LLM passes no memset stream, so no remainder context may exist.
    assert created == ([remainder] if memset else [])
    assert res.num_resources == (3 if memset else 2)
    assert kwargs["localized_streams"] == res.streams[:2]
    if memset:
        assert kwargs["localized_memset_stream"].remainder is remainder
        assert res.sm_per_resource == [100, 100, 12]
