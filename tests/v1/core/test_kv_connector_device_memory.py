# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A KV connector may take part of the KV cache memory budget as device memory
of its own (`KVConnectorBase_V1.get_num_gpu_blocks_to_keep`): the engine core
re-plans the KV cache with the blocks the connector keeps and hands each
worker the bytes that frees (`KVCacheConfig.kv_connector_device_bytes`)."""

import math

import pytest
import torch

from tests.v1.core.test_draft_kv_pool import (
    D_BUDGET,
    TARGET_BLOCK,
    _config,
    _layers,
)
from vllm.config import KVTransferConfig, ModelConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
)
from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

pytestmark = pytest.mark.cpu_test

SPEC = AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
EXAMPLE = KVTransferConfig(kv_connector="ExampleConnector", kv_role="kv_both")


def _vllm_config(kv_transfer_config: KVTransferConfig | None) -> VllmConfig:
    config = VllmConfig(model_config=ModelConfig(max_model_len=2048))
    config.cache_config.kv_cache_layout = "BLHNC"
    config.cache_config.enable_extensible_kv_cache = False
    config.kv_transfer_config = kv_transfer_config
    return config


def _single_pool_layers() -> dict:
    return {
        f"layers.{i}.attn": FullAttentionManager.layer_config(SPEC) for i in range(4)
    }


def _hybrid_layers() -> dict:
    layers = {}
    for i in range(4):
        layers[f"layers.{i}.attn"] = (
            FullAttentionManager.layer_config(SPEC)
            if i % 2 == 0
            else SlidingWindowManager.layer_config(SPEC, sliding_window=128)
        )
    return layers


def _plan(config: VllmConfig, layers: dict, memory: int) -> list[KVCacheConfig]:
    groups = planning.get_global_kv_cache_groups(config, [layers])
    return planning.get_kv_cache_configs(config, [layers], [memory], groups)


def _reserve(config: VllmConfig, layers: dict, memory: int) -> list[KVCacheConfig]:
    groups = planning.get_global_kv_cache_groups(config, [layers])
    whole = planning.get_kv_cache_configs(config, [layers], [memory], groups)
    return planning.reserve_kv_connector_device_memory(
        config, [layers], [memory], groups, whole
    )


def _keep(monkeypatch, num_blocks: int | None) -> list[KVCacheConfig]:
    """The example connector keeps `num_blocks`; returns the plans it saw."""
    seen: list[KVCacheConfig] = []

    def keep(cls, vllm_config, kv_cache_config):
        seen.append(kv_cache_config)
        return num_blocks

    monkeypatch.setattr(
        ExampleConnector, "get_num_gpu_blocks_to_keep", classmethod(keep)
    )
    return seen


def test_no_connector_and_default_connectors_keep_the_plan():
    memory = 64 << 20
    for kv_transfer_config in (None, EXAMPLE):
        config = _vllm_config(kv_transfer_config)
        layers = _single_pool_layers()
        (whole,) = _plan(config, layers, memory)
        (kept,) = _reserve(config, layers, memory)
        assert kept.num_blocks == whole.num_blocks
        assert kept.kv_connector_device_bytes == 0
        assert config.cache_config.num_gpu_blocks_override is None


@pytest.mark.parametrize(
    "layers", [_single_pool_layers(), _hybrid_layers()], ids=["single", "hybrid"]
)
def test_connector_takes_the_budget_beyond_the_blocks_it_keeps(layers, monkeypatch):
    memory = 64 << 20
    config = _vllm_config(EXAMPLE)
    (whole,) = _plan(config, layers, memory)
    # One max_model_len request, the null block and a spare.
    per_request = whole.num_blocks / get_max_concurrency_for_kv_cache_config(
        config, whole
    )
    keep = math.ceil(per_request) + 2
    seen = _keep(monkeypatch, keep)
    (kept,) = _reserve(config, layers, memory)

    assert [c.num_blocks for c in seen] == [whole.num_blocks]
    assert kept.num_blocks == keep
    assert config.cache_config.num_gpu_blocks_override == keep
    whole_bytes = planning.device_kv_cache_bytes(whole)
    kept_bytes = planning.device_kv_cache_bytes(kept)
    bytes_per_block = whole_bytes // whole.num_blocks
    assert kept_bytes == keep * bytes_per_block
    assert kept.kv_connector_device_bytes == (whole.num_blocks - keep) * bytes_per_block
    assert get_max_concurrency_for_kv_cache_config(config, kept) >= 1
    # Never more than the budget.
    assert kept_bytes + kept.kv_connector_device_bytes <= memory


def test_connector_cannot_keep_more_than_the_plan(monkeypatch):
    memory = 64 << 20
    config = _vllm_config(EXAMPLE)
    layers = _single_pool_layers()
    (whole,) = _plan(config, layers, memory)
    _keep(monkeypatch, whole.num_blocks + 100)
    (kept,) = _reserve(config, layers, memory)
    assert kept.num_blocks == whole.num_blocks
    assert kept.kv_connector_device_bytes == 0


def test_private_pools_keep_their_blocks_and_memory(monkeypatch):
    """With a drafter KV pool, the connector takes shared-pool blocks only:
    the freed bytes are the target's blocks, the drafter's pool is unchanged."""
    monkeypatch.setenv(planning.DRAFT_KV_POOL_ENV, "1")
    monkeypatch.delenv(planning.DRAFT_KV_POOL_NUM_BLOCKS_ENV, raising=False)
    monkeypatch.delenv(planning.DRAFT_KV_POOL_CACHE_FRACTION_ENV, raising=False)
    monkeypatch.setattr(
        ExampleConnector,
        "supports_private_kv_cache_pools",
        classmethod(lambda cls, kv_transfer_config: True),
    )
    config = _config(kv_transfer_config=EXAMPLE)
    config.cache_config.enable_extensible_kv_cache = False
    layers = _layers()
    (whole,) = _plan(config, layers, D_BUDGET)
    assert whole.pool_num_blocks
    config = _config(kv_transfer_config=EXAMPLE)
    config.cache_config.enable_extensible_kv_cache = False
    # One 1M-token request at 128 tokens per block, the null block and a spare.
    keep = (1 << 20) // 128 + 2
    _keep(monkeypatch, keep)
    (kept,) = _reserve(config, layers, D_BUDGET)

    assert kept.num_blocks == keep
    assert kept.pool_num_blocks == whole.pool_num_blocks
    assert kept.kv_connector_device_bytes == (whole.num_blocks - keep) * TARGET_BLOCK
    kept_bytes = planning.device_kv_cache_bytes(kept)
    assert kept_bytes + kept.kv_connector_device_bytes <= D_BUDGET


def test_taking_memory_needs_the_extensible_kv_cache_off(monkeypatch):
    config = _vllm_config(EXAMPLE)
    layers = _single_pool_layers()
    _keep(monkeypatch, 130)
    config.cache_config.enable_extensible_kv_cache = True
    with pytest.raises(ValueError, match="extensible"):
        _reserve(config, layers, 64 << 20)


def test_connector_refuses_the_extensible_kv_cache(monkeypatch):
    assert (
        planning.kv_connector_extensible_kv_cache_unsupported_reason(_vllm_config(None))
        is None
    )
    assert (
        planning.kv_connector_extensible_kv_cache_unsupported_reason(
            _vllm_config(EXAMPLE)
        )
        is None
    )
    monkeypatch.setattr(
        ExampleConnector,
        "extensible_kv_cache_unsupported_reason",
        classmethod(lambda cls, kv_transfer_config: "it takes device memory"),
    )
    assert (
        planning.kv_connector_extensible_kv_cache_unsupported_reason(
            _vllm_config(EXAMPLE)
        )
        == "it takes device memory"
    )
