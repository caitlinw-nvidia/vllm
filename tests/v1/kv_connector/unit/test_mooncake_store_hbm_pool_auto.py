# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An "auto" Mooncake hbm_pool: the store connector keeps one max_model_len
request's KV cache blocks in vLLM and takes the rest of the budget for its HBM
segment, through the engine core's KV connector device-memory hook."""

from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from tests.v1.core.test_draft_kv_pool import D_BUDGET, TARGET_BLOCK, _config, _layers
from vllm.config import KVTransferConfig, ModelConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import hbm_pool
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    MooncakeStoreWorker,
)
from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec

SPEC = AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
SLAB = 4 << 20


@pytest.fixture(autouse=True)
def _uncached_envs():
    # An engine core started earlier in the session caches envs.
    envs.disable_envs_cache()


@pytest.fixture
def hbm_pool_on(monkeypatch):
    monkeypatch.setenv("VLLM_MOONCAKE_STORE_HBM_POOL", "1")


def _store(role: str = "kv_producer", size="auto") -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector="MooncakeStoreConnector",
        kv_role=role,
        kv_connector_extra_config={"hbm_pool": {"segment_size": size}},
    )


def _multi(store: KVTransferConfig) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role=store.kv_role,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": store.kv_role},
                {
                    "kv_connector": "MooncakeStoreConnector",
                    "kv_role": store.kv_role,
                    "kv_connector_extra_config": store.kv_connector_extra_config,
                },
            ]
        },
    )


def _cls(kv_transfer_config: KVTransferConfig):
    return KVConnectorFactory.get_connector_class(kv_transfer_config)


# ---- Finding the pool ----


def test_pool_is_ignored_without_the_env_var(monkeypatch):
    monkeypatch.delenv("VLLM_MOONCAKE_STORE_HBM_POOL", raising=False)
    for config in (_store(), _multi(_store())):
        assert _cls(config).extensible_kv_cache_unsupported_reason(config) is None
    assert hbm_pool.get_hbm_pool(_store()) is None


@pytest.mark.usefixtures("hbm_pool_on")
def test_a_pool_refuses_the_extensible_kv_cache():
    for config in (_store(), _store(size="8GB"), _multi(_store())):
        reason = _cls(config).extensible_kv_cache_unsupported_reason(config)
        assert reason is not None and "hbm_pool" in reason
    plain = KVTransferConfig(kv_connector="MooncakeStoreConnector", kv_role="kv_both")
    assert _cls(plain).extensible_kv_cache_unsupported_reason(plain) is None
    nixl = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={"hbm_pool": {"segment_size": "auto"}},
    )
    assert _cls(nixl).extensible_kv_cache_unsupported_reason(nixl) is None


@pytest.mark.usefixtures("hbm_pool_on")
def test_auto_needs_a_producer():
    with pytest.raises(ValueError, match="kv_producer or kv_both"):
        hbm_pool.get_hbm_pool(_store(role="kv_consumer"))
    assert hbm_pool.get_hbm_pool(_store(role="kv_consumer", size="8GB")) == {
        "segment_size": "8GB"
    }
    assert hbm_pool.get_hbm_pool(_store(role="kv_both")) is not None


# ---- How many blocks "auto" keeps, end to end through the engine core ----


def _vllm_config(kv_transfer_config: KVTransferConfig) -> VllmConfig:
    config = VllmConfig(model_config=ModelConfig(max_model_len=2048))
    config.cache_config.kv_cache_layout = "BLHNC"
    config.cache_config.enable_extensible_kv_cache = False
    config.kv_transfer_config = kv_transfer_config
    return config


def _reserve(config: VllmConfig, layers: dict, memory: int):
    groups = planning.get_global_kv_cache_groups(config, [layers])
    (whole,) = planning.get_kv_cache_configs(config, [layers], [memory], groups)
    (kept,) = planning.reserve_kv_connector_device_memory(
        config, [layers], [memory], groups, [whole]
    )
    return whole, kept


def _single_pool_layers() -> dict:
    return {
        f"layers.{i}.attn": FullAttentionManager.layer_config(SPEC) for i in range(4)
    }


def _hybrid_layers() -> dict:
    return {
        f"layers.{i}.attn": (
            FullAttentionManager.layer_config(SPEC)
            if i % 2 == 0
            else SlidingWindowManager.layer_config(SPEC, sliding_window=128)
        )
        for i in range(4)
    }


@pytest.mark.usefixtures("hbm_pool_on")
@pytest.mark.parametrize(
    "layers", [_single_pool_layers(), _hybrid_layers()], ids=["single", "hybrid"]
)
@pytest.mark.parametrize("multi", [False, True], ids=["store", "multi"])
def test_auto_keeps_one_request_and_gives_the_rest_to_the_store(layers, multi):
    memory = 64 << 20
    config = _vllm_config(_multi(_store()) if multi else _store())
    whole, kept = _reserve(config, layers, memory)

    # One max_model_len request fits, with the null block and a spare.
    per_request = round(
        whole.num_blocks / get_max_concurrency_for_kv_cache_config(config, whole)
    )
    assert kept.num_blocks == min(per_request + 2, whole.num_blocks)
    assert get_max_concurrency_for_kv_cache_config(config, kept) >= 1
    # The store's segment is the rest of the budget, and no more.
    kept_bytes = planning.device_kv_cache_bytes(kept)
    segment = kept.kv_connector_device_bytes
    assert segment == planning.device_kv_cache_bytes(whole) - kept_bytes > 0
    assert kept_bytes + segment <= memory


@pytest.mark.usefixtures("hbm_pool_on")
def test_explicit_sizes_keep_the_plan():
    config = _vllm_config(_store(size="1GB"))
    whole, kept = _reserve(config, _single_pool_layers(), 64 << 20)
    assert kept.num_blocks == whole.num_blocks
    assert kept.kv_connector_device_bytes == 0


@pytest.mark.usefixtures("hbm_pool_on")
def test_auto_with_a_drafter_pool_takes_shared_pool_bytes_only(monkeypatch):
    """With a drafter KV pool, "auto" keeps one request's shared-pool blocks;
    the drafter's pool keeps its blocks, and its bytes are not the store's."""
    monkeypatch.setenv(planning.DRAFT_KV_POOL_ENV, "1")
    monkeypatch.delenv(planning.DRAFT_KV_POOL_NUM_BLOCKS_ENV, raising=False)
    monkeypatch.delenv(planning.DRAFT_KV_POOL_CACHE_FRACTION_ENV, raising=False)
    config = _config(kv_transfer_config=_multi(_store()))
    config.cache_config.enable_extensible_kv_cache = False
    whole, kept = _reserve(config, _layers(), D_BUDGET)

    assert whole.pool_num_blocks and kept.pool_num_blocks == whole.pool_num_blocks
    shared_per_request = sum(
        group.max_allocated_blocks_per_request(config)
        for group in whole.kv_cache_groups
        if not group.pool_id
    )
    assert kept.num_blocks == shared_per_request + 2
    assert kept.kv_connector_device_bytes == (
        (whole.num_blocks - kept.num_blocks) * TARGET_BLOCK
    )
    kept_bytes = planning.device_kv_cache_bytes(kept)
    assert kept_bytes + kept.kv_connector_device_bytes <= D_BUDGET


def test_auto_never_keeps_more_than_the_plan():
    plan = SimpleNamespace(num_blocks=1, pool_num_blocks={1: 5}, kv_cache_groups=[])
    assert hbm_pool.auto_hbm_pool_blocks_to_keep(_vllm_config(_store()), plan) == 1


# ---- The worker mounts what the engine core took ----


class _FakeStore:
    def __init__(self):
        self.mounts: list[tuple[int, int, str]] = []

    def mount_external_segment(self, base: int, size: int, device: str) -> int:
        self.mounts.append((base, size, device))
        return 0


def _kv_cache_config(kv_connector_device_bytes: int) -> SimpleNamespace:
    return SimpleNamespace(
        kv_cache_tensors=[], kv_connector_device_bytes=kv_connector_device_bytes
    )


def test_auto_with_nothing_taken_mounts_nothing():
    store = _FakeStore()
    worker = SimpleNamespace(store=store, _hbm_segment=None)
    MooncakeStoreWorker._mount_hbm_segment(worker, "auto", _kv_cache_config(0))
    assert store.mounts == [] and worker._hbm_segment is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_auto_mounts_the_bytes_the_engine_core_took():
    store = _FakeStore()
    worker = SimpleNamespace(store=store, _hbm_segment=None)
    MooncakeStoreWorker._mount_hbm_segment(
        worker, "auto", _kv_cache_config(3 * SLAB + 5)
    )
    [(_, size, _)] = store.mounts
    assert size == 3 * SLAB
