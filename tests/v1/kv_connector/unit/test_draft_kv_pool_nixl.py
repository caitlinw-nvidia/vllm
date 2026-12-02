# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL regions and descriptors with a drafter KV pool (`VLLM_DRAFT_KV_POOL`):
each region carries its pool's block count, descriptors address the pool's
own rows, and a peer without the pool pairs region by layer."""

from unittest.mock import MagicMock, patch

import msgspec
import pytest
import torch

from vllm.config import KVTransferConfig, set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    NixlPushConnectorWorker,
)
from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import allocate_kv_cache

from .test_nixl_desc_geometry import _RecordingNixl
from .utils import create_vllm_config, expand_strided_descs, make_kv_cache_group

pytestmark = pytest.mark.cpu_test

BLOCK = 16
TARGET = AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=8, dtype=torch.uint8)
INDEXER = AttentionSpec(
    block_size=BLOCK, num_kv_heads=1, head_size=8, head_size_v=0, dtype=torch.uint8
)
# A drafter page (192 B) unlike either target page, as on MiniMax-M3.1.
DRAFT = AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=6, dtype=torch.uint8)
TARGET_LAYERS = ["model.layers.0.attn", "model.layers.0.indexer", "model.layers.1.attn"]
DRAFT_LAYERS = ["model.layers.9.draft.attn", "model.layers.10.draft.attn"]


def _groups(pool: bool):
    target = make_kv_cache_group(TARGET_LAYERS[:1], TARGET)
    target.kv_cache_specs = {
        TARGET_LAYERS[0]: TARGET,
        TARGET_LAYERS[1]: INDEXER,
        TARGET_LAYERS[2]: TARGET,
    }
    drafter = make_kv_cache_group(
        DRAFT_LAYERS,
        DRAFT,
        DFlashSlidingWindowManager,
        DFlashSlidingWindowManager.config(sliding_window=32),
        pool_id=1 if pool else 0,
    )
    return [target, drafter]


def _backend():
    backend = MagicMock()
    backend.get_supported_kernel_block_sizes.return_value = [BLOCK]
    backend.get_name.return_value = "FLASH_ATTN"
    backend.full_cls_name.return_value = "fake.FLASH_ATTN"
    return backend


def _kv_cache_config(config, num_blocks: int, pool_blocks: int | None, monkeypatch):
    if pool_blocks is None:
        return planning.get_kv_cache_config_from_groups(
            config, _groups(pool=False), num_blocks
        )
    monkeypatch.setenv(planning.DRAFT_KV_POOL_NUM_BLOCKS_ENV, str(pool_blocks))
    kv_cache_config = (
        planning.DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(
            config, _groups(pool=True), num_blocks
        )
    )
    assert kv_cache_config.pool_num_blocks == {1: pool_blocks}
    return kv_cache_config


# Pull (READ) and push (WRITE) workers share the registration.
WORKERS = {"pull": NixlPullConnectorWorker, "push": NixlPushConnectorWorker}


def _worker(num_blocks: int, pool_blocks: int | None, monkeypatch, mode: str = "pull"):
    config = create_vllm_config(block_size=BLOCK, kv_role="kv_both")
    config.cache_config.kv_cache_layout = "BLHNC"
    kv_cache_config = _kv_cache_config(config, num_blocks, pool_blocks, monkeypatch)
    caches = allocate_kv_cache(
        kv_cache_config, torch.device("cpu"), KVCacheLayout.BLHNC
    )
    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[_backend()]),
        patch.object(bw, "select_common_block_size", return_value=BLOCK),
        patch("threading.Thread"),
        set_current_vllm_config(config),
    ):
        worker = WORKERS[mode](config, "engine", kv_cache_config)
        worker.register_kv_caches(caches)
    return worker, kv_cache_config, caches


def _region_of(worker) -> dict[str, int]:
    """Each layer's region."""
    return {
        name: region
        for region, names in enumerate(worker.region_members)
        for name in names
    }


def _resolve(worker, desc_ids) -> list[int]:
    """Start address of each local descriptor id."""
    rows = expand_strided_descs(worker.src_blocks_data)
    return [int(rows[i, 0]) for i in desc_ids]


@pytest.mark.parametrize(
    ("name", "transfer_mode"),
    [
        ("NixlConnector", None),
        ("NixlConnector", "push"),
        ("NixlPullConnector", None),
        ("NixlPushConnector", None),
    ],
)
def test_nixl_declares_private_pools(name, transfer_mode):
    config = KVTransferConfig(
        kv_connector=name,
        kv_role="kv_both",
        kv_connector_extra_config=(
            {"transfer_mode": transfer_mode} if transfer_mode else {}
        ),
    )
    connector_cls = KVConnectorFactory.get_connector_class(config)
    assert connector_cls.supports_private_kv_cache_pools(config)


@pytest.mark.parametrize("mode", ["pull", "push"])
@pytest.mark.parametrize("pool", [False, True], ids=["one-pool", "drafter-pool"])
def test_regions_carry_their_pool_and_address_its_rows(pool, mode, monkeypatch):
    num_blocks, pool_blocks = 6, (12 if pool else None)
    worker, kv_cache_config, caches = _worker(
        num_blocks, pool_blocks, monkeypatch, mode
    )
    assert isinstance(worker, WORKERS[mode])
    region_of = _region_of(worker)
    target_block = 2 * 256 + 128
    draft_block = 2 * 192
    base = caches[TARGET_LAYERS[0]].untyped_storage().data_ptr()
    # Without the pool the drafter's pages alias the first bytes of the
    # target-sized blocks; with it they are rows of their own pool.
    pool_base = base + (num_blocks * target_block if pool else 0)
    for name in TARGET_LAYERS:
        r = region_of[name]
        assert worker.region_num_blocks[r] == num_blocks
        assert worker.block_stride_per_layer[r] == target_block
    for i, name in enumerate(DRAFT_LAYERS):
        r = region_of[name]
        assert worker.region_num_blocks[r] == (pool_blocks if pool else num_blocks)
        assert worker.block_stride_per_layer[r] == (
            draft_block if pool else target_block
        )
        assert worker.block_len_per_layer[r] == 192
        assert worker.kv_caches_base_addr["engine"][0][r] == pool_base + i * 192
    # Every descriptor row lies in the backing storage.
    rows = expand_strided_descs(worker.src_blocks_data)
    assert len(rows) == sum(worker.region_num_blocks)
    storage_end = base + kv_cache_config.kv_cache_tensors[0].size
    assert all(base <= a and a + n <= storage_end for a, n, _ in rows.tolist())

    # A read of target blocks [1, 4] and drafter blocks [2, 3] addresses block
    # b of each layer at its pool's row b.
    regions = [region_of[name] for name in TARGET_LAYERS + DRAFT_LAYERS]
    groups = [0] * len(TARGET_LAYERS) + [1] * len(DRAFT_LAYERS)
    desc_ids = worker._compute_desc_ids(
        block_ids=([1, 4], [2, 3]),
        dst_num_blocks=worker.num_blocks,
        block_size_ratio=None,
        physical_blocks_per_logical=1,
        pairs=(regions, groups),
        region_num_blocks=worker.region_num_blocks,
    )
    expected = []
    for name in TARGET_LAYERS + DRAFT_LAYERS:
        view = caches[name]
        blocks = [1, 4] if name in TARGET_LAYERS else [2, 3]
        expected += [view[b].data_ptr() for b in blocks]
    assert _resolve(worker, desc_ids) == expected
    if pool:
        drafter_rows = _resolve(worker, desc_ids[-4:])
        assert all(a >= pool_base for a in drafter_rows)


@pytest.mark.parametrize("mode", ["pull", "push"])
def test_handshake_advertises_each_regions_pool(mode, monkeypatch):
    p, _, _ = _worker(6, 12, monkeypatch, mode)
    meta = msgspec.msgpack.decode(
        p.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    assert meta.num_blocks == 6
    assert meta.region_num_blocks == p.region_num_blocks
    assert sorted(meta.region_num_blocks) == [6, 6, 6, 12, 12]


@pytest.mark.parametrize(
    "decode_pool", [None, 13], ids=["decode-one-pool", "decode-pool"]
)
def test_peer_without_or_with_the_pool_pairs_by_layer(decode_pool, monkeypatch):
    """Prefill with the pool, decode with or without it: regions pair by layer
    with the same page length, so each pair moves one layer's page."""
    p, _, _ = _worker(6, 12, monkeypatch)
    d, _, _ = _worker(9, decode_pool, monkeypatch)
    meta = msgspec.msgpack.decode(
        p.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    pairs = d._pair_regions(meta)
    assert len(pairs.local) == len(TARGET_LAYERS) + len(DRAFT_LAYERS)
    paired_layers = set()
    for remote, local, group in zip(pairs.remote, pairs.local, pairs.group):
        remote_region = pairs.remote_regions[remote]
        layers = set(meta.region_members[remote_region]) & set(d.region_members[local])
        assert len(layers) == 1
        (layer,) = layers
        paired_layers.add(layer)
        assert meta.block_lens[remote_region] == d.block_len_per_layer[local]
        is_draft = layer in DRAFT_LAYERS
        assert group == int(is_draft)
        assert meta.region_num_blocks[remote_region] == (12 if is_draft else 6)
        assert d.region_num_blocks[local] == ((decode_pool or 9) if is_draft else 9)
    assert paired_layers == set(TARGET_LAYERS + DRAFT_LAYERS)


def test_host_transfer_buffer_is_refused(monkeypatch):
    config = create_vllm_config(block_size=BLOCK, kv_role="kv_both")
    config.cache_config.kv_cache_layout = "BLHNC"
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.kv_buffer_device = "cpu"
    kv_cache_config = _kv_cache_config(config, 6, 12, monkeypatch)
    with (
        patch.object(bw, "NixlWrapper", _RecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[_backend()]),
        patch.object(bw, "select_common_block_size", return_value=BLOCK),
        patch("threading.Thread"),
        set_current_vllm_config(config),
        # A CPU worker never stages through the host, so pretend to be a GPU.
        patch.object(bw.current_platform, "device_type", "cuda"),
        patch.object(bw.current_platform, "get_nixl_memory_type", return_value=None),
        pytest.raises(NotImplementedError, match="host transfer buffer"),
    ):
        NixlPullConnectorWorker(config, "engine", kv_cache_config)


def test_planning_accepts_nixl_with_the_pool(monkeypatch):
    from tests.v1.core.test_draft_kv_pool import _config, _layers

    monkeypatch.setenv(planning.DRAFT_KV_POOL_ENV, "1")
    monkeypatch.delenv(planning.DRAFT_KV_POOL_NUM_BLOCKS_ENV, raising=False)
    config = _config(
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector", kv_role="kv_both"
        )
    )
    groups = planning.get_global_kv_cache_groups(config, [_layers()])
    assert groups[-1].pool_id == 1
    # So does the push connector.
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"transfer_mode": "push"},
    )
    groups = planning.get_global_kv_cache_groups(config, [_layers()])
    assert groups[-1].pool_id == 1
