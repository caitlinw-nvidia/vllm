# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NIXL worker's chunked KV registration: device KV storages too long to
register whole go to NIXL in pieces, the handshake carries the cuts, and both
the local and the remote descriptor runs are split at them. The size limits
are scaled down so a few hundred KiB of CUDA KV cache is cut."""

import functools
import os
from unittest.mock import patch

import msgspec
import numpy as np
import pytest
import torch

import vllm.envs as envs
from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.registration import (
    plan_registration_pieces,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import allocate_kv_cache

from .test_draft_kv_pool_nixl import BLOCK, _backend, _kv_cache_config
from .test_nixl_desc_geometry import _RecordingNixl
from .utils import create_vllm_config, expand_strided_descs

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="NIXL registers only device KV in pieces"
)

PIECE_BYTES = 64 << 10
MAX_WHOLE_BYTES = 96 << 10


class _StridedRecordingNixl(_RecordingNixl):
    """Also keeps each prepared descriptor list as NIXL receives it."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prepped: list[tuple[str, np.ndarray]] = []

    def create_backend(self, backend, params):
        pass

    def prep_xfer_dlist(self, agent, descs, mem_type=None):
        self.prepped.append((agent, np.asarray(descs, dtype=np.uint64)))
        return super().prep_xfer_dlist(agent, descs, mem_type)


@pytest.fixture(autouse=True)
def _small_limits(monkeypatch):
    envs.disable_envs_cache()
    monkeypatch.setattr(
        bw,
        "plan_registration_pieces",
        functools.partial(
            plan_registration_pieces,
            piece_bytes=PIECE_BYTES,
            max_whole_bytes=MAX_WHOLE_BYTES,
        ),
    )
    monkeypatch.setattr(bw, "KV_REGISTRATION_MAX_WHOLE_BYTES", MAX_WHOLE_BYTES)
    # The worker may set UCX_RCACHE_ENABLE: restore it after each test.
    monkeypatch.setenv("UCX_RCACHE_ENABLE", "unset")
    monkeypatch.delenv("UCX_RCACHE_ENABLE")


def _worker(
    num_blocks: int,
    monkeypatch,
    engine_id: str = "engine",
    device: str = "cuda",
    kv_connector_extra_config: dict | None = None,
):
    config = create_vllm_config(
        block_size=BLOCK,
        kv_role="kv_both",
        kv_connector_extra_config=kv_connector_extra_config,
    )
    config.cache_config.kv_cache_layout = "BLHNC"
    kv_cache_config = _kv_cache_config(config, num_blocks, None, monkeypatch)
    caches = allocate_kv_cache(
        kv_cache_config, torch.device(device), KVCacheLayout.BLHNC
    )
    with (
        patch.object(bw, "NixlWrapper", _StridedRecordingNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[_backend()]),
        patch.object(bw, "select_common_block_size", return_value=BLOCK),
        patch("threading.Thread"),
        set_current_vllm_config(config),
    ):
        worker = NixlPullConnectorWorker(config, engine_id, kv_cache_config)
        worker.register_kv_caches(caches)
    return worker, caches


def _crossing(descs: np.ndarray, cuts) -> list[int]:
    """Cuts strictly inside some strided run [addr, last block's end)."""
    crossing = []
    for addr, length, _, stride, count in descs.tolist():
        end = addr + (count - 1) * stride + length
        crossing += [cut for cut in cuts if addr < cut < end]
    return crossing


@needs_cuda
def test_storage_is_registered_in_pieces_and_the_handshake_has_the_cuts(
    monkeypatch,
):
    worker, caches = _worker(512, monkeypatch)
    [(pieces, _)] = worker.nixl_wrapper.registered
    assert len(pieces) > 1
    assert all(length <= MAX_WHOLE_BYTES for _, length, _, _ in pieces)
    # The pieces tile the storage, in order.
    storage = next(iter(caches.values())).untyped_storage()
    assert pieces[0][0] == storage.data_ptr()
    assert all(a + n == b for (a, n, *_), (b, *_) in zip(pieces, pieces[1:]))
    assert pieces[-1][0] + pieces[-1][1] == storage.data_ptr() + storage.nbytes()

    cuts = [addr for addr, *_ in pieces[1:]]
    assert worker._kv_registration_cuts == cuts
    meta = msgspec.msgpack.decode(
        worker.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    assert meta.kv_registration_cuts == cuts


@needs_cuda
def test_local_runs_are_split_at_the_cuts_and_keep_their_indices(monkeypatch):
    worker, _ = _worker(512, monkeypatch)
    cuts = worker._kv_registration_cuts
    assert cuts
    local = [descs for agent, descs in worker.nixl_wrapper.prepped]
    assert local and all(not _crossing(descs, cuts) for descs in local)
    # The split only cut runs: NIXL sees the same blocks at the same indices.
    unsplit = np.asarray(worker.src_blocks_data, dtype=np.uint64)
    assert _crossing(unsplit, cuts)
    assert np.array_equal(expand_strided_descs(local[0]), expand_strided_descs(unsplit))


@needs_cuda
@pytest.mark.parametrize("decode_cuts", [True, False], ids=["both", "prefill-only"])
def test_remote_runs_are_split_at_the_peers_cuts(decode_cuts, monkeypatch):
    p, _ = _worker(512, monkeypatch, engine_id="prefill")
    if not decode_cuts:
        monkeypatch.setenv("VLLM_NIXL_CHUNKED_KV_REGISTRATION", "0")
    d, _ = _worker(512, monkeypatch, engine_id="decode")
    assert bool(d._kv_registration_cuts) is decode_cuts
    meta = msgspec.msgpack.decode(
        p.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata
    )
    assert meta.kv_registration_cuts
    d.add_remote_agent(meta)
    remote = [
        descs for agent, descs in d.nixl_wrapper.prepped if agent != "NIXL_INIT_AGENT"
    ]
    assert remote
    assert all(not _crossing(descs, meta.kv_registration_cuts) for descs in remote)


@pytest.mark.parametrize(
    ("cut", "chunked", "user_env", "engine_config", "expected"),
    [
        # A storage will be cut: UCX's registration cache goes off.
        (True, True, None, None, "n"),
        # Nothing will be cut, or the switch is off: UCX is left alone.
        (False, True, None, None, None),
        (True, False, None, None, None),
        # A value the user set wins, in the environment or the engine_config.
        (True, True, "y", None, "y"),
        (True, True, None, "RCACHE_ENABLE=y", None),
    ],
)
def test_ucx_rcache_is_turned_off_only_for_storages_that_are_cut(
    cut, chunked, user_env, engine_config, expected, monkeypatch
):
    if not cut:
        monkeypatch.setattr(bw, "KV_REGISTRATION_MAX_WHOLE_BYTES", 1 << 40)
    if not chunked:
        monkeypatch.setenv("VLLM_NIXL_CHUNKED_KV_REGISTRATION", "0")
    if user_env is not None:
        monkeypatch.setenv("UCX_RCACHE_ENABLE", user_env)
    extra = (
        {"ucx_backend_params": {"engine_config": engine_config}}
        if engine_config
        else None
    )
    _worker(512, monkeypatch, device="cpu", kv_connector_extra_config=extra)
    assert os.environ.get("UCX_RCACHE_ENABLE") == expected
