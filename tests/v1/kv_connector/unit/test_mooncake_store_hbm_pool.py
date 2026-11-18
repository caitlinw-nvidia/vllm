# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MooncakeStoreWorker's hbm_pool: a GPU-memory segment mounted in the store."""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    MooncakeStoreWorker,
)

SLAB = 4 << 20


class _FakeStore:
    def __init__(self, result: int = 0):
        self.result = result
        self.mounts: list[tuple[int, int, str]] = []

    def mount_external_segment(self, base: int, size: int, device: str) -> int:
        self.mounts.append((base, size, device))
        return self.result


def _worker(store) -> SimpleNamespace:
    return SimpleNamespace(store=store, _hbm_segment=None)


def _kv_config(*sizes: int) -> SimpleNamespace:
    return SimpleNamespace(
        kv_cache_tensors=[SimpleNamespace(size=s, host_resident=False) for s in sizes]
    )


def _mount(worker, segment_size, kv_cache_config=None) -> None:
    MooncakeStoreWorker._mount_hbm_segment(
        worker, segment_size, kv_cache_config or _kv_config()
    )


def test_auto_is_not_supported():
    with pytest.raises(ValueError, match="'auto' is not supported"):
        _mount(_worker(_FakeStore()), "auto")


def test_store_without_mount_external_segment_is_rejected():
    with pytest.raises(RuntimeError, match="mount_external_segment"):
        _mount(_worker(object()), "1GB")


@pytest.mark.parametrize("segment_size", [1, SLAB - 1, -SLAB])
def test_sizes_under_one_slab_are_rejected(segment_size):
    with pytest.raises(ValueError, match="at least 4 MiB"):
        _mount(_worker(_FakeStore()), segment_size)


def test_zero_size_skips_the_mount():
    store = _FakeStore()
    worker = _worker(store)
    _mount(worker, 0)
    assert store.mounts == []
    assert worker._hbm_segment is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_mounts_whole_slabs_at_a_slab_aligned_base():
    store = _FakeStore()
    worker = _worker(store)
    _mount(worker, 2 * SLAB + 123)
    [(base, size, device)] = store.mounts
    assert size == 2 * SLAB
    assert base % SLAB == 0
    assert device == f"cuda:{torch.accelerator.current_device_index()}"
    segment = worker._hbm_segment
    assert segment is not None and segment.is_cuda
    assert segment.data_ptr() <= base
    assert base + size <= segment.data_ptr() + segment.numel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_segment_and_kv_cache_must_fit_in_free_memory():
    # Free as the worker counts it: device free memory plus what torch has
    # cached but not allocated (earlier tests in the process may leave some).
    free = torch.accelerator.get_memory_info()[0] + (
        torch.accelerator.memory_reserved() - torch.accelerator.memory_allocated()
    )
    store = _FakeStore()
    with pytest.raises(ValueError, match="free"):
        _mount(_worker(store), 2 * SLAB, _kv_config(free))
    assert store.mounts == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_failed_mount_raises():
    with pytest.raises(RuntimeError, match="Failed to mount"):
        _mount(_worker(_FakeStore(result=-1)), SLAB)
