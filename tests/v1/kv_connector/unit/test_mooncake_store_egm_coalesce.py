# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MOONCAKE_STORE_EGM_COALESCE's runtime against a byte-level fake
Mooncake store: a coalesced put stores the object a per-part put stores, a
coalesced get restores every part, keys it cannot coalesce pass through
unchanged, and install() puts the proxy under the worker's transfer threads."""

import threading
import time
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    egm_coalesce as C,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    egm_plan as P,
)

OBJECT_NOT_FOUND = -704
SLOT = 8192


class _ByteStore:
    """Stores each key's parts concatenated, as Mooncake writes an object."""

    def __init__(self, device):
        self.device = device
        self.objects: dict[str, torch.Tensor] = {}
        self.calls: list[tuple[str, list[int]]] = []
        self.registered: list[tuple[int, int]] = []

    def _view(self, addr, n):
        return torch.as_tensor(C._DeviceBytes(addr, n), device=self.device)

    def batch_put_from_multi_buffers(self, keys, all_addrs, all_sizes, *args):
        self.calls.append(("put", [len(a) for a in all_addrs]))
        torch.accelerator.synchronize(self.device)
        for key, addrs, sizes in zip(keys, all_addrs, all_sizes, strict=True):
            self.objects[key] = torch.cat(
                [self._view(a, n) for a, n in zip(addrs, sizes)]
            ).cpu()
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, all_addrs, all_sizes, *args):
        self.calls.append(("get", [len(a) for a in all_addrs]))
        out = []
        for key, addrs, sizes in zip(keys, all_addrs, all_sizes, strict=True):
            obj = self.objects.get(key)
            if obj is None:
                out.append(OBJECT_NOT_FOUND)
                continue
            off = 0
            for a, n in zip(addrs, sizes):
                self._view(a, n).copy_(obj[off : off + n].to(self.device))
                off += n
            out.append(off)
        torch.accelerator.synchronize(self.device)
        return out

    def batch_is_exist(self, keys):
        return [int(k in self.objects) for k in keys]

    def register_buffer(self, addr, n):
        self.registered.append((addr, n))
        return 0


def _device():
    return torch.device("cuda", torch.accelerator.current_device_index())


def _kv(device, nbytes=1 << 16, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=gen).to(device)


def _proxy(store, kv, *, chunk=2, verify_every=0, n_slots=8):
    device = kv.device
    stage = torch.empty(n_slots * SLOT, dtype=torch.uint8, device=device)
    vbuf = (
        torch.empty(8 * SLOT, dtype=torch.uint8, device=device)
        if verify_every
        else None
    )
    return C.CoalescingStore(
        store,
        device=device,
        stage=stage,
        slot=SLOT,
        chunk=chunk,
        ctas=4,
        gets=True,
        puts=True,
        device_ranges=P.merge_ranges([(kv.data_ptr(), kv.data_ptr() + kv.numel())]),
        vbuf=vbuf,
        verify_every=verify_every,
        verify_keys=8,
        period=3600.0,
    )


def _keys(kv, num_keys=5, parts=4, part=512):
    """Each key's parts are spread over the KV buffer, as a block's regions."""
    base = kv.data_ptr()
    stride = num_keys * part
    all_addrs = [
        [base + k * part + j * stride for j in range(parts)] for k in range(num_keys)
    ]
    all_sizes = [[part] * parts for _ in range(num_keys)]
    return [f"key-{k}" for k in range(num_keys)], all_addrs, all_sizes


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"
)


@pytest.mark.parametrize("verify_every", [0, 1])
def test_put_and_get_match_the_per_part_path(verify_every):
    device = _device()
    kv = _kv(device)
    keys, addrs, sizes = _keys(kv)
    stock = _ByteStore(device)
    stock.batch_put_from_multi_buffers(keys, addrs, sizes, None)

    store = _ByteStore(device)
    proxy = _proxy(store, kv, verify_every=verify_every)
    assert proxy.batch_put_from_multi_buffers(keys, addrs, sizes, None) == [0] * 5
    # One buffer per key reaches the store, and the objects are the same bytes.
    assert all(n == [1] * len(n) for op, n in store.calls if op == "put")
    assert store.objects.keys() == stock.objects.keys()
    for key, obj in stock.objects.items():
        assert torch.equal(store.objects[key], obj)

    expected = kv.clone()
    kv.zero_()
    store.calls.clear()
    got = proxy.batch_get_into_multi_buffers(keys, addrs, sizes)
    assert got == [4 * 512] * 5
    # The first read of each chunk is one buffer per key (the debug compare
    # re-reads sampled keys per part after it).
    assert store.calls[0] == ("get", [1, 1])
    if not verify_every:
        assert all(n == [1] * len(n) for _, n in store.calls)
    # The keys' parts tile the start of the KV buffer; nothing else is written.
    extent = 5 * 4 * 512
    assert torch.equal(kv[:extent], expected[:extent])
    assert not kv[extent:].any()
    if verify_every:
        assert proxy.stats.c["verify_get_ok"] > 0
        assert proxy.stats.c["verify_put_gather_ok"] > 0


def test_missing_keys_fail_and_are_not_scattered():
    device = _device()
    kv = _kv(device)
    keys, addrs, sizes = _keys(kv, num_keys=3)
    store = _ByteStore(device)
    proxy = _proxy(store, kv)
    proxy.batch_put_from_multi_buffers(keys, addrs, sizes, None)
    del store.objects["key-1"]
    before = kv.clone()
    got = proxy.batch_get_into_multi_buffers(keys, addrs, sizes)
    assert got[1] == OBJECT_NOT_FOUND and got[0] > 0 and got[2] > 0
    assert torch.equal(kv, before)


def test_keys_it_cannot_coalesce_pass_through():
    device = _device()
    kv = _kv(device)
    outside = _kv(device, 4096, seed=1)
    base = kv.data_ptr()
    keys = ["single", "outside", "whole"]
    addrs = [[base], [outside.data_ptr(), base + 512], [base + 1024, base + 2048]]
    sizes = [[256], [256, 256], [256, 256]]
    store = _ByteStore(device)
    proxy = _proxy(store, kv)
    proxy.batch_put_from_multi_buffers(keys, addrs, sizes, None)
    # The stock keys go to the store in one call with their own parts.
    assert ("put", [1, 2]) in store.calls
    assert ("put", [1]) in store.calls
    assert torch.equal(
        store.objects["outside"],
        torch.cat([outside[:256], kv[512:768]]).cpu(),
    )


def test_put_with_group_ids_over_a_chunk_stays_stock():
    device = _device()
    kv = _kv(device)
    keys, addrs, sizes = _keys(kv, num_keys=5)
    store = _ByteStore(device)
    proxy = _proxy(store, kv, chunk=2)
    config = SimpleNamespace(group_ids=list(range(5)))
    proxy.batch_put_from_multi_buffers(keys, addrs, sizes, config)
    assert store.calls == [("put", [4] * 5)]
    assert proxy.stats.c["put_group_ids_stock"] == 1


def test_other_store_methods_pass_through():
    device = _device()
    kv = _kv(device)
    store = _ByteStore(device)
    proxy = _proxy(store, kv)
    store.objects["k"] = torch.zeros(1, dtype=torch.uint8)
    assert proxy.batch_is_exist(["k", "x"]) == [1, 0]


def test_pool_serves_waiters_in_order_and_quarantines():
    pool = C._Pool(base=0, slot=SLOT, n=4)
    first = pool.acquire(3)
    assert pool.try_acquire(2) is None
    got = []

    def waiter():
        got.append(pool.acquire(2))

    t = threading.Thread(target=waiter)
    t.start()
    deadline = time.monotonic() + 5
    while not pool.waits and time.monotonic() < deadline:
        time.sleep(0.01)
    # A newcomer does not take slots ahead of the queued waiter.
    assert pool.try_acquire(1) is None
    pool.release(first)
    t.join(5)
    assert len(got) == 1 and len(got[0]) == 2
    pool.cap = 1
    early = pool.quarantine(got[0], seconds=60.0)
    assert early == 1 and pool.held() == 1
    assert pool.addrs([1, 3]).tolist() == [SLOT, 3 * SLOT]


def _worker(store, kv):
    send = SimpleNamespace(store=store)
    recv = [SimpleNamespace(store=store), SimpleNamespace(store=store)]
    return SimpleNamespace(
        _capacity_only=False,
        kv_send_thread=send,
        kv_recv_threads=recv,
        token_dbs=[SimpleNamespace(store_layout=SimpleNamespace(block_len=[512] * 4))],
        store=store,
        store_service=SimpleNamespace(store=store),
        _kv_cache_groups=None,
    )


@pytest.fixture(autouse=True)
def _default_knobs(monkeypatch):
    envs.disable_envs_cache()
    for name in (
        P.ENV_VERIFY,
        P.ENV_VERIFY_KEYS,
        P.ENV_STAGE_MB,
        P.ENV_CHUNK,
        P.ENV_CTAS,
        P.ENV_LOG_S,
    ):
        monkeypatch.delenv(name, raising=False)


def test_install_puts_the_proxy_under_every_transfer_path(monkeypatch):
    monkeypatch.setenv(P.ENV, "1")
    monkeypatch.setenv(P.ENV_STAGE_MB, "1")
    device = _device()
    kv = _kv(device)
    store = _ByteStore(device)
    worker = _worker(store, kv)
    proxy = C.install(worker, {"layer.0": kv})
    assert isinstance(proxy, C.CoalescingStore)
    assert worker.kv_send_thread.store is proxy
    assert all(t.store is proxy for t in worker.kv_recv_threads)
    assert worker.store_service.store is proxy
    assert worker._egm_coalesce is proxy
    # The staging pool is registered with the store.
    assert store.registered == [(proxy._stage.data_ptr(), 1 << 20)]
    assert proxy._slot == 4096 and proxy._pool.n == 256


def test_object_sizes_are_one_block_per_cache_group():
    worker = SimpleNamespace(
        token_dbs=[
            SimpleNamespace(store_layout=SimpleNamespace(block_len=[512] * 4)),
            # A group with its own layout, e.g. a drafter in its own KV pool.
            SimpleNamespace(store_layout=SimpleNamespace(block_len=[128, 64])),
            SimpleNamespace(store_layout=SimpleNamespace(block_len=[])),
        ]
    )
    assert C._object_sizes(worker) == [2048, 192]


def test_install_is_a_no_op_when_off_or_capacity_only(monkeypatch):
    device = _device()
    kv = _kv(device)
    store = _ByteStore(device)
    monkeypatch.delenv(P.ENV, raising=False)
    worker = _worker(store, kv)
    assert C.install(worker, {"layer.0": kv}) is None
    assert worker.kv_send_thread.store is store
    monkeypatch.setenv(P.ENV, "1")
    worker._capacity_only = True
    assert C.install(worker, {"layer.0": kv}) is None
    assert worker.store_service.store is store
