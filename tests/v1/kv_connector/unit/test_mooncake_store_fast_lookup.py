# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MOONCAKE_STORE_FAST_LOOKUP: the store prefix lookup without per-block
Python gives the generic lookup's keys and results, and synchronous lookups run
on the scheduler thread."""

import random
import tempfile
import threading
from collections.abc import Iterator

import pytest
import zmq

from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _make_bare_worker,
)
from vllm.config import DeviceConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    fast_lookup,
    worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    BlobBlockHashes,
    MooncakeLookupResult,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (  # noqa: E501
    encode_lookup_response,
)
from vllm.v1.core.kv_cache_utils import BlockHash

pytestmark = pytest.mark.cpu_test

BLOCK = 16
HASH_LEN = 32


def _workers(prefixes: tuple[str, ...] | None):
    """A generic and a fast-lookup worker over the same store layout."""
    generic = _make_bare_worker(block_size=BLOCK)
    fast = _make_bare_worker(block_size=BLOCK)
    if prefixes is not None:
        generic._lookup_key_prefixes = (prefixes,)
        fast._lookup_key_prefixes = (prefixes,)
    fast._fast_lookup, why = fast_lookup.plan(fast)
    assert fast._fast_lookup is not None, why
    return generic, fast


class _Store:
    """`batch_is_exist` over the keys present, recording what it was asked."""

    def __init__(self, present: set[str], fail: bool) -> None:
        self.present = present
        self.fail = fail
        self.calls: list[list[str]] = []

    def __call__(self, keys: list[str]) -> list[int]:
        self.calls.append(list(keys))
        answers = [1 if key in self.present else 0 for key in keys]
        if self.fail and answers:
            answers[len(answers) // 2] = -1
        return answers


@pytest.mark.parametrize("prefixes", [None, ("ns0", "ns1")], ids=["one", "two"])
@pytest.mark.parametrize("seed", range(3))
def test_fast_lookup_matches_generic(prefixes, seed):
    rng = random.Random(seed)
    generic, fast = _workers(prefixes)
    key_prefixes = generic._lookup_key_prefixes[0]
    for _ in range(60):
        num_hashes = rng.randint(1, 40)
        hashes = [BlockHash(rng.randbytes(HASH_LEN)) for _ in range(num_hashes)]
        num_tokens = rng.randint(1, num_hashes * BLOCK + 2 * BLOCK)
        # A prefix of present blocks, then holes and stragglers; sometimes a
        # block present in only some namespaces.
        run = rng.randint(0, num_hashes)
        present: set[str] = set()
        for i, block_hash in enumerate(hashes):
            if i < run or rng.random() < 0.3:
                for prefix in key_prefixes:
                    if i == run and rng.random() < 0.5:
                        continue
                    present.add(f"{prefix}@{block_hash.hex()}")
        fail = rng.random() < 0.1
        generic_store, fast_store = _Store(present, fail), _Store(present, fail)
        generic.store.batch_is_exist.side_effect = generic_store
        fast.store.batch_is_exist.side_effect = fast_store
        lookup_hashes = (
            BlobBlockHashes(memoryview(b"".join(hashes)), HASH_LEN)
            if rng.random() < 0.5
            else hashes
        )

        expected = generic.lookup(num_tokens, lookup_hashes)
        assert fast.lookup(num_tokens, lookup_hashes) == expected
        assert fast_store.calls == generic_store.calls


def test_plan_declines_other_layouts():
    worker_ = _make_bare_worker(block_size=BLOCK)
    worker_._selective_lease = object()
    assert fast_lookup.plan(worker_) == (None, "selective lookup lease")

    worker_ = _make_bare_worker(block_size=BLOCK)
    worker_.hash_block_size = BLOCK // 2
    plan, why = fast_lookup.plan(worker_)
    assert plan is None and "needs all equal" in why


def test_plan_engages_for_one_full_attention_group():
    worker_ = _make_bare_worker(block_size=BLOCK)
    plan, why = fast_lookup.plan(worker_)
    assert why == ""
    assert plan == fast_lookup.FastLookup(
        0, BLOCK, tuple(worker_._lookup_key_prefixes[0])
    )


@pytest.fixture
def lookup_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[worker.LookupKeyClient, zmq.Socket]]:
    monkeypatch.setenv(fast_lookup.ENV, "1")
    # Keep Unix socket paths below the platform limit.
    with tempfile.TemporaryDirectory(prefix="mc-", dir="/tmp") as rpc_dir:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)
        config = VllmConfig(
            device_config=DeviceConfig("cpu"),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MooncakeStoreConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"lookup_timeout_s": 2.0},
            ),
        )
        context = zmq.Context()
        peer = context.socket(zmq.REP)
        peer.setsockopt(zmq.RCVTIMEO, 2000)
        peer.bind(worker.get_zmq_rpc_path_lookup(config))
        client = worker.LookupKeyClient(config)
        try:
            yield client, peer
        finally:
            client.executor.shutdown(wait=True, cancel_futures=True)
            client.close()
            client.ctx.term()
            peer.close(linger=0)
            context.term()


def test_blocking_lookups_run_on_the_calling_thread(lookup_client, monkeypatch):
    """Synchronous lookups skip the executor until a non-blocking lookup first
    uses it."""
    client, peer = lookup_client
    assert client._inline_lookups
    submitted: list[object] = []
    submit = client.executor.submit

    def recording_submit(fn, *args, **kwargs):
        submitted.append(fn)
        return submit(fn, *args, **kwargs)

    monkeypatch.setattr(client.executor, "submit", recording_submit)

    def serve(hit: int, n: int) -> threading.Thread:
        def run() -> None:
            for _ in range(n):
                peer.recv_multipart()
                peer.send(encode_lookup_response(MooncakeLookupResult(hit)))

        thread = threading.Thread(target=run)
        thread.start()
        return thread

    server = serve(32, 1)
    assert client.lookup("a", 64, [b"\0" * HASH_LEN]) == MooncakeLookupResult(32)
    server.join()
    assert submitted == []

    server = serve(16, 1)
    result = None
    while result is None:
        result = client.lookup("b", 64, [b"\1" * HASH_LEN], non_block=True)
    server.join()
    assert result == MooncakeLookupResult(16)
    assert len(submitted) == 1
    assert not client._inline_lookups
