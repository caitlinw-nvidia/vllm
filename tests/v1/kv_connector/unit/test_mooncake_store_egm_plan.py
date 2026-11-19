# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MOONCAKE_STORE_EGM_COALESCE's plan: which keys of a Mooncake store
call move as one copy per key, and the scatter/gather copies between their
staging slots and their parts."""

import numpy as np
import pytest

import vllm.envs as envs
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    egm_plan as P,
)

pytestmark = pytest.mark.cpu_test

BASE = 1 << 40
DEVICE = P.merge_ranges([(BASE, BASE + (1 << 20))])


@pytest.fixture(autouse=True)
def _uncached_envs():
    envs.disable_envs_cache()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, (False, False)),
        ("", (False, False)),
        ("0", (False, False)),
        ("off", (False, False)),
        ("get", (True, False)),
        ("1", (True, True)),
        ("all", (True, True)),
        ("ON", (True, True)),
    ],
)
def test_mode(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(P.ENV, raising=False)
    else:
        monkeypatch.setenv(P.ENV, value)
    assert P.mode() == expected


def test_mode_rejects_other_values(monkeypatch):
    monkeypatch.setenv(P.ENV, "put")
    with pytest.raises(ValueError, match="must be off, get, or 1/all"):
        P.mode()


def test_knobs(monkeypatch):
    for name in (
        P.ENV_STAGE_MB,
        P.ENV_CHUNK,
        P.ENV_CTAS,
        P.ENV_VERIFY,
        P.ENV_VERIFY_KEYS,
        P.ENV_LOG_S,
    ):
        monkeypatch.delenv(name, raising=False)
    assert P.stage_bytes() == P.DEFAULT_STAGE_MB << 20
    assert P.chunk_keys() == P.DEFAULT_CHUNK
    assert P.scatter_ctas() == P.DEFAULT_CTAS
    assert P.verify_every() == 0
    assert P.verify_keys() == P.DEFAULT_VERIFY_KEYS
    assert P.log_s() == P.DEFAULT_LOG_S
    monkeypatch.setenv(P.ENV_STAGE_MB, "16")
    monkeypatch.setenv(P.ENV_VERIFY, "5")
    monkeypatch.setenv(P.ENV_VERIFY_KEYS, "3")
    monkeypatch.setenv(P.ENV_CTAS, "32")
    monkeypatch.setenv(P.ENV_LOG_S, "2.5")
    assert P.stage_bytes() == 16 << 20
    assert P.verify_every() == 5
    assert P.verify_keys() == 3
    assert P.scatter_ctas() == 32
    assert P.log_s() == 2.5
    monkeypatch.setenv(P.ENV_CHUNK, "0")
    with pytest.raises(ValueError, match=">= 1"):
        P.chunk_keys()


def test_knobs_are_registered_in_envs():
    names = {
        P.ENV,
        P.ENV_STAGE_MB,
        P.ENV_CHUNK,
        P.ENV_CTAS,
        P.ENV_VERIFY,
        P.ENV_VERIFY_KEYS,
        P.ENV_LOG_S,
    }
    assert names <= set(envs.environment_variables)


def test_merge_ranges_and_slots():
    merged = P.merge_ranges([(10, 20), (0, 5), (15, 30), (40, 40), (5, 8)])
    assert merged.tolist() == [[0, 8], [10, 30]]
    assert P.slot_bytes_for([100, 5000, 4096]) == 8192
    addrs, sizes = P.reference_layout([8, 16, 24], 1000)
    assert addrs == [1000, 1008, 1024] and sizes == [8, 16, 24]


def _key(*parts):
    """One key's (addrs, sizes) from (offset in the device range, size) parts."""
    return [BASE + off for off, _ in parts], [size for _, size in parts]


def _plan(keys, **kw):
    kw.setdefault("slot_bytes", 4096)
    kw.setdefault("device", DEVICE)
    return P.plan([a for a, _ in keys], [s for _, s in keys], **kw)


def test_coalesces_multi_part_keys_in_caller_order():
    keys = [
        _key((0, 64), (512, 128), (256, 8)),
        _key((1024, 32), (2048, 32)),
    ]
    p = _plan(keys)
    assert p.keys == [0, 1] and p.stock == [] and p.why == {}
    assert p.obj_bytes.tolist() == [200, 64]
    assert p.part_key.tolist() == [0, 0, 0, 1, 1]
    assert p.part_off.tolist() == [0, 64, 192, 0, 32]
    assert p.part_addr.tolist() == [
        BASE + 0,
        BASE + 512,
        BASE + 256,
        BASE + 1024,
        BASE + 2048,
    ]
    assert p.part_len.tolist() == [64, 128, 8, 32, 32]
    assert p.parts_total == 5 and p.stock_parts == 0
    assert p.chunk(1, 2) == slice(3, 5)


def test_keys_it_cannot_coalesce_stay_stock():
    keys = [
        _key((0, 64)),  # single part
        _key((0, 4096), (4096, 8)),  # larger than a slot
        _key((0, 64), ((1 << 20) - 8, 16)),  # a part leaves the device range
        _key((4, 64), (128, 64)),  # misaligned address
        _key((0, 60), (128, 64)),  # misaligned size
        _key((0, 64), (128, 64)),  # coalesced
    ]
    p = _plan(keys)
    assert p.keys == [5]
    assert p.stock == [0, 1, 2, 3, 4]
    assert p.why == {"single": 1, "size": 1, "range": 1, "align": 2}
    assert p.stock_parts == 9


def test_mismatched_part_counts_are_rejected():
    with pytest.raises(ValueError, match="part counts"):
        P.plan([[BASE]], [[64, 64]], slot_bytes=4096, device=DEVICE)


def test_descriptors_scatter_and_gather():
    keys = [_key((0, 64), (512, 128)), _key((1024, 32), (2048, 32))]
    p = _plan(keys)
    slots = np.asarray([1 << 30, (1 << 30) + 4096], dtype=np.int64)
    get = P.descriptors(p, p.chunk(0, 2), slots, 0, "get")
    assert get.tolist() == [
        [1 << 30, (1 << 30) + 64, (1 << 30) + 4096, (1 << 30) + 4096 + 32],
        [BASE, BASE + 512, BASE + 1024, BASE + 2048],
        [64, 128, 32, 32],
    ]
    put = P.descriptors(p, p.chunk(0, 2), slots, 0, "put")
    assert np.array_equal(put[0], get[1]) and np.array_equal(put[1], get[0])
    # A get scatters only the keys the store returned.
    kept = P.descriptors(p, p.chunk(0, 2), slots, 0, "get", np.array([False, True]))
    assert kept[1].tolist() == [BASE + 1024, BASE + 2048]
    # The second key alone, as the chunk starting at key 1.
    second = P.descriptors(p, p.chunk(1, 2), slots[1:], 1, "get")
    assert second[0].tolist() == [(1 << 30) + 4096, (1 << 30) + 4096 + 32]
    with pytest.raises(ValueError):
        P.descriptors(p, p.chunk(0, 2), slots, 0, "copy")
