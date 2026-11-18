# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL KV registration in pieces a dma-buf MR cannot wrap."""

import numpy as np
import pytest

import vllm.envs as envs
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.registration import (
    KV_REGISTRATION_MAX_WHOLE_BYTES,
    KV_REGISTRATION_PIECE_BYTES,
    RegionRun,
    check_registration_pieces,
    chunked_kv_registration_enabled,
    plan_registration_pieces,
    spans_4gib_boundary,
    split_strided_descs,
    ucx_rcache_enabled,
)

pytestmark = pytest.mark.cpu_test

GiB = 1 << 30
MiB = 1 << 20
# A 4 GiB-aligned base, like a large CUDA allocation.
BASE = 7 << 32


@pytest.fixture(autouse=True)
def _uncached_envs():
    envs.disable_envs_cache()


def _descs(runs: list[RegionRun], dev_id: int = 0) -> np.ndarray:
    """One (addr, len, dev_id, stride, count) row per region run."""
    return np.array(
        [[r.base, r.block_len, dev_id, r.stride, r.num_blocks] for r in runs],
        dtype=np.uint64,
    )


def _blocks(descs: np.ndarray) -> list[tuple[int, int]]:
    """The (addr, len) of every block, in flat descriptor order."""
    return [
        (int(addr) + k * int(stride), int(length))
        for addr, length, _, stride, count in descs
        for k in range(int(count))
    ]


def _piece_of(addr: int, pieces) -> int:
    return next(i for i, (lo, hi) in enumerate(pieces) if lo <= addr < hi)


def _assert_split_fits(runs, pieces):
    """After the split every run lies in one piece and the flat block order is
    unchanged."""
    descs = _descs(runs)
    cuts = [lo for lo, _ in pieces[1:]]
    split = split_strided_descs(descs, cuts)
    assert _blocks(split) == _blocks(descs)
    for addr, length, _, stride, count in split.tolist():
        end = addr + (count - 1) * stride + length
        assert _piece_of(addr, pieces) == _piece_of(end - 1, pieces)
    return split


def test_small_registration_stays_whole():
    runs = [RegionRun(BASE, 64 * 1024, 64 * 1024, 1024)]
    end = runs[0].end
    assert plan_registration_pieces(BASE, end, runs) == [(BASE, end)]


def test_layer_outermost_regions_are_pieces_of_their_own():
    page = 2 * MiB
    # Three layers of 3 GiB each, back to back: every run fits under 4 GiB.
    runs = [
        RegionRun(BASE + i * 3 * GiB, page, page, 3 * GiB // page) for i in range(3)
    ]
    pieces = plan_registration_pieces(BASE, BASE + 9 * GiB, runs)
    assert pieces == [(r.base, r.end) for r in runs]
    check_registration_pieces(BASE, BASE + 9 * GiB, pieces, runs)
    split = _assert_split_fits(runs, pieces)
    # No run is cut, so the descriptors are prepared as before.
    assert np.array_equal(split, _descs(runs))


def test_long_run_is_cut_on_block_rows():
    page = 3 * MiB
    num_blocks = 3000  # ~8.8 GiB
    runs = [RegionRun(BASE, page, page, num_blocks)]
    end = runs[0].end
    pieces = plan_registration_pieces(BASE, end, runs)
    assert len(pieces) > 1
    assert all(hi - lo <= KV_REGISTRATION_PIECE_BYTES for lo, hi in pieces)
    assert all((lo - BASE) % page == 0 for lo, _ in pieces)
    split = _assert_split_fits(runs, pieces)
    # Equal pieces keep NIXL's flat-index lookup a single division.
    assert len(set(split[:, 4].tolist())) == 1


def test_packed_block_rows_are_cut_between_rows():
    # Block-outermost layout: every block row packs four layers' pages.
    page = 1 * MiB
    num_layers = 4
    row = num_layers * page
    num_blocks = 2048  # 8 GiB
    runs = [RegionRun(BASE + i * page, page, row, num_blocks) for i in range(4)]
    end = BASE + num_blocks * row
    pieces = plan_registration_pieces(BASE, end, runs)
    assert len(pieces) == 4
    assert all((lo - BASE) % row == 0 for lo, _ in pieces)
    check_registration_pieces(BASE, end, pieces, runs)
    _assert_split_fits(runs, pieces)


def test_interleaved_runs_without_shared_rows_use_greedy_cuts():
    page = 1 * MiB
    runs = [
        RegionRun(BASE, page, 2 * page, 3000),
        RegionRun(BASE + page, page, 4 * page, 1500),
    ]
    end = max(r.end for r in runs)
    pieces = plan_registration_pieces(BASE, end, runs)
    assert len(pieces) > 1
    assert all(hi - lo <= KV_REGISTRATION_PIECE_BYTES for lo, hi in pieces)
    check_registration_pieces(BASE, end, pieces, runs)
    _assert_split_fits(runs, pieces)


def test_bytes_between_regions_are_cut_anywhere():
    page = 2 * MiB
    runs = [
        RegionRun(BASE, page, page, 512),  # 1 GiB
        RegionRun(BASE + 9 * GiB, page, page, 512),
    ]
    end = BASE + 10 * GiB
    pieces = plan_registration_pieces(BASE, end, runs)
    assert pieces[0][0] == BASE and pieces[-1][1] == end
    assert all(hi - lo <= KV_REGISTRATION_PIECE_BYTES for lo, hi in pieces)
    check_registration_pieces(BASE, end, pieces, runs)


def test_run_outside_the_registration_is_rejected():
    page = 2 * MiB
    runs = [RegionRun(BASE + 8 * GiB, page, page, 1024)]
    with pytest.raises(ValueError, match="not inside"):
        plan_registration_pieces(BASE, BASE + 5 * GiB, runs)


def test_check_rejects_a_cut_inside_a_descriptor():
    page = 3 * MiB
    runs = [RegionRun(BASE, page, page, 3000)]
    end = runs[0].end
    bad = [(BASE, BASE + GiB + 1), (BASE + GiB + 1, end)]
    with pytest.raises(ValueError):
        check_registration_pieces(BASE, end, bad, runs)


def test_split_rejects_a_cut_inside_a_block():
    descs = _descs([RegionRun(BASE, 4 * MiB, 4 * MiB, 1024)])
    with pytest.raises(ValueError, match="falls inside"):
        split_strided_descs(descs, [BASE + GiB + MiB])


def test_split_without_cuts_is_a_no_op():
    descs = _descs([RegionRun(BASE, 4 * MiB, 4 * MiB, 1024)])
    assert split_strided_descs(descs, []) is descs
    assert split_strided_descs(descs, [BASE + 8 * GiB]) is descs


def test_split_keeps_rows_on_other_devices_and_order():
    runs = [
        RegionRun(BASE, MiB, MiB, 4096),
        RegionRun(BASE + 4 * GiB, MiB, MiB, 4096),
    ]
    descs = _descs(runs, dev_id=3)
    cuts = [BASE + 2 * GiB, BASE + 6 * GiB]
    split = split_strided_descs(descs, cuts)
    assert _blocks(split) == _blocks(descs)
    assert set(split[:, 2].tolist()) == {3}
    assert split[:, 4].sum() == 8192


def test_spans_4gib_boundary():
    assert not spans_4gib_boundary(BASE, BASE + (1 << 32))
    assert spans_4gib_boundary(BASE - 1, BASE + 1)
    assert not spans_4gib_boundary(BASE + 1, BASE + 2)


def test_whole_registration_limit_is_under_4gib():
    assert KV_REGISTRATION_MAX_WHOLE_BYTES < 1 << 32
    assert KV_REGISTRATION_PIECE_BYTES <= KV_REGISTRATION_MAX_WHOLE_BYTES


@pytest.mark.parametrize(
    ("value", "enabled"),
    [(None, True), ("1", True), ("0", False), ("off", False), ("False", False)],
)
def test_chunked_kv_registration_switch(monkeypatch, value, enabled):
    if value is None:
        monkeypatch.delenv("VLLM_NIXL_CHUNKED_KV_REGISTRATION", raising=False)
    else:
        monkeypatch.setenv("VLLM_NIXL_CHUNKED_KV_REGISTRATION", value)
    assert chunked_kv_registration_enabled() is enabled


@pytest.mark.parametrize(
    ("env", "engine_config", "enabled"),
    [
        (None, "", True),
        (None, "RCACHE_ENABLE=n,TLS=^cuda_ipc", False),
        (None, "TLS=^cuda_ipc, RCACHE_ENABLE=y", True),
        ("n", "", False),
        ("y", "RCACHE_ENABLE=n", True),
        ("no", "RCACHE_ENABLE=y", False),
    ],
)
def test_ucx_rcache_enabled(monkeypatch, env, engine_config, enabled):
    if env is None:
        monkeypatch.delenv("UCX_RCACHE_ENABLE", raising=False)
    else:
        monkeypatch.setenv("UCX_RCACHE_ENABLE", env)
    assert ucx_rcache_enabled(engine_config) is enabled
