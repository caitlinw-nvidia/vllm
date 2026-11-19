# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MOONCAKE_STORE_EGM_COALESCE: a Mooncake store get or put as ONE
copy per key through an HBM staging pool, with a GPU scatter (get) or gather
(put) between the staging slot and the key's parts in the KV cache.

Why. Under Mooncake's EGM store pool (>= 0.3.14, protocol nvlink) a get or a put
is one `cudaMemcpyBatchAsync` entry per (address, size) the caller passes
(nvlink_transport.cpp: one slice per transfer request, one request per part).
The store worker passes one part per KV region and block: with 60 layers that
each keep a 73,728-B KV part and a 9,216-B indexer part, a key is 120 parts, so
a 1,292-key load is 155,040 copies, serialized per process; one copy per key is
far faster.

Object layout (Mooncake 0.3.14; this module rests on it). A put allocates one
buffer per replica of `sum(sizes)` bytes from one segment's offset allocator
(master_service.cpp AllocateReplicas -> allocation_strategy.h allocateSingle ->
OffsetBufferAllocator::allocate: one contiguous range; replica.h MemoryDescriptor
holds a single buffer_descriptor) and writes the caller's parts at increasing
offsets in caller order (transfer_task.cpp: `target_offset =
buffer_address_ + offset; offset += slice.size`). A get reads them back the same
way (real_client.cpp batch_get_into_multi_buffers_internal: one slice per
buffer, `dst_total_size >= total_size`). An EGM segment is one cuMemCreate
mapping (nvlink_host_numa_allocation.cpp Create). So a key's value is the
concatenation of its parts in one contiguous range of the provider's segment:
one buffer of `sum(sizes)` bytes reads it whole, and part `j` sits at offset
`sum(sizes[:j])`. A scatter from those offsets to `addrs[j]` reproduces the
per-part get byte for byte; a gather of the parts to those offsets followed by
one put writes the identical object, so coalesced and stock processes read and
write each other's keys.

Pure functions only (numpy and vllm.envs; no torch, no vLLM runtime), so the CPU
checks import them: the environment, the per-call plan and the copy descriptors.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

import vllm.envs as envs

# Registered in vllm/envs.py and read through vllm.envs as raw strings; the
# functions below parse them.
ENV = "VLLM_MOONCAKE_STORE_EGM_COALESCE"
# Debug: byte-compare 1 in N coalesced store calls against the per-part path.
ENV_VERIFY = "VLLM_MOONCAKE_STORE_EGM_COALESCE_VERIFY"
ENV_VERIFY_KEYS = "VLLM_MOONCAKE_STORE_EGM_COALESCE_VERIFY_KEYS"
ENV_STAGE_MB = "VLLM_MOONCAKE_STORE_EGM_STAGE_MB"
ENV_CHUNK = "VLLM_MOONCAKE_STORE_EGM_STAGE_KEYS"
ENV_CTAS = "VLLM_MOONCAKE_STORE_EGM_SCATTER_CTAS"
ENV_LOG_S = "VLLM_MOONCAKE_STORE_EGM_LOG_S"

DEFAULT_STAGE_MB = 1024
DEFAULT_CHUNK = 64
DEFAULT_CTAS = 64
DEFAULT_VERIFY_KEYS = 8
DEFAULT_LOG_S = 60.0
SLOT_ALIGN = 4096  # staging slot granularity (bytes)
WORD = 8  # the copy kernel moves 8-byte words

_OFF = ("", "0", "off", "false", "no")
_ALL = ("1", "on", "true", "yes", "all")


def mode() -> tuple[bool, bool]:
    """(gets, puts) coalesced. `VLLM_MOONCAKE_STORE_EGM_COALESCE`: unset/0/off =
    neither (the default, the stock path); `get` = gets only; 1/on/all = gets
    and puts."""
    raw = envs.VLLM_MOONCAKE_STORE_EGM_COALESCE.strip().lower()
    if raw in _OFF:
        return False, False
    if raw == "get":
        return True, False
    if raw in _ALL:
        return True, True
    raise ValueError(f"{ENV}={raw}: must be off, get, or 1/all")


def _int_env(name: str, value: str, default: int, lo: int) -> int:
    """`value` (the environment variable `name`) as an int >= `lo`; `default`
    when it is empty."""
    raw = value.strip()
    if raw == "":
        return default
    v = int(raw)
    if v < lo:
        raise ValueError(f"{name}={raw}: must be >= {lo}")
    return v


def verify_every() -> int:
    """`VLLM_MOONCAKE_STORE_EGM_COALESCE_VERIFY=N`: compare 1 in N coalesced
    calls (gets and puts counted apart, the first of each compared);
    0/unset/off = never."""
    value = envs.VLLM_MOONCAKE_STORE_EGM_COALESCE_VERIFY
    if value.strip().lower() in _OFF:
        return 0
    return _int_env(ENV_VERIFY, value, 0, 1)


def verify_keys() -> int:
    value = envs.VLLM_MOONCAKE_STORE_EGM_COALESCE_VERIFY_KEYS
    return _int_env(ENV_VERIFY_KEYS, value, DEFAULT_VERIFY_KEYS, 1)


def stage_bytes() -> int:
    value = envs.VLLM_MOONCAKE_STORE_EGM_STAGE_MB
    return _int_env(ENV_STAGE_MB, value, DEFAULT_STAGE_MB, 1) << 20


def chunk_keys() -> int:
    value = envs.VLLM_MOONCAKE_STORE_EGM_STAGE_KEYS
    return _int_env(ENV_CHUNK, value, DEFAULT_CHUNK, 1)


def scatter_ctas() -> int:
    value = envs.VLLM_MOONCAKE_STORE_EGM_SCATTER_CTAS
    return _int_env(ENV_CTAS, value, DEFAULT_CTAS, 1)


def log_s() -> float:
    raw = envs.VLLM_MOONCAKE_STORE_EGM_LOG_S.strip()
    return float(raw) if raw else DEFAULT_LOG_S


def align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def slot_bytes_for(object_sizes: Sequence[int]) -> int:
    """A staging slot holds the largest object this process puts or gets whole
    (larger keys stay on the stock path)."""
    return align_up(max(int(s) for s in object_sizes), SLOT_ALIGN)


def merge_ranges(ranges: Sequence[tuple[int, int]]) -> np.ndarray:
    """Sorted, merged `[start, end)` ranges as int64 [n, 2]."""
    rs = sorted((int(a), int(b)) for a, b in ranges if b > a)
    out: list[list[int]] = []
    for a, b in rs:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return np.asarray(out, dtype=np.int64).reshape(-1, 2)


@dataclass
class Plan:
    """One store call's keys, split into coalesced keys (one staging slot and one
    store copy each) and stock keys (passed through unchanged).

    Arrays are over the copied (non-empty) parts of the coalesced keys, ordered
    by key then by part (the caller's order): `part_key` indexes `keys`;
    `part_off` is the part's byte offset in the stored object; `part_addr` the
    device address the kernel reads (put) or writes (get); `part_len` bytes."""

    keys: list[int]
    obj_bytes: np.ndarray
    part_key: np.ndarray
    part_off: np.ndarray
    part_addr: np.ndarray
    part_len: np.ndarray
    stock: list[int]
    why: dict[str, int] = field(default_factory=dict)
    parts_total: int = 0  # parts of the coalesced keys (what the stock call copies)
    stock_parts: int = 0  # parts of the stock keys

    def chunk(self, c0: int, c1: int) -> slice:
        """The part rows of coalesced keys `[c0, c1)`."""
        lo, hi = np.searchsorted(self.part_key, [c0, c1], side="left")
        return slice(int(lo), int(hi))


def _contained(a: np.ndarray, e: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """Index of the merged range wholly holding `[a, e)`, else -1."""
    if rs.shape[0] == 0:
        return np.full(a.shape, -1, dtype=np.int64)
    i = np.searchsorted(rs[:, 0], a, side="right") - 1
    ok = (i >= 0) & (e <= rs[np.maximum(i, 0), 1])
    return np.where(ok, i, -1)


def plan(
    all_addrs: Sequence[Sequence[int]],
    all_sizes: Sequence[Sequence[int]],
    *,
    slot_bytes: int,
    device: np.ndarray,
) -> Plan:
    """Split a store call (`all_addrs[k]`/`all_sizes[k]`: key `k`'s parts
    in caller order) into coalesced and stock keys.

    `device`: merged `[start, end)` ranges a kernel may touch (the registered
    KV cache storages, `merge_ranges`).

    A key is coalesced when it has >= 2 parts, its object (sum of all its parts)
    fits one slot, and every non-empty part lies wholly inside one device range
    with its address, size and object offset 8-byte aligned. Any other key stays
    on the stock path, byte for byte as before."""
    n = len(all_addrs)
    assert len(all_sizes) == n
    counts = np.fromiter((len(a) for a in all_addrs), dtype=np.int64, count=n)
    total = int(counts.sum())
    addr = np.fromiter(
        itertools.chain.from_iterable(all_addrs), dtype=np.int64, count=total
    )
    size = np.fromiter(
        itertools.chain.from_iterable(all_sizes), dtype=np.int64, count=total
    )
    sizes_counts = np.fromiter((len(s) for s in all_sizes), dtype=np.int64, count=n)
    if not np.array_equal(counts, sizes_counts):
        raise ValueError(f"{ENV}: addrs and sizes differ in part counts")
    key_of = np.repeat(np.arange(n, dtype=np.int64), counts)
    first = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=first[1:])
    csum = np.zeros(total + 1, dtype=np.int64)
    np.cumsum(size, out=csum[1:])
    obj = csum[first[1:]] - csum[first[:-1]]
    off = csum[:-1] - csum[first[:-1]][key_of]
    end = addr + size

    in_dev = _contained(addr, end, device) >= 0
    copied = size > 0
    bad_range = copied & ~in_dev
    bad_align = copied & (((addr | size | off) & (WORD - 1)) != 0)

    def per_key(mask: np.ndarray) -> np.ndarray:
        return np.bincount(key_of[mask], minlength=n) > 0

    k_range = per_key(bad_range)
    k_align = per_key(bad_align)
    k_single = counts < 2
    k_size = (obj > slot_bytes) | (obj <= 0)
    why: dict[str, int] = {}
    stock_mask = np.zeros(n, dtype=bool)
    for name, m in (
        ("single", k_single),
        ("size", k_size),
        ("range", k_range),
        ("align", k_align),
    ):
        m = m & ~stock_mask
        if m.any():
            why[name] = int(m.sum())
        stock_mask |= m
    ok = ~stock_mask
    keys = np.flatnonzero(ok)
    rank = np.cumsum(ok) - 1  # key index -> position in ``keys``
    rows = ok[key_of] & copied
    return Plan(
        keys=keys.tolist(),
        obj_bytes=obj[keys],
        part_key=rank[key_of[rows]],
        part_off=off[rows],
        part_addr=addr[rows],
        part_len=size[rows],
        stock=np.flatnonzero(stock_mask).tolist(),
        why=why,
        parts_total=int(counts[keys].sum()),
        stock_parts=int(counts[stock_mask].sum()),
    )


def descriptors(
    p: Plan,
    rows: slice,
    slot_addrs: np.ndarray,
    c0: int,
    direction: str,
    keep_keys: np.ndarray | None = None,
) -> np.ndarray:
    """int64 [3, P]: (src, dst, len) of the kernel copies for part `rows` (of
    coalesced keys `c0 ..`), whose objects sit at `slot_addrs[key - c0]`.
    `get`: staging -> parts (scatter); `put`: parts -> staging (gather).
    `keep_keys`: bool over the chunk's keys; parts of other keys are dropped
    (a get scatters only the keys the store returned)."""
    pk = p.part_key[rows] - c0
    stage = np.asarray(slot_addrs, dtype=np.int64)[pk] + p.part_off[rows]
    addr = p.part_addr[rows]
    ln = p.part_len[rows]
    if keep_keys is not None:
        sel = np.asarray(keep_keys, dtype=bool)[pk]
        stage, addr, ln = stage[sel], addr[sel], ln[sel]
    if direction == "get":
        return np.stack([stage, addr, ln])
    if direction == "put":
        return np.stack([addr, stage, ln])
    raise ValueError(direction)


def reference_layout(sizes: Sequence[int], base: int) -> tuple[list[int], list[int]]:
    """The per-part (stock-shape) buffers of one key read into a contiguous
    region at `base`: part `j` at `base + sum(sizes[:j])`. The debug compare
    reads a key this way (one store copy per part) next to the coalesced read."""
    out: list[int] = []
    o = base
    for s in sizes:
        out.append(o)
        o += int(s)
    return out, [int(s) for s in sizes]
