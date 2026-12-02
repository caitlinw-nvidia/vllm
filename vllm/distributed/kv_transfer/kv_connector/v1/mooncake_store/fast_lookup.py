# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MOONCAKE_STORE_FAST_LOOKUP=1: the store prefix lookup without its
per-block Python.

A scheduler-side store lookup (`get_num_new_matched_tokens`) is a synchronous
round trip: the scheduler's `LookupKeyClient` hands it to an executor thread,
which sends it over ZMQ to the `LookupKeyServer` thread in worker rank 0, whose
`MooncakeStoreWorker.lookup` builds one key per block, checks them, rebuilds a
`(group, hash)` exists set, and walks it with the coordinator's hit finder. At
agentic prompt lengths (about a thousand blocks) these per-block Python passes
cost more than the store RPC, and the worker thread runs them beside the
model's main thread and the transfer threads.

With this flag, for the store layout where the generic path reduces to a
prefix run (one prefix-cacheable KV-cache group, full attention, block size
equal to the hash block size and the store chunk size, no fine-grained hits,
no selective lease), the worker:

- builds the same key strings from one `hex()` of the hash blob (same order,
  same text, so the store sees the identical key list);
- takes the hit as the run of present blocks from the start
  (`FullAttentionManager.find_longest_cache_hit` phase 1: chained hashes, so a
  missing block ends the hit), exactly as the coordinator computes it;
- returns the same result as the generic path (hit length and tail-key
  boundary), with the same failure handling.

The scheduler-side client also runs a synchronous lookup on the calling thread
instead of through its one-thread executor (two thread hand-offs fewer) until
a non-blocking lookup or a prefetch first uses the executor.

Any other layout logs why and keeps the generic path. Unset, nothing here
runs.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
        MooncakeStoreWorker,
    )

logger = init_logger(__name__)

ENV = "VLLM_MOONCAKE_STORE_FAST_LOOKUP"


def enabled() -> bool:
    return envs.VLLM_MOONCAKE_STORE_FAST_LOOKUP


@dataclass(frozen=True, slots=True)
class FastLookup:
    """What the fast path needs; built once per worker by `plan`."""

    group_id: int
    """The one prefix-cacheable KV-cache group."""
    block_size: int
    """== hash block size == store chunk size == the coordinator's lcm."""
    prefixes: tuple[str, ...]
    """The group's lookup key prefixes, in order."""


def plan(worker: "MooncakeStoreWorker") -> tuple[FastLookup | None, str]:
    """Return the fast-path plan, or None and why the generic path stays."""
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    if worker._selective_lease is not None:
        return None, "selective lookup lease"
    coord = worker.coord
    if coord.enable_partial_hash_hits:
        return None, "fine-grained (partial hash) hits"
    groups = [
        g for g, grp in enumerate(worker._kv_cache_groups) if grp.prefix_cacheable
    ]
    if len(groups) != 1:
        return None, f"{len(groups)} prefix-cacheable groups (needs 1)"
    g0 = groups[0]
    block = worker._kv_cache_groups[g0].block_size
    chunk = worker.token_dbs[g0].chunk_size
    sizes = (
        block,
        chunk,
        worker.hash_block_size,
        coord.hash_block_size,
        coord.lcm_block_size,
    )
    if len(set(sizes)) != 1:
        return None, (
            f"block {block}, store chunk {chunk}, hash block "
            f"{worker.hash_block_size}/{coord.hash_block_size}, lcm block "
            f"{coord.lcm_block_size} (needs all equal)"
        )
    if len(coord.attention_groups) != 1:
        return None, f"{len(coord.attention_groups)} attention groups (needs 1)"
    attention_group = coord.attention_groups[0]
    if attention_group.manager_cls is not FullAttentionManager:
        return None, f"{attention_group.manager_cls.__name__} (needs full attention)"
    if attention_group.block_size != block:
        return None, f"attention block {attention_group.block_size} != {block}"
    if list(attention_group.group_ids) != [g0]:
        return None, f"attention group ids {list(attention_group.group_ids)}"
    for num_blocks in (1, 2, 1024):
        if coord.lookup_mask(num_blocks * block)[g0] is not None:
            return None, "the group's lookup mask is not all-true"
    prefixes = tuple(worker._lookup_key_prefixes[g0])
    if not prefixes:
        return None, "no lookup key prefix"
    return FastLookup(g0, block, prefixes), ""


def hash_hex(block_hashes: Sequence[bytes], n: int) -> tuple[str, int]:
    """Hex of the first `n` block hashes, back to back, and one hash's width
    in hex digits. `block_hashes` is the server's `BlobBlockHashes` view (one
    `hex()` of its buffer) or any sequence of equal-length bytes."""
    blob = getattr(block_hashes, "_blob", None)
    hash_len = getattr(block_hashes, "_hash_len", None)
    if blob is None or not hash_len:
        first = bytes(block_hashes[0])
        hash_len = len(first)
        data = b"".join(bytes(block_hashes[i]) for i in range(n))
        return data.hex(), 2 * hash_len
    return bytes(blob[: n * hash_len]).hex(), 2 * hash_len


def build_keys(fl: FastLookup, block_hashes: Sequence[bytes], n: int) -> list[str]:
    """The generic path's candidate keys, block-major then prefix:
    `f"{prefix}@{hash.hex()}"` (`PoolKey.build_key_string`)."""
    hx, width = hash_hex(block_hashes, n)
    if len(fl.prefixes) == 1:
        prefix = fl.prefixes[0] + "@"
        return [prefix + hx[i : i + width] for i in range(0, n * width, width)]
    prefixes = [prefix + "@" for prefix in fl.prefixes]
    return [
        prefix + hx[i : i + width]
        for i in range(0, n * width, width)
        for prefix in prefixes
    ]


def present_run(res: Sequence[int], n: int, n_prefixes: int) -> int:
    """Blocks from the start whose every namespace answered 1 (exists). The
    first answer that is not 1 belongs to the first missing block (keys are
    block-major), so the run ends there."""
    if len(res) < n * n_prefixes:
        raise IndexError(f"{len(res)} store answers for {n * n_prefixes} keys")
    first = n * n_prefixes
    for value in set(res):
        if value != 1:
            first = min(first, res.index(value))
    return min(n, first // n_prefixes)


def hit_tokens(fl: FastLookup, run: int, max_length: int) -> int:
    """`FullAttentionManager.find_longest_cache_hit` over the present run with
    alignment == block size: the run capped at `max_length`."""
    return min(run, max_length // fl.block_size) * fl.block_size


class ServerStats:
    """Worker-side lookup time (from the request's arrival in Python to the
    reply), logged every VLLM_MOONCAKE_STORE_FAST_LOOKUP_LOG_S seconds by the
    lookup thread. The scheduler's lookup time minus this is the ZMQ hop and
    the wait for the worker's GIL."""

    def __init__(self) -> None:
        self.log_s = float(envs.VLLM_MOONCAKE_STORE_FAST_LOOKUP_LOG_S)
        self.last = time.monotonic()
        self.n = 0
        self.s = 0.0
        self.max_s = 0.0

    def note(self, seconds: float) -> None:
        self.n += 1
        self.s += seconds
        self.max_s = max(self.max_s, seconds)
        now = time.monotonic()
        if now - self.last >= self.log_s:
            logger.info(
                "Mooncake store lookups served in the last %.1f s: %d, "
                "%.1f ms in all, mean %.3f ms, max %.1f ms",
                now - self.last,
                self.n,
                1e3 * self.s,
                1e3 * self.s / max(self.n, 1),
                1e3 * self.max_s,
            )
            self.last = now
            self.n = 0
            self.s = 0.0
            self.max_s = 0.0
