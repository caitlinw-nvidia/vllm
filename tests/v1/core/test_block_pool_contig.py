# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random

import numpy as np
import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.sampling_params import SamplingParams
from vllm.v1.core.block_pool import BlockPool, _FreeMapBlockQueue
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def make_pool_with_free_order(block_ids: list[int]) -> BlockPool:
    pool = BlockPool(
        num_gpu_blocks=len(block_ids) + 1,
        enable_caching=False,
        hash_block_size=16,
    )
    blocks = pool.get_new_blocks(pool.get_num_free_blocks())
    blocks_by_id = {block.block_id: block for block in blocks}
    pool.free_blocks([blocks_by_id[block_id] for block_id in block_ids])
    return pool


@pytest.mark.parametrize(
    ("free_order", "expected"),
    [
        (
            [20, *range(8, 16), 1, 2, *range(18, 15, -1), *range(7, 2, -1), 19],
            list(range(8, 16)),
        ),
        (
            [20, *range(15, 7, -1), 1, 3, 2, *range(4, 8), *range(16, 20)],
            list(range(8, 16)),
        ),
    ],
)
def test_contiguous_alloc_returns_runs_ascending(
    free_order: list[int], expected: list[int]
):
    pool = make_pool_with_free_order(free_order)
    pool.use_contiguous_allocation = True

    blocks = pool.get_new_blocks(8)

    assert [block.block_id for block in blocks] == expected


def test_contiguous_alloc_fills_remainder_from_lru_head():
    free_order = [14, 4, 5, 6, 1, 8, 2, 10, 3, 12, 13, 11, 9, 7]
    pool = make_pool_with_free_order(free_order)
    pool.use_contiguous_allocation = True

    blocks = pool.get_new_blocks(8)

    # Runs [4..6] and [12, 13], then 14, 1, 8 from the LRU head; returned in
    # block-ID order, which rejoins 12, 13 and 14.
    assert [block.block_id for block in blocks] == [1, 4, 5, 6, 8, 12, 13, 14]


def test_contiguous_alloc_sorts_whole_allocation():
    # Two ID-adjacent runs of equal length, the higher one first in the queue:
    # longest-first selection takes [9..12] then [5..8]; the sort rejoins them
    # into one run of block IDs.
    free_order = [14, *range(9, 13), 1, *range(5, 9), 3, 13, 2, 4]
    pool = make_pool_with_free_order(free_order)
    pool.use_contiguous_allocation = True

    blocks = pool.get_new_blocks(8)

    assert [block.block_id for block in blocks] == list(range(5, 13))


def test_contiguous_alloc_preserves_queue_links_after_free():
    pool = make_pool_with_free_order([12, 4, 5, 6, 7, 8, 9, 10, 11, 3, 2, 1])
    pool.use_contiguous_allocation = True

    blocks = pool.get_new_blocks(8)
    assert pool.get_num_free_blocks() == 4
    assert [
        block.block_id for block in pool.free_block_queue.get_all_free_blocks()
    ] == [12, 3, 2, 1]
    assert all(
        block.prev_free_block is None and block.next_free_block is None
        for block in blocks
    )

    pool.free_blocks(blocks)

    queue = pool.free_block_queue
    free_blocks = queue.get_all_free_blocks()
    assert queue.num_free_blocks == 12
    assert queue.fake_free_list_head.next_free_block is free_blocks[0]
    assert free_blocks[0].prev_free_block is queue.fake_free_list_head
    assert queue.fake_free_list_tail.prev_free_block is free_blocks[-1]
    assert free_blocks[-1].next_free_block is queue.fake_free_list_tail
    assert all(
        left.next_free_block is right and right.prev_free_block is left
        for left, right in zip(free_blocks, free_blocks[1:])
    )


def test_contiguous_alloc_keeps_unpinned_blocks_as_last_resort():
    pool = BlockPool(num_gpu_blocks=17, enable_caching=False, hash_block_size=16)
    blocks = pool.get_new_blocks(16)
    blocks_by_id = {block.block_id: block for block in blocks}
    ordinary_order = [1, 3, 5, 7, 2, 4, 6, 8]
    pool.free_blocks([blocks_by_id[block_id] for block_id in ordinary_order])
    reused: list[int] = []
    pool.unpin_blocks(
        [blocks_by_id[block_id] for block_id in range(9, 17)],
        lambda block: reused.append(block.block_id),
    )
    pool.use_contiguous_allocation = True

    allocated = pool.get_new_blocks(8)

    assert [block.block_id for block in allocated] == sorted(ordinary_order)
    assert not reused

    pool.get_new_blocks(1)
    assert reused == [9]


def test_contiguous_alloc_disabled_keeps_lru_order():
    free_order = [12, 4, 5, 6, 7, 8, 9, 10, 11, 3, 2, 1]
    pool = make_pool_with_free_order(free_order)

    blocks = pool.get_new_blocks(8)

    assert [block.block_id for block in blocks] == free_order[:8]


def test_contiguous_alloc_keeps_lru_order_for_small_allocations():
    free_order = [12, 4, 5, 6, 7, 8, 9, 10, 11, 3, 2, 1]
    pool = make_pool_with_free_order(free_order)
    pool.use_contiguous_allocation = True

    blocks = pool.get_new_blocks(7)

    assert [block.block_id for block in blocks] == free_order[:7]


def test_contiguous_alloc_search_is_bounded():
    free_order = list(range(1, 32, 2)) + list(range(2, 33, 2)) + list(range(33, 41))
    pool = make_pool_with_free_order(free_order)
    pool.use_contiguous_allocation = True

    blocks = pool.get_new_blocks(8)

    assert [block.block_id for block in blocks] == list(range(1, 16, 2))


def test_contiguous_alloc_enabled_from_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_KV_CONTIG_ALLOC", "1")

    pool = make_pool_with_free_order([12, 4, 5, 6, 7, 8, 9, 10, 11, 3, 2, 1])

    assert pool.use_contiguous_allocation


def make_contiguous_pool(
    free_order: list[int], num_gpu_blocks: int | None = None
) -> BlockPool:
    """A VLLM_KV_CONTIG_POOL pool whose free queue is `free_order`; the other
    blocks stay allocated."""
    if num_gpu_blocks is None:
        num_gpu_blocks = len(free_order) + 1
    pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks, enable_caching=False, hash_block_size=16
    )
    blocks = pool.get_new_blocks(pool.get_num_free_blocks())
    blocks_by_id = {block.block_id: block for block in blocks}
    pool.free_blocks([blocks_by_id[block_id] for block_id in free_order])
    pool.enable_contiguous_pool()
    return pool


def assert_free_map_matches_queue(pool: BlockPool) -> None:
    queue = pool.free_block_queue
    assert isinstance(queue, _FreeMapBlockQueue)
    free_ids = [block.block_id for block in queue.get_all_free_blocks()]
    assert len(free_ids) == queue.num_free_blocks
    assert sorted(free_ids) == np.flatnonzero(queue.free_map).tolist()


def test_contiguous_pool_implies_contiguous_allocation():
    pool = make_contiguous_pool(list(range(1, 17)))

    assert pool.use_contiguous_pool
    assert pool.use_contiguous_allocation
    assert_free_map_matches_queue(pool)


def test_contiguous_pool_splits_a_long_run_and_extends_in_place():
    pool = make_contiguous_pool(list(range(1, 65)))

    # One free run of 64 holds twice the need: take the middle of it, so the
    # request can grow behind itself while others start before it.
    first = pool.get_new_blocks(8)
    assert [block.block_id for block in first] == list(range(29, 37))

    # The request grows in place while the IDs after its last block are free,
    # even for an allocation under the contiguous minimum.
    pool.next_block_hint = first[-1].block_id + 1
    grown = pool.get_new_blocks(4)
    assert [block.block_id for block in grown] == list(range(37, 41))
    assert pool.next_block_hint == -1

    # Another request: the middle of the longest run left ([1..28]).
    other = pool.get_new_blocks(8)
    assert [block.block_id for block in other] == list(range(11, 19))
    assert_free_map_matches_queue(pool)


def test_contiguous_pool_takes_the_smallest_run_that_fits():
    free_order = [*range(24, 39), *range(1, 10), *range(11, 23)]
    pool = make_contiguous_pool(free_order, num_gpu_blocks=40)

    # Runs of 9, 12 and 15 blocks: none holds twice the need, so the smallest
    # one that holds it all, from its start.
    blocks = pool.get_new_blocks(10)

    assert [block.block_id for block in blocks] == list(range(11, 21))
    assert_free_map_matches_queue(pool)


def test_contiguous_pool_takes_the_longest_runs_when_none_fits():
    free_order = [16, 18, *range(12, 15), *range(7, 11), *range(1, 6)]
    pool = make_contiguous_pool(free_order, num_gpu_blocks=20)

    # Runs of 5, 4 and 3 blocks for 10: the longest first, never single blocks.
    blocks = pool.get_new_blocks(10)

    assert [block.block_id for block in blocks] == [1, 2, 3, 4, 5, 7, 8, 9, 10, 12]
    assert_free_map_matches_queue(pool)


def test_contiguous_pool_small_allocations_keep_lru_order():
    free_order = [12, 4, 5, 6, 7, 8, 9, 10, 11, 3, 2, 1]
    pool = make_contiguous_pool(free_order)

    blocks = pool.get_new_blocks(7)

    assert [block.block_id for block in blocks] == sorted(free_order[:7])
    assert_free_map_matches_queue(pool)


def test_contiguous_pool_keeps_unpinned_blocks_as_last_resort():
    pool = BlockPool(num_gpu_blocks=17, enable_caching=False, hash_block_size=16)
    blocks = pool.get_new_blocks(16)
    blocks_by_id = {block.block_id: block for block in blocks}
    ordinary_order = [1, 3, 5, 7, 2, 4, 6, 8]
    pool.free_blocks([blocks_by_id[block_id] for block_id in ordinary_order])
    reused: list[int] = []
    pool.unpin_blocks(
        [blocks_by_id[block_id] for block_id in range(9, 17)],
        lambda block: reused.append(block.block_id),
    )
    pool.enable_contiguous_pool()

    # The unpinned run [9..16] is longer, but stays out of the run search, also
    # for an in-place extension into it.
    pool.next_block_hint = 9
    allocated = pool.get_new_blocks(8)

    assert [block.block_id for block in allocated] == list(range(1, 9))
    assert not reused

    pool.get_new_blocks(1)
    assert reused == [9]
    assert_free_map_matches_queue(pool)


@pytest.mark.parametrize("enable_caching", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_contiguous_pool_free_map_tracks_the_free_queue(enable_caching, seed):
    """Random allocations, frees, touches of cached blocks, unpins and
    deprioritizations keep the free bitmap equal to the free queue, and every
    allocation is distinct, free, and in block-ID order."""
    rng = random.Random(seed)
    pool = BlockPool(
        num_gpu_blocks=257, enable_caching=enable_caching, hash_block_size=16
    )
    pool.enable_contiguous_pool()
    held: list[list] = []
    for _ in range(400):
        op = rng.random()
        num_free = pool.get_num_free_blocks()
        if op < 0.45 and num_free:
            num_blocks = rng.randint(1, min(40, num_free))
            if held and rng.random() < 0.5:
                pool.next_block_hint = held[-1][-1].block_id + 1
            blocks = pool.get_new_blocks(num_blocks)
            block_ids = [block.block_id for block in blocks]
            assert len(blocks) == num_blocks
            assert block_ids == sorted(set(block_ids))
            assert all(block.ref_cnt == 1 and not block.is_null for block in blocks)
            held.append(blocks)
        elif op < 0.75 and held:
            blocks = held.pop(rng.randrange(len(held)))
            pool.free_blocks(reversed(blocks))
            if rng.random() < 0.3:
                pool.deprioritize_blocks(blocks)
        elif op < 0.85 and held:
            blocks = held.pop(rng.randrange(len(held)))
            pool.unpin_blocks(blocks, lambda block: None)
        elif op < 0.95 and held:
            # Another reference to held blocks, released right away.
            blocks = held[rng.randrange(len(held))]
            pool.touch(blocks)
            pool.free_blocks(blocks)
        assert_free_map_matches_queue(pool)


def test_contiguous_pool_enabled_from_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_KV_CONTIG_POOL", "1")
    kv_cache_config = KVCacheConfig(
        num_blocks=65,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer"],
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            )
        ],
    )
    manager = KVCacheManager(
        kv_cache_config,
        max_model_len=1024,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=False,
    )
    pool = manager.block_pool
    assert pool.use_contiguous_pool

    # The manager asks the pool to extend a request in place.
    request = Request(
        request_id="0",
        prompt_token_ids=list(range(16 * 8)),
        sampling_params=SamplingParams(max_tokens=64),
        pooling_params=None,
    )
    first = manager.allocate_slots(request, 16 * 8)
    assert first is not None
    (first_ids,) = first.get_block_ids()
    assert first_ids == list(range(29, 37))
    request.num_computed_tokens = 16 * 8
    second = manager.allocate_slots(request, 16 * 2)
    assert second is not None
    assert second.get_block_ids() == ([37, 38],)
    assert_free_map_matches_queue(pool)
