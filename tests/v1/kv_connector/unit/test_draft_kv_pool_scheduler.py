# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A prefill instance (NIXL for the decode side's reads, a MooncakeStore prefix
cache with async loads) whose DFlash/DSpark drafter group has its own block
pool (`VLLM_DRAFT_KV_POOL`): async loads are reserved in each pool, store saves
pin each block in its own pool, and no pool size that fits a request stalls.

A store hit with a long hit and a short tail (an agentic next turn) is parked
while its KV loads; its reservation keeps later loads from taking the blocks
its promotion needs, in each pool. A completed load that cannot be allocated
stops the waiting loop, and with nothing running no block is ever freed, so
an undersized reservation would stall the instance for good.
"""

import random
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    scheduler as store_scheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import (
    MooncakeStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    MooncakeLookupResult,
    MooncakeStoreWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorWorkerMetadata,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import Request, RequestStatus

from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_group,
)

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16
WINDOW = 64
# A prefill instance's connectors: NIXL for the decode side's reads, and a
# MooncakeStore prefix cache whose hits load asynchronously.
PREFILL_CONNECTORS = {
    "connectors": [
        {
            "kv_connector": "NixlConnector",
            "kv_role": "kv_both",
            "kv_load_failure_policy": "fail",
            "kv_buffer_device": "cuda",
            "kv_connector_extra_config": {"backends": ["UCX"]},
        },
        {
            "kv_connector": "MooncakeStoreConnector",
            "kv_role": "kv_both",
            "kv_load_failure_policy": "recompute",
            "kv_connector_extra_config": {
                "load_async": True,
                "lookup_async": True,
                "enable_offload": False,
            },
        },
    ]
}
# Long store hits with short tails, as in agentic sessions' next turns.
SHORT_TAILS = [(640 + 48, 640), (640 + 16, 640)]


class _StoreStub:
    """MooncakeStore lookups that hit a fixed number of tokens per request."""

    def __init__(self) -> None:
        self.hits: dict[str, int] = {}

    def prefetch(self, req_id, num_tokens, block_hashes) -> bool:
        return False

    def discard(self, req_id) -> None:
        pass

    def close(self) -> None:
        pass

    def lookup(self, req_id, num_tokens, block_hashes, non_block=False):
        return MooncakeLookupResult(self.hits.get(req_id, 0))


def _spec() -> AttentionSpec:
    return AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )


def _scheduler(num_blocks: int, pool_blocks: int) -> tuple[Scheduler, _StoreStub]:
    vllm_config = create_vllm_config(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config=PREFILL_CONNECTORS,
        kv_load_failure_policy="recompute",
        max_num_seqs=16,
        max_num_batched_tokens=128,
        block_size=BLOCK_SIZE,
    )
    vllm_config.scheduler_config.long_prefill_token_threshold = 64
    vllm_config.scheduler_config.max_num_inflight_kv_loads = 8
    vllm_config.scheduler_config.max_async_kv_loads_per_step = 4
    groups = [
        make_kv_cache_group(["target"], _spec()),
        replace(
            make_kv_cache_group(
                ["drafter"],
                _spec(),
                DFlashSlidingWindowManager,
                DFlashSlidingWindowManager.config(sliding_window=WINDOW),
            ),
            pool_id=1,
        ),
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        pool_num_blocks={1: pool_blocks},
    )
    store = _StoreStub()
    with patch.object(store_scheduler, "LookupKeyClient", return_value=store):
        scheduler = create_scheduler(
            vllm_config, num_blocks=num_blocks, kv_cache_config=kv_cache_config
        )
    assert isinstance(scheduler, Scheduler)
    return scheduler, store


def _store_scheduler(scheduler: Scheduler) -> store_scheduler.MooncakeStoreScheduler:
    """The scheduler side of the MultiConnector's MooncakeStore child."""
    connector = scheduler.connector
    assert isinstance(connector, MultiConnector)
    store_connector = connector.sub_connectors[1]
    assert isinstance(store_connector, MooncakeStoreConnector)
    assert store_connector.connector_scheduler is not None
    return store_connector.connector_scheduler


def _run(
    num_blocks: int, pool_blocks: int, prompts: list[tuple[int, int]], steps: int
) -> tuple[Scheduler, list[Request], bool]:
    """Serve `prompts` ((prompt tokens, store-hit tokens) each) for `steps`
    steps. A load completes one step after it starts, store saves complete at
    once, and the decode side reads a finished request's KV one step after it
    finishes. Returns whether the instance stalled: requests left, a completed
    load waiting, and no token scheduled in the last 30 steps."""
    scheduler, store = _scheduler(num_blocks, pool_blocks)
    store_connector = _store_scheduler(scheduler)
    requests = []
    for num_tokens, num_hit_tokens in prompts:
        request = create_request(
            num_tokens=num_tokens, block_size=BLOCK_SIZE, do_remote_decode=True
        )
        store.hits[request.request_id] = num_hit_tokens
        scheduler.add_request(request)
        requests.append(request)
    loading: dict[str, int] = {}
    finished: dict[str, int] = {}
    seen_finished: set[str] = set()
    scheduled_tokens: list[int] = []
    output = scheduler.schedule()
    for step in range(1, steps + 1):
        scheduled = [scheduler.requests[i] for i in output.num_scheduled_tokens]
        received = {i for i, start in loading.items() if step - start >= 1}
        sent = {i for i, end in finished.items() if step - end >= 1}
        for request_id in received:
            del loading[request_id]
        for request_id in sent:
            del finished[request_id]
        saves = MooncakeStoreWorkerMetadata(
            completed_saves={
                job: n for job, (_, n) in store_connector._pinned_saves.items()
            }
        )
        runner_output = create_model_runner_output(
            scheduled,
            finished_recving=received or None,
            finished_sending=sent or None,
            kv_connector_worker_meta=MultiKVConnectorWorkerMetadata((None, saves)),
        )
        runner_output.sampled_token_ids = [
            [] if request.is_prefill_chunk else tokens
            for request, tokens in zip(scheduled, runner_output.sampled_token_ids)
        ]
        scheduler.update_from_output(output, runner_output)
        for request in requests:
            if request.is_finished() and request.request_id not in seen_finished:
                seen_finished.add(request.request_id)
                finished[request.request_id] = step
        output = scheduler.schedule()
        for request in requests:
            if (
                request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and request.request_id not in loading
            ):
                loading[request.request_id] = step
        scheduled_tokens.append(sum(output.num_scheduled_tokens.values()))
    stalled = (
        any(request.request_id in scheduler.requests for request in requests)
        and len(scheduler.kv_holding_waiting) > 0
        and not any(scheduled_tokens[-30:])
    )
    return scheduler, requests, stalled


def _drafter_cap(scheduler) -> int:
    drafter = scheduler.kv_cache_manager.coordinator.single_type_managers[1]
    assert drafter.max_admission_blocks_per_request is not None
    return drafter.max_admission_blocks_per_request


def test_parked_load_reserves_in_each_pool():
    scheduler, requests, _ = _run(200, 40, SHORT_TAILS, steps=1)
    head = requests[0]
    assert head.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    shared, private = scheduler.kv_cache_manager.coordinator.block_pools
    target, drafter = scheduler.kv_cache_manager.coordinator.single_type_managers
    assert target.block_pool is shared and drafter.block_pool is private
    # The 48-token tail in the target's group; the drafter reserves in its own
    # pool, never in the shared one.
    assert scheduler._parked_reservations[head] == 3
    (drafter_reservation,) = scheduler._parked_private_reservations[head]
    assert 0 < drafter_reservation <= _drafter_cap(scheduler)
    # The pool's total is the sum over every parked load.
    assert scheduler._parked_private_reserved_blocks == [
        sum(r[0] for r in scheduler._parked_private_reservations.values())
    ]
    assert scheduler._parked_reserved_blocks == sum(
        scheduler._parked_reservations.values()
    )
    assert scheduler._spec_decode_step_blocks_by_pool == [0, 0]
    # The head's drafter blocks were allocated from the drafter's pool.
    held = [b for b in drafter.req_to_blocks[head.request_id] if not b.is_null]
    assert held and all(b.pool is not None and b.pool() is private for b in held)


def _assert_drained(scheduler, requests):
    """Every request finished, every reservation and pin released, and every
    block of both pools free again (cached blocks are free)."""
    assert all(r.request_id not in scheduler.requests for r in requests)
    assert scheduler._parked_reserved_blocks == 0
    assert scheduler._parked_private_reserved_blocks == [0]
    assert not scheduler._parked_private_reservations
    store = _store_scheduler(scheduler)
    assert not store._pinned_saves and not store._pinned_private_blocks
    for pool in scheduler.kv_cache_manager.coordinator.block_pools:
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


@pytest.mark.parametrize(
    "prompts",
    [
        SHORT_TAILS,
        [(640 + 48, 640), (640 + 16, 640), (320 + 100, 320), (960 + 30, 960)],
        [(1600 + 16, 1600), (800 + 200, 800), (400 + 8, 400)],
        [(1900 + 120, 1900), (64 + 300, 64), (1200 + 64, 1200), (500 + 40, 480)],
    ],
)
def test_store_hits_never_stall_with_a_drafter_pool(prompts):
    """Every shared pool that fits the longest prompt, with every drafter pool
    from the smallest that admits a request at its cap, serves every prompt."""
    smallest = max(-(-n // BLOCK_SIZE) for n, _ in prompts) + 16
    probe, _, _ = _run(smallest, 1000, prompts, steps=0)
    cap = _drafter_cap(probe)
    stalled = []
    for num_blocks in range(smallest, smallest + 40, 3):
        for pool_blocks in (1 + cap, 2 + cap, 2 * cap, 4 * cap, 1000):
            scheduler, requests, stall = _run(num_blocks, pool_blocks, prompts, 160)
            if stall:
                stalled.append((num_blocks, pool_blocks))
            else:
                _assert_drained(scheduler, requests)
    assert stalled == []


def test_seeded_store_hit_mixes_never_stall_with_a_drafter_pool():
    rng = random.Random(82)
    stalled = []
    for _ in range(20):
        prompts = []
        for _ in range(rng.randint(2, 5)):
            num_hit_tokens = rng.randrange(128, 1800, BLOCK_SIZE)
            prompts.append((num_hit_tokens + rng.randint(1, 64), num_hit_tokens))
        if rng.random() < 0.5:
            prompts.append((rng.randint(64, 600), 0))
        smallest = max(-(-n // BLOCK_SIZE) for n, _ in prompts) + 16
        probe, _, _ = _run(smallest, 1000, prompts, steps=0)
        cap = _drafter_cap(probe)
        for num_blocks in range(smallest, smallest + 30, 5):
            pool_blocks = rng.choice([1 + cap, 2 * cap, 3 * cap + 7])
            scheduler, requests, stall = _run(num_blocks, pool_blocks, prompts, 160)
            if stall:
                stalled.append((prompts, num_blocks, pool_blocks))
            else:
                _assert_drained(scheduler, requests)
    assert stalled == []


def test_store_saves_pin_blocks_in_their_own_pool():
    """A store job references the drafter's blocks in the drafter's pool: one
    reference each while the job runs, released when every rank reports it."""
    scheduler, _ = _scheduler(200, 40)
    shared, private = scheduler.kv_cache_manager.coordinator.block_pools
    store_scheduler_ = _store_scheduler(scheduler)
    request_meta = store_scheduler.ReqMeta(
        req_id="r",
        token_len_chunk=0,
        block_ids=([1, 2], [1, 3]),
        block_hashes=[],
        can_save=True,
        boundary_puts=[store_scheduler.BoundaryPut(1, 5, 32)],
    )
    request_meta.token_len_chunk = 32
    store_scheduler_._reference_save_blocks([request_meta])
    job = request_meta.store_job_id
    assert job is not None
    assert store_scheduler_._pinned_saves[job][0] == [1, 2]
    pinned = store_scheduler_._pinned_private_blocks[job]
    assert sorted(b.block_id for b in pinned) == [1, 3, 5]
    assert all(b.pool is not None and b.pool() is private for b in pinned)
    assert [shared.blocks[i].ref_cnt for i in (1, 2, 3)] == [1, 1, 0]
    assert [private.blocks[i].ref_cnt for i in (1, 2, 3, 5)] == [1, 0, 1, 1]
    store_scheduler_.update_connector_output(
        type(
            "Out",
            (),
            {
                "kv_connector_worker_meta": MooncakeStoreWorkerMetadata(
                    completed_saves={job: store_scheduler_._num_workers}
                ),
                "failed_recving": set(),
            },
        )()
    )
    assert job not in store_scheduler_._pinned_saves
    assert job not in store_scheduler_._pinned_private_blocks
    assert all(private.blocks[i].ref_cnt == 0 for i in (1, 3, 5))
    assert all(shared.blocks[i].ref_cnt == 0 for i in (1, 2))
    assert private.get_num_free_blocks() == private.num_gpu_blocks - 1
    assert shared.get_num_free_blocks() == shared.num_gpu_blocks - 1
