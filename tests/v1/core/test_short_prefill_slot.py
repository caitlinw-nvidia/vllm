# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_SHORT_PREFILL_SLOT: one long-prefill slice of the token budget kept for
short waiting requests while long prefill chunks would fill it."""

import pytest

from vllm.v1.core.sched import scheduler as core_scheduler
from vllm.v1.core.sched import short_prefill_slot
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

ENV = short_prefill_slot.ENV
BUDGET = 256
THRESHOLD = 64
LONG = 1000
SHORT = 32


def _scheduler(monkeypatch, enabled: bool, **kwargs) -> Scheduler:
    if enabled:
        monkeypatch.setenv(ENV, "1")
    else:
        monkeypatch.delenv(ENV, raising=False)
    kwargs.setdefault("long_prefill_token_threshold", THRESHOLD)
    scheduler = create_scheduler(
        max_num_seqs=16,
        max_num_batched_tokens=BUDGET,
        max_model_len=2048,
        **kwargs,
    )
    assert isinstance(scheduler, Scheduler)
    return scheduler


def _requests(num_tokens: int, n: int, prefix: str) -> list[Request]:
    return create_requests(
        num_requests=n,
        num_tokens=num_tokens,
        max_tokens=1,
        req_ids=[f"{prefix}{i}" for i in range(n)],
    )


def _step(scheduler: Scheduler) -> dict[str, int]:
    """Schedule one step, finish it with no token for prefill chunks, and
    return the tokens scheduled per request."""
    output = scheduler.schedule()
    scheduled = dict(output.num_scheduled_tokens)
    assert sum(scheduled.values()) <= BUDGET
    req_ids = list(scheduled)
    sampled = [
        [] if scheduler.requests[req_id].is_prefill_chunk else [0] for req_id in req_ids
    ]
    scheduler.update_from_output(
        output, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled)
    )
    return scheduled


def _long_prefills_fill_the_budget(scheduler: Scheduler) -> list[Request]:
    longs = _requests(LONG, BUDGET // THRESHOLD, "long")
    for request in longs:
        scheduler.add_request(request)
    first = _step(scheduler)
    assert first == {request.request_id: THRESHOLD for request in longs}
    return longs


def test_off_by_default(monkeypatch):
    scheduler = _scheduler(monkeypatch, enabled=False)
    assert scheduler._short_slot is None


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"long_prefill_token_threshold": 0}, "long_prefill_token_threshold is 0"),
        ({"long_prefill_token_threshold": BUDGET}, "threshold >= the token budget"),
    ],
)
def test_stays_off_and_says_why(monkeypatch, kwargs, reason):
    warnings: list[str] = []
    monkeypatch.setattr(
        short_prefill_slot.logger, "warning", lambda msg, *a: warnings.append(msg % a)
    )
    scheduler = _scheduler(monkeypatch, enabled=True, **kwargs)
    assert scheduler._short_slot is None
    assert len(warnings) == 1 and reason in warnings[0]


@pytest.mark.parametrize("enabled", [False, True])
def test_short_request_takes_the_reserve(monkeypatch, enabled):
    """Four long prefills at the threshold fill the budget. Stock, a short
    request that arrives waits for one of them to finish; with the slot it is
    scheduled at once, and the long chunk it displaced gets the rest of the
    budget back."""
    scheduler = _scheduler(monkeypatch, enabled)
    longs = _long_prefills_fill_the_budget(scheduler)
    (short,) = _requests(SHORT, 1, "short")
    scheduler.add_request(short)

    scheduled = _step(scheduler)

    assert sum(scheduled.values()) == BUDGET
    if not enabled:
        assert short.request_id not in scheduled
        assert scheduled == {request.request_id: THRESHOLD for request in longs}
        return
    assert scheduled[short.request_id] == SHORT
    # Three long chunks fit beside the reserve; the fourth is held, then topped
    # up with what the short request left.
    assert [scheduled[request.request_id] for request in longs] == [
        THRESHOLD,
        THRESHOLD,
        THRESHOLD,
        THRESHOLD - SHORT,
    ]
    slot = scheduler._short_slot
    assert slot is not None
    # Both steps were armed: the first deferred the last long request until
    # the reserve was released, the second held a running chunk.
    assert (slot.armed, slot.applied, slot.short_admits) == (2, 2, 1)
    assert slot.topup_tokens == THRESHOLD - SHORT


@pytest.mark.parametrize("enabled", [False, True])
def test_work_conserving_when_the_waiting_request_is_long(monkeypatch, enabled):
    """A waiting request that turns out long is deferred while the reserve
    holds; once the scan runs out of requests, the reserve goes back to the
    held running chunk, so the step schedules what a stock step would."""
    scheduler = _scheduler(monkeypatch, enabled)
    longs = _long_prefills_fill_the_budget(scheduler)
    (late,) = _requests(LONG, 1, "late")
    scheduler.add_request(late)

    scheduled = _step(scheduler)

    assert scheduled == {request.request_id: THRESHOLD for request in longs}
    if enabled:
        slot = scheduler._short_slot
        assert slot is not None
        # The last long request of the first step, then the late one.
        assert slot.long_defers == 2
        assert slot.topup_tokens == THRESHOLD


@pytest.mark.parametrize("enabled", [False, True])
def test_rescan_admits_deferred_longs_with_the_budget_left(monkeypatch, enabled):
    """Waiting long requests deferred by the reserve are admitted in one more
    pass of the scan once it is released: the same step as stock."""
    scheduler = _scheduler(monkeypatch, enabled)
    longs = _requests(LONG, 2, "long")
    for request in longs:
        scheduler.add_request(request)
    assert _step(scheduler) == {request.request_id: THRESHOLD for request in longs}
    late = _requests(LONG, 2, "late")
    for request in late:
        scheduler.add_request(request)

    scheduled = _step(scheduler)

    assert scheduled == {request.request_id: THRESHOLD for request in (*longs, *late)}
    if enabled:
        slot = scheduler._short_slot
        assert slot is not None
        assert slot.rescans == 1


def test_stock_step_without_a_possibly_short_request(monkeypatch):
    """With nothing waiting that may be short, the step is not armed."""
    scheduler = _scheduler(monkeypatch, enabled=True)
    _long_prefills_fill_the_budget(scheduler)
    slot = scheduler._short_slot
    assert slot is not None
    armed = slot.armed

    _step(scheduler)

    assert slot.armed == armed
    assert slot.steps == 2


def test_engagement_line(monkeypatch):
    infos: list[str] = []
    monkeypatch.setattr(
        short_prefill_slot.logger, "info", lambda msg, *a: infos.append(msg % a)
    )
    scheduler = _scheduler(monkeypatch, enabled=True)
    assert isinstance(scheduler, core_scheduler.Scheduler)
    lines = [line for line in infos if line.startswith(f"{ENV} engaged")]
    assert len(lines) == 1
    assert f"reserve={THRESHOLD} tokens" in lines[0]


def test_lookup_cap_and_long_memo():
    """The optional bound on the scan's store lookups, and the memo that passes
    a request found long without repeating its lookup."""
    step = short_prefill_slot.ShortSlotStep(
        THRESHOLD, recheck_steps=4, max_lookups=2, jitter=0
    )
    for _ in range(2):
        assert not step.lookup_capped()
        step.note_lookup(0.001)
    assert step.lookup_capped()
    assert step.capped == 1

    (request,) = _requests(LONG, 1, "memo")
    # No long slice fits beside the reserve: deferred, and remembered.
    assert step.clip_waiting(request, THRESHOLD, THRESHOLD, False, True, 10) is None
    assert step.memo_skip(request, THRESHOLD, 13)
    assert not step.memo_skip(request, THRESHOLD, 14)  # past the recheck window
    # Once the reserve is released, a long slice fits again and the cap grows
    # by the rescan's extra lookups.
    assert step.release(THRESHOLD)
    assert not step.memo_skip(request, THRESHOLD, 11)
    assert not step.lookup_capped()


@pytest.mark.parametrize("final", [False, True])
def test_topped_up_final_chunk_counts_for_the_drafts(monkeypatch, final):
    """A held chunk the top-up schedules counts toward whether the step's
    drafts are needed, as a chunk the running loop schedules does: drafts
    proposed after a final prefill chunk are verified in the request's next
    decode step. The chunks held in the scenarios above are not final, so
    this drives the top-up directly."""
    scheduler = _scheduler(monkeypatch, enabled=True)
    (request,) = create_requests(
        num_requests=1, num_tokens=BUDGET + SHORT, max_tokens=8, req_ids=["long"]
    )
    scheduler.add_request(request)
    # Alone, it takes the whole budget; SHORT tokens are left.
    assert _step(scheduler) == {"long": BUDGET}
    slot_step = short_prefill_slot.ShortSlotStep(THRESHOLD, recheck_steps=32)
    want = SHORT if final else SHORT - 1
    slot_step.held = [(request, want)]
    num_scheduled_tokens: dict[str, int] = {}

    _, _, topped, drafts_needed = scheduler._short_slot_topup(
        slot_step, BUDGET, BUDGET, [], {}, num_scheduled_tokens, 0
    )

    assert topped and num_scheduled_tokens == {"long": want}
    assert drafts_needed == final
