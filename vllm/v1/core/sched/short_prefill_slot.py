# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_SHORT_PREFILL_SLOT=1: one long-prefill slice of the token budget for
short waiting requests while long prefill chunks would fill it.

Stock, with `long_prefill_token_threshold` T (and its adaptive floor), each
long prefill chunk takes at most T tokens per step, so
`max_num_batched_tokens / T` long prefills fill the budget. The waiting scan
then never runs: a short request (at most T tokens left to compute once its
prefix hits are counted) waits until one of them finishes, and FCFS may hand
that slot to the next long one.

With the flag set, on a step where a request that may be short is waiting
(`ShortSlot.begin_step`), the scheduler keeps a reserve R = T for it:

- running long chunks (more than T tokens left) are scheduled whole if they
  fit in budget - R; one that does not is held this step, never cut short
  (`clip_running`);
- in the waiting scan, short requests take any budget, the reserve first
  (`admit_short`). A long one is admitted, or its store load started, only
  if a T-token slice and its chunk fit beside what is left of the reserve;
  otherwise it is deferred before its blocks are allocated (`clip_waiting`)
  and remembered for `VLLM_SHORT_PREFILL_SLOT_RECHECK` steps (default 32),
  so while no long slice fits the scan passes it without repeating its prefix
  lookup (`memo_skip`);
- it is work-conserving: when the scan has run out of requests, the reserve is
  released and the budget left goes to the long chunks, the held running ones
  first (`Scheduler._short_slot_topup`), then the deferred waiting ones
  in one more pass of the scan (`release`).

On a step with no request that may be short waiting, the step is stock. A
request that may be short: a waiting request not known to be long (its prefix
hit is known only after its lookup), or a KV-holding waiting request that is
ready and has at most T tokens left. The flag needs T > 0 and below the
budget, chunked prefill, no Mamba block-aligned split, no multi-token prefill
lookahead and no LoRA; otherwise it logs why and stays off.

Optional bounds on the scan's synchronous store lookups (unset: unbounded):

- `VLLM_SHORT_PREFILL_SLOT_MAX_LOOKUPS` N: on an armed step, at most N
  connector lookups by the scan; a waiting request past the cap is passed
  without its lookup (as if deferred) and the scan goes on, so the cost of one
  `schedule()` call is bounded at a burst. The one extra pass after the
  reserve is released may make `RESCAN_EXTRA_LOOKUPS` more, to place the
  budget left. Requests past the cap are reached on later steps, since the
  ones looked up are then loading, admitted or remembered as long.
- `VLLM_SHORT_PREFILL_SLOT_RECHECK_JITTER` J: a long is remembered for
  `recheck + crc32(request id) % (J + 1)` steps, so a cohort found long on
  one step is not looked up again all on one later step.

Per-interval counters are logged as one `VLLM_SHORT_PREFILL_SLOT dp=..` line
every `VLLM_SHORT_PREFILL_SLOT_LOG_S` seconds (default 60) on each engine
core, with the scan's lookups on armed steps (count, per-step maximum, wall
time). The flag also stays off with a prefill cadence above 1
(`prefill_schedule_interval`): deferred longs sit in `deferred_waiting`,
which feeds the cadence's capacity escape.
"""

import time
import zlib
from typing import TYPE_CHECKING

from vllm import envs
from vllm.logger import init_logger
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler

logger = init_logger(__name__)

ENV = "VLLM_SHORT_PREFILL_SLOT"
# Step at which a waiting request was last found long while the reserve bound.
LONG_MEMO_ATTR = "_short_prefill_slot_long_step"
# Steps that memo lasts, when the expiry is staggered
# (VLLM_SHORT_PREFILL_SLOT_RECHECK_JITTER).
LONG_MEMO_WIN_ATTR = "_short_prefill_slot_long_win"
# Extra lookups the pass after the reserve's release may make past the cap.
RESCAN_EXTRA_LOOKUPS = 4

_READY_WAITING = (RequestStatus.WAITING, RequestStatus.PREEMPTED)


def _env_int(value: str | None, default: int) -> int:
    """An integer knob's value; `default` when it is unset or not an integer."""
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def flag_set() -> bool:
    return envs.VLLM_SHORT_PREFILL_SLOT


class ShortSlotStep:
    """One step's reserve state; `None` in its place means a stock step."""

    __slots__ = (
        "threshold",
        "recheck_steps",
        "reserve_left",
        "held",
        "held_reqs",
        "applied",
        "deferred_long",
        "released",
        "rescanned",
        "held_tokens",
        "topup_tokens",
        "short_admits",
        "short_tokens",
        "short_loads",
        "long_defers",
        "memo_skips",
        "max_lookups",
        "jitter",
        "lookups",
        "lookup_s",
        "capped",
        "capped_any",
        "topup_failed",
    )

    def __init__(
        self,
        threshold: int,
        recheck_steps: int,
        max_lookups: int | None = None,
        jitter: int = 0,
    ) -> None:
        self.threshold = threshold
        self.recheck_steps = recheck_steps
        # Lookup bounds (None / 0: unbounded).
        self.max_lookups = max_lookups
        self.jitter = jitter
        self.lookups = 0
        self.lookup_s = 0.0
        self.capped = 0
        self.capped_any = False
        self.topup_failed = 0
        # Budget still kept for short requests.
        self.reserve_left = threshold
        # Running long chunks held this step: (request, tokens it would take).
        self.held: list[tuple[Request, int]] = []
        self.held_reqs = 0
        # The reserve withheld budget from a long request this step.
        self.applied = False
        # A waiting long request was deferred by the reserve this step.
        self.deferred_long = False
        self.released = False
        self.rescanned = False
        self.held_tokens = 0
        self.topup_tokens = 0
        self.short_admits = 0
        self.short_tokens = 0
        self.short_loads = 0
        self.long_defers = 0
        self.memo_skips = 0

    def clip_running(
        self, request: Request, num_new_tokens: int, token_budget: int
    ) -> int:
        """A running long chunk's tokens this step: all of them if they fit
        beside the reserve, else 0 (held; the top-up gives it what the waiting
        scan leaves, so a chunk is never cut short for the reserve)."""
        if token_budget - self.reserve_left >= num_new_tokens:
            return num_new_tokens
        self.applied = True
        self.held_tokens += num_new_tokens
        self.held.append((request, num_new_tokens))
        self.held_reqs += 1
        return 0

    def clip_waiting(
        self,
        request: Request,
        num_new_tokens: int,
        token_budget: int,
        load_kv_async: bool,
        looked_up: bool,
        step: int,
    ) -> int | None:
        """A waiting long request's tokens this step if a long slice fits
        beside the reserve, else None (deferred before its blocks are taken;
        the rescan gives it what the scan leaves). An async load takes no
        budget now; it starts on the same condition."""
        allow = token_budget - self.reserve_left
        if self.long_fits(token_budget) and (load_kv_async or num_new_tokens <= allow):
            return num_new_tokens
        self.applied = True
        self.deferred_long = True
        self.long_defers += 1
        if looked_up:
            setattr(request, LONG_MEMO_ATTR, step)
            if self.jitter > 0:
                setattr(
                    request,
                    LONG_MEMO_WIN_ATTR,
                    self.recheck_steps
                    + zlib.crc32(request.request_id.encode()) % (self.jitter + 1),
                )
        return None

    def long_fits(self, token_budget: int) -> bool:
        """A long slice (T tokens) fits beside what is left of the reserve."""
        return (
            self.reserve_left == 0 or token_budget - self.reserve_left >= self.threshold
        )

    def memo_skip(self, request: Request, token_budget: int, step: int) -> bool:
        """Pass a waiting request found long within `recheck_steps` without
        its lookup, while no long slice fits beside the reserve."""
        if self.long_fits(token_budget):
            return False
        memo = getattr(request, LONG_MEMO_ATTR, None)
        if memo is None or step - memo >= getattr(
            request, LONG_MEMO_WIN_ATTR, self.recheck_steps
        ):
            return False
        self.applied = True
        self.deferred_long = True
        self.memo_skips += 1
        return True

    def lookup_capped(self) -> bool:
        """The scan has made its cap of store lookups this step; pass the
        request without its lookup."""
        if self.max_lookups is None:
            return False
        limit = self.max_lookups + (RESCAN_EXTRA_LOOKUPS if self.released else 0)
        if self.lookups < limit:
            return False
        self.capped += 1
        self.capped_any = True
        return True

    def note_lookup(self, seconds: float) -> None:
        self.lookups += 1
        self.lookup_s += seconds

    def admit_short(self, num_new_tokens: int) -> None:
        self.reserve_left = max(self.reserve_left - num_new_tokens, 0)
        self.short_admits += 1
        self.short_tokens += num_new_tokens

    def release(self, token_budget: int) -> bool:
        """Free the reserve once the scan has run out of requests. True if it
        held a long request back and budget is left: the caller gives it to
        the held running chunks, then rescans the deferred waiting ones."""
        if self.released:
            return False
        self.released = True
        self.reserve_left = 0
        return token_budget > 0 and (
            bool(self.held) or self.deferred_long or self.capped_any
        )


class ShortSlot:
    """Per-scheduler short-slot state: arming, the long memo and the counters."""

    def __init__(
        self,
        threshold: int,
        budget: int,
        dp_rank: int,
        recheck_steps: int,
        log_s: float,
        max_lookups: int | None = None,
        jitter: int = 0,
    ) -> None:
        self.threshold = threshold
        self.budget = budget
        self.dp_rank = dp_rank
        self.recheck_steps = recheck_steps
        self.log_s = log_s
        self.max_lookups = max_lookups
        self.jitter = jitter
        self._last_log = time.monotonic()
        self._reset()

    def _reset(self) -> None:
        self.steps = 0
        self.armed = 0
        self.applied = 0
        self.short_admits = 0
        self.short_tokens = 0
        self.short_loads = 0
        self.held_tokens = 0
        self.topup_tokens = 0
        self.long_defers = 0
        self.memo_skips = 0
        self.rescans = 0
        self.unused_tokens = 0
        self.max_held = 0
        self.lookups = 0
        self.max_lookups_step = 0
        self.lookup_ms = 0.0
        self.max_step_lookup_ms = 0.0
        self.lookup_capped = 0
        self.cap_steps = 0
        self.cap_idle_tokens = 0
        self.topup_fail = 0

    @classmethod
    def create(cls, scheduler: "Scheduler") -> "ShortSlot | None":
        if not flag_set():
            return None
        sc = scheduler.scheduler_config
        threshold = sc.long_prefill_token_threshold
        why = None
        if threshold <= 0:
            why = "long_prefill_token_threshold is 0"
        elif not sc.enable_chunked_prefill:
            why = "chunked prefill is off"
        elif scheduler.need_mamba_block_aligned_split:
            why = "Mamba block-aligned split"
        elif scheduler.num_prefill_lookahead > 1:
            why = "multi-token prefill lookahead"
        elif threshold >= scheduler.max_num_scheduled_tokens:
            why = "threshold >= the token budget"
        elif scheduler.lora_config is not None:
            why = "LoRA"
        elif sc.prefill_schedule_interval > 1:
            # The engine core applies prefill_schedule_interval to every engine.
            why = (
                "prefill cadence above 1 (deferred longs would read as not "
                "capacity-bound)"
            )
        dp_rank = scheduler.parallel_config.data_parallel_index
        if why is not None:
            logger.warning("%s set but off (dp=%d): %s", ENV, dp_rank, why)
            return None
        recheck = max(_env_int(envs.VLLM_SHORT_PREFILL_SLOT_RECHECK, 32), 1)
        log_s = float(max(_env_int(envs.VLLM_SHORT_PREFILL_SLOT_LOG_S, 60), 1))
        cap = _env_int(envs.VLLM_SHORT_PREFILL_SLOT_MAX_LOOKUPS, 0)
        max_lookups = cap if cap > 0 else None
        jitter = max(_env_int(envs.VLLM_SHORT_PREFILL_SLOT_RECHECK_JITTER, 0), 0)
        logger.info(
            "%s engaged: dp=%d reserve=%d tokens (long_prefill_token_threshold) "
            "of max_num_scheduled_tokens=%d, adaptive=%s, recheck_steps=%d, "
            "log_interval_s=%d, max_lookups=%s, recheck_jitter=%d",
            ENV,
            dp_rank,
            threshold,
            scheduler.max_num_scheduled_tokens,
            sc.long_prefill_token_threshold_adaptive,
            recheck,
            log_s,
            max_lookups if max_lookups is not None else "off",
            jitter,
        )
        return cls(
            threshold,
            scheduler.max_num_scheduled_tokens,
            dp_rank,
            recheck,
            log_s,
            max_lookups,
            jitter,
        )

    def begin_step(self, scheduler: "Scheduler") -> ShortSlotStep | None:
        """Arm the reserve if a request that may be short is waiting."""
        threshold = self.threshold
        finished = scheduler.finished_recving_kv_req_ids
        for request in scheduler.kv_holding_waiting:
            status = request.status
            if status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                if request.request_id not in finished:
                    continue  # still loading
            elif status not in _READY_WAITING:
                continue
            if request.num_tokens - request.num_computed_tokens <= threshold:
                return ShortSlotStep(
                    threshold, self.recheck_steps, self.max_lookups, self.jitter
                )
        step = scheduler.current_step
        recheck = self.recheck_steps
        for request in scheduler.waiting:
            if request.status not in _READY_WAITING:
                continue
            memo = getattr(request, LONG_MEMO_ATTR, None)
            if memo is not None and step - memo < getattr(
                request, LONG_MEMO_WIN_ATTR, recheck
            ):
                continue  # known long
            return ShortSlotStep(threshold, recheck, self.max_lookups, self.jitter)
        return None

    def end_step(self, st: ShortSlotStep | None, token_budget: int) -> None:
        self.steps += 1
        if st is not None:
            self.armed += 1
            self.short_loads += st.short_loads
            self.long_defers += st.long_defers
            self.memo_skips += st.memo_skips
            self.topup_tokens += st.topup_tokens
            self.lookups += st.lookups
            self.max_lookups_step = max(self.max_lookups_step, st.lookups)
            self.lookup_ms += 1e3 * st.lookup_s
            self.max_step_lookup_ms = max(self.max_step_lookup_ms, 1e3 * st.lookup_s)
            self.lookup_capped += st.capped
            self.topup_fail += st.topup_failed
            if st.capped_any:
                self.cap_steps += 1
                # Budget left idle on a step the cap bound (none if 0).
                self.cap_idle_tokens += token_budget
            if st.applied:
                self.applied += 1
                self.short_admits += st.short_admits
                self.short_tokens += st.short_tokens
                self.held_tokens += st.held_tokens
                self.max_held = max(self.max_held, st.held_reqs)
                if st.held or (st.deferred_long and not st.rescanned):
                    # Budget left idle while a long request the reserve held
                    # back still waited (e.g. its blocks did not fit).
                    self.unused_tokens += token_budget
        now = time.monotonic()
        if now - self._last_log >= self.log_s:
            logger.info(
                "%s dp=%d window_s=%.1f steps=%d armed=%d applied=%d "
                "short_admits=%d short_tokens=%d short_loads=%d "
                "long_held_tokens=%d topup_tokens=%d long_defers=%d "
                "memo_skips=%d rescans=%d unused_tokens=%d max_held=%d "
                "lookups=%d max_lookups_step=%d lookup_ms=%.1f "
                "max_step_lookup_ms=%.1f lookup_capped=%d cap_steps=%d "
                "cap_idle_tokens=%d topup_fail=%d",
                ENV,
                self.dp_rank,
                now - self._last_log,
                self.steps,
                self.armed,
                self.applied,
                self.short_admits,
                self.short_tokens,
                self.short_loads,
                self.held_tokens,
                self.topup_tokens,
                self.long_defers,
                self.memo_skips,
                self.rescans,
                self.unused_tokens,
                self.max_held,
                self.lookups,
                self.max_lookups_step,
                self.lookup_ms,
                self.max_step_lookup_ms,
                self.lookup_capped,
                self.cap_steps,
                self.cap_idle_tokens,
                self.topup_fail,
            )
            self._last_log = now
            self._reset()
