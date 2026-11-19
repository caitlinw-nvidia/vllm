# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MOONCAKE_STORE_EGM_COALESCE runtime: the HBM staging pool, the store
proxy the transfer threads call (it launches the scatter/gather copy kernel of
egm_copy.py), the debug compare and the engagement lines. Which bytes go where
is egm_plan.py (pure, CPU-tested).

`install` runs from MooncakeStoreConnector.register_kv_caches after the worker
started its transfer threads. Each thread's `store` becomes a CoalescingStore
that intercepts `batch_get_into_multi_buffers` and
`batch_put_from_multi_buffers` and passes every other call through unchanged.
It never engages on a capacity-only worker (a decode role, which neither
gets nor puts), and with `VLLM_MOONCAKE_STORE_EGM_COALESCE` unset nothing here
is imported.

A get: plan the call (egm_plan.plan), pass the keys it cannot coalesce to the
store unchanged, then per chunk of keys: take staging slots, read each key with
ONE buffer of its object size, scatter the parts to their KV addresses with one
kernel launch, and return the slots once the scatter is done (the next chunk's
store read overlaps it). A put: gather the parts into slots, wait, put each key
from ONE buffer. The call returns only after every kernel it launched finished.

Debug compare (VLLM_MOONCAKE_STORE_EGM_COALESCE_VERIFY=N, 1 in N calls, keys
spread over the call): a get re-reads the sampled keys per part and compares
the staging slot and the scattered parts with torch; a put compares the
gathered slot with the parts BEFORE the put (a bad gather is never stored); it
probes the sampled keys with batch_is_exist right before the put (an existing
key is another writer's: put_dup, not read back), then re-reads the others per
part; a mismatch there is put_suspect (logged, never removed: the gather check
already proved the bytes this process handed over, and 0.3.14 reports success
without writing for a key another writer holds or is still writing). The proxy
never removes a key. A slot whose read failed (TRANSFER_FAIL, or raised) after
LATE_S or longer is quarantined for QUARANTINE_S, at most pool size minus one
chunk at a time.
"""

from __future__ import annotations

import collections
import threading
import time
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

from . import egm_plan as P
from .egm_copy import egm_copy

logger = init_logger(__name__)

TAG = "[egm-coalesce]"
# Result code of a key whose debug compare failed: the worker treats any value
# < 0 as a failed key (a load reports its blocks, which the target recomputes).
VERIFY_FAIL = -8041
# Mooncake ErrorCode (types.h): TRANSFER_FAIL is also what a batch gets after its
# 60-s wait (transfer_task.cpp wait_for_completion) while the copy may still be
# in flight; OBJECT_HAS_LEASE is what a non-forced remove of a leased key returns.
MC_TRANSFER_FAIL = -800
MC_OBJECT_HAS_LEASE = -706
# Only Mooncake's 60-s wait can return while a copy is still in flight: a batch
# result is set once every task is terminal (transfer_task.cpp
# check_task_status), and a submit failure issues no copy. So a slot is held
# out of the pool (QUARANTINE_S) only when its store read returned
# TRANSFER_FAIL, or raised, after running LATE_S or longer; an earlier failure
# releases it. At most pool size minus one chunk is ever held out, so the pool
# can always serve a chunk (the oldest are released early beyond that).
LATE_S = 55.0
QUARANTINE_S = 300.0


class _DeviceBytes:
    """`__cuda_array_interface__` of `nbytes` at a raw device address, for a
    non-owning torch view (the debug compare reads KV parts through torch, not
    through the kernel it checks)."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
        }


def _alloc(nbytes: int, device: torch.device) -> torch.Tensor:
    """A device buffer from PyTorch's caching allocator, allocated on a helper
    thread. register_kv_caches runs inside vLLM's CuMem 'runtime' pool context
    (gpu_worker.py initialize_kv_cache, enable-cumem-allocator), which routes the
    calling thread's allocations (torch.cuda.memory.use_mem_pool) to cuMem
    memory; NvlinkTransport::registerLocalMemory would try to export that as a
    fabric handle. Plain cudaMalloc memory registers as a local buffer."""
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            with torch.accelerator.device_index(device.index):
                t = torch.empty(nbytes, dtype=torch.uint8, device=device)
                torch.accelerator.synchronize(device)
            out["t"] = t
        except BaseException as e:  # re-raised on the caller's thread
            out["e"] = e

    th = threading.Thread(target=run, name="egm-alloc", daemon=True)
    th.start()
    th.join()
    if "e" in out:
        raise out["e"]
    return out["t"]


class _Pool:
    """Fixed staging slots; acquire/release by count, thread-safe, first come
    first served: a thread that has to wait queues, and neither a newcomer's
    `try_acquire` nor its `acquire` takes slots ahead of a queued thread. A
    thread holding slots never blocks for more (CoalescingStore uses
    try_acquire then), so threads cannot deadlock on the pool. Quarantined slots
    come back after their time (checked at least once a second by waiters)."""

    def __init__(self, base: int, slot: int, n: int):
        self.base = base
        self.slot = slot
        self.n = n
        self._free = list(range(n))
        self._cv = threading.Condition()
        self._queue: collections.deque[object] = collections.deque()
        self._quarantine: list[tuple[float, list[int]]] = []
        self.waits = 0
        self.peak = 0
        self.quarantined = 0
        self.released_early = 0
        self.cap = n  # most slots held out at once; CoalescingStore sets n - chunk

    def _reclaim(self) -> None:
        if not self._quarantine:
            return
        now = time.monotonic()
        keep = []
        for until, slots in self._quarantine:
            if until <= now:
                self._free.extend(slots)
            else:
                keep.append((until, slots))
        self._quarantine = keep

    def _take(self, k: int) -> list[int]:
        out = self._free[-k:]
        del self._free[-k:]
        self.peak = max(self.peak, self.n - len(self._free))
        return out

    def try_acquire(self, k: int) -> list[int] | None:
        with self._cv:
            self._reclaim()
            if self._queue or len(self._free) < k:
                return None
            return self._take(k)

    def acquire(self, k: int) -> list[int]:
        assert 0 < k <= self.n
        with self._cv:
            self._reclaim()
            if not self._queue and len(self._free) >= k:
                return self._take(k)
            self.waits += 1
            me = object()
            self._queue.append(me)
            try:
                while not (self._queue[0] is me and len(self._free) >= k):
                    self._cv.wait(timeout=1.0)
                    self._reclaim()
            finally:
                self._queue.remove(me)
                self._cv.notify_all()
            return self._take(k)

    def release(self, slots: list[int]) -> None:
        if not slots:
            return
        with self._cv:
            self._free.extend(slots)
            self._cv.notify_all()

    def quarantine(self, slots: list[int], seconds: float) -> int:
        """Hold `slots` out for `seconds`. Beyond `cap` slots held out,
        the oldest come back now; returns how many did."""
        if not slots:
            return 0
        with self._cv:
            self._reclaim()
            self._quarantine.append((time.monotonic() + seconds, list(slots)))
            self.quarantined += len(slots)
            held = sum(len(q) for _, q in self._quarantine)
            early = 0
            while held > self.cap and self._quarantine:
                until, oldest = self._quarantine[0]
                k = min(len(oldest), held - self.cap)
                self._free.extend(oldest[:k])
                if k == len(oldest):
                    self._quarantine.pop(0)
                else:
                    self._quarantine[0] = (until, oldest[k:])
                held -= k
                early += k
            if early:
                self.released_early += early
                self._cv.notify_all()
        return early

    def held(self) -> int:
        with self._cv:
            return sum(len(q) for _, q in self._quarantine)

    def addrs(self, slots: list[int]) -> np.ndarray:
        return self.base + np.asarray(slots, dtype=np.int64) * self.slot

    def take_peak(self) -> int:
        with self._cv:
            p, self.peak = self.peak, self.n - len(self._free)
        return p


class _Stats:
    """Counters (cumulative) and latencies (per log window), logged every
    VLLM_MOONCAKE_STORE_EGM_LOG_S seconds by whichever thread ends a call after
    the period."""

    def __init__(self, period: float):
        self.lock = threading.Lock()
        self.c: collections.Counter[str] = collections.Counter()
        self.why: collections.Counter[str] = collections.Counter()
        self.lat: dict[str, list[float]] = {"get": [], "put": []}
        self.period = period
        self.last = time.monotonic()

    def add(self, op: str, ms: float, why: dict[str, int], **kv: int) -> None:
        with self.lock:
            self.lat[op].append(ms)
            for k, v in kv.items():
                self.c[f"{op}_{k}"] += v
            for k, v in why.items():
                self.why[f"{op}:{k}"] += v

    def inc(self, key: str, v: int = 1) -> None:
        with self.lock:
            self.c[key] += v

    def maybe_log(self, store: CoalescingStore) -> None:
        now = time.monotonic()
        if now - self.last < self.period:
            return
        with self.lock:
            if now - self.last < self.period:
                return
            window = now - self.last
            self.last = now
            lat = {k: v for k, v in self.lat.items()}
            self.lat = {"get": [], "put": []}
            c = dict(self.c)
            why = dict(self.why)
        logger.info("%s", store.line(c, lat, why, window))


def _pct(v: list[float]) -> str:
    if not v:
        return "p50=- p90=- max=- (n=0)"
    a = np.asarray(v)
    return (
        f"p50={np.percentile(a, 50):.1f} p90={np.percentile(a, 90):.1f} "
        f"max={a.max():.1f} (n={a.size})"
    )


class CoalescingStore:
    """The Mooncake store as the transfer threads see it under
    VLLM_MOONCAKE_STORE_EGM_COALESCE."""

    def __init__(
        self,
        store: Any,
        *,
        device: torch.device,
        stage: torch.Tensor,
        slot: int,
        chunk: int,
        ctas: int,
        gets: bool,
        puts: bool,
        device_ranges: np.ndarray,
        vbuf: torch.Tensor | None,
        verify_every: int,
        verify_keys: int,
        period: float,
    ):
        self._store = store
        self._device = device
        self._stage = stage
        self._slot = slot
        self._pool = _Pool(stage.data_ptr(), slot, stage.numel() // slot)
        self._chunk = max(1, min(chunk, self._pool.n))
        self._pool.cap = self._pool.n - self._chunk
        self._ctas = ctas
        self._gets = gets
        self._puts = puts
        self._ranges = device_ranges
        self._vbuf = vbuf
        self._vevery = verify_every if vbuf is not None else 0
        self._vkeys = verify_keys
        self._vlock = threading.Lock()
        self._calls = {"get": 0, "put": 0}
        self._calls_lock = threading.Lock()
        self._tls = threading.local()
        self.stats = _Stats(period)

    # Every other store method (batch_is_exist, register_buffer, close, ...) is
    # the store's own.
    def __getattr__(self, name: str) -> Any:
        store = self.__dict__.get("_store")
        if store is None:
            raise AttributeError(name)
        return getattr(store, name)

    # ---- helpers ---------------------------------------------------------
    def _stream(self) -> torch.cuda.Stream:
        s = getattr(self._tls, "stream", None)
        if s is None:
            s = torch.cuda.Stream(device=self._device)
            self._tls.stream = s
        return s

    def _launch(
        self, desc: np.ndarray, stream: torch.cuda.Stream
    ) -> tuple[torch.cuda.Event, torch.Tensor | None]:
        """Run the copies `desc` (int64 [3, n]: src, dst, len) on `stream`;
        the event marks their end. The descriptor tensor rides along so it
        outlives the kernel."""
        return egm_copy(desc, self._device, stream, self._ctas)

    def _finish(self, pending: tuple[list[int], torch.cuda.Event, Any]) -> None:
        slots, ev, _ = pending
        try:
            ev.synchronize()
        finally:
            self._pool.release(slots)

    def _hold(self, slots: list[int], elapsed: float, why: str) -> None:
        """Slots of a store read that failed: quarantined if the read ran long
        enough for Mooncake's 60-s wait to have fired (a copy may still be in
        flight), else back to the pool now."""
        if not slots:
            return
        if elapsed < LATE_S:
            self._pool.release(slots)
            return
        early = self._pool.quarantine(slots, QUARANTINE_S)
        self.stats.inc("get_quarantined", len(slots))
        logger.warning(
            "%s %s after %.1f s: %d staging slot(s) held out for %.0f s (a copy may "
            "still be in flight); %d held out in all, cap %d%s",
            TAG,
            why,
            elapsed,
            len(slots),
            QUARANTINE_S,
            self._pool.held(),
            self._pool.cap,
            f"; cap reached, {early} oldest released early" if early else "",
        )

    def _sample(self, op: str, n: int) -> set[int]:
        """Positions (into a call's coalesced keys) the debug compare checks: on
        1 in VLLM_MOONCAKE_STORE_EGM_COALESCE_VERIFY calls, up to
        VLLM_MOONCAKE_STORE_EGM_COALESCE_VERIFY_KEYS keys spread evenly over the
        whole call, its first and last included."""
        if not self._vevery or n == 0:
            return set()
        with self._calls_lock:
            self._calls[op] += 1
            if (self._calls[op] - 1) % self._vevery:
                return set()
        if n <= self._vkeys:
            return set(range(n))
        return {int(x) for x in np.linspace(0, n - 1, self._vkeys).round()}

    def _view(self, addr: int, n: int) -> torch.Tensor:
        return torch.as_tensor(_DeviceBytes(addr, n), device=self._device)

    # ---- gets ------------------------------------------------------------
    def batch_get_into_multi_buffers(self, keys, all_addrs, all_sizes, *args, **kwargs):
        real = self._store.batch_get_into_multi_buffers
        if not self._gets or not keys:
            return real(keys, all_addrs, all_sizes, *args, **kwargs)
        t0 = time.perf_counter()
        p = P.plan(all_addrs, all_sizes, slot_bytes=self._slot, device=self._ranges)
        results: list[Any] = [None] * len(keys)
        if p.stock:
            sub = real(
                [keys[i] for i in p.stock],
                [all_addrs[i] for i in p.stock],
                [all_sizes[i] for i in p.stock],
                *args,
                **kwargs,
            )
            for i, r in zip(p.stock, sub, strict=True):
                results[i] = r
        vset = self._sample("get", len(p.keys))
        stream = self._stream()
        pending = None
        chunks = 0
        try:
            for c0 in range(0, len(p.keys), self._chunk):
                c1 = min(c0 + self._chunk, len(p.keys))
                slots = self._pool.try_acquire(c1 - c0)
                if slots is None:
                    if pending is not None:
                        self._finish(pending)
                        pending = None
                    slots = self._pool.acquire(c1 - c0)
                t_read = time.monotonic()
                try:
                    sa = self._pool.addrs(slots)
                    idx = p.keys[c0:c1]
                    res = list(
                        real(
                            [keys[i] for i in idx],
                            [[int(a)] for a in sa],
                            [[int(b)] for b in p.obj_bytes[c0:c1]],
                            *args,
                            **kwargs,
                        )
                    )
                except BaseException:
                    # A read that raised after LATE_S may have left a copy in
                    # flight: quarantine its slots; an early raise releases them.
                    self._hold(slots, time.monotonic() - t_read, "store read raised")
                    raise
                # A TRANSFER_FAIL key is not scattered (its blocks are
                # recomputed, as in stock). Its slot is quarantined only when the
                # read ran LATE_S or longer (Mooncake's 60-s wait).
                elapsed = time.monotonic() - t_read
                late = (
                    [s for s, r in zip(slots, res) if r == MC_TRANSFER_FAIL]
                    if elapsed >= LATE_S
                    else []
                )
                if late:
                    self._hold(late, elapsed, "TRANSFER_FAIL")
                keep = [s for s in slots if s not in late] if late else slots
                try:
                    ok = np.fromiter((r >= 0 for r in res), dtype=bool, count=c1 - c0)
                    desc = P.descriptors(p, p.chunk(c0, c1), sa, c0, "get", ok)
                    ev, d = self._launch(desc, stream)
                except BaseException:
                    # The read itself returned: nothing of its own in flight.
                    self._pool.release(keep)
                    raise
                chunks += 1
                if pending is not None:
                    self._finish(pending)
                pending = (keep, ev, d)
                vjs = [j for j in range(c1 - c0) if ok[j] and c0 + j in vset]
                if vjs:
                    ev.synchronize()
                    self._verify_read(
                        "get", p, c0, vjs, sa, keys, all_sizes, res, stream
                    )
                for j, i in enumerate(idx):
                    results[i] = res[j]
        finally:
            if pending is not None:
                self._finish(pending)
        self._account("get", t0, p, results, chunks)
        return results

    # ---- puts ------------------------------------------------------------
    def batch_put_from_multi_buffers(self, keys, all_addrs, all_sizes, *args, **kwargs):
        real = self._store.batch_put_from_multi_buffers
        if not self._puts or not keys:
            return real(keys, all_addrs, all_sizes, *args, **kwargs)
        t0 = time.perf_counter()
        p = P.plan(all_addrs, all_sizes, slot_bytes=self._slot, device=self._ranges)
        config = args[0] if args else kwargs.get("config")
        gids = getattr(config, "group_ids", None)
        if gids and (p.stock or len(p.keys) > self._chunk):
            # group_ids follow the caller's whole key list: no split, stock call.
            self.stats.inc("put_group_ids_stock")
            return real(keys, all_addrs, all_sizes, *args, **kwargs)
        results: list[Any] = [None] * len(keys)
        if p.stock:
            sub = real(
                [keys[i] for i in p.stock],
                [all_addrs[i] for i in p.stock],
                [all_sizes[i] for i in p.stock],
                *args,
                **kwargs,
            )
            for i, r in zip(p.stock, sub, strict=True):
                results[i] = r
        # With group_ids a key cannot be dropped from the call, so no compare.
        vset = set() if gids else self._sample("put", len(p.keys))
        stream = self._stream()
        chunks = 0
        for c0 in range(0, len(p.keys), self._chunk):
            c1 = min(c0 + self._chunk, len(p.keys))
            slots = self._pool.acquire(c1 - c0)
            try:
                sa = self._pool.addrs(slots)
                idx = p.keys[c0:c1]
                ev, d = self._launch(
                    P.descriptors(p, p.chunk(c0, c1), sa, c0, "put"), stream
                )
                ev.synchronize()
                del d
                vjs = [j for j in range(c1 - c0) if c0 + j in vset]
                # Before the put: a key whose gathered object differs from its
                # parts is never stored (a later save re-puts it).
                bad = self._check_gather(p, c0, vjs, sa, keys, stream) if vjs else set()
                # Pre-put probe: keys carry no DP
                # rank, and 0.3.14's PutStart answers OBJECT_ALREADY_EXISTS for a
                # key another writer stored or is still writing, which the client
                # reports as success without writing. A sampled key already
                # readable here is put_dup: no read-back, never removed, its
                # result as the store returns it. (An in-flight foreign put is
                # not readable yet; its read-back is put_suspect, below.)
                dup: set[int] = set()
                probe = [j for j in vjs if j not in bad]
                if probe:
                    try:
                        ex = self._store.batch_is_exist([keys[idx[j]] for j in probe])
                        dup = {j for j, e in zip(probe, ex, strict=True) if e == 1}
                    except Exception:  # the debug probe never fails the save
                        dup = set(probe)
                        self.stats.inc("verify_put_miss", len(probe))
                    else:
                        if dup:
                            self.stats.inc("verify_put_dup", len(dup))
                res: list[Any] = [VERIFY_FAIL] * (c1 - c0)
                put_js = [j for j in range(c1 - c0) if j not in bad]
                if put_js:
                    sub = real(
                        [keys[idx[j]] for j in put_js],
                        [[int(sa[j])] for j in put_js],
                        [[int(p.obj_bytes[c0 + j])] for j in put_js],
                        *args,
                        **kwargs,
                    )
                    for j, r in zip(put_js, sub, strict=True):
                        res[j] = r
                chunks += 1
                # After the put: read the stored object back per part.
                vok = [j for j in vjs if j not in bad and j not in dup and res[j] >= 0]
                if vok:
                    self._verify_read(
                        "put", p, c0, vok, sa, keys, all_sizes, res, stream
                    )
            finally:
                self._pool.release(slots)
            for j, i in enumerate(idx):
                results[i] = res[j]
        self._account("put", t0, p, results, chunks)
        return results

    # ---- debug compare (VLLM_MOONCAKE_STORE_EGM_COALESCE_VERIFY) ---------
    def _check_gather(
        self,
        p: P.Plan,
        c0: int,
        js: list[int],
        sa: np.ndarray,
        keys: list[str],
        stream: torch.cuda.Stream,
    ) -> set[int]:
        """Before a put: the gathered staging slot of each sampled key against
        its parts at their KV addresses, read with torch, not the kernel.
        Returns the chunk positions that differ; those keys are not put and
        fail with VERIFY_FAIL."""
        bad: set[int] = set()
        with (
            torch.accelerator.device_index(self._device.index),
            torch.cuda.stream(stream),
        ):
            for j in js:
                i = p.keys[c0 + j]
                rows = p.chunk(c0 + j, c0 + j + 1)
                offs = p.part_off[rows].tolist()
                addrs = p.part_addr[rows].tolist()
                lens = p.part_len[rows].tolist()
                s_off = int(sa[j]) - self._pool.base
                stage = self._stage[s_off : s_off + int(p.obj_bytes[c0 + j])]
                src = torch.cat([self._view(a, n) for a, n in zip(addrs, lens)])
                got = torch.cat([stage[o : o + n] for o, n in zip(offs, lens)])
                if torch.equal(src, got):
                    self.stats.inc("verify_put_gather_ok")
                    continue
                bad.add(j)
                self.stats.inc("verify_put_gather_fail")
                first = next(
                    (
                        t
                        for t, (a, o, n) in enumerate(zip(addrs, offs, lens))
                        if not torch.equal(self._view(a, n), stage[o : o + n])
                    ),
                    None,
                )
                logger.warning(
                    "%s verify put MISMATCH key=%s gathered_object_vs_parts=DIFFER "
                    "first_bad_part=%s of %d; not stored, key failed (code %d)",
                    TAG,
                    keys[i],
                    first,
                    len(lens),
                    VERIFY_FAIL,
                )
        return bad

    def _verify_read(
        self,
        op: str,
        p: P.Plan,
        c0: int,
        js: list[int],
        sa: np.ndarray,
        keys: list[str],
        all_sizes: list[list[int]],
        res: list[Any],
        stream: torch.cuda.Stream,
    ) -> None:
        """Read the chunk's sampled keys `js` again the per-part way (one store
        copy per part, the stock shape) into the verify buffer, then compare
        with torch, not the kernel: (A) the staging slot, i.e. the object as one
        copy read (get) or wrote (put) it, and (B) every part at its KV address
        (get: what the scatter wrote; put: what the gather read). A get key
        that differs fails (VERIFY_FAIL; its blocks are recomputed). A put key
        that differs is put_suspect: its gather check passed, so the bytes this
        process handed the store were right, and the likely cause is a
        duplicate put (another P rank's object, bitwise different KV for the
        same prefix; 0.3.14 reports success to the second writer without
        writing). It is logged, never removed (a forced remove would delete the
        other writer's valid object and could tear a concurrent reader's
        load), and its result is the store's."""
        assert self._vbuf is not None
        if not self._vlock.acquire(blocking=False):
            self.stats.inc(f"verify_{op}_busy")
            return
        try:
            js = js[: self._vkeys]
            idx = [p.keys[c0 + j] for j in js]
            vb = self._vbuf.data_ptr()
            ref_addrs: list[list[int]] = []
            ref_sizes: list[list[int]] = []
            for v, i in enumerate(idx):
                a, s = P.reference_layout(all_sizes[i], vb + v * self._slot)
                ref_addrs.append(a)
                ref_sizes.append(s)
            ref = list(
                self._store.batch_get_into_multi_buffers(
                    [keys[i] for i in idx], ref_addrs, ref_sizes
                )
            )
            self.stats.inc(f"verify_{op}_ref_copies", sum(len(s) for s in ref_sizes))
            with (
                torch.accelerator.device_index(self._device.index),
                torch.cuda.stream(stream),
            ):
                for v, (j, i) in enumerate(zip(js, idx)):
                    if ref[v] < 0:
                        self.stats.inc(f"verify_{op}_miss")
                        continue
                    obj = int(p.obj_bytes[c0 + j])
                    row = self._vbuf[v * self._slot : v * self._slot + obj]
                    s_off = int(sa[j]) - self._pool.base
                    stage = self._stage[s_off : s_off + obj]
                    ok_a = torch.equal(stage, row)
                    rows = p.chunk(c0 + j, c0 + j + 1)
                    offs = p.part_off[rows].tolist()
                    addrs = p.part_addr[rows].tolist()
                    lens = p.part_len[rows].tolist()
                    if lens:
                        kv = torch.cat([self._view(a, n) for a, n in zip(addrs, lens)])
                        rp = torch.cat([row[o : o + n] for o, n in zip(offs, lens)])
                        ok_b = torch.equal(kv, rp)
                    else:
                        ok_b = True
                    if ok_a and ok_b:
                        self.stats.inc(f"verify_{op}_ok")
                        continue
                    self.stats.inc(
                        "verify_put_suspect" if op == "put" else "verify_get_fail"
                    )
                    bad = next(
                        (
                            t
                            for t, (a, o, n) in enumerate(zip(addrs, offs, lens))
                            if not torch.equal(self._view(a, n), row[o : o + n])
                        ),
                        None,
                    )
                    if op == "get":
                        res[j] = VERIFY_FAIL
                    logger.warning(
                        "%s verify %s MISMATCH key=%s object_vs_per_part=%s "
                        "parts_vs_per_part=%s first_bad_part=%s of %d (offset %s, "
                        "%s B); %s",
                        TAG,
                        op,
                        keys[i],
                        "equal" if ok_a else "DIFFER",
                        "equal" if ok_b else "DIFFER",
                        bad,
                        len(lens),
                        offs[bad] if bad is not None else "-",
                        lens[bad] if bad is not None else "-",
                        f"key failed (code {VERIFY_FAIL})"
                        if op == "get"
                        else "gathered_ok; possible duplicate put (another "
                        "writer's object); not removed (put_suspect)",
                    )
        finally:
            self._vlock.release()

    # ---- engagement ------------------------------------------------------
    def _account(
        self, op: str, t0: float, p: P.Plan, results: list[Any], chunks: int
    ) -> None:
        ms = (time.perf_counter() - t0) * 1e3
        self.stats.add(
            op,
            ms,
            p.why,
            calls=1,
            keys=len(results),
            coalesced=len(p.keys),
            stock=len(p.stock),
            failed=sum(1 for r in results if r is None or r < 0),
            copies=len(p.keys) + p.stock_parts,
            stock_copies=p.parts_total + p.stock_parts,
            kernel_parts=int(p.part_len.size),
            staged_bytes=int(p.obj_bytes.sum()),
            chunks=chunks,
        )
        self.stats.maybe_log(self)

    def line(
        self,
        c: dict[str, int],
        lat: dict[str, list[float]],
        why: dict[str, int],
        window: float,
    ) -> str:
        def g(k: str) -> int:
            return c.get(k, 0)

        def per(op: str, k: str) -> str:
            n = g(f"{op}_calls")
            return f"{g(f'{op}_{k}') / n:.1f}" if n else "-"

        parts = []
        for op, what in (("get", "load"), ("put", "put")):
            parts.append(
                f"{op}: calls={g(f'{op}_calls')} keys={g(f'{op}_keys')} "
                f"coalesced={g(f'{op}_coalesced')} stock={g(f'{op}_stock')} "
                f"failed={g(f'{op}_failed')} copies_per_{what}={per(op, 'copies')} "
                f"(per-part path {per(op, 'stock_copies')}) "
                f"kernel_parts={g(f'{op}_kernel_parts')} "
                f"staged_bytes={g(f'{op}_staged_bytes')} chunks={g(f'{op}_chunks')}; "
                f"{what}_ms {_pct(lat[op])}"
            )
        parts.append(
            f"staging: pool={self._pool.n * self._slot} B ({self._pool.n} x "
            f"{self._slot} B) peak_in_use={self._pool.take_peak() * self._slot} B "
            f"waits={self._pool.waits} quarantined={self._pool.quarantined} "
            f"released_early={self._pool.released_early}"
        )
        parts.append(
            "verify: "
            + " ".join(
                f"{op}_{k}={g(f'verify_{op}_{k}')}"
                for op in ("get", "put")
                for k in ("ok", "fail", "miss", "busy", "ref_copies")
            )
            + " "
            + " ".join(
                f"put_{k}={g(f'verify_put_{k}')}"
                for k in ("gather_ok", "gather_fail", "dup", "suspect")
            )
        )
        parts.append(
            "stock_why: "
            + (" ".join(f"{k}={v}" for k, v in sorted(why.items())) or "-")
            + f" group_ids={g('put_group_ids_stock')}"
        )
        return f"{TAG} window {window:.0f} s | " + " | ".join(parts)


def _registered_storages(worker: Any, kv_caches: dict[str, Any]) -> np.ndarray:
    """`[start, end)` of the KV cache storages register_kv_caches registered
    with the store (the layers of the store's KV cache groups), merged."""
    groups = getattr(worker, "_kv_cache_groups", None)
    names = {n for g in groups for n in g.layer_names} if groups else set(kv_caches)
    ranges = []
    for name, v in kv_caches.items():
        if name not in names:
            continue
        t = v if isinstance(v, torch.Tensor) else v[0]
        st = t.untyped_storage()
        ranges.append((st.data_ptr(), st.data_ptr() + st.nbytes()))
    return P.merge_ranges(ranges)


def _object_sizes(worker: Any) -> list[int]:
    """The object sizes this worker's store keys take: one block of each KV
    cache group's store layout (the sum of its parts)."""
    out: list[int] = []
    for db in getattr(worker, "token_dbs", []):
        bl = [int(b) for b in (getattr(db.store_layout, "block_len", None) or [])]
        out.append(sum(bl))
    return [s for s in out if s > 0]


def install(worker: Any, kv_caches: dict[str, Any]) -> CoalescingStore | None:
    """Put a CoalescingStore under the worker's transfer threads (see the module
    docstring). A no-op when VLLM_MOONCAKE_STORE_EGM_COALESCE is off or the
    worker transfers nothing (capacity-only); raises when a transferring worker
    cannot engage, so a run that asked for it never falls back to the per-part
    path silently."""
    gets, puts = P.mode()
    if not (gets or puts):
        return None
    if getattr(worker, "_capacity_only", False):
        logger.info(
            "%s not engaged: capacity-only store worker (no gets, no puts)", TAG
        )
        return None
    send = getattr(worker, "kv_send_thread", None)
    recv = list(getattr(worker, "kv_recv_threads", None) or [])
    threads = [t for t in (send, *recv) if t is not None]
    if not threads or not kv_caches:
        logger.warning("%s not engaged: no Mooncake transfer threads", TAG)
        return None
    sizes = _object_sizes(worker)
    if not sizes:
        raise RuntimeError(
            f"{TAG} {P.ENV} is set but the store layout has no block_len"
        )
    first = next(iter(kv_caches.values()))
    device = (first if isinstance(first, torch.Tensor) else first[0]).device
    store = worker.store
    slot = P.slot_bytes_for(sizes)
    n_slots = P.stage_bytes() // slot
    if n_slots < 1:
        raise RuntimeError(
            f"{TAG} {P.ENV_STAGE_MB}={P.stage_bytes() >> 20} MiB holds no {slot}-B slot"
        )
    vevery = P.verify_every()
    vkeys = P.verify_keys()
    stage = _alloc(n_slots * slot, device)
    vbuf = _alloc(vkeys * slot, device) if vevery else None
    rc = store.register_buffer(stage.data_ptr(), stage.numel())
    rcv = (
        store.register_buffer(vbuf.data_ptr(), vbuf.numel()) if vbuf is not None else 0
    )
    if rc != 0 or rcv != 0:
        # Fail fast: with the toggle set, the stock per-part path is the slow
        # path this flag exists to avoid.
        raise RuntimeError(
            f"{TAG} register_buffer of the staging pool returned {rc} "
            f"(verify buffer {rcv})"
        )
    proxy = CoalescingStore(
        store,
        device=device,
        stage=stage,
        slot=slot,
        chunk=P.chunk_keys(),
        ctas=P.scatter_ctas(),
        gets=gets,
        puts=puts,
        device_ranges=_registered_storages(worker, kv_caches),
        vbuf=vbuf,
        verify_every=vevery,
        verify_keys=vkeys,
        period=P.log_s(),
    )
    # Compile the kernel once here, not concurrently in 20 receive threads.
    base = stage.data_ptr()
    ev, _ = proxy._launch(
        np.asarray([[base], [base + P.SLOT_ALIGN], [64]], dtype=np.int64),
        proxy._stream(),
    )
    ev.synchronize()
    for t in threads:
        t.store = proxy
    # main routes the transfer threads' gets and puts through the worker's
    # MooncakeStoreService (#64363), not the threads' own store attribute.
    service = getattr(worker, "store_service", None)
    if service is not None:
        service.store = proxy
    worker._egm_coalesce = proxy
    hbm = stage.numel() + (vbuf.numel() if vbuf is not None else 0)
    logger.info(
        "%s engaged: gets=%s puts=%s on %s; staging %d B (%d slots x %d B; object "
        "sizes %s), chunk %d keys, kernel %d CTAs, HBM %d B (staging + verify "
        "%d B); device ranges %d; verify 1 in %s calls (%d keys); %d transfer "
        "threads; registered rc=%d",
        TAG,
        "on" if gets else "off",
        "on" if puts else "off",
        device,
        stage.numel(),
        n_slots,
        slot,
        sorted(set(sizes)),
        proxy._chunk,
        proxy._ctas,
        hbm,
        vbuf.numel() if vbuf is not None else 0,
        int(proxy._ranges.shape[0]),
        vevery or "-",
        vkeys if vevery else 0,
        len(threads),
        rc,
    )
    return proxy
