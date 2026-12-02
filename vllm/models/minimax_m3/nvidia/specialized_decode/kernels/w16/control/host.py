# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the W16 cycle commit (`cycle_control.cu`,
`mm3_cycle_commit`).

A port of μLLM's `kernels/cycle_control/kernel.cpp`
(`prepare_mm3_cycle_commit`) to Python. One warp decides, on the device and
identically on every rank, how many of the step's drafts are accepted (`A`,
vLLM's rule, with vLLM's sampling random numbers from `vllm_random.h`) and
which token follows them, from the token sampler's `rowstats`:

- synthetic mode: draft `i` is accepted while `u < accept_rates[i]`,
  `u = Rand32(seed, p + i)` (vLLM's conditional synthetic rates);
- real mode: greedy (temperature 0) accepts while the draft equals the row's
  argmax; sampled accepts while `u < p_draft`;
- the token after them: the argmax (greedy), `winner_excl` of the first
  rejected row, or `winner_full` of the last row when all drafts are accepted.

It advances `control` (word 0 = p + A + 1, ...), `token_log`, `argmax_log` and
`counters`, and writes `draft_in` [4] (j < A: the accepted drafts, else the
token), `sel` [1] (A) and `pos1..pos3` [16].

Kernel signature:

    mm3_cycle_commit(const int32_t* rowstats, int32_t* control,
        int32_t* token_log, int32_t* argmax_log, const int32_t* sampling,
        const float* accept_rates, int32_t* counters, int32_t* draft_in,
        int32_t* sel, int32_t* pos1, int32_t* pos2, int32_t* pos3,
        int capacity)

Grid 1, block 32, PDL; every input is read after the grid-dependency wait.
It traps (a dead CUDA context) on `p < 0 or p >= capacity - rows`, a sampler
row flagged UNSUPPORTED, a mode other than real/synthetic, or a negative or
NaN temperature: the logs need slack past the longest position, and the
`sampling` words must be valid (`sampling_words`).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import torch

from .. import _launch
from .._buffers import CONTROL_WORDS, ROWS
from ..gemv.host import _check

BUILD = "control/cycle_control"
SYMBOL_COMMIT = "mm3_cycle_commit"
THREADS = 32


@dataclass(frozen=True)
class CommitWords:
    """The build's word layout (`kernels.json` defines of `control/cycle_control`)."""

    rows: int
    sampling_words: int
    counter_words: int
    rowstat_words: int
    position_words: int
    temperature: int
    top_p: int
    seed_lo: int
    seed_hi: int
    mode: int
    top_k: int
    mode_real: int
    mode_synthetic: int

    @classmethod
    def of(cls, build: str = BUILD) -> CommitWords:
        d = _launch.defines(build)
        return cls(
            rows=d["MM3_ROWS"],
            sampling_words=d["MM3_SAMPLING_WORDS"],
            counter_words=d["MM3_COUNTER_WORDS"],
            rowstat_words=d["MM3_ROWSTAT_WORDS"],
            position_words=d["MM3_POSITION_WORDS"],
            temperature=d["MM3_SW_TEMPERATURE_BITS"],
            top_p=d["MM3_SW_TOP_P_BITS"],
            seed_lo=d["MM3_SW_SEED_LO"],
            seed_hi=d["MM3_SW_SEED_HI"],
            mode=d["MM3_SW_MODE"],
            top_k=d["MM3_SW_TOP_K"],
            mode_real=d["MM3_MODE_REAL"],
            mode_synthetic=d["MM3_MODE_SYNTHETIC"],
        )


def _f32_bits(value: float) -> int:
    return struct.unpack("<i", struct.pack("<f", value))[0]


def sampling_words(
    temperature: float, top_p: float, seed: int, synthetic: bool
) -> list[int]:
    """The int32 `sampling` words the sampler and the commit read, sanitized so
    that neither marks the row unsupported nor traps: a temperature that is
    not a finite non-negative number becomes 0 (greedy), a top-p outside
    (0, 1] becomes 1, top-k is always 0 (no top-k), the seed is taken as its
    64-bit two's complement."""
    w = CommitWords.of()
    t = float(temperature)
    if not math.isfinite(t) or t < 0.0:
        t = 0.0
    p = float(top_p)
    if not (math.isfinite(p) and 0.0 < p <= 1.0):
        p = 1.0
    seed64 = int(seed) & 0xFFFFFFFFFFFFFFFF
    words = [0] * w.sampling_words
    words[w.temperature] = _f32_bits(t)
    words[w.top_p] = _f32_bits(p)
    words[w.seed_lo] = struct.unpack("<i", struct.pack("<I", seed64 & 0xFFFFFFFF))[0]
    words[w.seed_hi] = struct.unpack("<i", struct.pack("<I", seed64 >> 32))[0]
    words[w.mode] = w.mode_synthetic if synthetic else w.mode_real
    words[w.top_k] = 0
    return words


class CycleCommit:
    """`mm3_cycle_commit` bound to this rank's decode state: `control` int32
    [16], `token_log` and `argmax_log` int32 [capacity], `sampling` int32 [8],
    `accept_rates` fp32 [rows - 1], `counters` int32 [16]."""

    def __init__(
        self,
        control: torch.Tensor,
        token_log: torch.Tensor,
        argmax_log: torch.Tensor,
        sampling: torch.Tensor,
        accept_rates: torch.Tensor,
        counters: torch.Tensor,
    ) -> None:
        self.words = w = CommitWords.of()
        if w.rows != ROWS:
            raise ValueError(f"{BUILD} is built for {w.rows} rows, the step has {ROWS}")
        _check(control, "control", (CONTROL_WORDS,), torch.int32)
        for name, log in (("token_log", token_log), ("argmax_log", argmax_log)):
            if log.dtype != torch.int32 or log.dim() != 1 or not log.is_contiguous():
                raise ValueError(f"{name}: {log.dtype} {tuple(log.shape)}")
            if not 0 < log.shape[0] < 2**31:
                raise ValueError(f"{name} capacity {log.shape[0]} out of range")
        _check(sampling, "sampling", (w.sampling_words,), torch.int32)
        _check(accept_rates, "accept_rates", (ROWS - 1,), torch.float32)
        _check(counters, "counters", (w.counter_words,), torch.int32)
        self.control, self.token_log, self.argmax_log = control, token_log, argmax_log
        self.sampling, self.accept_rates, self.counters = (
            sampling,
            accept_rates,
            counters,
        )
        self.capacity = int(min(token_log.shape[0], argmax_log.shape[0]))
        self._kernel = _launch.kernel(BUILD, SYMBOL_COMMIT)

    def load(self) -> CycleCommit:
        """Compile (NVRTC) and load the kernel now (at build, outside capture)."""
        _ = self._kernel.function
        return self

    def __call__(
        self,
        rowstats: torch.Tensor,
        draft_in: torch.Tensor,
        sel: torch.Tensor,
        pos1: torch.Tensor,
        pos2: torch.Tensor,
        pos3: torch.Tensor,
    ) -> None:
        """Commit the step from `rowstats` [rows, 8] int32 into this rank's
        state and the results (int32 `draft_in` [rows], `sel` [1],
        `pos1..pos3` [16]); every tensor preallocated."""
        w = self.words
        _check(rowstats, "rowstats", (ROWS, w.rowstat_words), torch.int32)
        _check(draft_in, "draft_in", (ROWS,), torch.int32)
        _check(sel, "sel", (1,), torch.int32)
        for name, t in (("pos1", pos1), ("pos2", pos2), ("pos3", pos3)):
            _check(t, name, (w.position_words,), torch.int32)
        _launch.launch(
            self._kernel,
            grid=1,
            block=THREADS,
            args=[
                _launch.ptr(rowstats),
                _launch.ptr(self.control),
                _launch.ptr(self.token_log),
                _launch.ptr(self.argmax_log),
                _launch.ptr(self.sampling),
                _launch.ptr(self.accept_rates),
                _launch.ptr(self.counters),
                _launch.ptr(draft_in),
                _launch.ptr(sel),
                _launch.ptr(pos1),
                _launch.ptr(pos2),
                _launch.ptr(pos3),
                _launch.i32(self.capacity),
            ],
            pdl=True,
        )


__all__ = ["BUILD", "CommitWords", "CycleCommit", "SYMBOL_COMMIT", "sampling_words"]
