# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the W16 token sampler (`token_sampler.cu`, Cake).

A port of μLLM's `kernels/token_sampler/kernel.cpp` (`Launch`,
`prepare_mm3_token_sample`) to Python. `mm3.token_sample` reduces each verify
row's fp32 logit shard (`lm_head/lm_head.cu`'s output, 12,504 valid columns of
12,512 per rank) to one `rowstats` row with vLLM's exact full-vocabulary top-p
sampling, exchanging a few tagged records per row with every rank through the
`sampler` slice of the step's mailbox arena (`_buffers.SAMPLER`):

    rowstats[r] = [argmax, winner_full, winner_excl, p_draft (fp32 bits),
                   kept_count, flags, 0, 0]

(μLLM's `kernels/token_sampler/reference.py` defines every word; the commit,
`control/host.py`, reads them).

Kernel signature (Cake's physical parameter order):

    kernel_mm3_token_sample(float* Logits, int* Control, int* TokenLog,
        int* Sampling, unsigned int* State, int* RowStats, int peer_rank,
        const LoomParamArray<unsigned long long, 16> peers)

`peers` is every rank's base of its `sampler` slice, in TP rank order, by value
(16 x u64). Grid `rows` (one CTA per verify row), block and dynamic shared
memory from `kernels.json` (1,024 threads, 167,040 B), PDL on.

Inputs read before the grid-dependency wait (complete when the kernel
launches, i.e. written two or more launches earlier): `State` word 0 (the
launch counter), `Sampling` words 0, 1 and 5 (temperature, top-p, top-k),
`Control` word 0 (the committed length `p`) and `TokenLog[p + r + 1]` (row r's
draft, rows 0..2). The last CTA of a launch advances `State[0]` (wrapping
before 0xFFFFFFFE) and clears `State[1]`.

`State` is the sampler's own [2] words, zeroed once and never written by the
host: the mailbox tags are `State[0] + 1` and the parity `State[0] % 2`, so
every rank must launch the sampler the same number of times. It is not the
shared O-TAG epoch (`_buffers.TOKEN_SAMPLE_STATE`), which vLLM's step start
already advances once per step: advancing it twice would break the sampler's
parity alternation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .. import _launch, nvrtc
from .._buffers import CONTROL_WORDS, ROWS, SAMPLER, WORLD
from ..gemv.host import _check

BUILD = "sampler/token_sampler"
SYMBOL = "kernel_mm3_token_sample"
#: Valid and padded vocabulary rows of one rank's logits (200,064 / 16).
VOCAB_VALID = 12504
VOCAB_PADDED = 12512
#: Candidates per rank and row of the sampled path (the build's).
CANDIDATES = 256
#: int32 words of one `rowstats` row, of `sampling`, of the state.
ROWSTATS_WORDS = 8
SAMPLING_WORDS = 8
STATE_WORDS = 2
#: `rowstats` word indices and flags (μLLM `reference.py`).
ARGMAX, WINNER_FULL, WINNER_EXCL, P_DRAFT, KEPT_COUNT, FLAGS = range(6)
FLAG_FALLBACK = 1
FLAG_EMPTY_RESIDUAL = 2
FLAG_UNSUPPORTED = 4
#: Bytes of one rank's `sampler` slice (`_buffers.SAMPLER`).
SLICE_BYTES = SAMPLER.nbytes


@dataclass(frozen=True)
class SamplerLaunch:
    """The build's recorded launch configuration (`kernels.json`)."""

    block: int
    shared_bytes: int
    parameters: tuple[str, ...]

    @classmethod
    def of(cls, build: str = BUILD) -> SamplerLaunch:
        spec = nvrtc.KernelBuild(build).spec["launch"]
        block = tuple(int(b) for b in spec["block"])
        if block[1:] != (1, 1) or spec.get("cluster_dimensions"):
            raise ValueError(f"{build}: unexpected launch {spec['block']}")
        return cls(
            block[0],
            int(spec["shared_memory_bytes"]),
            tuple(p["name"] for p in spec["parameters"]),
        )


class TokenSample:
    """One rank's bound `mm3.token_sample`: its peer table, rank and state.

    `peers` are every rank's `sampler` slice bases in TP rank order (the lo
    arena's, `W16Buffers.peers("lo", "sampler")`); `state` is int32 [2],
    zeroed once (the sampler's own launch counter and CTA arrivals)."""

    def __init__(self, peers: Sequence[int], rank: int, state: torch.Tensor) -> None:
        peers = tuple(int(p) for p in peers)
        if len(peers) != WORLD:
            raise ValueError(f"{len(peers)} sampler slice bases, expected {WORLD}")
        if any(p == 0 or p % 128 for p in peers):
            raise ValueError(
                "every sampler slice base must be non-null and 128-byte aligned"
            )
        if not 0 <= rank < WORLD:
            raise ValueError(f"rank {rank} outside [0, {WORLD})")
        _check(state, "state", (STATE_WORDS,), torch.int32)
        self.peers, self.rank, self.state = peers, rank, state
        self.spec = SamplerLaunch.of()
        expected = (
            "Logits",
            "Control",
            "TokenLog",
            "Sampling",
            "State",
            "RowStats",
            "peer_rank",
            "peers",
        )
        if self.spec.parameters != expected:
            raise ValueError(
                f"{BUILD}: parameters {self.spec.parameters}, expected {expected}"
            )
        self._kernel = _launch.kernel(BUILD, SYMBOL, self.spec.shared_bytes)

    def load(self) -> TokenSample:
        """Compile (NVRTC) and load the kernel now (at build, outside capture)."""
        _ = self._kernel.function
        return self

    def __call__(
        self,
        logits: torch.Tensor,
        control: torch.Tensor,
        token_log: torch.Tensor,
        sampling: torch.Tensor,
        rowstats: torch.Tensor,
    ) -> torch.Tensor:
        """`rowstats` [ROWS, 8] int32 of `logits` [ROWS, VOCAB_PADDED] fp32;
        every tensor preallocated (fixed addresses under capture)."""
        _check(logits, "logits", (ROWS, VOCAB_PADDED), torch.float32)
        _check(control, "control", (CONTROL_WORDS,), torch.int32)
        if token_log.dtype != torch.int32 or token_log.dim() != 1:
            raise ValueError(f"token_log: {token_log.dtype} {tuple(token_log.shape)}")
        if token_log.shape[0] <= ROWS or not token_log.is_contiguous():
            raise ValueError(
                "token_log must be a contiguous int32 vector of > rows entries"
            )
        _check(sampling, "sampling", (SAMPLING_WORDS,), torch.int32)
        _check(rowstats, "rowstats", (ROWS, ROWSTATS_WORDS), torch.int32)
        _launch.launch(
            self._kernel,
            grid=ROWS,
            block=self.spec.block,
            args=[
                _launch.ptr(logits),
                _launch.ptr(control),
                _launch.ptr(token_log),
                _launch.ptr(sampling),
                _launch.ptr(self.state),
                _launch.ptr(rowstats),
                _launch.i32(self.rank),
                _launch.u64_array(self.peers),
            ],
            shared_memory_bytes=self.spec.shared_bytes,
            pdl=True,
        )
        return rowstats


__all__ = [
    "ARGMAX",
    "BUILD",
    "CANDIDATES",
    "FLAGS",
    "KEPT_COUNT",
    "P_DRAFT",
    "ROWSTATS_WORDS",
    "SAMPLING_WORDS",
    "STATE_WORDS",
    "SYMBOL",
    "SamplerLaunch",
    "TokenSample",
    "VOCAB_PADDED",
    "VOCAB_VALID",
    "WINNER_EXCL",
    "WINNER_FULL",
]
