# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the W16 Lamport all-reduce + Gemma RMSNorm
(`lamport.cu`).

A port of μLLM's `kernels/lamport/kernel.cpp` (`DenseLaunch`, `MoeLaunch`,
`FromArena`) to Python, for the two entries the W16 decode step launches:

- `mm3.allreduce_gemma` (`mm3_allreduce_gemma`): after each dense MLP and in
  the DSpark draft,

      residual' = bf16(AR(partial) + residual)
      normed    = bf16(rmsnorm(residual') * gamma)

- `mm3.allreduce_moe_gemma` (`mm3_allreduce_moe_gemma`): after each routed
  MoE layer, the rank's partial being
  `bf16(sum_k weights[r, k] * y[r * top_k + k] + shared[r])`.

Kernel signatures:

    mm3_allreduce_gemma(const bf16* partial, const bf16* residual,
        const float* gamma, bf16* residual_out, bf16* normed, float* sum_out,
        const PeerBases<16> peers, unsigned long long local, int rank,
        int buffer)
    mm3_allreduce_moe_gemma(const bf16* y, const float* route_weights,
        const bf16* shared, const bf16* residual, const float* gamma,
        bf16* residual_out, bf16* normed, float* sum_out,
        const PeerBases<16> peers, unsigned long long local, int rank,
        int buffer, int top_k)

`PeerBases<16>` is 16 by-value u64 words: every rank's base of its `ar`
mailbox slice in TP rank order (`_buffers.AR`); `local` is `peers[rank]`,
passed separately so the kernel never indexes the table at run time.

Grid `(8, rows)`: one 8-CTA cluster per row (cluster `(8, 1, 1)` set at
launch; the kernel has no `__cluster_dims__`), `width / 64` = 96 threads per
CTA, no dynamic shared memory, PDL on. `sum_out` is the `_tap` entries' fp32
sum and null in the served step.

Each exchange takes a static mailbox `buffer` (0, 1 or 2) such that two
consecutive exchanges on one `ar` slice (across kernels, replays and graphs
sharing the slice) never use the same buffer: `_buffers.ExchangeSchedule`.
A wrong buffer, a non-zero mailbox at start, or a rank that skips a launch
hangs all 16 GPUs in the poll loop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from .. import _launch
from ..gemv.host import _check

BUILD = "allreduce/lamport"
SYMBOL_DENSE = "mm3_allreduce_gemma"
SYMBOL_MOE = "mm3_allreduce_moe_gemma"
CLUSTER = 8  # mm3::kNormCluster: one 8-CTA cluster per row
MAX_TOP_K = 8  # kMaxTopK of lamport.cu


@dataclass(frozen=True)
class LamportPlan:
    """The build's shape defines and its launch geometry."""

    world: int
    width: int
    rows: int
    buffers: int

    @classmethod
    def of(cls, build: str = BUILD) -> LamportPlan:
        d = _launch.defines(build)
        return cls(d["MM3_WORLD"], d["MM3_WIDTH"], d["MM3_ROWS"], d["MM3_BUFFERS"])

    @property
    def threads(self) -> int:
        return self.width // (8 * CLUSTER)

    @property
    def grid(self) -> tuple[int, int, int]:
        return (CLUSTER, self.rows, 1)

    @property
    def slice_bytes(self) -> int:
        """Bytes of one rank's `ar` slice: [buffer][source][row][record]."""
        return self.buffers * self.world * self.rows * self.width * 2


@dataclass
class LamportAllReduce:
    """Both all-reduce entries bound to one `ar` slice.

    `peer_bases[r]` is rank `r`'s base address of the slice (TP rank order,
    `PeerBuffer.peer_ptrs`); `rank` is this rank's position in it.
    """

    peer_bases: Sequence[int]
    rank: int
    plan: LamportPlan = field(init=False)

    def __post_init__(self) -> None:
        p = self.plan = LamportPlan.of()
        bases = [int(b) for b in self.peer_bases]
        if len(bases) != p.world:
            raise ValueError(
                f"{len(bases)} peer bases; the build exchanges over {p.world}"
            )
        if not 0 <= self.rank < p.world:
            raise ValueError(f"rank {self.rank} outside [0, {p.world})")
        if any(b == 0 or b % 16 for b in bases):
            raise ValueError("`ar` slice bases must be non-null and 16-byte aligned")
        self.peer_bases = tuple(bases)
        self._peers = _launch.u64_array(bases)
        self._local = bases[self.rank]
        self._dense = _launch.kernel(BUILD, SYMBOL_DENSE)
        self._moe = _launch.kernel(BUILD, SYMBOL_MOE)

    @classmethod
    def from_buffer(cls, ar) -> LamportAllReduce:
        """Bind to a `_comm.PeerBuffer` holding the `ar` slice (at least
        `plan.slice_bytes`)."""
        plan = LamportPlan.of()
        if ar.nbytes < plan.slice_bytes:
            raise ValueError(
                f"{ar.name}: {ar.nbytes} B, the `ar` slice needs {plan.slice_bytes}"
            )
        return cls(ar.peer_ptrs, ar.rank)

    def _buffer(self, buffer: int) -> int:
        if not 0 <= buffer < self.plan.buffers:
            raise ValueError(f"buffer {buffer} outside [0, {self.plan.buffers})")
        return buffer

    def _common(self, residual, gamma, residual_out, normed, sum_out) -> None:
        p = self.plan
        _check(residual, "residual", (p.rows, p.width), torch.bfloat16)
        _check(gamma, "gamma", (p.width,), torch.float32)
        _check(residual_out, "residual_out", (p.rows, p.width), torch.bfloat16)
        _check(normed, "normed", (p.rows, p.width), torch.bfloat16)
        if sum_out is not None:
            _check(sum_out, "sum", (p.rows, p.width), torch.float32)

    def gemma(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        residual_out: torch.Tensor,
        normed: torch.Tensor,
        *,
        buffer: int,
        sum_out: torch.Tensor | None = None,
    ) -> None:
        """`mm3.allreduce_gemma` (`kernel.cpp` `DenseLaunch`)."""
        p = self.plan
        _check(partial, "partial", (p.rows, p.width), torch.bfloat16)
        self._common(residual, gamma, residual_out, normed, sum_out)
        _launch.launch(
            self._dense,
            grid=p.grid,
            block=p.threads,
            args=[
                _launch.ptr(partial),
                _launch.ptr(residual),
                _launch.ptr(gamma),
                _launch.ptr(residual_out),
                _launch.ptr(normed),
                _launch.ptr(sum_out),
                self._peers,
                _launch.u64(self._local),
                _launch.i32(self.rank),
                _launch.i32(self._buffer(buffer)),
            ],
            cluster=CLUSTER,
        )

    def moe_gemma(
        self,
        y: torch.Tensor,
        weights: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        residual_out: torch.Tensor,
        normed: torch.Tensor,
        *,
        buffer: int,
        sum_out: torch.Tensor | None = None,
    ) -> None:
        """`mm3.allreduce_moe_gemma` (`kernel.cpp` `MoeLaunch`); `top_k` is
        `weights.shape[1]` (4 for M3.1)."""
        p = self.plan
        if weights.dim() != 2 or not 1 <= weights.shape[1] <= MAX_TOP_K:
            raise ValueError(f"weights must be [rows, top_k <= {MAX_TOP_K}]")
        top_k = int(weights.shape[1])
        _check(weights, "weights", (p.rows, top_k), torch.float32, align=4)
        _check(y, "y", (p.rows * top_k, p.width), torch.bfloat16)
        _check(shared, "shared", (p.rows, p.width), torch.bfloat16)
        self._common(residual, gamma, residual_out, normed, sum_out)
        _launch.launch(
            self._moe,
            grid=p.grid,
            block=p.threads,
            args=[
                _launch.ptr(y),
                _launch.ptr(weights),
                _launch.ptr(shared),
                _launch.ptr(residual),
                _launch.ptr(gamma),
                _launch.ptr(residual_out),
                _launch.ptr(normed),
                _launch.ptr(sum_out),
                self._peers,
                _launch.u64(self._local),
                _launch.i32(self.rank),
                _launch.i32(self._buffer(buffer)),
                _launch.i32(top_k),
            ],
            cluster=CLUSTER,
        )


__all__ = ["BUILD", "LamportAllReduce", "LamportPlan"]
