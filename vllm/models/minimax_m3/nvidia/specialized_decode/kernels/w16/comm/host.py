# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the W16 cross-GPU receive heads (`receive.cu`,
`receive_route.cu`).

The attention back (K-ATT-B, `attention/back*.cu`) publishes its o_proj
partial from its epilogue straight into slot `[buffer][rank]` of every rank's
`ar` mailbox slice (and, in the routed layers, its fp32 router record into
every rank's `route` slice). These kernels receive that exchange on each
rank: poll the 16 sources of their own slice, clear each slot as it is read,
add in rank order, add the residual and apply the Gemma RMSNorm, bit for bit
as `mm3.allreduce_gemma` would.

A port of μLLM's `kernels/cake/kcomm/receive.cpp` and
`receive_route_q_row.cpp` (`Launch`, `prepare_*`) to Python:

- `mm3c.kcomm_receive` (layers 0-2, dense MLP):

      kernel_mm3c_kcomm_receive(u32* Residual, float* Gamma,
          u32* ResidualOut, u32* Normed, float* Sum,
          unsigned long long local, int buffer, int tap)

- `mm3c.kcomm_receive_route_q_row` (layers 3-59, routed MoE): also sums the
  16 router records, selects the top-4 experts and quantizes the normed rows
  for the experts (`xq`: per row 3,072 B NVFP4 codes, 384 B E4M3 scales,
  6,144 B MXFP8 codes, 192 B E8M0 scales; `xq_scale`: the per-row FC1
  scale):

      kernel_mm3c_kcomm_receive_route_q_row(u32* Residual, float* Gamma,
          float* Bias, u32* ResidualOut, u32* Normed, float* Sum, int* Ids,
          u32* Weights, u32* XqWords, uint8_t* XqBytes, float* XqScale,
          unsigned long long local, unsigned long long route_local,
          int buffer, int tap)

  `XqWords` and `XqBytes` are the same `xq` buffer (its u32 and u8 views).

`local` is this rank's own `ar` slice and `route_local` its own `route`
slice (`_buffers.AR`, `_buffers.ROUTE`): the receive only reads and clears
local memory, so it needs no peer table. μLLM's operator also takes a `token`
input (the publisher's `sel`) that carries the graph edge only; it is not a
kernel argument. `Sum` is always passed (written only when `tap` is 1).

Grid `(8, rows)`: one 8-CTA cluster per row (`__cluster_dims__(8, 1, 1)` is
in the cubin; μLLM also passes it at launch), block and dynamic shared memory
from `kernels.json` (96 threads / 1,152 B and 128 threads / 1,280 B), PDL on.
`Residual`, `Gamma` (and `Bias`) are read before the grid-dependency wait, so
they must be complete when the kernel launches (written two or more kernels
earlier, or before the graph). `buffer` must be the publishing K-ATT-B's
`publish_buffer` (`_buffers.ExchangeSchedule`); exactly one receive may read
each exchange on a rank, since it clears what it reads.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .. import _launch, nvrtc
from ..gemv.host import _check

RECEIVE = "comm/receive"
RECEIVE_ROUTE = "comm/receive_route"
SYMBOL_RECEIVE = "kernel_mm3c_kcomm_receive"
SYMBOL_RECEIVE_ROUTE = "kernel_mm3c_kcomm_receive_route_q_row"
WORLD = 16
ROWS = 4
WIDTH = 6144
BUFFERS = 3
EXPERTS = 128
TOP_K = 4
XQ_ROW_BYTES = 9792
#: Bytes of one rank's `ar` slice (`receive.cpp` kSliceBytes) and `route`
#: slice (`receive_route_q_row.cpp` kRouteBytes).
AR_SLICE_BYTES = BUFFERS * WORLD * ROWS * WIDTH * 2
ROUTE_SLICE_BYTES = BUFFERS * WORLD * ROWS * EXPERTS * 4


@dataclass(frozen=True)
class CakeLaunch:
    """A Cake build's recorded launch configuration (`kernels.json`)."""

    block: tuple[int, int, int]
    cluster: tuple[int, int, int]
    shared_bytes: int

    @classmethod
    def of(cls, build: str) -> CakeLaunch:
        spec = nvrtc.KernelBuild(build).spec["launch"]
        return cls(
            tuple(spec["block"]),
            tuple(spec["cluster_dimensions"]),
            int(spec["shared_memory_bytes"]),
        )

    @property
    def grid(self) -> tuple[int, int, int]:
        return (self.cluster[0], ROWS, 1)


def _local(address: int, name: str) -> int:
    address = int(address)
    if address == 0 or address % 128:
        raise ValueError(f"{name} must be a non-null, 128-byte aligned slice base")
    return address


def _scalars(buffer: int, tap: int) -> tuple[int, int]:
    if not 0 <= buffer < BUFFERS:
        raise ValueError(f"buffer {buffer} outside [0, {BUFFERS})")
    if tap not in (0, 1):
        raise ValueError("tap must be 0 or 1")
    return buffer, tap


def _rows(residual, gamma, residual_out, normed, sum_out) -> None:
    _check(residual, "residual", (ROWS, WIDTH), torch.bfloat16)
    _check(gamma, "gamma", (WIDTH,), torch.float32)
    _check(residual_out, "residual_out", (ROWS, WIDTH), torch.bfloat16)
    _check(normed, "normed", (ROWS, WIDTH), torch.bfloat16)
    _check(sum_out, "sum", (ROWS, WIDTH), torch.float32)


class KcommReceive:
    """`mm3c.kcomm_receive` bound to this rank's `ar` slice."""

    def __init__(self, ar_local: int) -> None:
        self.ar_local = _local(ar_local, "ar_local")
        self.config = CakeLaunch.of(RECEIVE)
        self._kernel = _launch.kernel(RECEIVE, SYMBOL_RECEIVE, self.config.shared_bytes)

    @classmethod
    def from_buffer(cls, ar) -> KcommReceive:
        """Bind to a `_comm.PeerBuffer` holding the `ar` slice."""
        if ar.nbytes < AR_SLICE_BYTES:
            raise ValueError(f"{ar.name}: {ar.nbytes} B < {AR_SLICE_BYTES}")
        return cls(ar.peer_ptrs[ar.rank])

    def __call__(
        self,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        residual_out: torch.Tensor,
        normed: torch.Tensor,
        sum_out: torch.Tensor,
        *,
        buffer: int,
        tap: int = 0,
    ) -> None:
        buffer, tap = _scalars(buffer, tap)
        _rows(residual, gamma, residual_out, normed, sum_out)
        c = self.config
        _launch.launch(
            self._kernel,
            grid=c.grid,
            block=c.block,
            args=[
                _launch.ptr(residual),
                _launch.ptr(gamma),
                _launch.ptr(residual_out),
                _launch.ptr(normed),
                _launch.ptr(sum_out),
                _launch.u64(self.ar_local),
                _launch.i32(buffer),
                _launch.i32(tap),
            ],
            shared_memory_bytes=c.shared_bytes,
            cluster=c.cluster,
        )


class KcommReceiveRouteQRow:
    """`mm3c.kcomm_receive_route_q_row` bound to this rank's `ar` and
    `route` slices."""

    def __init__(self, ar_local: int, route_local: int) -> None:
        self.ar_local = _local(ar_local, "ar_local")
        self.route_local = _local(route_local, "route_local")
        self.config = CakeLaunch.of(RECEIVE_ROUTE)
        self._kernel = _launch.kernel(
            RECEIVE_ROUTE, SYMBOL_RECEIVE_ROUTE, self.config.shared_bytes
        )

    @classmethod
    def from_buffers(cls, ar, route) -> KcommReceiveRouteQRow:
        """Bind to the `_comm.PeerBuffer`s of the `ar` and `route` slices."""
        if ar.nbytes < AR_SLICE_BYTES or route.nbytes < ROUTE_SLICE_BYTES:
            raise ValueError("the `ar` or `route` slice is too small")
        return cls(ar.peer_ptrs[ar.rank], route.peer_ptrs[route.rank])

    def __call__(
        self,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        bias: torch.Tensor,
        residual_out: torch.Tensor,
        normed: torch.Tensor,
        sum_out: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        xq: torch.Tensor,
        xq_scale: torch.Tensor,
        *,
        buffer: int,
        tap: int = 0,
    ) -> None:
        buffer, tap = _scalars(buffer, tap)
        _rows(residual, gamma, residual_out, normed, sum_out)
        _check(bias, "bias", (EXPERTS,), torch.float32)
        _check(ids, "ids", (ROWS, TOP_K), torch.int32)
        _check(weights, "weights", (ROWS, TOP_K), torch.float32)
        _check(xq, "xq", (ROWS, XQ_ROW_BYTES), torch.uint8)
        _check(xq_scale, "xq_scale", (ROWS,), torch.float32)
        c = self.config
        _launch.launch(
            self._kernel,
            grid=c.grid,
            block=c.block,
            args=[
                _launch.ptr(residual),
                _launch.ptr(gamma),
                _launch.ptr(bias),
                _launch.ptr(residual_out),
                _launch.ptr(normed),
                _launch.ptr(sum_out),
                _launch.ptr(ids),
                _launch.ptr(weights),
                _launch.ptr(xq),  # XqWords
                _launch.ptr(xq),  # XqBytes: the same buffer
                _launch.ptr(xq_scale),
                _launch.u64(self.ar_local),
                _launch.u64(self.route_local),
                _launch.i32(buffer),
                _launch.i32(tap),
            ],
            shared_memory_bytes=c.shared_bytes,
            cluster=c.cluster,
        )


__all__ = [
    "AR_SLICE_BYTES",
    "CakeLaunch",
    "KcommReceive",
    "KcommReceiveRouteQRow",
    "RECEIVE",
    "RECEIVE_ROUTE",
    "ROUTE_SLICE_BYTES",
]
