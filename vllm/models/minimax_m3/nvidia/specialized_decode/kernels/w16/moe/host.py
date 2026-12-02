# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the W16 MoE FFN (`moe/experts.cu`, entry
`mm3c.moe_ffn_q_row`).

A port of μLLM's `kernels/cake/moe_experts/kernel_row.cpp`
(`prepare_mm3c_moe_ffn_q_row`) to Python. One launch computes a sparse
layer's routed experts and the rank's shared expert for `R` = 4 verify rows:

    y [4 R, 6144] bf16, shared [R, 6144] bf16 =
        moe_ffn_q_row(xq [R, 9792] u8, xq_scale [R] f32, ids [R, 4] i32,
                      up_pages, down_pages, gs13, gs2,
                      shared_up_pages, shared_down_pages)

`xq`, `xq_scale` and `ids` come from the per-row route receive
(`comm/receive_route`, `mm3c.kcomm_receive_route_q_row`): each row's FC1
input quantized to NVFP4 with its own scale `s_t`, and its four experts. Row
`r * 4 + slot` of `y` is row `r`'s `slot`-th expert's output (unweighted: the
MoE all-reduce applies the routing weights). The pages and scales are
`weights.py`'s.

Kernel signature (Cake's physical parameter order):

    kernel_mm3_moe_ffn_q_row(
        bf16* Xn, int* Ids, u8* UpPages, u8* DownPages, float* Gs13,
        float* Gs2, bf16* Y, u64* Trace, u8* SharedUp, u8* SharedDown,
        bf16* Shared, float* XqScale, float a13, float a2, float g13,
        float g2)

`Xn` carries `xq` (the static build's name for the activation operand),
`Trace` is null (the release build never writes it) and the four scalars,
unread by the per-row build, are 1. Grid `9 (4 R + 1)` CTAs of 192 threads in
9-CTA clusters (the shared expert's cluster first, then one per (row, slot)),
209,920 bytes of dynamic shared memory, programmatic dependent launch (the
kernel waits on `griddepcontrol.wait` before it reads `ids`). A cluster of 9
is above the portable 8, so the function allows non-portable cluster sizes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .. import _launch
from .weights import (
    BANDS,
    EXPERTS,
    HIDDEN,
    PAGE_BYTES,
    SHARED_PAGE_BYTES,
    SHARED_STAGES,
    STAGES,
    TILES,
    ExpertPages,
    SharedPages,
)

BUILD = "moe/experts"
SYMBOL = "kernel_mm3_moe_ffn_q_row"
#: Verify rows of the W16 build (`kRows`; the launch order's `xq` is [4, 9792]).
ROWS = 4
TOP_K = 4
#: Bytes of one `xq` row (`kernels/cake/kcomm/route.py` XQ_ROW_BYTES).
XQ_ROW_BYTES = 9792
#: 3 gate/up tiles x 3 K splits per union expert.
CLUSTER = 9


def grid_ctas(rows: int) -> int:
    """The shared expert's cluster, then one cluster per (row, slot)."""
    return CLUSTER + CLUSTER * rows * TOP_K


def _check(t: torch.Tensor, name: str, shape, dtype, align: int = 16) -> None:
    if tuple(t.shape) != tuple(shape) or t.dtype != dtype:
        raise ValueError(
            f"moe_ffn_q_row {name}: {t.dtype} {tuple(t.shape)}, expected {dtype} "
            f"{tuple(shape)}"
        )
    if not t.is_contiguous():
        raise ValueError(f"moe_ffn_q_row {name} must be contiguous")
    if t.data_ptr() % align:
        raise ValueError(f"moe_ffn_q_row {name} must be {align}-byte aligned")


def _allow_non_portable_cluster(handle: _launch.KernelHandle) -> None:
    from cuda.bindings import driver as cu

    attr = cu.CUfunction_attribute
    (err,) = cu.cuFuncSetAttribute(
        handle.function, attr.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1
    )
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            f"cuFuncSetAttribute(non-portable cluster size) failed: {err}"
        )


@dataclass(frozen=True)
class MoeFfnPlan:
    """The build's launch record (`kernels.json`)."""

    block: int
    cluster: int
    shared_bytes: int

    @classmethod
    def of(cls, build: str) -> MoeFfnPlan:
        from .. import nvrtc

        launch = nvrtc.KernelBuild(build).spec["launch"]
        block = launch["block"]
        cluster = launch["cluster_dimensions"]
        if block[1:] != [1, 1] or cluster != [CLUSTER, 1, 1]:
            raise ValueError(f"{build}: unexpected block {block} / cluster {cluster}")
        if launch["kernel_symbol"] != SYMBOL or not launch["use_pdl"]:
            raise ValueError(f"{build}: unexpected launch record")
        return cls(block[0], cluster[0], launch["shared_memory_bytes"])


@dataclass
class MoeFfnQRow:
    """One sparse layer's bound MoE FFN: the build, the rank's pages."""

    experts: ExpertPages
    shared: SharedPages
    rows: int = ROWS
    plan: MoeFfnPlan = field(init=False)

    def __post_init__(self) -> None:
        if self.rows != ROWS:
            raise ValueError(f"the W16 build serves {ROWS} rows, not {self.rows}")
        ex, sh = self.experts, self.shared
        _check(
            ex.up_pages, "up_pages", (EXPERTS, TILES, STAGES, PAGE_BYTES), torch.uint8
        )
        _check(ex.down_pages, "down_pages", (EXPERTS, BANDS, PAGE_BYTES), torch.uint8)
        _check(ex.gs13, "gs13", (EXPERTS,), torch.float32)
        _check(ex.gs2, "gs2", (EXPERTS,), torch.float32)
        _check(
            sh.shared_up_pages,
            "shared_up_pages",
            (TILES, SHARED_STAGES, SHARED_PAGE_BYTES),
            torch.uint8,
        )
        _check(
            sh.shared_down_pages,
            "shared_down_pages",
            (BANDS, 2, SHARED_PAGE_BYTES),
            torch.uint8,
        )
        self.plan = MoeFfnPlan.of(BUILD)
        self._kernel = _launch.kernel(BUILD, SYMBOL, self.plan.shared_bytes)
        _allow_non_portable_cluster(self._kernel)

    def __call__(
        self,
        xq: torch.Tensor,
        xq_scale: torch.Tensor,
        ids: torch.Tensor,
        y: torch.Tensor,
        shared: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fill `y [4 R, 6144]` and `shared [R, 6144]`; every tensor is
        preallocated (fixed addresses under CUDA graph capture)."""
        r = self.rows
        _check(xq, "xq", (r, XQ_ROW_BYTES), torch.uint8)
        _check(xq_scale, "xq_scale", (r,), torch.float32)
        _check(ids, "ids", (r, TOP_K), torch.int32)
        _check(y, "y", (r * TOP_K, HIDDEN), torch.bfloat16)
        _check(shared, "shared", (r, HIDDEN), torch.bfloat16)
        ex, sh = self.experts, self.shared
        _launch.launch(
            self._kernel,
            grid=grid_ctas(r),
            block=self.plan.block,
            args=[
                _launch.ptr(xq),
                _launch.ptr(ids),
                _launch.ptr(ex.up_pages),
                _launch.ptr(ex.down_pages),
                _launch.ptr(ex.gs13),
                _launch.ptr(ex.gs2),
                _launch.ptr(y),
                _launch.ptr(None),  # Trace
                _launch.ptr(sh.shared_up_pages),
                _launch.ptr(sh.shared_down_pages),
                _launch.ptr(shared),
                _launch.ptr(xq_scale),
                _launch.f32(1.0),  # a13
                _launch.f32(1.0),  # a2
                _launch.f32(1.0),  # g13
                _launch.f32(1.0),  # g2
            ],
            shared_memory_bytes=self.plan.shared_bytes,
            cluster=self.plan.cluster,
        )
        return y, shared


__all__ = ["BUILD", "MoeFfnPlan", "MoeFfnQRow", "ROWS", "SYMBOL", "grid_ctas"]
