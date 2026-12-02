# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the W16 BF16 GEMV (`bf16_gemv.cu`, DSpark's `fc`).

A port of μLLM's `kernels/bf16_gemv/kernel.cpp` (`GemvLaunch`,
`prepare_mm3_bf16_gemv`) to Python:

    y [rows, N] bf16 = x [rows, K] bf16 @ w [N, K]^T bf16 (fp32 sums)

Kernel signature (`mm3_bf16_gemv`):

    (const __nv_bfloat16* xa, const __nv_bfloat16* xb,
     const __nv_bfloat16* __restrict__ w, __nv_bfloat16* y,
     int split_chunk, int xa_stride, int xb_stride)

The kernel reads `x` as two column ranges (`xa` for 32-column chunks below
`split_chunk`, `xb` above); the single-operand entry `mm3.bf16_gemv`, the one
the W16 official launched, passes `x` twice with `split_chunk = K / 32` and
both strides `K`. Grid `(SPLITS, N / 16)` CTAs of 128 threads, the SPLITS
CTAs of a 16-row weight tile forming one `(SPLITS, 1, 1)` cluster that sums
its K-split partials in distributed shared memory; static shared memory only.

The weight is the checkpoint-native BF16 `[N, K]` row-major linear weight,
read in place (no packing).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .. import _launch
from .host import _check

SYMBOL = "mm3_bf16_gemv"
THREADS = 128
BUILDS = {(384, 30720): "gemv/bf16_gemv_n384_k30720"}


@dataclass(frozen=True)
class Bf16GemvPlan:
    n: int
    k: int
    rows: int
    splits: int

    @classmethod
    def of(cls, build: str) -> Bf16GemvPlan:
        d = _launch.defines(build)
        return cls(d["MM3_N"], d["MM3_K"], d["MM3_ROWS"], d["MM3_SPLITS"])


@dataclass
class Bf16Gemv:
    """One bound BF16 GEMV: a build and its `w [N, K]` weight."""

    w: torch.Tensor
    build: str = field(init=False)
    plan: Bf16GemvPlan = field(init=False)

    def __post_init__(self) -> None:
        key = tuple(self.w.shape)
        if key not in BUILDS:
            raise ValueError(f"no W16 BF16 GEMV build for (N, K) = {key}")
        self.build = BUILDS[key]
        p = self.plan = Bf16GemvPlan.of(self.build)
        _check(self.w, "w", (p.n, p.k), torch.bfloat16)
        self._kernel = _launch.kernel(self.build, SYMBOL)

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Y [rows, N] = x [rows, K] @ w^T; both preallocated, fixed addresses
        under CUDA graph capture."""
        p = self.plan
        _check(x, "x", (p.rows, p.k), torch.bfloat16)
        _check(y, "y", (p.rows, p.n), torch.bfloat16)
        _launch.launch(
            self._kernel,
            grid=(p.splits, p.n // 16, 1),
            block=THREADS,
            args=[
                _launch.ptr(x),
                _launch.ptr(x),
                _launch.ptr(self.w),
                _launch.ptr(y),
                _launch.i32(p.k // 32),
                _launch.i32(p.k),
                _launch.i32(p.k),
            ],
            cluster=(p.splits, 1, 1) if p.splits > 1 else None,
        )
        return y


__all__ = ["BUILDS", "Bf16Gemv", "Bf16GemvPlan"]
