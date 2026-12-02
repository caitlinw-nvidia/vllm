# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the W16 clamped SwiGLU-OAI (`swiglu_oai.cu`).

A port of μLLM's `kernels/swiglu_oai/kernel.cpp` (`prepare_mm3_swiglu_oai`)
to Python. The shared expert's and dense MLP's activation between the
gate/up and down GEMVs, vLLM's `swigluoai` (alpha 1.702, limit 7) over the
uninterleaved `gu = [gate | up]`:

    h [rows, W] bf16 = swiglu_oai(gu [rows, 2 W] bf16)

Kernel signature (`mm3_swiglu_oai`):

    (const __nv_bfloat16* gu, __nv_bfloat16* __restrict__ h)

Grid `(ceil(W / 128), rows)` CTAs of 128 threads, one thread per output
element; no cluster, no dynamic shared memory. The build fixes `W`
(`MM3_WIDTH`) and `rows` (`MM3_ROWS`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .. import _launch
from ..gemv.host import _check

SYMBOL = "mm3_swiglu_oai"
THREADS = 128
BUILD = "mlp/swiglu_oai"


@dataclass
class SwigluOai:
    """The bound W16 SwiGLU-OAI build."""

    build: str = BUILD
    width: int = field(init=False)
    rows: int = field(init=False)

    def __post_init__(self) -> None:
        d = _launch.defines(self.build)
        self.width, self.rows = d["MM3_WIDTH"], d["MM3_ROWS"]
        self._kernel = _launch.kernel(self.build, SYMBOL)

    def __call__(self, gu: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """H [rows, W] = swiglu_oai(gu [rows, 2 W]); both preallocated."""
        _check(gu, "gu", (self.rows, 2 * self.width), torch.bfloat16)
        _check(h, "h", (self.rows, self.width), torch.bfloat16)
        _launch.launch(
            self._kernel,
            grid=(-(-self.width // THREADS), self.rows, 1),
            block=THREADS,
            args=[_launch.ptr(gu), _launch.ptr(h)],
        )
        return h


__all__ = ["BUILD", "SwigluOai"]
