# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 GEMV operands from a loaded vLLM MXFP8 linear.

`gemv/mxfp8_gemv.cu` reads the checkpoint-native layout: the e4m3 weight
row-major `w [N, K]` and its UE8M0 scales row-major `s [N, K / 32]` (one per
32 K values; μLLM: "weights stay checkpoint-native, no packer"). vLLM's stock
MXFP8 linear keeps the same weight bytes but its scales F8_128x4-swizzled
(`kernels/_mxfp8.py`), so the scales are un-swizzled once at build into a
linear copy (N * K / 32 bytes per linear); the weight is used in place.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..._mxfp8 import mxfp8_linear_nk
from ...o_proj.weights import unswizzle_128x4


@dataclass(frozen=True)
class GemvWeights:
    """`w [N, K]` float8_e4m3fn (the linear's own storage) and `s [N, K / 32]`
    uint8 (a linear copy of its UE8M0 scales)."""

    w: torch.Tensor
    s: torch.Tensor

    @property
    def n(self) -> int:
        return self.w.shape[0]

    @property
    def k(self) -> int:
        return self.w.shape[1]


def gemv_weights(
    linear: torch.nn.Module, what: str, shape: tuple[int, int]
) -> GemvWeights:
    """The GEMV operands of `linear`, whose rank-local weight is `shape` =
    `(N, K)`."""
    w, sf = mxfp8_linear_nk(linear, what, shape)
    n, k = shape
    s = unswizzle_128x4(sf, n, k // 32).contiguous()
    return GemvWeights(w, s)


__all__ = ["GemvWeights", "gemv_weights"]
