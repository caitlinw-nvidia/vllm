# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the W16 MXFP8 GEMV (`mxfp8_gemv.cu`).

A port of μLLM's `kernels/mxfp8_gemv/kernel.cpp` (`GemvLaunch`) to Python:

    y [rows, N] bf16 = x [rows, K] bf16 (quantized in-kernel to MXFP8) @ w^T

Kernel signature (`mm3_mxfp8_gemv`):

    (const __grid_constant__ CUtensorMap w_map,
     const __grid_constant__ CUtensorMap s_map,
     const __nv_bfloat16* x, const uint8_t* w_scales, __nv_bfloat16* y,
     int stage_before_wait)

Grid `(N / 16) * SPLIT` CTAs of `32 * WARPS` threads; with `SPLIT > 1` the
SPLIT CTAs of a 16-row weight tile form one cluster. The weight (and with a
split the scales) are read through TMA maps encoded once at bind time from
the fixed weight addresses. `stage_before_wait = 1` is the `.staged` entry
the W16 official launched (weights staged before the grid-dependency wait);
0 requests the activation first.

The four W16 builds (`gemv/mxfp8_gemv_n{N}_k{K}`, 4 rows each) are selected
by `(N, K)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .. import _launch
from .weights import GemvWeights

SYMBOL = "mm3_mxfp8_gemv"
BUILDS = {
    (768, 6144): "gemv/mxfp8_gemv_n768_k6144",
    (1280, 6144): "gemv/mxfp8_gemv_n1280_k6144",
    (1536, 6144): "gemv/mxfp8_gemv_n1536_k6144",
    (6144, 768): "gemv/mxfp8_gemv_n6144_k768",
}


@dataclass(frozen=True)
class GemvPlan:
    n: int
    k: int
    rows: int
    split: int
    chunks: int
    warps: int
    shared_bytes: int

    @classmethod
    def of(cls, build: str) -> GemvPlan:
        d = _launch.defines(build)
        return cls(
            d["MM3_N"],
            d["MM3_K"],
            d["MM3_ROWS"],
            d["MM3_SPLIT"],
            d["MM3_CHUNKS"],
            d["MM3_WARPS"],
            d["MM3_SHARED_BYTES"],
        )

    @property
    def slice(self) -> int:
        return self.k // self.split

    @property
    def chunk_bytes(self) -> int:
        return self.slice // self.chunks

    @property
    def swizzled(self) -> bool:
        return self.chunk_bytes % 128 == 0


def _check(t: torch.Tensor, name: str, shape, dtype, align: int = 16) -> None:
    if tuple(t.shape) != tuple(shape) or t.dtype != dtype:
        raise ValueError(
            f"{name}: {t.dtype} {tuple(t.shape)}, expected {dtype} {tuple(shape)}"
        )
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if t.data_ptr() % align:
        raise ValueError(f"{name} must be {align}-byte aligned")


@dataclass
class Mxfp8Gemv:
    """One bound GEMV: a build, its weights and their TMA maps."""

    weights: GemvWeights
    stage_before_wait: int = 1
    build: str = field(init=False)
    plan: GemvPlan = field(init=False)

    def __post_init__(self) -> None:
        key = (self.weights.n, self.weights.k)
        if key not in BUILDS:
            raise ValueError(f"no W16 MXFP8 GEMV build for (N, K) = {key}")
        self.build = BUILDS[key]
        p = self.plan = GemvPlan.of(self.build)
        _check(self.weights.w, "w", (p.n, p.k), torch.float8_e4m3fn)
        _check(self.weights.s, "w_scales", (p.n, p.k // 32), torch.uint8)
        self._kernel = _launch.kernel(self.build, SYMBOL, p.shared_bytes)
        self._w_map = self._weight_map()
        self._s_map = self._scale_map()

    def _weight_map(self) -> _launch.Arg:
        p, base = self.plan, self.weights.w.data_ptr()
        if p.swizzled:  # {128 B, 16 rows, CHUNK / 128 segments} of {128, N, K / 128}
            return _launch.encode_tiled_u8(
                base,
                [128, p.n, p.k // 128],
                [p.k, 128],
                [128, 16, p.chunk_bytes // 128],
                swizzle_128b=True,
            )
        return _launch.encode_tiled_u8(base, [p.k, p.n], [p.k], [p.k, 16])

    def _scale_map(self) -> _launch.Arg:
        p = self.plan
        if p.split == 1:
            return _launch.null_tensor_map()
        blocks = p.k // 32
        return _launch.encode_tiled_u8(
            self.weights.s.data_ptr(), [blocks, p.n], [blocks], [p.slice // 32, 16]
        )

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Y [rows, N] = GEMV(x [rows, K]); both preallocated, fixed addresses
        under CUDA graph capture."""
        p = self.plan
        _check(x, "x", (p.rows, p.k), torch.bfloat16)
        _check(y, "y", (p.rows, p.n), torch.bfloat16)
        _launch.launch(
            self._kernel,
            grid=p.n // 16 * p.split,
            block=32 * p.warps,
            args=[
                self._w_map,
                self._s_map,
                _launch.ptr(x),
                _launch.ptr(self.weights.s),
                _launch.ptr(y),
                _launch.i32(self.stage_before_wait),
            ],
            shared_memory_bytes=p.shared_bytes,
            cluster=p.split if p.split > 1 else None,
        )
        return y


__all__ = ["BUILDS", "GemvPlan", "Mxfp8Gemv"]
