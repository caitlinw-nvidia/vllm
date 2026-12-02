# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the W16 vocabulary-shard LM head (`lm_head.cu`).

A port of μLLM's `kernels/lm_head/kernel.cpp` (`HeadGeometry`,
`prepare_mm3_lm_head_logits`) to Python, the logits-only entry
`mm3.lm_head_logits` (the fused cross-rank argmax entry is not ported):

    logits [rows, VOCAB_PADDED] fp32 = normed [rows, HIDDEN] bf16
                                       @ w [VOCAB_PADDED, HIDDEN]^T bf16

Kernel signature (`mm3_lm_head_logits`):

    (const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ weight,
     float* logits, int tiles_per_cta, int stage_warps, int stages)

Grid `ceil(tiles / tiles_per_cta)` CTAs (about 148, one per SM) of 544
threads (16 compute warps and a weight-streaming producer warp), no cluster;
dynamic shared memory holds the double-buffered warp partials and a ring of
`stages` weight stages, sized from the 227 KB opt-in limit (`_geometry`).

Output per rank: `logits[n, j]` is verify row `n`'s fp32 logit of global
token `rank * VOCAB_VALID + j` for `j < VOCAB_VALID` (12504), and -inf for
the 8 pad columns. Full logits for vLLM's sampler are
`all_gather(logits[:, :VOCAB_VALID], dim=-1)` over the 16 TP ranks in rank
order: `[rows, 16 * 12504 = 200064]`. The pad columns must be dropped before
the gather, or they interleave into the vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .. import _launch, nvrtc
from ..gemv.host import _check

SYMBOL = "mm3_lm_head_logits"
BUILD = "lm_head/lm_head"
WARPS = 16
THREADS = (WARPS + 1) * 32
ROW_PAD = 64
MAX_STAGES = 16
STATIC_SHARED = 1024
SHARED_LIMIT = 232448  # opt-in dynamic shared memory per block, sm_103a
CTA_TARGET = 148


@dataclass(frozen=True)
class HeadPlan:
    hidden: int
    vocab_valid: int
    vocab_padded: int
    rows: int
    world: int
    tiles_per_cta: int
    ctas: int
    shared_bytes: int
    stage_warps: int
    stages: int

    @classmethod
    def of(cls, build: str) -> HeadPlan:
        d = {}
        for line in nvrtc.KernelBuild(build).spec["defines"]:
            _, name, value = line.split(None, 2)
            if value.lstrip("-").isdigit():  # MM3_KEY_ROUNDING is an identifier
                d[name] = int(value)
        hidden, padded = d["MM3_HIDDEN"], d["MM3_VOCAB_PADDED"]
        return cls(
            hidden,
            d["MM3_VOCAB_VALID"],
            padded,
            d["MM3_ROWS"],
            d["MM3_WORLD"],
            *_geometry(hidden, padded),
        )


def _geometry(hidden: int, vocab_padded: int) -> tuple[int, int, int, int, int]:
    """(tiles_per_cta, ctas, shared_bytes, stage_warps, stages): the stage
    ring holding the most weight bytes, wider stage items on a tie."""
    slice_bytes = hidden // WARPS * 2
    partial_bytes = 2 * WARPS * 32 * 16
    tiles = vocab_padded // 16
    per_cta = -(-tiles // CTA_TARGET)
    ctas = -(-tiles // per_cta)
    budget = SHARED_LIMIT - STATIC_SHARED - partial_bytes
    best_warps = best_stages = best_data = 0
    for warps in (4, 2, 1):
        stages = min(budget // (16 * (warps * slice_bytes + ROW_PAD)), MAX_STAGES)
        data = stages * 16 * warps * slice_bytes
        if stages >= 1 and data > best_data:
            best_warps, best_stages, best_data = warps, stages, data
    if best_stages < 1:
        raise ValueError("shared memory is too small for a stage")
    stage_bytes = 16 * (best_warps * slice_bytes + ROW_PAD)
    shared = partial_bytes + best_stages * stage_bytes
    return per_cta, ctas, shared, best_warps, best_stages


@dataclass
class LmHeadLogits:
    """One bound LM head: the build and this rank's packed shard
    `w [VOCAB_PADDED, HIDDEN]` bf16 (`weights.lm_head_weight`)."""

    w: torch.Tensor
    build: str = BUILD
    plan: HeadPlan = field(init=False)

    def __post_init__(self) -> None:
        p = self.plan = HeadPlan.of(self.build)
        _check(self.w, "w", (p.vocab_padded, p.hidden), torch.bfloat16)
        # μLLM opts the function in to the whole limit (231424 B).
        self._kernel = _launch.kernel(self.build, SYMBOL, SHARED_LIMIT - STATIC_SHARED)

    def __call__(self, normed: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Logits [rows, VOCAB_PADDED] fp32 of normed [rows, HIDDEN] bf16; both
        preallocated, fixed addresses under CUDA graph capture."""
        p = self.plan
        _check(normed, "normed", (p.rows, p.hidden), torch.bfloat16)
        _check(logits, "logits", (p.rows, p.vocab_padded), torch.float32)
        _launch.launch(
            self._kernel,
            grid=p.ctas,
            block=THREADS,
            args=[
                _launch.ptr(normed),
                _launch.ptr(self.w),
                _launch.ptr(logits),
                _launch.i32(p.tiles_per_cta),
                _launch.i32(p.stage_warps),
                _launch.i32(p.stages),
            ],
            shared_memory_bytes=p.shared_bytes,
        )
        return logits


__all__ = ["BUILD", "HeadPlan", "LmHeadLogits"]
