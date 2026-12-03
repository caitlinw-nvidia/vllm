# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the W16 in-graph verify's two vLLM glue kernels
(`verify.cu`).

With the in-graph verify (`runtime/w16_decode.py`), a W16 step ends with
the original LM head, token sampler and cycle commit instead of vLLM's LM head,
top-p sampler and rejection sampler. These two kernels connect them to vLLM:

1. `VerifyDrafts` (`w16_verify_drafts`), the step's first W16 launch:
   `token_log[p + r] = input_ids[r]` for `r = 1 .. 3` with `p = positions[0]`
   (vLLM's input rows 1..3 are the drafts being verified; the sampler and the
   commit read them from the token log as the original draft tail left them);
2. `VerifyOutputs` (`w16_verify_outputs`), the step's last launch: vLLM's
   `SamplerOutput` words from the commit's `draft_in` and `sel` in one packed
   int32 buffer (`PACKED_WORDS`): words 0..7 the sampled ids as int64 [4]
   (the accepted drafts, the committed token, then -1), word 8 `num_sampled`
   (A + 1) and word 12 `num_rejected` (3 - A), each 16-byte aligned (vLLM's
   Triton kernels that take them, e.g. the post-update and the drafter's
   input prep, specialize on 16-byte pointer alignment: an unaligned view
   would compile a second variant of each on every rank at the first served
   step), every other word 0.

Kernel signatures:

    w16_verify_drafts(const long long* positions, const int32_t* input_ids,
                      int32_t* token_log, int capacity)
    w16_verify_outputs(const int32_t* draft_in, const int32_t* sel,
                       int32_t* out)

Both wait on their grid dependency before reading and trigger their
dependents after their writes; grid 1, block 32, PDL. The builds go through
`step/host.py`'s NVRTC path (`StepBuild`, the hand-written option set).
"""

from __future__ import annotations

import torch

from .. import _launch
from .._buffers import ROWS
from .host import StepBuild, _check, kernel

#: int32 words of the packed output: ROWS int64 ids, num_sampled, num_rejected,
#: padding to a 64-byte line.
PACKED_WORDS = 16
#: Word offsets of the two counts in the packed output: 16-byte aligned (four
#: words apart), so that their views keep the alignment of a fresh tensor.
NUM_SAMPLED_WORD = 2 * ROWS
NUM_REJECTED_WORD = NUM_SAMPLED_WORD + 4
THREADS = 32

_DEFINES = (
    f"#define MM3_ROWS {ROWS}",
    f"#define MM3_PACKED_WORDS {PACKED_WORDS}",
    f"#define MM3_NUM_SAMPLED_WORD {NUM_SAMPLED_WORD}",
    f"#define MM3_NUM_REJECTED_WORD {NUM_REJECTED_WORD}",
)
VERIFY_DRAFTS = StepBuild(
    name="step/verify_drafts",
    file="step/verify.cu",
    defines=_DEFINES,
    symbol="w16_verify_drafts",
    parameters=("positions", "input_ids", "token_log", "capacity"),
)
VERIFY_OUTPUTS = StepBuild(
    name="step/verify_outputs",
    file="step/verify.cu",
    defines=_DEFINES,
    symbol="w16_verify_outputs",
    parameters=("draft_in", "sel", "out"),
)
BUILDS: tuple[StepBuild, ...] = (VERIFY_DRAFTS, VERIFY_OUTPUTS)


class VerifyDrafts:
    """`w16_verify_drafts` bound to this rank's token log (int32 [capacity])."""

    def __init__(self, token_log: torch.Tensor) -> None:
        _check(token_log, "token_log", (-1,), torch.int32)
        if not ROWS < token_log.shape[0] < 2**31:
            raise ValueError(f"token_log capacity {token_log.shape[0]} out of range")
        self.token_log = token_log
        self.capacity = int(token_log.shape[0])
        self._kernel = kernel(VERIFY_DRAFTS)

    def load(self) -> VerifyDrafts:
        """Compile and load the kernel now (at build, outside capture)."""
        self._kernel.load()
        return self

    def launch(
        self,
        positions: torch.Tensor,
        input_ids: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Scatter the step's drafts (`input_ids[1:ROWS]`) into the token log
        at `positions[0] + 1 ..`, on `stream` (default: the current stream).
        `positions` int64 and `input_ids` int32 are vLLM's persistent step
        inputs (at least `ROWS` rows each)."""
        if positions.dtype != torch.int64 or positions.dim() != 1:
            raise ValueError(
                f"positions: {positions.dtype} {tuple(positions.shape)}, "
                "expected int64 [rows]"
            )
        if input_ids.dtype != torch.int32 or input_ids.dim() != 1:
            raise ValueError(
                f"input_ids: {input_ids.dtype} {tuple(input_ids.shape)}, "
                "expected int32 [rows]"
            )
        if positions.shape[0] < ROWS or input_ids.shape[0] < ROWS:
            raise ValueError(f"the step needs {ROWS} positions and token ids")
        if positions.data_ptr() % 8 or input_ids.data_ptr() % 4:
            raise ValueError("positions / input_ids are misaligned")
        _launch.launch(
            self._kernel,
            grid=1,
            block=THREADS,
            args=[
                _launch.ptr(positions),
                _launch.ptr(input_ids),
                _launch.ptr(self.token_log),
                _launch.i32(self.capacity),
            ],
            pdl=True,
            stream=stream,
        )


class VerifyOutputs:
    """`w16_verify_outputs`: the commit's results in vLLM's SamplerOutput words."""

    def __init__(self) -> None:
        self._kernel = kernel(VERIFY_OUTPUTS)

    def load(self) -> VerifyOutputs:
        """Compile and load the kernel now (at build, outside capture)."""
        self._kernel.load()
        return self

    def launch(
        self,
        draft_in: torch.Tensor,
        sel: torch.Tensor,
        out: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """`out` (int32 [PACKED_WORDS], 16-byte aligned) from `draft_in`
        (int32 [ROWS]) and `sel` (int32 [1]), on `stream`."""
        _check(draft_in, "draft_in", (ROWS,), torch.int32)
        _check(sel, "sel", (1,), torch.int32)
        _check(out, "out", (PACKED_WORDS,), torch.int32)
        _launch.launch(
            self._kernel,
            grid=1,
            block=THREADS,
            args=[_launch.ptr(draft_in), _launch.ptr(sel), _launch.ptr(out)],
            pdl=True,
            stream=stream,
        )


def unpack(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(sampled_token_ids int64 [1, ROWS], num_sampled int32 [1],
    num_rejected int32 [1])`: views of one packed output (a copy of the
    graph's, which the next replay overwrites), each 16-byte aligned when
    `packed` is."""
    if packed.dtype != torch.int32 or tuple(packed.shape) != (PACKED_WORDS,):
        raise ValueError(f"packed: {packed.dtype} {tuple(packed.shape)}")
    sampled = packed[: 2 * ROWS].view(torch.int64).view(1, ROWS)
    num_sampled = packed[NUM_SAMPLED_WORD : NUM_SAMPLED_WORD + 1]
    num_rejected = packed[NUM_REJECTED_WORD : NUM_REJECTED_WORD + 1]
    return sampled, num_sampled, num_rejected


__all__ = [
    "BUILDS",
    "NUM_REJECTED_WORD",
    "NUM_SAMPLED_WORD",
    "PACKED_WORDS",
    "VERIFY_DRAFTS",
    "VERIFY_OUTPUTS",
    "VerifyDrafts",
    "VerifyOutputs",
    "unpack",
]
