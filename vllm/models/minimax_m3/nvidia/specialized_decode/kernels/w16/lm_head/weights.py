# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One rank's LM-head shard in the layout `lm_head/lm_head.cu` streams.

A port of μLLM's `kernels/lm_head/packing.py` (`pack_rows`). The BF16 head
`[200064, 6144]` is vocabulary-sharded over the 16 decode ranks: rank `r`
owns the contiguous rows `[r * 12504, (r + 1) * 12504)`, the same rows as
vLLM's `ParallelLMHead` shard at TP16 (200064 is a multiple of vLLM's
64-row vocabulary padding, so the shards carry no padding of their own). The
kernel streams 16-row tiles, so the stored shard is the rank's rows followed
by zero rows up to the next multiple of 16 (12512); the kernel writes those
rows' logits as -inf. This is a copy of the shard (about 154 MB per rank).
"""

from __future__ import annotations

import torch

ROW_ALIGN = 16


def pack_rows(weight: torch.Tensor, rows: range, padded: int) -> torch.Tensor:
    """`weight[rows]` (BF16 `[len(rows), hidden]`) then zero rows up to
    `padded`, contiguous on the weight's device."""
    if rows.step != 1 or len(rows) == 0 or rows.start < 0:
        raise ValueError(f"vocabulary rows must be a non-empty unit-step range: {rows}")
    if padded < len(rows) or padded % ROW_ALIGN or padded - len(rows) >= ROW_ALIGN:
        raise ValueError(
            f"padded {padded} must be {len(rows)} rounded up to a multiple of "
            f"{ROW_ALIGN}"
        )
    shard = weight[rows.start : rows.stop]
    if shard.dtype != torch.bfloat16 or shard.dim() != 2:
        raise ValueError(
            f"the head shard must be BF16 [rows, hidden], got {shard.dtype} "
            f"{tuple(shard.shape)}"
        )
    if shard.shape[0] != len(rows):
        raise ValueError(f"rows {rows} exceed the table of {weight.shape[0]} rows")
    out = torch.zeros(
        (padded, shard.shape[1]), dtype=torch.bfloat16, device=shard.device
    )
    out[: len(rows)].copy_(shard)
    return out


def lm_head_weight(
    lm_head: torch.nn.Module, rank: int, vocab_valid: int, vocab_padded: int
) -> torch.Tensor:
    """The packed `[vocab_padded, hidden]` shard of `rank` from a vLLM
    `ParallelLMHead`: its weight is either this rank's `[vocab_valid, hidden]`
    shard (TP16) or the full `[world * vocab_valid, hidden]` table."""
    w = lm_head.weight.detach()
    if w.shape[0] == vocab_valid:
        rows = range(vocab_valid)
    else:
        rows = range(rank * vocab_valid, (rank + 1) * vocab_valid)
    return pack_rows(w, rows, vocab_padded)


__all__ = ["ROW_ALIGN", "lm_head_weight", "pack_rows"]
