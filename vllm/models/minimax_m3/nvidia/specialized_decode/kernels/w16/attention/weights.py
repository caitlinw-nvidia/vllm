# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W16 attention operands (and the router weights the attention back fuses)
from one TP16 rank of a loaded vLLM MiniMax-M3.1 sparse decoder layer.

Role of rank `r` (of 16; μLLM `layout.py`, W16 = contiguous role map): query
heads `4 r .. 4 r + 3`, KV head (and index head) `r // 4`, so each KV head
is replicated on the four ranks of one tray. vLLM's TP16 sharding gives the
same rows: `QKVParallelLinear` takes the KV head `tp_rank // 4` on the
KV-head replication path, and the indexer's `index_q` rides that path too.

Layouts (per rank; MXFP8 stays checkpoint-native row-major, no packer):

=======================  ===================  ==================================
operand                  shape, dtype         contents
=======================  ===================  ==================================
`attention.qkv_w`        [1408, 6144] e4m3    rows `[q 4 heads | k | v |
                                              index_q heads 0..3 | index_k]`,
                                              128 rows per head
`attention.qkv_s`        [1408, 192] u8       their UE8M0 scales, linear (one
                                              per 32 K values)
`attention.head_gamma`   [4, 128] f32         Gemma gains `1 + w` of q_norm,
                                              k_norm, index_q_norm, index_k_norm
`attention.o_w`          [6144, 512] e4m3     o_proj's K columns of the rank's
                                              query heads
`attention.o_s`          [6144, 16] u8        their UE8M0 scales, linear
`ffn.route_fold`         [128, 512] f32       `round32(G @ deq(o_w))` in fp64
`ffn.route_gate`         [128, 384] f32       `G[:, 384 r : 384 (r + 1)]`
`ffn.router_bias`        [128] f32            `e_score_correction_bias`
=======================  ===================  ==================================

with `G = round32(router_w * (1 + post_attention_layernorm.w))` (fp32): the
router weight with the post-attention Gemma gain folded in. The attention
back computes each rank's router partial `a_r @ route_fold^T + x_r @
route_gate^T` (`a_r` the rank's o_proj input, `x_r` its 384 residual
columns); the rank sum times the row's rstd is the router logit.

The QKV GEMV of the front kernel reads only the own index head's `index_q`
rows (`768 + 128 * kv_head ..`; the launch's `head` scalar), so the vLLM
rank's single `index_q` head fills that slot and the other three slots are
zero codes with zero scale bytes, unless the caller passes all four heads
(`index_q=`, e.g. gathered from the ranks 0, 4, 8, 12) or the linear was
built with `replicate_index_q` (then its rows are taken as they are).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..._mxfp8 import mxfp8_linear_nk
from ...o_proj.weights import unswizzle_128x4

WORLD = 16
HIDDEN = 6144
HEAD_DIM = 128
Q_HEADS = 64
KV_HEADS = 4
INDEX_HEADS = 4
EXPERTS = 128
MXFP8_BLOCK = 32
#: Query heads per rank and ranks per KV head at TP16.
RANK_Q_HEADS = Q_HEADS // WORLD
RANKS_PER_KV_HEAD = WORLD // KV_HEADS
#: Rows of the W16 fused QKV: 4 q heads, k, v, 4 index_q heads, index_k.
QKV_ROWS = (RANK_Q_HEADS + 2 + INDEX_HEADS + 1) * HEAD_DIM
#: Row offset of the index_q heads and of index_k in `qkv_w`.
INDEX_Q_ROW = (RANK_Q_HEADS + 2) * HEAD_DIM
INDEX_K_ROW = INDEX_Q_ROW + INDEX_HEADS * HEAD_DIM
#: o_proj K columns per rank and residual columns per rank.
O_K = RANK_Q_HEADS * HEAD_DIM
ROUTE_COLUMNS = HIDDEN // WORLD


class W16AttentionWeightError(ValueError):
    pass


def kv_head(rank: int) -> int:
    """The KV head (also the index head and the launch's `head` scalar) of
    `rank`."""
    if not 0 <= rank < WORLD:
        raise W16AttentionWeightError(f"rank {rank} outside [0, {WORLD})")
    return rank // RANKS_PER_KV_HEAD


@dataclass(frozen=True)
class AttentionWeights:
    """One rank's attention operands (module docstring)."""

    qkv_w: torch.Tensor
    qkv_s: torch.Tensor
    head_gamma: torch.Tensor
    o_w: torch.Tensor
    o_s: torch.Tensor

    def validate(self) -> None:
        _check(self.qkv_w, "qkv_w", (QKV_ROWS, HIDDEN), torch.float8_e4m3fn)
        _check(self.qkv_s, "qkv_s", (QKV_ROWS, HIDDEN // MXFP8_BLOCK), torch.uint8)
        _check(self.head_gamma, "head_gamma", (4, HEAD_DIM), torch.float32)
        _check(self.o_w, "o_w", (HIDDEN, O_K), torch.float8_e4m3fn)
        _check(self.o_s, "o_s", (HIDDEN, O_K // MXFP8_BLOCK), torch.uint8)


@dataclass(frozen=True)
class RouteWeights:
    """One rank's router operands of a sparse layer (module docstring)."""

    route_fold: torch.Tensor
    route_gate: torch.Tensor
    router_bias: torch.Tensor

    def validate(self) -> None:
        _check(self.route_fold, "route_fold", (EXPERTS, O_K), torch.float32)
        _check(self.route_gate, "route_gate", (EXPERTS, ROUTE_COLUMNS), torch.float32)
        _check(self.router_bias, "router_bias", (EXPERTS,), torch.float32)


def _check(t: torch.Tensor, name: str, shape: tuple[int, ...], dtype) -> None:
    if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
        raise W16AttentionWeightError(
            f"{name}: {t.dtype} {tuple(t.shape)} (contiguous {t.is_contiguous()}), "
            f"expected contiguous {dtype} {shape}"
        )


def _mxfp8_linear(
    lin: torch.nn.Module, what: str, shape: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """(e4m3 weight [N, K] row-major, its UE8M0 scales [N, K / 32] linear)."""
    w, sf = mxfp8_linear_nk(lin, what, shape)
    n, k = shape
    return w, unswizzle_128x4(sf, n, k // MXFP8_BLOCK).contiguous()


def _gamma(norm: torch.nn.Module) -> torch.Tensor:
    """The fp32 Gemma gain `1 + w` of a vLLM `MiniMAXGemmaRMSNorm` (which keeps
    the raw `w`)."""
    return norm.weight.detach().float() + 1.0


def pack_qkv(
    attn: torch.nn.Module,
    rank: int,
    index_q: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(qkv_w [1408, 6144] e4m3, qkv_s [1408, 192] u8)` of rank `rank` from a
    `MiniMaxM3SparseAttention` at TP16.

    vLLM's fused linear holds `[q | k | v | index_q | index_k]` with one index
    head per rank (1,024 rows), or four with `replicate_index_q` (1,408 rows,
    already the W16 layout). `index_q`: optional `(w [512, 6144] e4m3, s [512,
    192] u8)` of all four index heads, written in place of the zero slots."""
    head = kv_head(rank)
    qkv = attn.qkv_proj
    if attn.num_heads != RANK_Q_HEADS or attn.num_kv_heads != 1:
        raise W16AttentionWeightError(
            f"attention has {attn.num_heads} query / {attn.num_kv_heads} KV heads "
            f"per rank, expected TP16's {RANK_Q_HEADS} / 1"
        )
    tp_rank = getattr(qkv, "tp_rank", rank)
    if tp_rank != rank:
        raise W16AttentionWeightError(f"qkv_proj is rank {tp_rank}'s, not {rank}'s")
    if getattr(qkv, "num_kv_head_replicas", RANKS_PER_KV_HEAD) != RANKS_PER_KV_HEAD:
        raise W16AttentionWeightError(
            f"qkv_proj replicates each KV head on {qkv.num_kv_head_replicas} ranks, "
            f"expected {RANKS_PER_KV_HEAD}"
        )
    index_heads = getattr(qkv, "num_index_heads", 1)
    rows = (RANK_Q_HEADS + 2 + index_heads + 1) * HEAD_DIM
    w, s = _mxfp8_linear(qkv, f"rank {rank}: qkv_proj", (rows, HIDDEN))
    if index_heads == INDEX_HEADS and index_q is None:
        return w, s
    if index_heads not in (1, INDEX_HEADS):
        raise W16AttentionWeightError(
            f"qkv_proj has {index_heads} index heads per rank, expected 1 or "
            f"{INDEX_HEADS}"
        )
    out_w = torch.zeros(QKV_ROWS, HIDDEN, dtype=torch.uint8, device=w.device)
    out_s = torch.zeros(
        QKV_ROWS, HIDDEN // MXFP8_BLOCK, dtype=torch.uint8, device=w.device
    )
    wu = w.view(torch.uint8)
    # q, k, v keep their rows; index_k is the linear's last head.
    out_w[:INDEX_Q_ROW] = wu[:INDEX_Q_ROW]
    out_s[:INDEX_Q_ROW] = s[:INDEX_Q_ROW]
    out_w[INDEX_K_ROW:] = wu[rows - HEAD_DIM :]
    out_s[INDEX_K_ROW:] = s[rows - HEAD_DIM :]
    iq = slice(INDEX_Q_ROW, INDEX_K_ROW)
    if index_q is not None:
        iw, isf = index_q
        n_iq = INDEX_HEADS * HEAD_DIM
        if tuple(iw.shape) != (n_iq, HIDDEN) or tuple(isf.shape) != (
            n_iq,
            HIDDEN // MXFP8_BLOCK,
        ):
            raise W16AttentionWeightError(
                f"index_q: {tuple(iw.shape)} / {tuple(isf.shape)}, expected "
                f"[{n_iq}, {HIDDEN}] / [{n_iq}, {HIDDEN // MXFP8_BLOCK}]"
            )
        out_w[iq] = iw.to(w.device).view(torch.uint8)
        out_s[iq] = isf.to(w.device).view(torch.uint8)
    else:  # one index head per rank: the own head, at its slot
        own = slice(INDEX_Q_ROW + head * HEAD_DIM, INDEX_Q_ROW + (head + 1) * HEAD_DIM)
        src = slice(INDEX_Q_ROW, INDEX_Q_ROW + HEAD_DIM)
        out_w[own] = wu[src]
        out_s[own] = s[src]
    return out_w.view(torch.float8_e4m3fn), out_s


def pack_head_gamma(attn: torch.nn.Module) -> torch.Tensor:
    """`head_gamma [4, 128] f32`: `1 + w` of q_norm, k_norm, index_q_norm,
    index_k_norm (the front kernel's GAMMA_ROW order)."""
    norms = ("q_norm", "k_norm", "index_q_norm", "index_k_norm")
    missing = [n for n in norms if not hasattr(attn, n)]
    if missing:
        raise W16AttentionWeightError(
            f"attention has no {missing} (not a sparse MiniMax-M3 layer?)"
        )
    return torch.stack([_gamma(getattr(attn, n)) for n in norms]).contiguous()


def pack_o_proj(attn: torch.nn.Module, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`(o_w [6144, 512] e4m3, o_s [6144, 16] u8)`: vLLM's TP16 o_proj shard
    (the K columns of the rank's query heads) with linear scales. The weight is
    the linear's own storage."""
    return _mxfp8_linear(attn.o_proj, f"rank {rank}: o_proj", (HIDDEN, O_K))


def attention_weights(
    layer: torch.nn.Module,
    rank: int,
    index_q: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> AttentionWeights:
    """The attention operands of `layer` (a `MiniMaxM3DecoderLayer` with sparse
    attention) at TP16 rank `rank`."""
    attn = layer.self_attn
    qkv_w, qkv_s = pack_qkv(attn, rank, index_q)
    o_w, o_s = pack_o_proj(attn, rank)
    out = AttentionWeights(qkv_w, qkv_s, pack_head_gamma(attn), o_w, o_s)
    out.validate()
    return out


def mxfp8_dequantize(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp32 of an MXFP8 tensor: e4m3 `[N, K]` times `2^(e8m0 - 127)` per 32
    columns (μLLM's `materializers/split_route.py:mxfp8_dequantize`)."""
    factor = torch.exp2(scales.to(torch.float32) - 127.0).repeat_interleave(
        MXFP8_BLOCK, dim=-1
    )
    return values.to(torch.float32) * factor


def route_weights(
    layer: torch.nn.Module,
    rank: int,
    o_proj: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> RouteWeights:
    """The router operands of a sparse (MoE) `layer` at TP16 rank `rank`.

    `o_proj`: the rank's `(o_w, o_s)` if already packed (`pack_o_proj`)."""
    moe = getattr(layer, "block_sparse_moe", None)
    if moe is None:
        raise W16AttentionWeightError("route weights exist for MoE layers only")
    o_w, o_s = o_proj if o_proj is not None else pack_o_proj(layer.self_attn, rank)
    router = moe.gate.weight.detach()
    if tuple(router.shape) != (EXPERTS, HIDDEN):
        raise W16AttentionWeightError(
            f"router weight {tuple(router.shape)}, expected ({EXPERTS}, {HIDDEN})"
        )
    gate = router.float() * _gamma(layer.post_attention_layernorm).to(router.device)
    fold = (gate.double() @ mxfp8_dequantize(o_w, o_s).to(gate.device).double()).float()
    columns = slice(rank * ROUTE_COLUMNS, (rank + 1) * ROUTE_COLUMNS)
    out = RouteWeights(
        route_fold=fold.contiguous(),
        route_gate=gate[:, columns].contiguous(),
        router_bias=moe.e_score_correction_bias.detach().float().contiguous(),
    )
    out.validate()
    return out


__all__ = [
    "AttentionWeights",
    "QKV_ROWS",
    "RouteWeights",
    "W16AttentionWeightError",
    "attention_weights",
    "kv_head",
    "mxfp8_dequantize",
    "pack_head_gamma",
    "pack_o_proj",
    "pack_qkv",
    "route_weights",
]
