# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W16 FFN operands from one TP16 rank of a loaded vLLM MiniMax-M3.1 layer:
the routed experts and the shared expert as the pages `moe/experts.cu`
(`mm3c.moe_ffn_q_row`) streams, and the dense MLP's MXFP8 GEMV operands.

Every rank holds 192 of each routed expert's 3,072 intermediate channels
(`192 r ..`), 192 of the shared expert's and 768 of the dense MLP's; vLLM's
TP16 sharding (no expert parallelism) gives the same slices.

Routed-expert pages (μLLM `kernels/cake/moe_experts/packing.py`). The fused
kernel moves each pipeline stage with one bulk copy, so a page is 128 K-major
rows of 128 bytes (256 E2M1 codes, low nibble the even element) in the
128-byte swizzle (16-byte unit `j` of row `r` stored at unit `j ^ (r % 8)`),
followed by the rows' 16 E4M3 block scales: 16,384 + 2,048 = 18,432 bytes.

==================  =====================  ====================================
operand             shape, dtype           contents
==================  =====================  ====================================
`up_pages`          [128, 3, 24, 18432] u8 page `(e, g, ks)`: tile `g` (rows
                                           0-63 gate (w1) channels `64 g ..`,
                                           rows 64-127 the same up (w3)
                                           channels) times inputs `256 ks ..`
`down_pages`        [128, 48, 18432] u8    page `(e, b)`: w2 rows `128 b ..`
                                           times K = 256 (the 192 channels,
                                           then 64 zero codes, zero scales)
`gs13`, `gs2`       [128] f32              w1's and w2's per-expert
                                           dequantization scale (ModelOpt
                                           `weight_scale_2`, `1 /
                                           weight_global_scale`)
`shared_up_pages`   [3, 48, 16896] u8      MXFP8 page `(g, ks)`: tile `g`
                                           (gate rows, then up rows, 64 each)
                                           times inputs `128 ks ..`: 128 rows
                                           of 128 e4m3 codes, 128-byte
                                           swizzle, then 4 UE8M0 scales a row
`shared_down_pages` [48, 2, 16896] u8      band `b` (down rows `128 b ..`)
                                           times K 0-127 and 128-255 (the 192
                                           channels, then 64 zero codes, zero
                                           scales)
`ffn.gate_up_w/s`   [1536, 6144] e4m3,     dense MLP (layers 0-2): gate rows
                    [1536, 192] u8         then up rows; linear UE8M0 scales
`ffn.down_w/s`      [6144, 768] e4m3,      dense down K columns
                    [6144, 24] u8
==================  =====================  ====================================

vLLM's routed experts are in the FlashInfer TRT-LLM layout after
`process_weights_after_loading` (`prepare_nvfp4_moe_layer_for_fi_or_cutlass`):
w13 rows reordered to `[w3; w1]`, then the gated-activation row interleave and
the epilogue-tile-128 row shuffle (`_maybe_get_cached_w3_w1_permute_indices`),
w2 rows shuffled (`get_w2_permute_indices_with_cache`), and every block-scale
tensor row-permuted the same way, then 128x4-swizzled
(`nvfp4_block_scale_interleave`). These are row permutations that depend only
on the shapes, so the packer recomputes FlashInfer's indices, inverts them,
un-swizzles the scales and recovers the checkpoint slices byte for byte
before paging them. The 192-channel slice needs no TRT-LLM padding (gated
alignment 64; hidden 6144 is a multiple of 256). The pages are new memory
(about 170 + 113 MB per rank and sparse layer); vLLM's own expert tensors are
left untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..._mxfp8 import mxfp8_linear_nk
from ...o_proj.weights import sf128x4_index, unswizzle_128x4
from ..gemv.weights import GemvWeights, gemv_weights

WORLD = 16
HIDDEN = 6144
EXPERTS = 128
#: A rank's slice of each routed expert, of the shared expert and of the dense
#: MLP (3,072, 3,072 and 12,288 channels over 16 ranks).
INTER = 192
SHARED_INTER = 192
DENSE_INTER = 768
NVFP4_GROUP = 16
MXFP8_BLOCK = 32

GROUP = 64  # channels per gate (and per up) half of a 128-row tile
PAGE_ROWS = 128
ROW_BYTES = 128  # 256 E2M1 codes
SCALE_BYTES = 16  # 256 / 16
PAGE_CODE_BYTES = PAGE_ROWS * ROW_BYTES
PAGE_BYTES = PAGE_CODE_BYTES + PAGE_ROWS * SCALE_BYTES
TILES = INTER // GROUP
STAGES = HIDDEN // 256
BANDS = HIDDEN // PAGE_ROWS
#: The shared expert's page: 128 rows of K = 128 e4m3 codes, then 4 UE8M0 a row.
SHARED_K = 128
SHARED_PAGE_BYTES = PAGE_ROWS * SHARED_K + PAGE_ROWS * SHARED_K // MXFP8_BLOCK
SHARED_STAGES = HIDDEN // SHARED_K
#: FlashInfer's TRT-LLM epilogue tile (vLLM's `epilogue_tile_m`).
EPILOGUE_TILE_M = 128


class W16MoeWeightError(ValueError):
    pass


# ----------------------------------------------------------------------------- pages
def swizzle_rows(codes: torch.Tensor) -> torch.Tensor:
    """The 128-byte swizzle of `[..., rows, 128]` uint8 code rows (rows % 8 ==
    0): logical 16-byte unit `j` of row `r` lands at unit `j ^ (r % 8)`."""
    rows = codes.shape[-2]
    units = codes.unflatten(-1, (8, 16))
    row = torch.arange(rows, device=codes.device).view(rows, 1)
    unit = torch.arange(8, device=codes.device).view(1, 8)
    source = (unit ^ (row % 8)).expand(rows, 8)  # physical p holds logical p ^ r
    index = source.view(*([1] * (units.dim() - 3)), rows, 8, 1).expand(*units.shape)
    return torch.gather(units, -2, index).flatten(-2)


def _pages(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """`[..., 128, C]` codes + `[..., 128, S]` scale bytes -> `[..., 128 (C +
    S)]` pages (swizzled codes, then the scales)."""
    swizzled = swizzle_rows(codes).flatten(-2)
    return torch.cat(
        [swizzled, scales.view(torch.uint8).flatten(-2)], dim=-1
    ).contiguous()


def pack_up_pages(
    w1: torch.Tensor, s1: torch.Tensor, w3: torch.Tensor, s3: torch.Tensor
) -> torch.Tensor:
    """Gate/up into `[E, I / 64, H / 256, 18432]` pages.

    `w1`, `w3`: uint8 `[E, I, H / 2]` gate and up codes of the rank's
    channels; `s1`, `s3`: e4m3 or uint8 `[E, I, H / 16]` block scales."""
    experts, inter, half = w1.shape
    if inter % GROUP or half % ROW_BYTES:
        raise W16MoeWeightError(
            f"gate/up slice {tuple(w1.shape)} is not whole 64-channel tiles of "
            "256 inputs"
        )
    groups, stages = inter // GROUP, half // ROW_BYTES
    tile = torch.cat(
        [
            w1.view(experts, groups, GROUP, half),
            w3.view(experts, groups, GROUP, half),
        ],
        dim=2,
    )  # [E, G, 128, H / 2]
    tile_scales = torch.cat(
        [
            s1.view(torch.uint8).reshape(experts, groups, GROUP, -1),
            s3.view(torch.uint8).reshape(experts, groups, GROUP, -1),
        ],
        dim=2,
    )  # [E, G, 128, H / 16]
    codes = tile.view(experts, groups, PAGE_ROWS, stages, ROW_BYTES).transpose(2, 3)
    scales = tile_scales.view(
        experts, groups, PAGE_ROWS, stages, SCALE_BYTES
    ).transpose(2, 3)
    return _pages(codes, scales)


def pack_down_pages(w2: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Down into `[E, H / 128, 18432]` pages, K zero-padded to 256.

    `w2`: uint8 `[E, H, I / 2]` codes of the rank's K columns (`I <= 256`);
    `s2`: e4m3 or uint8 `[E, H, I / 16]`."""
    experts, hidden, half = w2.shape
    if half > ROW_BYTES or hidden % PAGE_ROWS:
        raise W16MoeWeightError(
            f"down slice {tuple(w2.shape)} does not fit 128-row pages of K <= 256"
        )
    codes = torch.zeros(experts, hidden, ROW_BYTES, dtype=torch.uint8, device=w2.device)
    codes[..., :half] = w2
    scales = torch.zeros(
        experts, hidden, SCALE_BYTES, dtype=torch.uint8, device=w2.device
    )
    scales[..., : s2.shape[-1]] = s2.view(torch.uint8)
    return _pages(
        codes.view(experts, -1, PAGE_ROWS, ROW_BYTES),
        scales.view(experts, -1, PAGE_ROWS, SCALE_BYTES),
    )


def pack_shared_pages(
    gate_up_w: torch.Tensor,
    gate_up_s: torch.Tensor,
    down_w: torch.Tensor,
    down_s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(shared_up_pages [I / 64, H / 128, 16896], shared_down_pages [H / 128,
    2, 16896])` from the rank's MXFP8 shared-expert slice: `gate_up_w` e4m3
    `[2 I, H]` (gate rows, then the same up rows) with linear UE8M0 scales
    `gate_up_s [2 I, H / 32]`, `down_w` e4m3 `[H, I]`, `down_s [H, I / 32]`."""
    w = gate_up_w.view(torch.uint8)
    s = gate_up_s.view(torch.uint8)
    rows, hidden = w.shape
    inter = rows // 2
    if (
        rows % 2
        or inter % GROUP
        or hidden % SHARED_K
        or tuple(s.shape) != (rows, hidden // MXFP8_BLOCK)
    ):
        raise W16MoeWeightError(
            f"shared gate_up {tuple(w.shape)} / scales {tuple(s.shape)} do not tile"
        )
    tiles = inter // GROUP
    tile_codes = torch.cat(
        [w[:inter].view(tiles, GROUP, hidden), w[inter:].view(tiles, GROUP, hidden)],
        dim=1,
    )
    tile_scales = torch.cat(
        [s[:inter].view(tiles, GROUP, -1), s[inter:].view(tiles, GROUP, -1)], dim=1
    )
    stages = hidden // SHARED_K
    sk = SHARED_K // MXFP8_BLOCK
    codes = tile_codes.view(tiles, PAGE_ROWS, stages, SHARED_K).transpose(1, 2)
    scales = tile_scales.view(tiles, PAGE_ROWS, stages, sk).transpose(1, 2)
    up = _pages(codes, scales)

    d = down_w.view(torch.uint8)
    ds = down_s.view(torch.uint8)
    if (
        tuple(d.shape) != (hidden, inter)
        or tuple(ds.shape) != (hidden, inter // MXFP8_BLOCK)
        or inter > 2 * SHARED_K
    ):
        raise W16MoeWeightError(
            f"shared down {tuple(d.shape)} / scales {tuple(ds.shape)} do not match "
            f"{inter} channels"
        )
    padded = torch.zeros(hidden, 2 * SHARED_K, dtype=torch.uint8, device=d.device)
    padded[:, :inter] = d
    padded_scales = torch.zeros(hidden, 2 * sk, dtype=torch.uint8, device=d.device)
    padded_scales[:, : inter // MXFP8_BLOCK] = ds
    bands = hidden // PAGE_ROWS
    dcodes = padded.view(bands, PAGE_ROWS, 2, SHARED_K).transpose(1, 2)
    dscales = padded_scales.view(bands, PAGE_ROWS, 2, sk).transpose(1, 2)
    return up, _pages(dcodes, dscales)


# ----------------------------------------------------------------- vLLM's TRT-LLM form
@dataclass(frozen=True)
class _TrtllmRowMaps:
    """Inverse row permutations of FlashInfer's TRT-LLM NVFP4 MoE layout:
    `checkpoint[j] = shuffled[inv[j]]` (each a long tensor on the weights'
    device)."""

    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor


def _invert(index: torch.Tensor, what: str) -> torch.Tensor:
    """`inv` with `inv[index[i]] = i`; `index` must be a permutation (the
    TRT-LLM prep is `shuffled[i] = src[index[i]]`)."""
    index = index.to(torch.long).cpu()
    n = index.numel()
    if not torch.equal(torch.sort(index).values, torch.arange(n)):
        raise W16MoeWeightError(f"{what}: FlashInfer's row map is not a permutation")
    inv = torch.empty(n, dtype=torch.long)
    inv[index] = torch.arange(n)
    return inv


def _trtllm_row_maps(inter: int, hidden: int, device: torch.device) -> _TrtllmRowMaps:
    """FlashInfer's row maps for one expert's `[2 I, H / 2]` w13, `[2 I, H /
    16]` w13 scales, `[H, I / 2]` w2 and `[H, I / 16]` w2 scales, as vLLM's
    `prepare_static_weights_for_trtllm_fp4_moe` computes them, inverted."""
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    cache: dict = {}

    def probe(rows: int, cols: int) -> torch.Tensor:
        return torch.empty(rows, cols, dtype=torch.uint8)

    w13 = _maybe_get_cached_w3_w1_permute_indices(
        cache, probe(2 * inter, hidden // 2), EPILOGUE_TILE_M, is_gated_act_gemm=True
    )
    w13s = _maybe_get_cached_w3_w1_permute_indices(
        cache,
        probe(2 * inter, hidden // NVFP4_GROUP),
        EPILOGUE_TILE_M,
        num_elts_per_sf=NVFP4_GROUP,
        is_gated_act_gemm=True,
    )
    w2 = get_w2_permute_indices_with_cache(
        cache, probe(hidden, inter // 2), EPILOGUE_TILE_M
    )
    w2s = get_w2_permute_indices_with_cache(
        cache,
        probe(hidden, inter // NVFP4_GROUP),
        EPILOGUE_TILE_M,
        num_elts_per_sf=NVFP4_GROUP,
    )
    return _TrtllmRowMaps(
        *(
            _invert(t, what).to(device)
            for t, what in (
                (w13, "w13"),
                (w13s, "w13 scales"),
                (w2, "w2"),
                (w2s, "w2 scales"),
            )
        )
    )


def _unswizzle_experts(swz: torch.Tensor, n: int, kb: int) -> torch.Tensor:
    """Per-expert 128x4-swizzled block scales `[E, ...]` -> linear `[E, n,
    kb]` uint8 (the NVFP4 128x4 swizzle has the MXFP8 one's index map)."""
    experts = swz.shape[0]
    flat = swz.reshape(experts, -1).view(torch.uint8)
    nn, kk = torch.meshgrid(
        torch.arange(n, device=flat.device),
        torch.arange(kb, device=flat.device),
        indexing="ij",
    )
    index = sf128x4_index(nn, kk, kb).reshape(-1)
    return flat[:, index].reshape(experts, n, kb)


def _routed_experts(moe: torch.nn.Module) -> torch.nn.Module:
    """The `RoutedExperts` layer of a `MiniMaxM3MoE`, checked to hold the
    TRT-LLM NVFP4 form of the TP16 slice."""
    if getattr(moe, "use_mega_moe", False):
        raise W16MoeWeightError("MegaMoE experts are not supported (TRT-LLM only)")
    ex = getattr(moe.experts, "routed_experts", moe.experts)
    backend = getattr(getattr(ex, "quant_method", None), "nvfp4_backend", None)
    if getattr(backend, "name", None) != "FLASHINFER_TRTLLM":
        raise W16MoeWeightError(
            f"routed experts use NvFp4 backend {backend}; the packer inverts the "
            "FLASHINFER_TRTLLM layout"
        )
    want = {
        "w13_weight": (EXPERTS, 2 * INTER, HIDDEN // 2),
        "w13_weight_scale": (EXPERTS, 2 * INTER, HIDDEN // NVFP4_GROUP),
        "w2_weight": (EXPERTS, HIDDEN, INTER // 2),
        "w2_weight_scale": (EXPERTS, HIDDEN, INTER // NVFP4_GROUP),
    }
    for name, shape in want.items():
        t = getattr(ex, name, None)
        if t is None or tuple(t.shape) != shape or t.element_size() != 1:
            got = None if t is None else (t.dtype, tuple(t.shape))
            raise W16MoeWeightError(
                f"routed experts {name}: {got}, expected 1-byte {shape} (the "
                "unpadded TP16 slice, all 128 experts)"
            )
        if not t.is_contiguous() or t.untyped_storage().nbytes() == 0:
            raise W16MoeWeightError(
                f"routed experts {name} is not contiguous or its storage was released"
            )
    return ex


def _expert_scalar(ex: torch.nn.Module, name: str) -> torch.Tensor:
    t = getattr(ex, name, None)
    if t is None:
        raise W16MoeWeightError(
            f"routed experts have no {name} (the per-expert NVFP4 dequantization "
            "scale; only the ModelOpt NVFP4 MoE method is supported)"
        )
    t = t.detach().float().reshape(-1)
    if t.numel() != EXPERTS:
        raise W16MoeWeightError(f"{name}: {t.numel()} values, expected {EXPERTS}")
    return t.contiguous()


@dataclass(frozen=True)
class ExpertPages:
    """One rank's routed experts of a sparse layer (module docstring)."""

    up_pages: torch.Tensor
    down_pages: torch.Tensor
    gs13: torch.Tensor
    gs2: torch.Tensor

    def validate(self) -> None:
        _check(self.up_pages, "up_pages", (EXPERTS, TILES, STAGES, PAGE_BYTES))
        _check(self.down_pages, "down_pages", (EXPERTS, BANDS, PAGE_BYTES))
        _check(self.gs13, "gs13", (EXPERTS,), torch.float32)
        _check(self.gs2, "gs2", (EXPERTS,), torch.float32)


@dataclass(frozen=True)
class SharedPages:
    """One rank's shared expert of a sparse layer (module docstring)."""

    shared_up_pages: torch.Tensor
    shared_down_pages: torch.Tensor

    def validate(self) -> None:
        _check(
            self.shared_up_pages,
            "shared_up_pages",
            (TILES, SHARED_STAGES, SHARED_PAGE_BYTES),
        )
        _check(
            self.shared_down_pages,
            "shared_down_pages",
            (BANDS, 2, SHARED_PAGE_BYTES),
        )


def _check(
    t: torch.Tensor, name: str, shape: tuple[int, ...], dtype=torch.uint8
) -> None:
    if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
        raise W16MoeWeightError(
            f"{name}: {t.dtype} {tuple(t.shape)} (contiguous {t.is_contiguous()}), "
            f"expected contiguous {dtype} {shape}"
        )


def unshuffle_trtllm_experts(
    ex: torch.nn.Module, experts: slice, maps: _TrtllmRowMaps
) -> dict[str, torch.Tensor]:
    """Checkpoint-layout slices of `experts` from vLLM's TRT-LLM NVFP4 tensors:
    `w1`, `w3` uint8 `[e, I, H / 2]`, `s1`, `s3` uint8 `[e, I, H / 16]`, `w2`
    uint8 `[e, H, I / 2]`, `s2` uint8 `[e, H, I / 16]`."""
    w13 = ex.w13_weight.detach()[experts].view(torch.uint8)
    w13 = w13.index_select(1, maps.w13)
    s13 = _unswizzle_experts(
        ex.w13_weight_scale.detach()[experts], 2 * INTER, HIDDEN // NVFP4_GROUP
    ).index_select(1, maps.w13_scale)
    w2 = ex.w2_weight.detach()[experts].view(torch.uint8)
    w2 = w2.index_select(1, maps.w2)
    s2 = _unswizzle_experts(
        ex.w2_weight_scale.detach()[experts], HIDDEN, INTER // NVFP4_GROUP
    ).index_select(1, maps.w2_scale)
    # vLLM reorders w13 to [w3 (up); w1 (gate)] for the FlashInfer kernels.
    return {
        "w1": w13[:, INTER:],
        "s1": s13[:, INTER:],
        "w3": w13[:, :INTER],
        "s3": s13[:, :INTER],
        "w2": w2,
        "s2": s2,
    }


def expert_pages(moe: torch.nn.Module, chunk: int = 16) -> ExpertPages:
    """`up_pages`, `down_pages`, `gs13`, `gs2` of a loaded `MiniMaxM3MoE`
    (`decoder_layer.block_sparse_moe`) at TP16, `chunk` experts at a time."""
    ex = _routed_experts(moe)
    device = ex.w13_weight.device
    maps = _trtllm_row_maps(INTER, HIDDEN, device)
    up = torch.empty(
        EXPERTS, TILES, STAGES, PAGE_BYTES, dtype=torch.uint8, device=device
    )
    down = torch.empty(EXPERTS, BANDS, PAGE_BYTES, dtype=torch.uint8, device=device)
    for e0 in range(0, EXPERTS, chunk):
        sel = slice(e0, min(e0 + chunk, EXPERTS))
        t = unshuffle_trtllm_experts(ex, sel, maps)
        up[sel] = pack_up_pages(t["w1"], t["s1"], t["w3"], t["s3"])
        down[sel] = pack_down_pages(t["w2"].contiguous(), t["s2"].contiguous())
    out = ExpertPages(
        up_pages=up,
        down_pages=down,
        gs13=_expert_scalar(ex, "w13_weight_scale_2").to(device),
        gs2=_expert_scalar(ex, "w2_weight_scale_2").to(device),
    )
    out.validate()
    return out


def _mxfp8_linear(
    lin: torch.nn.Module, what: str, shape: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """(e4m3 weight [N, K] row-major, its UE8M0 scales [N, K / 32] linear)."""
    w, sf = mxfp8_linear_nk(lin, what, shape)
    n, k = shape
    return w, unswizzle_128x4(sf, n, k // MXFP8_BLOCK).contiguous()


def shared_pages(moe: torch.nn.Module) -> SharedPages:
    """`shared_up_pages`, `shared_down_pages` of a loaded `MiniMaxM3MoE` at
    TP16: its `shared_experts` (`MergedColumnParallelLinear` gate_up `[gate
    slice; up slice]`, `RowParallelLinear` down)."""
    shared = getattr(moe, "shared_experts", None)
    if shared is None:
        raise W16MoeWeightError("the MoE has no separate shared expert (MegaMoE?)")
    gu_w, gu_s = _mxfp8_linear(
        shared.gate_up_proj, "shared gate_up_proj", (2 * SHARED_INTER, HIDDEN)
    )
    dn_w, dn_s = _mxfp8_linear(
        shared.down_proj, "shared down_proj", (HIDDEN, SHARED_INTER)
    )
    up, down = pack_shared_pages(gu_w, gu_s, dn_w, dn_s)
    out = SharedPages(up, down)
    out.validate()
    return out


def dense_ffn_weights(mlp: torch.nn.Module) -> tuple[GemvWeights, GemvWeights]:
    """`(ffn.gate_up_w/s [1536, 6144], ffn.down_w/s [6144, 768])` of a dense
    `MiniMaxM3MLP` (`decoder_layer.mlp`) at TP16: the GEMV operands, weights
    in place, scales un-swizzled (`gemv/weights.py`)."""
    gate_up = gemv_weights(
        mlp.gate_up_proj, "dense gate_up_proj", (2 * DENSE_INTER, HIDDEN)
    )
    down = gemv_weights(mlp.down_proj, "dense down_proj", (HIDDEN, DENSE_INTER))
    return gate_up, down


__all__ = [
    "ExpertPages",
    "SharedPages",
    "W16MoeWeightError",
    "dense_ffn_weights",
    "expert_pages",
    "pack_down_pages",
    "pack_shared_pages",
    "pack_up_pages",
    "shared_pages",
    "swizzle_rows",
    "unshuffle_trtllm_experts",
]
