# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-batch decode's fused attention front (`low_batch_decode/kernels/`)
with NVFP4 KV and index-K caches, on one GPU (a loopback peer transport):
one launch of the input boundary (an unfused MoE finalize + shared expert +
residual, Gemma RMSNorm, MXFP8), the QKV + index GEMV and the head norms,
RoPE and cache stores of one TP4 rank (16 query heads, one KV head, one
index head).

The front also writes its projection rows before the head norms
(`qkv_out`); the stock insert (`ops.fused_minimax_m3_qknorm_rope_kv_insert`,
NVFP4 with unit K/V global scales, as the model calls it) run on those rows
must write the same KV and index-K page bytes (V scales in the 4x4
token-quad swizzle; the front's pages have a padded page stride, rows with
slot -1 are not stored) and the same E4M3 queries.
"""

import pytest
import torch

from vllm.platforms import current_platform

GB_GPU = current_platform.is_cuda() and (
    current_platform.is_device_capability(100)
    or current_platform.is_device_capability(103)
)
needs_gb_gpu = pytest.mark.skipif(
    not GB_GPU, reason="the fused attention front runs on SM100 and SM103 GPUs"
)

HIDDEN, HEAD_DIM, ROT, PAGE = 6144, 128, 64, 128
NQ, NKV, NIQ = 16, 1, 1
HEADS = NQ + 2 * NKV + NIQ + 1
ROW = HEAD_DIM // 2 + HEAD_DIM // 16  # an NVFP4 head row: 64 code + 8 scale bytes
TOP_K = 4
MAX_POS = 4096
EPS, HEAD_EPS, Q_SCALE = 1e-6, 1e-6, 0.5
BLOCKS = 6
PAGE_PAD = 48
DEVICE = "cuda"


def test_cache_formats():
    """The front's copy of #66324's cache-format check takes NVFP4 only for a
    stage that opts in."""
    from vllm.models.minimax_m3.nvidia.low_batch_decode.kernels import _dtypes

    for resolve in (_dtypes.kv_cache_format, _dtypes.indexer_cache_format):
        with pytest.raises(_dtypes.CacheDtypeError, match="NVFP4"):
            resolve("nvfp4")
        assert resolve("nvfp4", allow_nvfp4=True) is _dtypes.CacheFormat.NVFP4
        assert resolve("fp8", allow_nvfp4=True) is _dtypes.CacheFormat.FP8_E4M3


def _cos_sin():
    inv_freq = 1.0 / (
        5_000_000.0
        ** (torch.arange(0, ROT, 2, dtype=torch.float32, device=DEVICE) / ROT)
    )
    freqs = torch.outer(
        torch.arange(MAX_POS, dtype=torch.float32, device=DEVICE), inv_freq
    )
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.bfloat16)


def _pages(heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zeroed NVFP4 pages [BLOCKS, heads, PAGE, ROW] in a buffer whose page
    stride has `PAGE_PAD` more bytes (and the raw buffer)."""
    raw = torch.zeros(
        BLOCKS, heads * PAGE * ROW + PAGE_PAD, dtype=torch.uint8, device=DEVICE
    )
    return raw[:, : heads * PAGE * ROW].view(BLOCKS, heads, PAGE, ROW), raw


@pytest.fixture(scope="module")
def stages():
    """The fronts of one layer for both buckets (8 and 16 rows), as the
    low-batch decode builds them, on a loopback transport."""
    if not GB_GPU:
        pytest.skip("the fused attention front runs on SM100 and SM103 GPUs")
    from vllm.models.minimax_m3.nvidia.low_batch_decode.kernels.front import (
        QkvFrontStage,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels._comm import (
        make_transport,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels._exchange import (
        exchange_words,
    )

    buckets = (8, 16)
    transport = make_transport(
        "loopback",
        rank=0,
        world=1,
        capacity=sum(4 * exchange_words(1, b) + 256 for b in buckets),
    )
    return {
        b: QkvFrontStage(
            transport=transport,
            nq=NQ,
            nkv=NKV,
            niq=NIQ,
            rot=ROT,
            block_size=PAGE,
            kv_cache_dtype="nvfp4",
            indexer_kv_dtype="nvfp4",
            prepushed=False,
            max_rows=b,
            eps=EPS,
            head_eps=HEAD_EPS,
            q_scale=Q_SCALE,
            with_step_meta=False,
        )
        for b in buckets
    }


def _inputs(rows: int, seed: int) -> dict:
    g = torch.Generator(device=DEVICE).manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g, device=DEVICE) * scale).to(
            torch.bfloat16
        )

    # E4M3 weights with unit block scales (every UE8M0 byte 127), so the
    # scales' 128x4 swizzle does not matter.
    w = (torch.randn(HEADS * HEAD_DIM, HIDDEN, generator=g, device=DEVICE) * 0.05).to(
        torch.float8_e4m3fn
    )
    wsf = torch.full(
        (HEADS * HEAD_DIM * HIDDEN // 32,), 127, dtype=torch.uint8, device=DEVICE
    )
    slots = torch.randperm(BLOCKS * PAGE, generator=g, device=DEVICE)
    slot_mapping = slots[:rows].clone()
    index_slot_mapping = slots[rows : 2 * rows].clone()
    if rows > 1:
        slot_mapping[-1] = -1  # a padded row is not stored
        index_slot_mapping[0] = -1
    expanded = rows * TOP_K
    return dict(
        residual=randn(rows, HIDDEN),
        norm_w=randn(HIDDEN, scale=0.1),
        w=w,
        wsf=wsf,
        q_w=randn(HEAD_DIM, scale=0.1),
        k_w=randn(HEAD_DIM, scale=0.1),
        iq_w=randn(HEAD_DIM, scale=0.1),
        ik_w=randn(HEAD_DIM, scale=0.1),
        cos_sin=_cos_sin(),
        positions=torch.randint(
            0, MAX_POS, (rows,), generator=g, device=DEVICE, dtype=torch.int64
        ),
        slot_mapping=slot_mapping,
        index_slot_mapping=index_slot_mapping,
        fc2=randn(expanded, HIDDEN, scale=0.5),
        perm=torch.randperm(expanded, generator=g, device=DEVICE).to(torch.int32),
        scales=torch.rand(expanded, generator=g, device=DEVICE),
        shared=randn(rows, HIDDEN, scale=0.5),
    )


def _front(stage, rows: int, inp: dict):
    from vllm.models.minimax_m3.nvidia.low_batch_decode.kernels.front import (
        FinalizeIn,
    )

    kv_cache, kv_raw = _pages(2 * NKV)
    index_cache, index_raw = _pages(1)
    index_cache = index_cache[:, 0]
    out = dict(
        out_residual=torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=DEVICE),
        q_fp8=torch.empty(
            rows, NQ * HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE
        ),
        index_q=torch.empty(
            rows, NIQ * HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE
        ),
        qkv_out=torch.empty(
            rows, HEADS * HEAD_DIM, dtype=torch.bfloat16, device=DEVICE
        ),
    )
    stage(
        rows,
        residual=inp["residual"],
        norm_w=inp["norm_w"],
        w=inp["w"],
        wsf=inp["wsf"],
        q_w=inp["q_w"],
        k_w=inp["k_w"],
        iq_w=inp["iq_w"],
        ik_w=inp["ik_w"],
        cos_sin=inp["cos_sin"],
        positions=inp["positions"],
        slot_mapping=inp["slot_mapping"],
        index_slot_mapping=inp["index_slot_mapping"],
        kv_cache=kv_cache,
        index_cache=index_cache,
        x2=inp["shared"],
        finalize=FinalizeIn(
            fc2=inp["fc2"], perm=inp["perm"], scales=inp["scales"], topk=TOP_K
        ),
        single_round=True,
        **out,
    )
    torch.accelerator.synchronize()
    return out, kv_cache, kv_raw, index_cache, index_raw


def _stock(qkv: torch.Tensor, inp: dict):
    """The stock insert of the model's sparse attention (E4M3 q for the
    CUTLASS decode, NVFP4 caches with unit K/V global scales) on `qkv`."""
    from vllm import _custom_ops as ops

    rows = qkv.shape[0]
    kv_cache = torch.zeros(BLOCKS, 2 * NKV, PAGE, ROW, dtype=torch.uint8, device=DEVICE)
    index_cache, _ = _pages(1)
    index_cache = index_cache[:, 0]
    q = torch.empty(rows, NQ * HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
    index_q = torch.empty(
        rows, NIQ * HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE
    )
    unit = torch.ones((), dtype=torch.float32, device=DEVICE)
    ops.fused_minimax_m3_qknorm_rope_kv_insert(
        qkv.clone(),
        inp["q_w"],
        inp["k_w"],
        inp["cos_sin"],
        inp["positions"],
        NQ,
        NKV,
        ROT,
        HEAD_EPS,
        inp["iq_w"],
        inp["ik_w"],
        NIQ,
        inp["slot_mapping"],
        inp["index_slot_mapping"],
        kv_cache,
        index_cache,
        PAGE,
        None,
        index_q,
        "nvfp4",
        q_fp8_out=q,
        q_fp8_scale=Q_SCALE,
        kv_k_scale=unit,
        kv_v_scale=unit,
        write_qkv=False,
    )
    torch.accelerator.synchronize()
    return q, index_q, kv_cache, index_cache


def _gemma_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * (1.0 + w.float())


def _assert_e4m3_close(got: torch.Tensor, want: torch.Tensor, what: str) -> None:
    """At most one E4M3 step apart, and equal bytes almost everywhere."""
    differ = got.view(torch.uint8) != want.view(torch.uint8)
    assert differ.float().mean().item() < 1e-3, f"{what}: {int(differ.sum())} differ"
    torch.testing.assert_close(
        got.float(), want.float(), rtol=0.125, atol=2.0**-9, msg=what
    )


@needs_gb_gpu
@pytest.mark.parametrize("rows", [1, 5, 8, 9, 16])
def test_front_matches_the_stock_insert(stages, rows):
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels._exchange import (
        bucket,
    )

    inp = _inputs(rows, seed=rows)
    out, kv_cache, kv_raw, index_cache, index_raw = _front(
        stages[bucket(rows)], rows, inp
    )

    # The input boundary: finalize + shared expert + residual, rounded once.
    gathered = inp["fc2"].float()[inp["perm"].long()] * inp["scales"][:, None]
    partial = gathered.view(rows, TOP_K, HIDDEN).sum(1) + inp["shared"].float()
    residual = (partial + inp["residual"].float()).to(torch.bfloat16)
    torch.testing.assert_close(
        out["out_residual"].float(), residual.float(), rtol=2.0**-7, atol=1e-2
    )

    # The projection (MXFP8 activations; unit weight scales): close to the
    # BF16 product of the normed rows.
    normed = _gemma_rms_norm(out["out_residual"], inp["norm_w"], EPS)
    want = normed @ inp["w"].float().t()
    got = out["qkv_out"].float()
    cosine = torch.nn.functional.cosine_similarity(got, want, dim=-1)
    assert cosine.min().item() > 0.995, cosine

    # The epilogue on the same projection rows: the stock insert's bytes.
    q, index_q, kv_ref, index_ref = _stock(out["qkv_out"], inp)
    assert torch.equal(kv_cache, kv_ref), (
        f"{int((kv_cache != kv_ref).sum())} NVFP4 KV page bytes differ"
    )
    assert torch.equal(index_cache, index_ref), (
        f"{int((index_cache != index_ref).sum())} NVFP4 index-K page bytes differ"
    )
    # Nothing is stored past a page, in the page stride's padding.
    assert not kv_raw[:, 2 * NKV * PAGE * ROW :].any()
    assert not index_raw[:, PAGE * ROW :].any()
    _assert_e4m3_close(out["q_fp8"], q, "q")
    _assert_e4m3_close(out["index_q"], index_q, "index_q")
