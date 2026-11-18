# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The vocabulary-slice kernels of VLLM_DP_SHARDED_LM_HEAD=1
(`dp_vocab_shard_kernels.py`), with the W ranks' slices run one after the
other on one GPU and the exchanges done by stacking the slices' outputs, and
the NVLink multicast exchange (`_MulticastAllGather`) on two GPUs."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist

import vllm.v1.sample.ops.topk_topp_triton as tt
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.math_utils import round_up
from vllm.v1.worker.gpu.sample import dp_vocab_shard_kernels as K
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_local_logits_stats_kernel,
    _compute_local_residual_mass_kernel,
    _insert_resampled_kernel,
    rejection_sample,
)

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")

DEVICE = torch.device("cuda")
VOCAB = 200064  # MiniMax-M3.1's vocabulary
META_WORDS = 16  # dp_vocab_shard._DRAFT_REQ_WORDS
BLOCK = 1024  # dp_vocab_shard._RESAMPLE_BLOCK
STATS_BLOCK = 8192  # dp_vocab_shard._STATS_BLOCK
ROW_WORDS = 4  # dp_vocab_shard._ROW_WORDS
REQ_WORDS = 8  # dp_vocab_shard._REQ_WORDS
SENTINEL = -(2**31)  # the Lamport mailbox's empty word, 0x80000000


def _slices(x: torch.Tensor, world: int) -> list[torch.Tensor]:
    """Each rank's slice of the last dim, with a row pitch divisible by 16 as
    the shard's logits buffer has."""
    shard = x.shape[-1] // world
    pitch = triton.cdiv(shard, 16) * 16
    out = []
    for r in range(world):
        buf = torch.full((x.shape[0], pitch), float("nan"), device=DEVICE)
        buf[:, :shard].copy_(x[:, r * shard : (r + 1) * shard])
        out.append(buf[:, :shard])
    return out


@pytest.mark.parametrize("world", [2, 4, 8, 16])
def test_topp_on_slices_matches_the_split_pipeline(world, monkeypatch):
    """The top-p stats, round and mask kernels, run on each rank's slice with
    the gathered partials, mask the rows bitwise as the replicated split
    pipeline does with as many slices as ranks."""
    gen = torch.Generator(device=DEVICE).manual_seed(world)
    rows = 12
    logits = torch.randn(rows, VOCAB, generator=gen, device=DEVICE)
    logits *= torch.rand(rows, 1, generator=gen, device=DEVICE) * 6 + 0.5
    # Ties across the slices that the boundary lands in, and a masked row.
    logits[0] = -8.0
    logits[0, torch.arange(4096, device=DEVICE) * 37] = 0.0
    logits[1, : VOCAB // 2] = float("-inf")
    p = torch.rand(rows, generator=gen, device=DEVICE) * 0.9 + 0.05
    p[0] = 0.75
    p[-1] = 1.0

    monkeypatch.setattr(tt, "_topp_split_count", lambda *args: world)
    expected = logits.clone()
    tt._apply_topp_split(expected, None, p, float("-inf"), 132)

    S, F, R = world, tt._SPLIT_FANOUT, tt._SPLIT_ROUNDS
    shards = _slices(logits, world)
    stats = torch.empty(rows, S, 4, device=DEVICE)
    stats_local = torch.empty(rows, 4, device=DEVICE)
    for r, x in enumerate(shards):
        K._topp_shard_stats_kernel[(rows,)](
            x,
            x.stride(0),
            stats_local,
            p,
            r,
            VOCAB_SIZE=VOCAB,
            S=S,
            BLOCK=8192,
            num_warps=8,
        )
        stats[:, r].copy_(stats_local)
    parts = torch.empty(rows, R, S, F * 3, device=DEVICE)
    part = torch.empty(rows, F * 3, device=DEVICE)
    for j in range(R):
        for r, x in enumerate(shards):
            part.fill_(float("nan"))
            K._topp_shard_step_kernel[(rows,)](
                x,
                x.stride(0),
                stats,
                parts,
                part,
                p,
                j,
                r,
                S=S,
                F=F,
                NUM_ROUNDS=R,
                VOCAB_SIZE=VOCAB,
                BLOCK=2048,
                num_warps=8,
            )
            # Rows that are done (or skipped) leave their partials unwritten,
            # and no later kernel reads them.
            parts[:, j, r].copy_(part)
    for r, x in enumerate(shards):
        K._topp_shard_mask_kernel[(rows,)](
            x,
            x.stride(0),
            stats,
            parts,
            p,
            r,
            MASK_VALUE=float("-inf"),
            S=S,
            F=F,
            NUM_ROUNDS=R,
            VOCAB_SIZE=VOCAB,
            BLOCK=8192,
            num_warps=8,
        )
    actual = torch.cat(shards, dim=1)
    assert torch.equal(actual, expected)
    # Top-p trimmed the sampled rows.
    assert ((actual[:-1] == float("-inf")).sum(-1) > VOCAB // 4).all()


@pytest.mark.parametrize("world", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_markov_step_on_slices_matches_gumbel_sample(world, dtype):
    """One draft position of the Markov chain on each rank's slice (block
    sample with the fused bias and the cache write, the slice's winner, the
    winners combined in token order) draws `gumbel_sample`'s tokens and
    caches its logits."""
    gen = torch.Generator(device=DEVICE).manual_seed(world)
    rows, max_reqs, col = 6, 9, 2
    shard = VOCAB // world
    logits = (torch.randn(rows, VOCAB, generator=gen, device=DEVICE) * 3).to(dtype)
    bias = torch.randn(rows, VOCAB, generator=gen, device=DEVICE).to(dtype)
    states = torch.tensor([4, 0, 7, 2, 8, -1], device=DEVICE)
    temperature = torch.zeros(max_reqs, device=DEVICE)
    temperature[states[:5]] = torch.tensor([0.0, 1.0, 0.6, 1.3, 0.9], device=DEVICE)
    seeds = torch.randint(0, 2**62, (max_reqs,), generator=gen, device=DEVICE)
    pos = torch.randint(10, 5000, (rows,), generator=gen, device=DEVICE)

    want_cache = torch.zeros(max_reqs, 4, VOCAB, dtype=dtype, device=DEVICE)
    want = gumbel_sample(
        logits + bias,
        states,
        temperature,
        seeds,
        pos - 1,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=want_cache,
        logits_cache_col=torch.tensor(col, dtype=torch.int32, device=DEVICE),
    )

    valid = states >= 0
    safe = states.clamp(min=0)
    meta = torch.zeros(rows, META_WORDS, dtype=torch.int32, device=DEVICE)
    meta[:, 1] = states.to(torch.int32)
    meta[:, 2] = torch.where(valid, temperature[safe], 0.0).view(torch.int32)
    seed = torch.where(valid, seeds[safe], 0)
    meta[:, 3] = (seed & 0xFFFFFFFF).to(torch.int32)
    meta[:, 4] = (seed >> 32).to(torch.int32)
    meta[:, 5 + col] = pos.to(torch.int32)

    nb = triton.cdiv(shard, BLOCK)
    caches, packed = [], []
    for r in range(world):
        cols = slice(r * shard, (r + 1) * shard)
        cache = torch.zeros(max_reqs, 4, shard, dtype=dtype, device=DEVICE)
        la = torch.empty(rows, nb, dtype=torch.int64, device=DEVICE)
        lm = torch.empty(rows, nb, dtype=torch.float32, device=DEVICE)
        x, b = logits[:, cols].contiguous(), bias[:, cols].contiguous()
        K._dp_markov_block_kernel[(rows, nb)](
            la,
            lm,
            nb,
            cache,
            cache.stride(0),
            cache.stride(1),
            col,
            x,
            x.stride(0),
            b,
            b.stride(0),
            meta,
            r * shard,
            shard,
            META_WORDS=META_WORDS,
            BLOCK_SIZE=BLOCK,
        )
        pack = torch.empty(rows, 2, dtype=torch.int32, device=DEVICE)
        K._dp_argmax_pack_kernel[(rows,)](
            la, lm, nb, pack, PADDED_NUM_BLOCKS=triton.next_power_of_2(nb)
        )
        caches.append(cache)
        packed.append(pack)
    gathered = torch.stack(packed).contiguous()
    tokens = torch.full((rows, 4), -1, dtype=torch.int64, device=DEVICE)
    K._dp_argmax_combine_kernel[(rows,)](
        gathered, rows, tokens[:, col], tokens.stride(0), WORLD=world
    )
    real = valid.nonzero().flatten()
    assert torch.equal(tokens[real, col], want[real])
    assert torch.equal(torch.cat(caches, dim=-1), want_cache)


# --------------------------------------------------------- rejection sampling


def _gather(parts: list[torch.Tensor]) -> torch.Tensor:
    """The exchange: every rank's words, [world, words]."""
    return torch.stack([x.reshape(-1).view(torch.int32) for x in parts])


def _rejection_on_slices(
    world, logits, draft, draft_sampled, cu, pos, expanded, local_pos, temp,
    seed, num_spec, rates, block,
):  # fmt: skip
    """The rejection sampler on `world` vocabulary slices, as
    DPVocabShard._rejection_sample runs it (request i is request state i and
    draft cache row i)."""
    rows, vocab = logits.shape
    reqs = cu.shape[0] - 1
    shard = vocab // world
    idx_mapping = torch.arange(reqs, dtype=torch.int32, device=DEVICE)
    cache_row = idx_mapping
    slices = _slices(logits, world)
    caches = [
        draft[:, :, r * shard : (r + 1) * shard].contiguous() for r in range(world)
    ]
    nb = triton.cdiv(shard, STATS_BLOCK)
    gnb = world * nb
    padded_gnb = triton.next_power_of_2(gnb)

    # Each slice's per-block statistics and the drafted tokens' logits.
    words = round_up(5 * nb + 2, 4)
    packs = []
    for r, (x, cache) in enumerate(zip(slices, caches)):
        pack = torch.empty(rows, words, dtype=torch.int32, device=DEVICE)
        pf = pack.view(torch.float32)
        argmax_v, tok_v = pack[:, 0:nb], pf[:, 5 * nb : 5 * nb + 2]
        stats_v = [pf[:, k * nb : (k + 1) * nb] for k in range(1, 5)]
        _compute_local_logits_stats_kernel[(rows, nb)](
            argmax_v,
            argmax_v.stride(0),
            stats_v[0],
            stats_v[0].stride(0),
            stats_v[1],
            stats_v[1].stride(0),
            stats_v[2],
            stats_v[2].stride(0),
            stats_v[3],
            stats_v[3].stride(0),
            x,
            x.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            cache_row,
            expanded,
            local_pos,
            temp,
            shard,
            rows,
            BLOCK_SIZE=STATS_BLOCK,
            HAS_DRAFT_LOGITS=True,
        )
        K._dp_token_logits_kernel[(triton.cdiv(rows, 1024),)](
            tok_v,
            tok_v.stride(0),
            x,
            x.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            cache_row,
            expanded,
            local_pos,
            draft_sampled,
            rows,
            r * shard,
            shard,
            BLOCK=1024,
        )
        packs.append(pack)
    gathered = _gather(packs)
    t_argmax = torch.empty(rows, gnb, dtype=torch.int64, device=DEVICE)
    t_max, t_sum, d_max, d_sum = (
        torch.empty(rows, gnb, device=DEVICE) for _ in range(4)
    )
    token_logits = torch.empty(rows, 2, device=DEVICE)
    K._dp_unpack_stats_kernel[(rows,)](
        gathered,
        rows,
        shard,
        t_argmax,
        t_max,
        t_sum,
        d_max,
        d_sum,
        token_logits,
        WORLD=world,
        NB=nb,
        NB_P2=triton.next_power_of_2(nb),
        WORDS=words,
    )

    if block:
        cumulative_log_p = torch.empty(rows, device=DEVICE)
        K._dp_cumulative_log_p_kernel[(reqs,)](
            cumulative_log_p,
            token_logits,
            t_max,
            t_max.stride(0),
            t_sum,
            t_sum.stride(0),
            draft_sampled,
            d_max,
            d_max.stride(0),
            d_sum,
            d_sum.stride(0),
            cu,
            idx_mapping,
            temp,
            gnb,
            PADDED_VOCAB_NUM_BLOCKS=padded_gnb,
            num_warps=1,
        )
        nb_pad = round_up(nb, 4)
        parts = []
        for x, cache in zip(slices, caches):
            part = torch.zeros(rows, nb_pad, device=DEVICE)
            _compute_local_residual_mass_kernel[(rows, nb)](
                part,
                part.stride(0),
                cumulative_log_p,
                x,
                x.stride(0),
                t_max,
                t_max.stride(0),
                t_sum,
                t_sum.stride(0),
                cache,
                cache.stride(0),
                cache.stride(1),
                cache_row,
                d_max,
                d_max.stride(0),
                d_sum,
                d_sum.stride(0),
                draft_sampled,
                expanded,
                local_pos,
                temp,
                shard,
                rows,
                gnb,
                BLOCK_SIZE=STATS_BLOCK,
                PADDED_VOCAB_NUM_BLOCKS=padded_gnb,
            )
            parts.append(part)
        g = _gather(parts).view(world, rows, nb_pad)[:, :, :nb]
        residual = g.view(torch.float32).transpose(0, 1).reshape(rows, gnb)
        residual = residual.contiguous()
    else:
        cumulative_log_p = torch.zeros(1, device=DEVICE)
        residual = torch.zeros(1, 1, device=DEVICE)

    sampled = torch.empty(reqs, num_spec + 1, dtype=torch.int64, device=DEVICE)
    num_sampled = torch.empty(reqs, dtype=torch.int32, device=DEVICE)
    t_rej_lse = torch.empty(reqs, device=DEVICE)
    d_rej_lse = torch.empty(reqs, device=DEVICE)
    K._dp_rejection_kernel[(reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        t_rej_lse,
        d_rej_lse,
        token_logits,
        t_argmax,
        t_argmax.stride(0),
        t_max,
        t_max.stride(0),
        t_sum,
        t_sum.stride(0),
        draft_sampled,
        d_max,
        d_max.stride(0),
        d_sum,
        d_sum.stride(0),
        cu,
        idx_mapping,
        temp,
        seed,
        pos,
        rates if rates is not None else temp,
        cumulative_log_p,
        residual,
        residual.stride(0),
        gnb,
        PADDED_VOCAB_NUM_BLOCKS=padded_gnb,
        SYNTHETIC_MODE=rates is not None,
        USE_BLOCK_VERIFICATION=block,
        num_warps=1,
    )

    # Each slice's resampling candidates, one per block.
    rnb = triton.cdiv(shard, BLOCK)
    rs_words = round_up(2 * rnb, 4)
    rs_packs = []
    for r, (x, cache) in enumerate(zip(slices, caches)):
        rs_pack = torch.empty(reqs, rs_words, dtype=torch.int32, device=DEVICE)
        K._dp_resample_kernel[(reqs, rnb)](
            rs_pack,
            rs_words,
            rnb,
            x,
            x.stride(0),
            t_rej_lse,
            cache,
            cache.stride(0),
            cache.stride(1),
            cache_row,
            d_rej_lse,
            num_sampled,
            cu,
            expanded,
            draft_sampled,
            temp,
            seed,
            pos,
            cumulative_log_p,
            vocab,
            r * shard,
            shard,
            BLOCK_SIZE=BLOCK,
            USE_BLOCK_VERIFICATION=block,
        )
        rs_packs.append(rs_pack)
    gnr = world * rnb
    rs_argmax = torch.empty(reqs, gnr, dtype=torch.int64, device=DEVICE)
    rs_max = torch.empty(reqs, gnr, device=DEVICE)
    K._dp_unpack_resample_kernel[(reqs,)](
        _gather(rs_packs),
        reqs,
        rs_argmax,
        rs_max,
        WORLD=world,
        NB=rnb,
        NB_P2=triton.next_power_of_2(rnb),
        WORDS=rs_words,
    )
    _insert_resampled_kernel[(reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        rs_argmax,
        rs_argmax.stride(0),
        rs_max,
        rs_max.stride(0),
        gnr,
        cu,
        expanded,
        temp,
        PADDED_RESAMPLE_NUM_BLOCKS=triton.next_power_of_2(gnr),
        num_warps=1,
    )
    return sampled, num_sampled


@pytest.mark.parametrize("method", ["standard", "block", "synthetic"])
@pytest.mark.parametrize("world", [2, 4, 8])
def test_rejection_on_slices_matches_rejection_sample(world, method):
    """The rejection sampler's kernels on each rank's slice (the drafted
    tokens' logits, the per-request rejection with the drafted logits read
    from the exchange, the block verification's running ratio, the slice's
    resampling) with the exchanged partials unpacked, accept and resample
    `rejection_sample`'s tokens on the full vocabulary."""
    gen = torch.Generator(device=DEVICE).manual_seed(world)
    num_spec = 3
    drafts = [3, 0, 2, 3, 1, 3, 2]
    temps = [0.0, 1.0, 0.7, 1.3, 0.0, 0.9, 1.1]
    reqs = len(drafts)
    cu_list = np.concatenate([[0], np.cumsum([n + 1 for n in drafts])])
    rows = int(cu_list[-1])
    cu = torch.tensor(cu_list, dtype=torch.int32, device=DEVICE)
    expanded = torch.repeat_interleave(
        torch.arange(reqs, dtype=torch.int32, device=DEVICE),
        torch.tensor([n + 1 for n in drafts], device=DEVICE),
    ).to(torch.int32)
    local_pos = torch.cat(
        [torch.arange(n + 1, dtype=torch.int32, device=DEVICE) for n in drafts]
    )
    temp = torch.tensor(temps, device=DEVICE)
    seed = torch.randint(0, 2**62, (reqs,), generator=gen, device=DEVICE)
    pos = torch.randint(10, 5000, (rows,), generator=gen, device=DEVICE)

    # Processed target logits (temperature applied), top-p-like masks on some
    # rows: below the row's top 10%, and all but 50 tokens (most of every
    # slice's resampling blocks hold no token).
    raw = torch.randn(rows, VOCAB, generator=gen, device=DEVICE) * 3
    logits = raw.clone()
    for row in (1, 5, 9):
        cut = logits[row].quantile(0.9)
        logits[row] = torch.where(logits[row] < cut, float("-inf"), logits[row])
    top50 = logits[7].topk(50).values[-1]
    logits[7] = torch.where(logits[7] < top50, float("-inf"), logits[7])
    # Pre-temperature draft logits near the target's.
    draft = torch.zeros(reqs, num_spec, VOCAB, device=DEVICE)
    for q, n in enumerate(drafts):
        for i in range(n):
            j = int(cu_list[q]) + i
            noise = torch.randn(VOCAB, generator=gen, device=DEVICE) * 0.5
            draft[q, i] = (raw[j] + noise) * max(temps[q], 1.0)
    # The token of row j + 1 is the draft that row j verifies: mostly the
    # target's argmax, else its second or third token; one placeholder (-1).
    top = logits.topk(3, dim=-1).indices
    pick = torch.randint(0, 6, (rows, 1), generator=gen, device=DEVICE)
    pick = torch.where(pick < 4, 0, pick - 3)
    draft_sampled = top.gather(1, pick).flatten().roll(1).to(torch.int32)
    draft_sampled[int(cu_list[5]) + 3] = -1
    rates = None
    if method == "synthetic":
        rates = torch.tensor([0.9, 0.6, 0.3], device=DEVICE)
    block = method == "block"

    want, want_num = rejection_sample(
        logits,
        SimpleNamespace(values=draft, row_mapping=None),
        draft_sampled,
        cu,
        pos,
        torch.arange(reqs, dtype=torch.int32, device=DEVICE),
        expanded,
        local_pos,
        temp,
        seed,
        num_spec,
        synthetic_conditional_rates=rates,
        use_block_verification=block,
    )
    got, got_num = _rejection_on_slices(
        world, logits, draft, draft_sampled, cu, pos, expanded, local_pos, temp,
        seed, num_spec, rates, block,
    )  # fmt: skip
    assert torch.equal(got_num, want_num)
    for q, n in enumerate(want_num.tolist()):
        assert torch.equal(got[q, :n], want[q, :n]), q
    # Some drafts are accepted, and some requests resample.
    assert int(want_num.sum()) > reqs
    assert (want_num.cpu() < torch.tensor(drafts) + 1).any()


# ------------------------------------------------ verification step payload


def _host_index(rows: tuple[int, ...], reqs: tuple[int, ...]) -> np.ndarray:
    """dp_vocab_shard._Layout.host_index: each global row's gathered row and
    its rank's first global request, each global request's gathered request
    and its rank's first global row."""
    row_cap, req_cap = max(1, max(rows)), max(1, max(reqs))
    row_off = np.concatenate([[0], np.cumsum(rows)])
    req_off = np.concatenate([[0], np.cumsum(reqs)])
    world = len(rows)
    return np.concatenate(
        [
            np.concatenate(
                [np.arange(r * row_cap, r * row_cap + rows[r]) for r in range(world)]
            ),
            np.repeat(req_off[:-1], rows),
            np.concatenate(
                [np.arange(r * req_cap, r * req_cap + reqs[r]) for r in range(world)]
            ),
            np.repeat(row_off[:-1], reqs),
        ]
    ).astype(np.int32)


def test_verify_payload_pack_unpack_round_trip():
    """Each rank packs its rows' hidden states, row metadata and request
    words (`_dp_pack_meta_kernel`); `_dp_unpack_step_kernel` lays the gathered
    payloads out as one step of every rank's rows and requests, an idle rank
    included."""
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    hidden_size = 3072  # 1536 words a row: more than one copy block
    h_words = hidden_size // 2
    rows, reqs = (5, 0, 3, 2), (2, 0, 2, 1)
    row_cap, req_cap = max(rows), max(reqs)
    n_words = row_cap * (h_words + ROW_WORDS) + req_cap * REQ_WORDS
    payloads, ranks = [], []
    for n, q in zip(rows, reqs):
        payload = torch.full((n_words,), SENTINEL, dtype=torch.int32, device=DEVICE)
        counts = np.array([n - q + 1] + [1] * (q - 1), dtype=np.int32) if q else []
        cu = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        rank = SimpleNamespace(
            hidden=torch.randn(n, hidden_size, generator=gen, device=DEVICE).to(
                torch.bfloat16
            ),
            local_pos=torch.randint(0, 4, (n,), generator=gen, device=DEVICE).to(
                torch.int32
            ),
            draft=torch.randint(-1, VOCAB, (n,), generator=gen, device=DEVICE).to(
                torch.int32
            ),
            pos=torch.randint(0, 2**31 - 1, (n,), generator=gen, device=DEVICE),
            cache_row=np.arange(q, dtype=np.int32) * 3 + 1,
            temp=np.linspace(0.0, 1.5, q, dtype=np.float32),
            top_p=np.linspace(0.5, 1.0, q, dtype=np.float32),
            seed=np.array([(1 << 40) + 7 * i for i in range(q)], dtype=np.int64),
            cu=cu,
        )
        ranks.append(rank)
        if n:
            rq = np.zeros((q, REQ_WORDS), dtype=np.int32)
            rq[:, 0] = rank.cache_row
            rq[:, 1] = rank.temp.view(np.int32)
            rq[:, 2] = rank.top_p.view(np.int32)
            rq[:, 3] = (rank.seed & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
            rq[:, 4] = (rank.seed >> 32).astype(np.int32)
            rq[:, 5] = np.diff(cu)
            rq[:, 6] = cu[:-1]
            req_local = np.repeat(np.arange(q, dtype=np.int32), np.diff(cu))
            host = torch.from_numpy(np.concatenate([req_local, rq.reshape(-1)]))
            host = host.to(DEVICE)
            payload[: row_cap * h_words].view(torch.bfloat16).view(row_cap, -1)[
                :n
            ].copy_(rank.hidden)
            K._dp_pack_meta_kernel[(n + q,)](
                payload[row_cap * h_words :],
                payload[row_cap * (h_words + ROW_WORDS) :],
                host,
                rank.local_pos,
                rank.draft,
                rank.pos,
                n,
                q,
                ROW_WORDS=ROW_WORDS,
                REQ_WORDS=REQ_WORDS,
            )
        payloads.append(payload)

    num_rows, num_reqs = sum(rows), sum(reqs)
    index = torch.from_numpy(_host_index(rows, reqs)).to(DEVICE)
    out = SimpleNamespace(
        hidden=torch.empty(num_rows, hidden_size, dtype=torch.bfloat16, device=DEVICE),
        req=torch.empty(num_rows, dtype=torch.int32, device=DEVICE),
        local_pos=torch.empty(num_rows, dtype=torch.int32, device=DEVICE),
        draft=torch.empty(num_rows, dtype=torch.int32, device=DEVICE),
        pos=torch.empty(num_rows, dtype=torch.int64, device=DEVICE),
        top_p=torch.empty(num_rows, device=DEVICE),
        cache_row=torch.empty(num_reqs, dtype=torch.int32, device=DEVICE),
        temp=torch.empty(num_reqs, device=DEVICE),
        seed=torch.empty(num_reqs, dtype=torch.int64, device=DEVICE),
        cu=torch.empty(num_reqs + 1, dtype=torch.int32, device=DEVICE),
    )
    K._dp_unpack_step_kernel[(num_rows + num_reqs,)](
        _gather(payloads),
        n_words,
        row_cap,
        req_cap,
        index,
        num_rows,
        num_reqs,
        out.hidden.view(torch.int32),
        out.req,
        out.local_pos,
        out.draft,
        out.pos,
        out.top_p,
        out.cache_row,
        out.temp,
        out.seed,
        out.cu,
        H_WORDS=h_words,
        ROW_WORDS=ROW_WORDS,
        REQ_WORDS=REQ_WORDS,
        BLOCK=1024,
    )

    live = [r for r, n in zip(ranks, rows) if n]
    req_off = np.concatenate([[0], np.cumsum(reqs)])
    row_off = np.concatenate([[0], np.cumsum(rows)])
    want_req = np.concatenate(
        [
            np.repeat(np.arange(q), np.diff(r.cu)) + req_off[i]
            for i, (r, q) in enumerate(zip(ranks, reqs))
            if q
        ]
    )
    assert torch.equal(out.hidden, torch.cat([r.hidden for r in live]))
    assert out.req.cpu().numpy().tolist() == want_req.tolist()
    assert torch.equal(out.local_pos, torch.cat([r.local_pos for r in live]))
    assert torch.equal(out.draft, torch.cat([r.draft for r in live]))
    assert torch.equal(out.pos, torch.cat([r.pos for r in live]))
    top_p = np.concatenate([r.top_p for r in live])
    np.testing.assert_array_equal(out.top_p.cpu().numpy(), top_p[want_req])
    np.testing.assert_array_equal(
        out.cache_row.cpu().numpy(), np.concatenate([r.cache_row for r in live])
    )
    np.testing.assert_array_equal(
        out.temp.cpu().numpy(), np.concatenate([r.temp for r in live])
    )
    np.testing.assert_array_equal(
        out.seed.cpu().numpy(), np.concatenate([r.seed for r in live])
    )
    want_cu = np.concatenate(
        [r.cu[:-1] + row_off[i] for i, r in enumerate(ranks) if reqs[i]] + [[num_rows]]
    )
    np.testing.assert_array_equal(out.cu.cpu().numpy(), want_cu)


# ------------------------------------------------- the exchange on two GPUs

EXCHANGE_WORLD = 2
# Bytes a rank; the exchange rounds them up to 16 (4112 bytes, 1028 words).
EXCHANGE_CAPACITY = 4100
# Words a rank of the eager exchanges: growing and shrinking, one 16-byte pack,
# a partial last CTA and the full capacity.
EXCHANGE_WORDS = (4, 1028, 12, 516, 4, 1028, 36, 1028, 8)
EXCHANGE_GRAPH_WORDS = (4, 1028, 200)
EXCHANGE_REPLAYS = 200


def _exchange_pattern(rank: int, kind: int, words: int) -> torch.Tensor:
    """(rank, kind, index) as int32 bits, never the sentinel; the replay
    counter goes into bits 16-23."""
    index = torch.arange(words, dtype=torch.int32, device="cuda") & 0xFFFF
    return (rank << 28) | (kind << 24) | index


def _exchange_worker(rank: int, init_file: str, skip_file: str) -> None:
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{init_file}",
        world_size=EXCHANGE_WORLD,
        rank=rank,
        device_id=device,
    )
    try:
        # A group of its own, as the DP group is.
        group = dist.new_group(list(range(EXCHANGE_WORLD)))
        xchg = K._MulticastAllGather(group, EXCHANGE_CAPACITY, device)
        assert xchg.capacity_bytes == 4112
        xchg.allocate()
        xchg.rendezvous()
        mapped = torch.tensor([int(bool(xchg.multicast))], device=device)
        dist.all_reduce(mapped, dist.ReduceOp.MIN, group=group)
        if not mapped.item():
            if rank == 0:
                with open(skip_file, "w") as f:
                    f.write("no NVLink multicast mapping")
            return

        # Eager, against NCCL: random words with sentinels, which arrive as 0
        # on every rank, one rank late each call.
        gen = torch.Generator(device=device).manual_seed(rank)
        for step, words in enumerate(EXCHANGE_WORDS):
            x = torch.randint(
                -(2**31), 2**31 - 1, (words,), generator=gen, device=device,
                dtype=torch.int64,
            ).to(torch.int32)  # fmt: skip
            x[(rank + step) % 4 :: 7] = SENTINEL
            want = torch.empty(EXCHANGE_WORLD * words, dtype=torch.int32, device=device)
            dist.all_gather_into_tensor(want, x, group=group)
            if rank == step % EXCHANGE_WORLD:
                torch.cuda._sleep(20_000)
            out = torch.full(
                (EXCHANGE_WORLD, words), 7, dtype=torch.int32, device=device
            )
            assert xchg(x, out) is out
            assert torch.equal(out.view(-1), torch.where(want == SENTINEL, 0, want))
        with pytest.raises(AssertionError):
            # Above the capacity.
            words = xchg.capacity_bytes // 4 + 4
            xchg(
                torch.zeros(words, dtype=torch.int32, device=device),
                torch.empty(EXCHANGE_WORLD * words, dtype=torch.int32, device=device),
            )

        # A CUDA graph of exchanges of three sizes, replayed with new contents.
        counter = torch.zeros(1, dtype=torch.int32, device=device)
        errors = torch.zeros(1, dtype=torch.int64, device=device)
        mine = [
            _exchange_pattern(rank, k, n) for k, n in enumerate(EXCHANGE_GRAPH_WORDS)
        ]
        want = [
            torch.stack([_exchange_pattern(r, k, n) for r in range(EXCHANGE_WORLD)])
            for k, n in enumerate(EXCHANGE_GRAPH_WORDS)
        ]
        inputs = [torch.empty_like(m) for m in mine]
        outs = [torch.empty_like(w) for w in want]

        def body():
            counter.add_(1)
            bits = (counter & 0xFF) << 16
            for k in range(len(mine)):
                torch.add(mine[k], bits, out=inputs[k])
                xchg(inputs[k], outs[k])
            for k in range(len(mine)):
                errors.add_((outs[k] != want[k] + bits).sum())

        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            body()
        torch.cuda.current_stream(device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            body()
        for _ in range(EXCHANGE_REPLAYS):
            graph.replay()
        torch.accelerator.synchronize()
        assert errors.item() == 0
        dist.barrier(group=group)
    finally:
        torch.accelerator.synchronize()
        dist.destroy_process_group()


@pytest.mark.distributed(num_gpus=EXCHANGE_WORLD)
def test_multicast_all_gather_on_two_gpus(tmp_path):
    """`_MulticastAllGather` on a group of two GPUs: the capacity rounded up
    to 16 bytes, eager exchanges of growing and shrinking sizes up to the
    capacity bitwise against NCCL (sentinel words arrive as 0), the capacity
    check, and a CUDA graph of exchanges of three sizes replayed with new
    contents."""
    from torch._C._autograd import DeviceType
    from torch._C._distributed_c10d import _SymmetricMemory

    if torch.accelerator.device_count() < EXCHANGE_WORLD:
        pytest.skip(f"needs {EXCHANGE_WORLD} GPUs")
    if not _SymmetricMemory.has_multicast_support(DeviceType.CUDA, 0):
        pytest.skip("no NVLink multicast")
    pytest.importorskip("cutlass")
    skip_file = str(tmp_path / "skipped")
    torch.multiprocessing.spawn(
        _exchange_worker,
        args=(str(tmp_path / "init"), skip_file),
        nprocs=EXCHANGE_WORLD,
    )
    if os.path.exists(skip_file):
        with open(skip_file) as f:
            pytest.skip(f.read())
