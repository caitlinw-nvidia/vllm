# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Planners of MiniMax-M3's capped NVFP4 prefill memory: every query keeps its
KV context, block table row and position in its chunk, and every chunk fits
the cap."""

import random

import pytest
import torch

from vllm.models.minimax_m3.nvidia import prefill_memory as pm


def _batch(seed: int, num_reqs: int, max_query: int, max_history: int):
    rng = random.Random(seed)
    query_lens = [rng.randint(0, max_query) for _ in range(num_reqs)]
    seq_lens = [q + rng.randint(1, max_history) for q in query_lens]
    qsl = [0]
    for q in query_lens:
        qsl.append(qsl[-1] + q)
    return qsl, seq_lens


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("chunk_tokens", [1, 7, 128, 1000])
def test_q8kv4_chunks_cover_every_query_once(seed, chunk_tokens):
    qsl, seq_lens = _batch(seed, num_reqs=1 + seed % 6, max_query=700, max_history=5000)
    total = qsl[-1]
    chunks = pm.plan_prefill_query_chunks(qsl, seq_lens, chunk_tokens)
    assert [c.token_start for c in chunks] == list(range(0, total, chunk_tokens))
    assert all(0 < c.token_end - c.token_start <= chunk_tokens for c in chunks)
    if chunks:
        assert chunks[-1].token_end == total
    for c in chunks:
        max_q = max_k = blocks = 0
        for r in range(c.req_start, c.req_end):
            qs, qe = max(qsl[r], c.token_start), min(qsl[r + 1], c.token_end)
            assert qs < qe or qsl[r] == qsl[r + 1]
            # Queries after the chunk are cut off the KV, so the last query
            # of the chunk keeps its absolute position.
            k = seq_lens[r] - (qsl[r + 1] - qe)
            max_q, max_k = max(max_q, qe - qs), max(max_k, k)
            blocks += pm.cdiv(k, pm.PAGE_SIZE)
        assert c.tail == qsl[c.req_end] - min(qsl[c.req_end], c.token_end)
        assert (c.max_query_len, c.max_seq_len, c.total_kv_blocks) == (
            max_q,
            max_k,
            blocks,
        )


def test_q8kv4_chunk_tensors_slice_the_prefill_metadata():
    qsl, seq_lens = [0, 5, 12, 20], [9, 30, 18]
    chunk = pm.plan_prefill_query_chunks(qsl, seq_lens, 8)[1]  # tokens 8..16
    block_table = torch.arange(3 * 4).view(3, 4)
    cu_q, cu_k, lens, table = pm.chunk_prefill_tensors(
        chunk,
        torch.tensor(qsl, dtype=torch.int32),
        torch.tensor(seq_lens, dtype=torch.int32),
        block_table,
    )
    assert (chunk.req_start, chunk.req_end, chunk.tail) == (1, 3, 4)
    assert cu_q.tolist() == [0, 4, 8]
    assert lens.tolist() == [30, 18 - 4]
    assert cu_k.tolist() == [0, 30, 44]
    assert torch.equal(table, block_table[1:3])


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("budget_pages", [64, 1024])
def test_indexer_chunks_fit_the_score_buffer(seed, budget_pages):
    qsl, seq_lens = _batch(
        seed, num_reqs=1 + seed % 5, max_query=3000, max_history=200_000
    )
    num_heads, max_gather_pages = 2, 4096
    budget = 512 * num_heads * 4 * budget_pages
    plan = pm.plan_indexer_prefill_chunks(
        qsl,
        seq_lens,
        max_gather_pages=max_gather_pages,
        num_heads=num_heads,
        score_budget_bytes=budget,
    )
    covered: dict[int, list[tuple[int, int]]] = {}
    for segments in plan:
        reqs = [s.req for s in segments]
        assert reqs == list(range(reqs[0], reqs[0] + len(reqs)))
        tokens = sum(s.num_tokens for s in segments)
        max_seq = max(s.seq_len for s in segments)
        assert len(segments) == 1 or (
            pm.indexer_score_bytes(tokens, num_heads, max_seq) <= budget
            and sum(s.history_pages for s in segments) <= max_gather_pages
        )
        for s in segments:
            q_len = qsl[s.req + 1] - qsl[s.req]
            # A cut segment's KV ends with its last query.
            assert s.seq_len == seq_lens[s.req] - (q_len - s.q_end)
            covered.setdefault(s.req, []).append((s.q_start, s.q_end))
    for r in range(len(seq_lens)):
        spans = covered[r]
        assert spans[0][0] == 0 and spans[-1][1] == qsl[r + 1] - qsl[r]
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


def test_caps_are_off_by_default(monkeypatch):
    monkeypatch.delenv(pm.Q8KV4_PREFILL_CHUNK_ENV, raising=False)
    monkeypatch.delenv(pm.INDEXER_SCORE_BUFFER_ENV, raising=False)
    assert pm.q8kv4_prefill_chunk_tokens(16384) == 16384
    assert pm.indexer_score_buffer_bytes(16384, 1 << 20, 2) == 0
    monkeypatch.setenv(pm.Q8KV4_PREFILL_CHUNK_ENV, "1024")
    assert pm.q8kv4_prefill_chunk_tokens(16384) == 1024
    assert pm.q8kv4_prefill_chunk_tokens(512) == 512
    monkeypatch.setenv(pm.Q8KV4_PREFILL_CHUNK_ENV, "-1")
    with pytest.raises(ValueError):
        pm.q8kv4_prefill_chunk_tokens(16384)
