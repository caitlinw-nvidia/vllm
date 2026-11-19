# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Memory caps for the MiniMax M3 NVFP4 prefill path.

Two opt-in caps, each off by default (unset knob = the stock behaviour):

* `VLLM_MINIMAX_M3_Q8KV4_PREFILL_CHUNK_TOKENS`: the Q8KV4 prefill split
  workspace holds 133,120 B per query token at 32 heads x top-16, reserved for
  `max_num_batched_tokens`. With a cap, the workspace is reserved for the cap
  and the attend loops over query-token chunks of at most that many tokens.
* `VLLM_MINIMAX_M3_INDEXER_SCORE_BUFFER_MB`: the Q8KV8 prefill indexer
  allocates a fresh `[tokens * heads, pages]` fp32 score buffer at every
  plan (up to 2 GiB at MNBT 32768 and a 1M context). With a cap, one buffer of
  that size is allocated in the memory-profiling run, reused by every plan,
  and prefill chunks are split so their scores fit it.

A chunk is a run of query tokens; a request cut by a chunk boundary keeps its
earlier queries as KV context. Every query of a chunk sees the same block
table row, the same absolute position (bottom-right causal alignment against
the truncated KV length) and the same top-k list as in the unchunked batch, so
per-query outputs do not change.

Pure torch and stdlib: the planners run on CPU lists and the device helpers on
any device, so all of it is unit-testable without a GPU.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

import torch

import vllm.envs as envs

PAGE_SIZE = 128

Q8KV4_PREFILL_CHUNK_ENV = "VLLM_MINIMAX_M3_Q8KV4_PREFILL_CHUNK_TOKENS"
INDEXER_SCORE_BUFFER_ENV = "VLLM_MINIMAX_M3_INDEXER_SCORE_BUFFER_MB"

_MiB = 1 << 20


def _env_nonneg_int(name: str) -> int:
    value = getattr(envs, name)
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value}")
    return value


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


# ---------------------------------------------------------------------------
# Q8KV4 prefill workspace chunking
# ---------------------------------------------------------------------------


def q8kv4_prefill_chunk_tokens(max_num_batched_tokens: int) -> int:
    """Query tokens one Q8KV4 prefill launch may cover: the env cap, else (and
    never more than) `max_num_batched_tokens`, i.e. one launch per step."""
    cap = _env_nonneg_int(Q8KV4_PREFILL_CHUNK_ENV)
    if cap == 0 or cap >= max_num_batched_tokens:
        return max_num_batched_tokens
    return cap


def q8kv4_prefill_workspace_bytes(
    tokens: int, num_q_heads: int, topk: int, head_dim: int = 128
) -> int:
    """Unstriped Q8KV4 split-workspace bytes: BF16 partials plus fp32 LSE per
    (split, token, head). 133,120 B/token at 32 heads x top-16."""
    return topk * tokens * num_q_heads * (head_dim * 2 + 4)


@dataclass(frozen=True)
class PrefillQueryChunk:
    """One Q8KV4 prefill launch over prefill-local query tokens
    `[token_start, token_end)`, which belong to prefill-local requests
    `[req_start, req_end)`. The last request has `tail` queries after the
    chunk; its KV length is shortened by `tail` so the chunk's queries keep
    their absolute positions. The first request may start before
    `token_start`; those queries stay in its KV context."""

    token_start: int
    token_end: int
    req_start: int
    req_end: int
    tail: int
    max_query_len: int
    max_seq_len: int
    total_kv_blocks: int


def plan_prefill_query_chunks(
    query_start_loc: Sequence[int],
    seq_lens: Sequence[int],
    chunk_tokens: int,
) -> list[PrefillQueryChunk]:
    """Split the prefill tokens into chunks of at most `chunk_tokens`.

    `query_start_loc` is the prefill-local `[num_prefills + 1]` prefix sum
    (starting at 0) and `seq_lens` the `[num_prefills]` total KV lengths
    (host values; an upper bound only over-sizes the host hints, exactly as in
    the unchunked metadata)."""
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")
    qsl = [int(x) for x in query_start_loc]
    sls = [int(x) for x in seq_lens]
    num_reqs = len(sls)
    if len(qsl) != num_reqs + 1 or (qsl and qsl[0] != 0):
        raise ValueError("query_start_loc must be [num_prefills + 1] starting at 0")
    total = qsl[-1] if qsl else 0
    chunks: list[PrefillQueryChunk] = []
    for t0 in range(0, total, chunk_tokens):
        t1 = min(t0 + chunk_tokens, total)
        # Requests holding the first and last token of the chunk.
        r0 = bisect.bisect_right(qsl, t0) - 1
        r_last = bisect.bisect_right(qsl, t1 - 1) - 1
        max_q = max_k = blocks = 0
        tail = 0
        for r in range(r0, r_last + 1):
            qs, qe = max(qsl[r], t0), min(qsl[r + 1], t1)
            req_tail = qsl[r + 1] - qe
            k = sls[r] - req_tail
            max_q = max(max_q, qe - qs)
            max_k = max(max_k, k)
            blocks += cdiv(k, PAGE_SIZE)
            tail = req_tail
        chunks.append(
            PrefillQueryChunk(
                token_start=t0,
                token_end=t1,
                req_start=r0,
                req_end=r_last + 1,
                tail=tail,
                max_query_len=max_q,
                max_seq_len=max_k,
                total_kv_blocks=blocks,
            )
        )
    return chunks


def chunk_prefill_tensors(
    chunk: PrefillQueryChunk,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunk-local `(cu_seqlens_q, cu_seqlens_k, seq_lens, block_table)` from
    the prefill-local device metadata; no host sync."""
    r0, r1 = chunk.req_start, chunk.req_end
    cu_q = (
        cu_seqlens_q[r0 : r1 + 1].clamp(chunk.token_start, chunk.token_end)
        - chunk.token_start
    ).to(torch.int32)
    lens = seq_lens[r0:r1]
    if chunk.tail:
        lens = lens.clone()
        lens[-1:].sub_(chunk.tail)
    cu_k = torch.empty(r1 - r0 + 1, dtype=torch.int32, device=seq_lens.device)
    cu_k[:1].zero_()
    torch.cumsum(lens, dim=0, out=cu_k[1:])
    return cu_q, cu_k, lens, block_table[r0:r1]


# ---------------------------------------------------------------------------
# Indexer prefill score buffer
# ---------------------------------------------------------------------------


def prefill_score_pitch(max_pages: int) -> int:
    """Row pitch (floats) of the Q8KV8 prefill score buffer: a multiple of 4.
    Mirrors `fmha_sm100`'s `_prefill_score_pitch`."""
    return cdiv(max_pages, 4) * 4


def prefill_score_pages(max_pages: int) -> int:
    """Columns of the score view. Mirrors `fmha_sm100`'s
    `_prefill_score_pages` so the TopK takes the same kernel family."""
    return max_pages if max_pages % 4 < 2 else cdiv(max_pages, 4) * 4


def indexer_score_bytes(num_tokens: int, num_heads: int, max_seq_len: int) -> int:
    """Bytes of the score buffer one prefill plan needs."""
    return (
        num_tokens * num_heads * prefill_score_pitch(cdiv(max_seq_len, PAGE_SIZE)) * 4
    )


def indexer_score_buffer_bytes(
    max_num_batched_tokens: int, max_model_len: int, num_heads: int
) -> int:
    """Bytes of the persistent score buffer; 0 when the cap is off.

    Clamped to what one step can ever need (MNBT tokens at `max_model_len`)
    and to at least one 128-token chunk at `max_model_len`, so a chunk can
    always make progress."""
    cap_mb = _env_nonneg_int(INDEXER_SCORE_BUFFER_ENV)
    if cap_mb == 0:
        return 0
    full = indexer_score_bytes(max_num_batched_tokens, num_heads, max_model_len)
    floor = indexer_score_bytes(
        min(PAGE_SIZE, max_num_batched_tokens), num_heads, max_model_len
    )
    return max(min(cap_mb * _MiB, full), floor)


def indexer_score_view(
    buffer: torch.Tensor, num_tokens: int, num_heads: int, max_seq_len: int
) -> torch.Tensor:
    """The `score_out` view of a flat fp32 buffer for one plan, with the same
    shape, pitch and alignment the wrapper's own fresh buffer would have."""
    max_pages = cdiv(max_seq_len, PAGE_SIZE)
    pitch = prefill_score_pitch(max_pages)
    rows = num_tokens * num_heads
    if rows * pitch > buffer.numel():
        raise ValueError(
            f"indexer score buffer holds {buffer.numel()} floats, the plan needs "
            f"{rows} x {pitch}"
        )
    return buffer[: rows * pitch].view(rows, pitch)[:, : prefill_score_pages(max_pages)]


@dataclass(frozen=True)
class IndexerSegment:
    """Prefill-local request `req`'s queries `[q_start, q_end)` (request-
    local), with KV length `seq_len` truncated after the last of them."""

    req: int
    q_start: int
    q_end: int
    seq_len: int

    @property
    def num_tokens(self) -> int:
        return self.q_end - self.q_start

    @property
    def history_pages(self) -> int:
        # Only pages before the last query's local page are ever scored.
        return (self.seq_len - 1) // PAGE_SIZE


def plan_indexer_prefill_chunks(
    query_start_loc: Sequence[int],
    seq_lens: Sequence[int],
    *,
    max_gather_pages: int,
    num_heads: int,
    score_budget_bytes: int,
) -> list[list[IndexerSegment]]:
    """Group prefill queries into indexer chunks that fit both the FP8 gather
    budget (`max_gather_pages`) and the score buffer (`score_budget_bytes`).

    Whole requests are packed in order as the request-granular planner does;
    a request is cut into query segments only when it cannot fit an empty
    chunk's score buffer by itself. A chunk then holds each request at most
    once, and only its first segment can start mid-request and only its last
    can end mid-request."""
    qsl = [int(x) for x in query_start_loc]
    sls = [int(x) for x in seq_lens]
    if len(qsl) != len(sls) + 1 or (qsl and qsl[0] != 0):
        raise ValueError("query_start_loc must be [num_prefills + 1] starting at 0")
    row_bytes = num_heads * 4

    def score_bytes(tokens: int, max_seq: int) -> int:
        return tokens * row_bytes * prefill_score_pitch(cdiv(max_seq, PAGE_SIZE))

    chunks: list[list[IndexerSegment]] = []
    cur: list[IndexerSegment] = []
    cur_tokens = cur_pages = cur_max_seq = 0

    def close() -> None:
        nonlocal cur, cur_tokens, cur_pages, cur_max_seq
        if cur:
            chunks.append(cur)
        cur, cur_tokens, cur_pages, cur_max_seq = [], 0, 0, 0

    for r, seq_len in enumerate(sls):
        q_len = qsl[r + 1] - qsl[r]
        a = 0
        # One pass even for a zero-query request, so every chunk covers a
        # contiguous run of requests (the builder slices seq_lens[lo:hi]).
        while True:
            seg = IndexerSegment(r, a, q_len, seq_len)
            fits = score_bytes(
                cur_tokens + seg.num_tokens, max(cur_max_seq, seq_len)
            ) <= score_budget_bytes and (
                not cur or cur_pages + seg.history_pages <= max_gather_pages
            )
            if not fits and cur:
                close()
                continue
            if not fits:
                # Alone in an empty chunk and still too big: cut it. The pitch
                # of the full KV length bounds every segment's.
                per_token = score_bytes(1, seq_len)
                n = max(1, score_budget_bytes // per_token)
                n = min(n, q_len - a)
                b = a + n
                seg = IndexerSegment(r, a, b, seq_len - (q_len - b))
            cur.append(seg)
            cur_tokens += seg.num_tokens
            cur_pages += seg.history_pages
            cur_max_seq = max(cur_max_seq, seg.seq_len)
            a = seg.q_end
            if a >= q_len:
                break
            close()
    close()
    return chunks
