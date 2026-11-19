# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MINIMAX_M3_SCORER_ONE_WAVE=1: the MiniMax-M3 decode index scorer
launches one wave of CTAs at batch 1 and writes the same scores."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ),
    reason="the CuTe-DSL index decode scorer is validated on SM100-family GPUs",
)

BLOCK_SIZE = 128


@pytest.mark.parametrize("num_idx_heads", [1, 2])
@pytest.mark.parametrize("seq_len", [4097, 300_000])
def test_one_wave_split_writes_the_same_scores(monkeypatch, num_idx_heads, seq_len):
    pytest.importorskip("cutlass")
    from vllm.models.minimax_m3.nvidia.ops import index_decode_score as ids

    torch.manual_seed(0)
    head_dim = 128
    max_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    seq_lens = torch.tensor([seq_len], device="cuda", dtype=torch.int32)
    block_table = torch.randperm(max_blocks, device="cuda", dtype=torch.int32)[None]
    idx_q = torch.randn(1, num_idx_heads, head_dim, device="cuda").to(
        torch.float8_e4m3fn
    )
    index_kv_cache = torch.randn(max_blocks, BLOCK_SIZE, head_dim, device="cuda").to(
        torch.float8_e4m3fn
    )
    stride = ((max_blocks + 15) // 16) * 16

    def run(one_wave: bool) -> tuple[torch.Tensor, int]:
        monkeypatch.setenv("VLLM_MINIMAX_M3_SCORER_ONE_WAVE", "1" if one_wave else "0")
        ids._one_wave_enabled.cache_clear()
        try:
            split_k = ids._decode_split_k(idx_q, 1, num_idx_heads)
            score = torch.full(
                (1, num_idx_heads, stride),
                -float("inf"),
                device="cuda",
                dtype=torch.float32,
            ).transpose(0, 1)
            ids.minimax_m3_index_decode_score_cutedsl(
                idx_q,
                index_kv_cache,
                block_table,
                seq_lens,
                max_seq_len=seq_len,
                init_blocks=0,
                local_blocks=0,
                num_kv_heads=num_idx_heads,
                decode_query_len=1,
                max_decode_query_len=1,
                score_out=score,
            )
            return score, split_k
        finally:
            ids._one_wave_enabled.cache_clear()

    ref, stock_split = run(False)
    out, one_wave_split = run(True)
    assert stock_split == ids._STOCK_SPLIT_K
    assert one_wave_split >= stock_split
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


def test_one_wave_applies_to_single_fp8_requests_only(monkeypatch):
    pytest.importorskip("cutlass")
    from vllm.models.minimax_m3.nvidia.ops import index_decode_score as ids

    monkeypatch.setenv("VLLM_MINIMAX_M3_SCORER_ONE_WAVE", "1")
    ids._one_wave_enabled.cache_clear()
    try:
        fp8 = torch.empty(1, 2, 128, device="cuda", dtype=torch.float8_e4m3fn)
        bf16 = torch.empty(1, 2, 128, device="cuda", dtype=torch.bfloat16)
        assert ids._decode_split_k(fp8, 2, 2) == ids._STOCK_SPLIT_K
        assert ids._decode_split_k(bf16, 1, 2) == ids._STOCK_SPLIT_K
        assert ids._decode_split_k(fp8, 1, 2) >= ids._STOCK_SPLIT_K
    finally:
        ids._one_wave_enabled.cache_clear()
