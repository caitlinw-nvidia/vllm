# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for MiniMax M3 MSA sparse attention (CUTLASS decode and
NVFP4 KV cache)."""

import math
from types import SimpleNamespace

import pytest
import torch

from tests.kernels.quantization.nvfp4_utils import dequant_nvfp4_kv_cache
from vllm import _custom_ops as ops
from vllm.config import AttentionConfig, CUDAGraphMode
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.models.minimax_m3.common.ops.sparse_attn import (
    minimax_m3_sparse_attn_decode,
)
from vllm.models.minimax_m3.common.sparse_attention import (
    MiniMaxM3SparseBackend,
    MiniMaxM3SparseMetadata,
    MiniMaxM3SparseMetadataBuilder,
    MiniMaxM3SparsePrefillMetadata,
    MiniMaxM3SparseTritonImpl,
    select_main_backend_and_impl_cls,
)
from vllm.models.minimax_m3.nvidia import (
    sparse_attention_msa as sparse_attention_msa_module,
)
from vllm.models.minimax_m3.nvidia.model import MiniMaxM3SparseAttention
from vllm.models.minimax_m3.nvidia.msa_cutlass_sparse_decode import (
    NVFP4_BLOCK_SCALE_SHIFT,
    MSACutlassDecodeMetadata,
    MSACutlassDecodePlanCache,
    msa_cutlass_sparse_decode,
    nvfp4_kv_cache_views,
    prepare_decode_metadata,
    should_prepare_decode_metadata,
    uses_q8kv4_decode,
)
from vllm.models.minimax_m3.nvidia.sparse_attention_msa import (
    MiniMaxM3SparseMSABackend,
    MiniMaxM3SparseMSADecodeMetadata,
    MiniMaxM3SparseMSAImpl,
    MiniMaxM3SparseMSAMetadataBuilder,
    MiniMaxM3SparseMSANvfp4Backend,
    MiniMaxM3SparseMSANvfp4Impl,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum

if not current_platform.is_device_capability_family(100):
    pytest.skip(
        "fmha_sm100 sparse decode requires SM100 (Blackwell).",
        allow_module_level=True,
    )


HEAD_DIM = 128
BLOCK_SIZE = 128
TOPK = 16
DEFAULT_QUERY_LEN = 4
SM_SCALE = HEAD_DIM**-0.5


@pytest.mark.parametrize(
    (
        "batch_size",
        "decode_query_len",
        "num_q_heads",
        "num_kv_heads",
        "is_sm103",
        "expected",
    ),
    [
        pytest.param(15, 1, 64, 4, True, False, id="qlen1-below-row-floor"),
        pytest.param(16, 1, 64, 4, True, True, id="qlen1-at-row-floor"),
        pytest.param(10, 3, 32, 2, True, False, id="qlen3-below-row-floor"),
        pytest.param(11, 3, 32, 2, True, True, id="qlen3-at-row-floor"),
        pytest.param(3, 4, 64, 4, True, False, id="qlen4-below-row-floor"),
        pytest.param(4, 4, 64, 4, True, True, id="qlen4-at-row-floor"),
        pytest.param(7, 8, 16, 1, True, False, id="qlen8-below-row-floor"),
        pytest.param(8, 8, 16, 1, True, True, id="qlen8-at-row-floor"),
        pytest.param(15, 9, 64, 4, True, False, id="unmeasured-query-length"),
        pytest.param(15, 4, 8, 1, True, False, id="unmeasured-heads"),
        pytest.param(15, 4, 64, 4, False, False, id="sm100-keeps-old-floor"),
        pytest.param(16, 32, 64, 4, True, True, id="query-len-upper-bound"),
        pytest.param(16, 0, 64, 4, True, False, id="query-len-zero"),
        pytest.param(16, 33, 64, 4, True, False, id="query-len-above-bound"),
    ],
)
def test_msa_cutlass_decode_static_dispatch(
    batch_size: int,
    decode_query_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    is_sm103: bool,
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda capability: is_sm103 and capability == (10, 3),
    )
    assert (
        should_prepare_decode_metadata(
            batch_size,
            decode_query_len,
            decode_backend="cutlass",
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            kv_cache_dtype="fp8_e4m3",
            page_size=BLOCK_SIZE,
            topk_blocks=TOPK,
        )
        is expected
    )


def test_msa_cutlass_decode_static_dispatch_requires_opt_in() -> None:
    assert not should_prepare_decode_metadata(
        32,
        DEFAULT_QUERY_LEN,
        decode_backend="triton",
        num_q_heads=16,
        num_kv_heads=1,
        kv_cache_dtype="fp8_e4m3",
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
    )


def test_msa_cutlass_decode_static_dispatch_accepts_fp8_alias() -> None:
    assert should_prepare_decode_metadata(
        32,
        DEFAULT_QUERY_LEN,
        decode_backend="cutlass",
        num_q_heads=16,
        num_kv_heads=1,
        kv_cache_dtype="fp8",
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
    )


@pytest.mark.parametrize(
    "kv_cache_dtype",
    ["auto", "bfloat16", "float16", "fp8_e5m2"],
)
def test_msa_cutlass_decode_static_dispatch_requires_fp8_e4m3(
    kv_cache_dtype: str,
) -> None:
    assert not should_prepare_decode_metadata(
        32,
        DEFAULT_QUERY_LEN,
        decode_backend="cutlass",
        num_q_heads=16,
        num_kv_heads=1,
        kv_cache_dtype=kv_cache_dtype,
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
    )


def test_msa_cutlass_decode_static_dispatch_requires_sm100(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda _: False,
    )
    assert not should_prepare_decode_metadata(
        32,
        DEFAULT_QUERY_LEN,
        decode_backend="cutlass",
        num_q_heads=16,
        num_kv_heads=1,
        kv_cache_dtype="fp8",
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
    )


def test_msa_cutlass_decode_static_dispatch_query_head_limits() -> None:
    """FP8 plans fit the kv_mode 3 work list (65536 query-head rows); NVFP4
    plans run on the Q8KV4 kernel, which takes 65535 query tokens."""

    def planned(batch_size: int, kv_cache_dtype: str) -> bool:
        return should_prepare_decode_metadata(
            batch_size,
            8,
            decode_backend="cutlass",
            num_q_heads=16,
            num_kv_heads=1,
            kv_cache_dtype=kv_cache_dtype,
            page_size=BLOCK_SIZE,
            topk_blocks=TOPK,
        )

    assert planned(512, "fp8") and not planned(513, "fp8")
    assert planned(8191, "nvfp4") and not planned(8192, "nvfp4")


@pytest.mark.parametrize("decode_backend", ["cutlass", "triton"])
def test_msa_cutlass_decode_static_dispatch_nvfp4_has_no_fallback(
    decode_backend: str,
) -> None:
    """NVFP4 has no Triton decode, so it plans CUTLASS for any batch size."""
    assert should_prepare_decode_metadata(
        1,
        DEFAULT_QUERY_LEN,
        decode_backend=decode_backend,
        num_q_heads=16,
        num_kv_heads=1,
        kv_cache_dtype="nvfp4",
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
    )


def test_nvfp4_selects_msa_nvfp4_backend_and_requires_sm100(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend_cls, impl_cls = select_main_backend_and_impl_cls(
        topk_blocks=TOPK,
        kv_cache_dtype="nvfp4",
        num_kv_heads=1,
    )
    assert backend_cls is MiniMaxM3SparseMSANvfp4Backend
    assert impl_cls is MiniMaxM3SparseMSANvfp4Impl
    with pytest.raises(ValueError, match="nvfp4_4over6"):
        select_main_backend_and_impl_cls(
            topk_blocks=TOPK,
            kv_cache_dtype="nvfp4_4over6",
            num_kv_heads=1,
        )

    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda _: False,
    )
    with pytest.raises(ValueError, match="NVFP4"):
        select_main_backend_and_impl_cls(
            topk_blocks=TOPK,
            kv_cache_dtype="nvfp4",
            num_kv_heads=1,
        )


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        (None, "cutlass"),
        (AttentionBackendEnum.CUTLASS_MSA, "cutlass"),
        (AttentionBackendEnum.TRITON_MSA, "triton"),
    ],
)
def test_msa_attention_backend_alias(
    backend: AttentionBackendEnum | None,
    expected: str,
) -> None:
    config = AttentionConfig(backend=backend)
    assert config.backend is None
    assert config.minimax_m3_msa_decode_backend == expected


def test_msa_backend_owns_msa_metadata_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend_cls, impl_cls = select_main_backend_and_impl_cls(
        topk_blocks=TOPK,
        kv_cache_dtype="fp8_e4m3",
        num_kv_heads=1,
    )
    assert backend_cls is MiniMaxM3SparseMSABackend
    assert impl_cls is MiniMaxM3SparseMSAImpl

    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda _: False,
    )
    backend_cls, impl_cls = select_main_backend_and_impl_cls(
        topk_blocks=TOPK,
        kv_cache_dtype="fp8_e4m3",
        num_kv_heads=1,
    )
    assert backend_cls is MiniMaxM3SparseBackend
    assert impl_cls is MiniMaxM3SparseTritonImpl


def test_msa_metadata_builder_prepares_cutlass_for_regular_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = 16
    block_table = torch.zeros(batch, 3, dtype=torch.int32, device="cuda")
    seq_lens = torch.full((batch,), 257, dtype=torch.int32, device="cuda")
    base_metadata = SimpleNamespace(
        num_decodes=batch,
        prefill=None,
        decode=SimpleNamespace(
            block_table=block_table,
            seq_lens=seq_lens,
            decode_query_len=1,
        ),
    )
    monkeypatch.setattr(
        MiniMaxM3SparseMetadataBuilder,
        "build",
        lambda *args, **kwargs: base_metadata,
    )
    expected_metadata = object()
    monkeypatch.setattr(
        sparse_attention_msa_module,
        "prepare_decode_metadata",
        lambda *args, **kwargs: expected_metadata,
    )

    builder = object.__new__(MiniMaxM3SparseMSAMetadataBuilder)
    builder.num_q_heads = 64
    builder.num_kv_heads = 4
    builder.topk_blocks = TOPK
    builder.kv_cache_spec = SimpleNamespace(num_kv_heads=4)
    builder.kv_cache_dtype = "fp8_e4m3"
    builder.decode_backend = "cutlass"
    builder.q8kv4_decode = False
    builder.msa_cutlass_plan_cache = object()
    builder.msa_cutlass_min_batch_size = None

    metadata = builder.build(
        0,
        SimpleNamespace(
            seq_lens_cpu_upper_bound=torch.full((batch,), 257, dtype=torch.int32)
        ),
    )

    assert isinstance(metadata.decode, MiniMaxM3SparseMSADecodeMetadata)
    assert metadata.decode.decode_query_len == 1
    assert metadata.decode.msa_cutlass is expected_metadata


def test_msa_nvfp4_impls_share_one_reserved_prefill_workspace(
    default_vllm_config,
) -> None:
    """Every NVFP4 impl reserves the Q8KV4 prefill split partials at init
    (model-load time) for the largest batch — memory profiling skips
    attention, so a workspace allocated per call after the KV cache is
    sized would exceed gpu_memory_utilization (#60791) — and the per-layer
    impls share one workspace rather than reserving one each."""
    _skip_without_q8kv4_prefill(16, 1)
    max_num_batched_tokens = 256
    default_vllm_config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens
    common = dict(
        num_heads=16,
        head_size=HEAD_DIM,
        scale=SM_SCALE,
        num_kv_heads=1,
        topk_blocks=TOPK,
        sparse_block_size=BLOCK_SIZE,
    )
    impl = MiniMaxM3SparseMSANvfp4Impl(**common)
    other = MiniMaxM3SparseMSANvfp4Impl(**common)

    workspace = impl._prefill_workspace
    assert workspace is other._prefill_workspace
    assert workspace._partials is not None
    assert workspace._partials.numel() >= workspace.required_bytes(
        TOPK, max_num_batched_tokens, 16
    )


def test_msa_cutlass_plan_cache_keys_query_len(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = 16
    block_table = torch.zeros(batch, 3, dtype=torch.int32, device="cuda")
    seq_lens = torch.full((batch,), 257, dtype=torch.int32, device="cuda")
    seq_lens_cpu = torch.full((batch,), 257, dtype=torch.int32)
    plan_cache = MSACutlassDecodePlanCache()
    built_query_lens: list[int] = []

    def fake_build_plan(**kwargs):
        query_len = kwargs["decode_query_len"]
        built_query_lens.append(query_len)
        num_rows = batch * query_len
        return (
            None,
            None,
            None,
            {
                "kv_segment_lens": torch.empty(
                    num_rows, dtype=torch.int32, device="cuda"
                ),
                "qo_offset": torch.empty(num_rows, dtype=torch.int32, device="cuda"),
            },
        )

    monkeypatch.setattr(plan_cache, "_build_plan", fake_build_plan)
    first = prepare_decode_metadata(
        block_table,
        seq_lens,
        seq_lens_cpu,
        1,
        num_q_heads=64,
        num_kv_heads=4,
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
        plan_cache=plan_cache,
    )
    repeated = prepare_decode_metadata(
        block_table,
        seq_lens,
        seq_lens_cpu,
        1,
        num_q_heads=64,
        num_kv_heads=4,
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
        plan_cache=plan_cache,
    )
    different = prepare_decode_metadata(
        block_table,
        seq_lens,
        seq_lens_cpu,
        2,
        num_q_heads=64,
        num_kv_heads=4,
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
        plan_cache=plan_cache,
    )
    current_platform.synchronize()

    assert first.plan is repeated.plan
    assert different.plan is not first.plan
    assert built_query_lens == [1, 2]


def test_query_stays_valid_when_cutlass_plan_appears_on_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.envs as envs
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )

    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    envs.disable_envs_cache()

    num_tokens = 16
    layer_name = "model.layers.0.self_attn.attn"
    seq_lens = torch.full((num_tokens,), 257, dtype=torch.int32, device="cuda")
    block_table = torch.zeros(num_tokens, 3, dtype=torch.int32, device="cuda")
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device="cuda")
    decode = MiniMaxM3SparseMSADecodeMetadata(
        seq_lens=seq_lens,
        block_table=block_table,
        decode_query_len=1,
        msa_cutlass=None,
    )
    metadata = MiniMaxM3SparseMetadata(
        seq_lens=seq_lens,
        max_seq_len=257,
        slot_mapping=slot_mapping,
        num_actual_tokens=num_tokens,
        num_decodes=num_tokens,
        num_decode_tokens=num_tokens,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
    )
    forward_context = ForwardContext(
        no_compile_layers={},
        attn_metadata={layer_name: metadata},
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
    )

    impl = object.__new__(MiniMaxM3SparseMSAImpl)
    impl.use_cutlass_decode = True
    attention = SimpleNamespace(impl=impl, q_size=HEAD_DIM)
    qkv = torch.empty(num_tokens, HEAD_DIM, device="cuda")
    observed_ptrs: list[int] = []

    @eager_break_during_capture
    def run_attention(query: torch.Tensor) -> None:
        if impl.should_use_msa_decode(layer_name):
            assert query.dtype == torch.float8_e4m3fn
            observed_ptrs.append(query.data_ptr())

    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream), override_forward_context(forward_context):
        capture = BreakableCUDAGraphCapture()
        with capture:
            query = MiniMaxM3SparseAttention._allocate_query(
                attention, num_tokens, qkv.dtype, qkv.device
            )
            query.zero_()
            run_attention(query)
            qkv.zero_()

        assert capture.num_graphs == 2
        assert capture.num_eager_breaks == 1
        assert observed_ptrs == []

        decode.msa_cutlass = object()
        for _ in range(3):
            capture.replay()
        stream.synchronize()

    assert len(observed_ptrs) == 3
    assert len(set(observed_ptrs)) == 1


def _make_topk(
    seq_lens: list[int],
    num_kv_heads: int,
    query_len: int,
) -> torch.Tensor:
    topk = torch.full(
        (len(seq_lens) * query_len, num_kv_heads, TOPK),
        -1,
        dtype=torch.int32,
        device="cuda",
    )
    for request, seq_len in enumerate(seq_lens):
        for local_query in range(query_len):
            token = request * query_len + local_query
            visible_tokens = seq_len - query_len + local_query + 1
            visible_pages = math.ceil(visible_tokens / BLOCK_SIZE)
            topk[token, :, :visible_pages] = torch.arange(
                visible_pages, dtype=torch.int32, device="cuda"
            )
    return topk


@pytest.mark.parametrize(
    (
        "num_q_heads",
        "num_kv_heads",
        "num_request_pairs",
        "query_len",
        "capture_graph",
    ),
    [
        pytest.param(64, 4, 8, 1, True, id="tp1-query-len-1"),
        pytest.param(64, 4, 8, 2, False, id="tp1-query-len-2"),
        pytest.param(64, 4, 8, 3, False, id="tp1-query-len-3"),
        pytest.param(64, 4, 8, 4, True, id="tp1-query-len-4"),
        pytest.param(64, 4, 8, 8, False, id="tp1-query-len-8"),
        pytest.param(16, 1, 8, 1, True, id="tp4-query-len-1"),
        pytest.param(16, 1, 16, 4, True, id="tp4-query-len-4"),
        # Measured B300 EAGLE3 dispatch boundaries.
        pytest.param(64, 4, 2, 4, True, id="tp1-batch-4-query-len-4"),
        pytest.param(32, 2, 4, 4, True, id="tp2-batch-8-query-len-4"),
        pytest.param(16, 1, 8, 4, True, id="tp4-batch-16-query-len-4"),
    ],
)
def test_msa_cutlass_decode_matches_triton_with_interleaved_cache(
    num_q_heads: int,
    num_kv_heads: int,
    num_request_pairs: int,
    query_len: int,
    capture_graph: bool,
) -> None:
    torch.manual_seed(0)
    seq_lens_list = [257, 513] * num_request_pairs
    seq_lens_cpu = torch.tensor(seq_lens_list, dtype=torch.int32)
    seq_lens = seq_lens_cpu.cuda()
    pages_per_request = [math.ceil(seq_len / BLOCK_SIZE) for seq_len in seq_lens_list]
    num_pages = sum(pages_per_request)
    max_pages = max(pages_per_request)

    block_table = torch.zeros(
        len(seq_lens_list), max_pages, dtype=torch.int32, device="cuda"
    )
    physical_pages = torch.randperm(num_pages, dtype=torch.int32, device="cuda")
    offset = 0
    for request, request_pages in enumerate(pages_per_request):
        block_table[request, :request_pages] = physical_pages[
            offset : offset + request_pages
        ]
        offset += request_pages

    key = (
        torch.randn(
            num_pages,
            num_kv_heads,
            BLOCK_SIZE,
            HEAD_DIM,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    value = (torch.randn_like(key, dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
    kv_cache = torch.cat((key, value), dim=-1)
    assert kv_cache.stride() == (
        num_kv_heads * BLOCK_SIZE * 2 * HEAD_DIM,
        BLOCK_SIZE * 2 * HEAD_DIM,
        2 * HEAD_DIM,
        1,
    )

    num_query_tokens = len(seq_lens_list) * query_len
    query = torch.randn(
        num_query_tokens,
        num_q_heads,
        HEAD_DIM,
        dtype=torch.bfloat16,
        device="cuda",
    )
    q_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    query_fp8 = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    ops.scaled_fp8_quant(
        query.view(num_query_tokens, -1),
        scale=q_scale,
        output=query_fp8.view(num_query_tokens, -1),
    )
    query_dequantized = query_fp8.to(torch.bfloat16) * q_scale

    topk_token_major = _make_topk(seq_lens_list, num_kv_heads, query_len)
    expected = torch.empty_like(query)
    minimax_m3_sparse_attn_decode(
        query_dequantized,
        kv_cache,
        topk_token_major.transpose(0, 1),
        block_table,
        seq_lens,
        num_kv_heads,
        SM_SCALE,
        expected,
        query_len,
        k_scale=None,
        v_scale=None,
    )

    plan_cache = MSACutlassDecodePlanCache()
    metadata = prepare_decode_metadata(
        block_table,
        seq_lens,
        seq_lens_cpu,
        query_len,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
        plan_cache=plan_cache,
    )
    assert metadata.page_table.data_ptr() == block_table.data_ptr()
    actual = torch.empty_like(query)
    msa_cutlass_sparse_decode(
        query_fp8,
        kv_cache,
        topk_token_major,
        actual,
        metadata,
        scale=SM_SCALE,
        q_scale_float=1.0,
        k_scale_float=1.0,
        v_scale_float=1.0,
    )

    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    # The same captured plan must remain correct as ragged lengths change.
    updated_seq_lens_list = [129, 385] * num_request_pairs
    seq_lens.copy_(
        torch.tensor(updated_seq_lens_list, dtype=torch.int32, device="cuda")
    )
    updated_seq_lens_cpu = torch.tensor(updated_seq_lens_list, dtype=torch.int32)
    topk_token_major.copy_(_make_topk(updated_seq_lens_list, num_kv_heads, query_len))
    updated_metadata = prepare_decode_metadata(
        block_table,
        seq_lens,
        updated_seq_lens_cpu,
        query_len,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
        plan_cache=plan_cache,
    )
    assert updated_metadata.plan is metadata.plan
    assert updated_metadata.page_table.data_ptr() == metadata.page_table.data_ptr()

    minimax_m3_sparse_attn_decode(
        query_dequantized,
        kv_cache,
        topk_token_major.transpose(0, 1),
        block_table,
        seq_lens,
        num_kv_heads,
        SM_SCALE,
        expected,
        query_len,
        k_scale=None,
        v_scale=None,
    )
    msa_cutlass_sparse_decode(
        query_fp8,
        kv_cache,
        topk_token_major,
        actual,
        updated_metadata,
        scale=SM_SCALE,
        q_scale_float=1.0,
        k_scale_float=1.0,
        v_scale_float=1.0,
    )
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    if capture_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            msa_cutlass_sparse_decode(
                query_fp8,
                kv_cache,
                topk_token_major,
                actual,
                updated_metadata,
                scale=SM_SCALE,
                q_scale_float=1.0,
                k_scale_float=1.0,
                v_scale_float=1.0,
            )

        replay_seq_lens_list = [257, 513] * num_request_pairs
        seq_lens.copy_(
            torch.tensor(replay_seq_lens_list, dtype=torch.int32, device="cuda")
        )
        topk_token_major.copy_(
            _make_topk(replay_seq_lens_list, num_kv_heads, query_len)
        )
        prepare_decode_metadata(
            block_table,
            seq_lens,
            torch.tensor(replay_seq_lens_list, dtype=torch.int32),
            query_len,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            page_size=BLOCK_SIZE,
            topk_blocks=TOPK,
            plan_cache=plan_cache,
        )
        minimax_m3_sparse_attn_decode(
            query_dequantized,
            kv_cache,
            topk_token_major.transpose(0, 1),
            block_table,
            seq_lens,
            num_kv_heads,
            SM_SCALE,
            expected,
            query_len,
            k_scale=None,
            v_scale=None,
        )
        graph.replay()
        current_platform.synchronize()
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


def _make_paged_layout(
    seq_lens_list: list[int],
) -> tuple[torch.Tensor, int]:
    """Block table over a shuffled physical page pool."""
    pages_per_request = [math.ceil(seq_len / BLOCK_SIZE) for seq_len in seq_lens_list]
    num_pages = sum(pages_per_request)
    block_table = torch.zeros(
        len(seq_lens_list), max(pages_per_request), dtype=torch.int32, device="cuda"
    )
    physical_pages = torch.randperm(num_pages, dtype=torch.int32, device="cuda")
    offset = 0
    for request, request_pages in enumerate(pages_per_request):
        block_table[request, :request_pages] = physical_pages[
            offset : offset + request_pages
        ]
        offset += request_pages
    return block_table, num_pages


def _make_nvfp4_kv_cache(
    num_pages: int,
    num_kv_heads: int,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write random K/V through the NVFP4 `reshape_and_cache_flash` writer,
    whose pages hold every head's data then every head's scales per side, and
    repack them into head slots.

    Returns the packed HND cache `[pages, 2 * Hkv, 128, 72]` and its BF16
    dequantization `[pages, Hkv, 128, 2 * 128]` for the Triton reference.
    """
    num_slots = num_pages * BLOCK_SIZE
    key = torch.randn(
        num_slots, num_kv_heads, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    value = torch.randn_like(key)
    written = torch.zeros(
        num_pages,
        2 * num_kv_heads,
        BLOCK_SIZE,
        HEAD_DIM // 2 + HEAD_DIM // 16,
        dtype=torch.uint8,
        device="cuda",
    )
    k_cache, v_cache = written.transpose(1, 2).split(num_kv_heads, dim=-2)
    ops.reshape_and_cache_flash(
        key,
        value,
        k_cache,
        v_cache,
        torch.arange(num_slots, dtype=torch.int64, device="cuda"),
        kv_cache_dtype,
        k_scale,
        v_scale,
    )

    kv_cache = torch.empty_like(written)
    head_slot_views = iter(nvfp4_kv_cache_views(kv_cache))
    dequantized = []
    for side, global_scale, swizzled in (
        (written[:, :num_kv_heads], k_scale, False),
        (written[:, num_kv_heads:], v_scale, True),
    ):
        data = side.as_strided(
            (num_pages, num_kv_heads, BLOCK_SIZE, HEAD_DIM // 2),
            (side.stride(0), BLOCK_SIZE * HEAD_DIM // 2, HEAD_DIM // 2, 1),
        )
        scale = side.as_strided(
            (num_pages, num_kv_heads, BLOCK_SIZE, HEAD_DIM // 16),
            (side.stride(0), BLOCK_SIZE * HEAD_DIM // 16, HEAD_DIM // 16, 1),
            side.storage_offset() + num_kv_heads * BLOCK_SIZE * HEAD_DIM // 2,
        )
        next(head_slot_views).copy_(data)
        next(head_slot_views).copy_(scale)
        dequantized.append(
            dequant_nvfp4_kv_cache(
                data,
                scale,
                global_scale.item(),
                HEAD_DIM,
                BLOCK_SIZE,
                swizzled_scales=swizzled,
            )
        )
    return kv_cache, torch.cat(dequantized, dim=-1).to(torch.bfloat16)


def _q8kv4_kv_reference(
    kv_reference: torch.Tensor, k_scale: torch.Tensor, v_scale: torch.Tensor
) -> torch.Tensor:
    """The dequantized cache as the Q8KV4 kernels read it: block scales staged
    by 2**NVFP4_BLOCK_SCALE_SHIFT, and each code * block_scale rounded to E4M3
    for the FP8 tensor core."""
    sides = []
    for side, global_scale in zip(
        kv_reference.float().split(HEAD_DIM, dim=-1), (k_scale, v_scale)
    ):
        unit = global_scale * 2.0**NVFP4_BLOCK_SCALE_SHIFT
        sides.append((side / unit).to(torch.float8_e4m3fn).float() * unit)
    return torch.cat(sides, dim=-1).to(torch.bfloat16)


def _assert_close_fp8_prefill(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """The fp8-q prefill rounds each split's probabilities to E4M3, and the splits
    follow the SM count, so a rare element moves past the BF16 tolerance."""
    close = torch.isclose(actual, expected, atol=0.05, rtol=0.05)
    assert close.float().mean().item() > 1 - 1e-4
    torch.testing.assert_close(actual, expected, atol=0.25, rtol=0.05)


def _record_query_dtypes(
    monkeypatch: pytest.MonkeyPatch, kernel_name: str
) -> list[torch.dtype]:
    """Record the query dtype of every `fmha_sm100.sparse.<kernel_name>` call."""
    from vllm.third_party.fmha_sm100 import sparse as msa_sparse

    kernel = getattr(msa_sparse, kernel_name)
    query_dtypes: list[torch.dtype] = []

    def record(q, *args, **kwargs):
        query_dtypes.append(q.dtype)
        return kernel(q, *args, **kwargs)

    monkeypatch.setattr(msa_sparse, kernel_name, record)
    return query_dtypes


def test_nvfp4_kv_cache_views_address_head_slots() -> None:
    """Slot 2h (K) and 2h + 1 (V) hold head h's data then scales, so each head
    is one contiguous run of the page: a TP rank's page is a byte slice."""
    num_kv_heads, slot_bytes = 4, BLOCK_SIZE * (HEAD_DIM // 2 + HEAD_DIM // 16)
    kv_cache = torch.randint(
        0,
        256,
        (3, 2 * num_kv_heads, BLOCK_SIZE, HEAD_DIM // 2 + HEAD_DIM // 16),
        dtype=torch.uint8,
    )
    k_data, k_sf, v_data, v_sf = nvfp4_kv_cache_views(kv_cache)
    runs = kv_cache.view(3, num_kv_heads, 2 * slot_bytes)
    for head in range(num_kv_heads):
        expected = torch.cat(
            [v[:, head].flatten(1) for v in (k_data, k_sf, v_data, v_sf)], dim=1
        )
        assert torch.equal(runs[:, head], expected)


@pytest.mark.parametrize("mxfp8", [False, True], ids=["bf16-out", "mxfp8-out"])
def test_msa_cutlass_decode_forwards_mxfp8_output(
    monkeypatch: pytest.MonkeyPatch, mxfp8: bool
) -> None:
    """`output_mxfp8=(data, scale)` reaches fmha_sm100 as `out_mxfp8`, with
    `out=None`. Unset, fmha_sm100 gets no `out_mxfp8` keyword at all, so MSA
    kernels without the MXFP8 output are called exactly as before."""
    from vllm.third_party.fmha_sm100 import api as fmha_api

    from vllm.models.minimax_m3.nvidia import msa_cutlass_sparse_decode as decode

    calls: list[dict] = []
    monkeypatch.setattr(
        fmha_api, "fmha_sm100", lambda *args, **kwargs: calls.append(kwargs)
    )
    # As with MSA kernels that carry the MXFP8 output (vllm-project/MSA#49).
    monkeypatch.setattr(decode, "msa_supports_mxfp8_output", lambda: True)
    num_tokens, num_q_heads, num_kv_heads = 4, 16, 1
    kv_cache = torch.zeros(
        (1, 2 * num_kv_heads, BLOCK_SIZE, HEAD_DIM // 2 + HEAD_DIM // 16),
        dtype=torch.uint8,
    )
    output = (
        None
        if mxfp8
        else torch.empty(num_tokens, num_q_heads, HEAD_DIM, dtype=torch.bfloat16)
    )
    output_mxfp8 = (
        (
            torch.empty(num_tokens, num_q_heads * HEAD_DIM, dtype=torch.float8_e4m3fn),
            # UE8M0 scales, rows padded to the 128-row swizzle tile
            torch.empty(128 * num_q_heads * HEAD_DIM // 32, dtype=torch.uint8),
        )
        if mxfp8
        else None
    )
    msa_cutlass_sparse_decode(
        torch.empty(num_tokens, num_q_heads, HEAD_DIM, dtype=torch.float8_e4m3fn),
        kv_cache,
        torch.zeros(num_tokens, num_kv_heads, TOPK, dtype=torch.int32),
        output,
        MSACutlassDecodeMetadata(
            plan=object(), page_table=torch.zeros(1, 1, dtype=torch.int32)
        ),
        scale=SM_SCALE,
        q_scale_float=1.0,
        k_scale_float=1.0,
        v_scale_float=1.0,
        k_scale=torch.ones(1),
        v_scale=torch.ones(1),
        output_mxfp8=output_mxfp8,
    )
    (kwargs,) = calls
    assert kwargs["out"] is output
    if mxfp8:
        assert kwargs["out_mxfp8"] is output_mxfp8
    else:
        assert "out_mxfp8" not in kwargs


_MSA49_DECODE = ("out_mxfp8",)
_MSA49_PREFILL = ("out_mxfp8", "out_mxfp8_first_row")
_MSA49_WARMUP = ("decode_output_mxfp8",)


def _msa_entry(keywords: tuple[str, ...] | None):
    """A stand-in MSA entry point taking `keywords` (None: only **kwargs)."""
    import inspect

    def entry(*args, **kwargs) -> None:
        pass

    if keywords is not None:
        entry.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
            [inspect.Parameter("q", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
            + [
                inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
                for name in ("out", *keywords)
            ]
        )
    return entry


@pytest.mark.parametrize(
    ("decode_kw", "prefill_kw", "warmup_kw", "expected"),
    [
        # vllm-project/MSA#49: every entry point takes the MXFP8 output.
        (_MSA49_DECODE, _MSA49_PREFILL, _MSA49_WARMUP, True),
        # MSA before #49 (the pinned revision): fixed keywords, no MXFP8.
        ((), (), (), False),
        # One entry point without it is enough to decline.
        (_MSA49_DECODE, ("out_mxfp8",), _MSA49_WARMUP, False),
        (_MSA49_DECODE, _MSA49_PREFILL, (), False),
        # A bare **kwargs says nothing about the kernel.
        (None, None, None, False),
    ],
)
def test_msa_supports_mxfp8_output_reads_the_kernel_signatures(
    monkeypatch: pytest.MonkeyPatch, decode_kw, prefill_kw, warmup_kw, expected
) -> None:
    """`msa_supports_mxfp8_output` is True only when the installed MSA
    package's decode, prefill and warmup all name the MXFP8-output keywords
    of vllm-project/MSA#49."""
    import sys
    import types

    from vllm.models.minimax_m3.nvidia import msa_cutlass_sparse_decode as decode

    for name, attr, keywords in (
        ("fake_msa.api", "fmha_sm100", decode_kw),
        ("fake_msa.prefill_q8kv4", "run_prefill", prefill_kw),
        ("fake_msa", "warmup", warmup_kw),
    ):
        module = types.ModuleType(name)
        setattr(module, attr, _msa_entry(keywords))
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        decode,
        "_MSA_MXFP8_OUTPUT_KEYWORDS",
        tuple(
            (module.replace(decode._MSA, "fake_msa"), name, keywords)
            for module, name, keywords in decode._MSA_MXFP8_OUTPUT_KEYWORDS
        ),
    )
    assert decode.msa_supports_mxfp8_output.__wrapped__() is expected


def test_msa_supports_mxfp8_output_without_the_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.models.minimax_m3.nvidia import msa_cutlass_sparse_decode as decode

    monkeypatch.setattr(
        decode,
        "_MSA_MXFP8_OUTPUT_KEYWORDS",
        (("vllm.third_party.no_such_msa.api", "fmha_sm100", ("out_mxfp8",)),),
    )
    assert decode.msa_supports_mxfp8_output.__wrapped__() is False


def test_msa_cutlass_decode_refuses_mxfp8_output_without_msa49(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On MSA kernels without the MXFP8 output, `output_mxfp8` raises a clear
    error naming vllm-project/MSA#49 and the pin, and launches nothing."""
    from vllm.third_party.fmha_sm100 import api as fmha_api

    from vllm.models.minimax_m3.nvidia import msa_cutlass_sparse_decode as decode

    calls: list[dict] = []
    monkeypatch.setattr(
        fmha_api, "fmha_sm100", lambda *args, **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(decode, "msa_supports_mxfp8_output", lambda: False)
    num_tokens, num_q_heads = 4, 16
    with pytest.raises(NotImplementedError, match=r"MSA#49.*fmha_sm100\.cmake"):
        msa_cutlass_sparse_decode(
            torch.empty(num_tokens, num_q_heads, HEAD_DIM, dtype=torch.float8_e4m3fn),
            torch.zeros(
                (1, 2, BLOCK_SIZE, HEAD_DIM // 2 + HEAD_DIM // 16), dtype=torch.uint8
            ),
            torch.zeros(num_tokens, 1, TOPK, dtype=torch.int32),
            None,
            MSACutlassDecodeMetadata(
                plan=object(), page_table=torch.zeros(1, 1, dtype=torch.int32)
            ),
            scale=SM_SCALE,
            q_scale_float=1.0,
            k_scale_float=1.0,
            v_scale_float=1.0,
            k_scale=torch.ones(1),
            v_scale=torch.ones(1),
            output_mxfp8=(
                torch.empty(
                    num_tokens, num_q_heads * HEAD_DIM, dtype=torch.float8_e4m3fn
                ),
                torch.empty(128 * num_q_heads * HEAD_DIM // 32, dtype=torch.uint8),
            ),
        )
    assert not calls


@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "num_request_pairs", "query_len", "capture"),
    [
        pytest.param(64, 4, 1, 1, True, id="tp1-small-batch-query-len-1"),
        pytest.param(64, 4, 8, 8, False, id="tp1-query-len-8"),
        pytest.param(16, 1, 16, 4, True, id="tp4-query-len-4"),
        # 8 Q heads per KV head: the kernel's 8-head variant (TP8, and TP16
        # zero-padded to 8).
        pytest.param(8, 1, 16, 4, True, id="tp8-query-len-4"),
        # 1024 x 8 x 16 = 131072 query-head rows, past the kv_mode 3 work list.
        pytest.param(16, 1, 512, 8, True, id="tp4-query-len-8-1024-requests"),
    ],
)
def test_msa_cutlass_decode_nvfp4_matches_triton_on_dequantized_cache(
    num_q_heads: int,
    num_kv_heads: int,
    num_request_pairs: int,
    query_len: int,
    capture: bool,
) -> None:
    """Q8KV4 decode reads vLLM's packed NVFP4 pages, including swizzled V
    scales and device global scales, as their exact dequantized values, and a
    reused plan follows new lengths and zero-length padding requests."""
    torch.manual_seed(0)
    seq_lens_list = [257, 513] * num_request_pairs
    seq_lens_cpu = torch.tensor(seq_lens_list, dtype=torch.int32)
    seq_lens = seq_lens_cpu.cuda()
    block_table, num_pages = _make_paged_layout(seq_lens_list)
    k_scale = torch.tensor(0.5, dtype=torch.float32, device="cuda")
    v_scale = torch.tensor(2.0, dtype=torch.float32, device="cuda")
    kv_cache, kv_reference = _make_nvfp4_kv_cache(
        num_pages, num_kv_heads, "nvfp4", k_scale, v_scale
    )

    num_query_tokens = len(seq_lens_list) * query_len
    query = torch.randn(
        num_query_tokens, num_q_heads, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    query_fp8 = query.to(torch.float8_e4m3fn)
    topk = _make_topk(seq_lens_list, num_kv_heads, query_len)
    kv_reference = _q8kv4_kv_reference(kv_reference, k_scale, v_scale)

    def reference(lens: list[int]) -> torch.Tensor:
        # Padding requests (length 0) trail the batch and are not compared.
        num_reqs = sum(1 for n in lens if n > 0)
        rows = num_reqs * query_len
        expected = torch.empty_like(query[:rows])
        minimax_m3_sparse_attn_decode(
            query_fp8[:rows].to(torch.bfloat16),
            kv_reference,
            topk[:rows].transpose(0, 1),
            block_table[:num_reqs],
            seq_lens[:num_reqs],
            num_kv_heads,
            SM_SCALE,
            expected,
            query_len,
        )
        return expected

    expected = reference(seq_lens_list)

    assert should_prepare_decode_metadata(
        len(seq_lens_list),
        query_len,
        decode_backend="triton",
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        kv_cache_dtype="nvfp4",
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
    )
    plan_cache = MSACutlassDecodePlanCache()

    def prepare(lens_cpu: torch.Tensor):
        return prepare_decode_metadata(
            block_table,
            seq_lens,
            lens_cpu,
            query_len,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            page_size=BLOCK_SIZE,
            topk_blocks=TOPK,
            q8kv4=True,
            plan_cache=plan_cache,
        )

    metadata = prepare(seq_lens_cpu)
    assert "q8kv4" in metadata.plan[3]
    actual = torch.zeros_like(query)

    def run() -> None:
        msa_cutlass_sparse_decode(
            query_fp8,
            kv_cache,
            topk,
            actual,
            metadata,
            scale=SM_SCALE,
            q_scale_float=1.0,
            k_scale_float=1.0,
            v_scale_float=1.0,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    graph = None
    if capture:
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        actual.zero_()
        graph.replay()
    else:
        run()
    current_platform.synchronize()
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.05)

    # Next step on the same plan: shorter requests and, as a padded full CUDA
    # graph batch has, a trailing zero-length request.
    updated_seq_lens_list = [129, 385] * num_request_pairs
    updated_seq_lens_list[-1] = 0
    seq_lens.copy_(torch.tensor(updated_seq_lens_list, dtype=torch.int32))
    topk.copy_(_make_topk(updated_seq_lens_list, num_kv_heads, query_len))
    updated_metadata = prepare(torch.tensor(updated_seq_lens_list, dtype=torch.int32))
    assert updated_metadata.plan is metadata.plan
    expected = reference(updated_seq_lens_list)
    actual.zero_()
    if graph is not None:
        graph.replay()
    else:
        run()
    current_platform.synchronize()
    torch.testing.assert_close(
        actual[: expected.shape[0]], expected, atol=0.05, rtol=0.05
    )


def _make_prefill_metadata(
    q_lens: list[int],
    seq_lens_list: list[int],
    block_table: torch.Tensor,
    num_kv_heads: int,
) -> tuple[MiniMaxM3SparseMetadata, torch.Tensor]:
    """Prefill-only metadata (chunks over cached context) and a top-k selecting
    every causally visible page (<= TOPK per query), ending with the local one."""
    total_q = sum(q_lens)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device="cuda")
    context_lens = seq_lens - torch.tensor(q_lens, dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.zeros(len(q_lens) + 1, dtype=torch.int32, device="cuda")
    cu_seqlens_q[1:] = torch.tensor(q_lens, device="cuda").cumsum(0)
    cu_seqlens_k = torch.zeros_like(cu_seqlens_q)
    cu_seqlens_k[1:] = seq_lens.cumsum(0)
    prefill = MiniMaxM3SparsePrefillMetadata(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seq_lens=seq_lens,
        context_lens=context_lens,
        block_table=block_table,
        max_query_len=max(q_lens),
        max_seq_len=max(seq_lens_list),
        total_kv_blocks=sum(math.ceil(n / BLOCK_SIZE) for n in seq_lens_list),
    )
    metadata = MiniMaxM3SparseMetadata(
        seq_lens=seq_lens,
        max_seq_len=max(seq_lens_list),
        slot_mapping=torch.empty(total_q, dtype=torch.int64, device="cuda"),
        num_actual_tokens=total_q,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=len(q_lens),
        num_prefill_tokens=total_q,
        prefill=prefill,
    )

    topk = torch.full(
        (total_q, num_kv_heads, TOPK), -1, dtype=torch.int32, device="cuda"
    )
    token = 0
    for q_len, seq_len in zip(q_lens, seq_lens_list):
        for local_q in range(q_len):
            visible = (seq_len - q_len + local_q) // BLOCK_SIZE + 1
            assert visible <= TOPK
            topk[token, :, :visible] = torch.arange(visible, device="cuda")
            token += 1
    return metadata, topk


def _skip_without_q8kv4_prefill(num_q_heads: int, num_kv_heads: int) -> None:
    blocker = sparse_attention_msa_module._q8kv4_prefill_blocker(
        num_q_heads, num_kv_heads, BLOCK_SIZE, TOPK
    )
    if blocker is not None:
        pytest.skip(blocker)


@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads"),
    [
        pytest.param(64, 4, id="tp1"),
        pytest.param(16, 1, id="tp4"),
        # Fewer than 16 Q heads per KV head: zero-padded to 16
        # (VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=1).
        pytest.param(8, 1, id="tp8"),
        pytest.param(4, 1, id="tp16"),
    ],
)
def test_msa_prefill_nvfp4_matches_triton_on_dequantized_cache(
    num_q_heads: int,
    num_kv_heads: int,
    default_vllm_config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MSA prefill reads NVFP4 pages as their exact dequantized values,
    including chunked prefill over cached context, with the fp8 q the fused
    insert writes (the only q it writes on this path), on the CUTLASS Q8KV4
    kernel; ranks with fewer than 16 Q heads per KV head (TP8, TP16) run it
    zero-padded."""
    _skip_without_q8kv4_prefill(16 * num_kv_heads, num_kv_heads)
    if num_q_heads < 16 * num_kv_heads:
        monkeypatch.setenv("VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS", "1")
    torch.manual_seed(0)
    q_lens = [300, 128, 77]
    seq_lens_list = [300, 640, 1100]
    block_table, num_pages = _make_paged_layout(seq_lens_list)
    k_scale = torch.tensor(0.5, dtype=torch.float32, device="cuda")
    v_scale = torch.tensor(2.0, dtype=torch.float32, device="cuda")
    kv_cache, kv_reference = _make_nvfp4_kv_cache(
        num_pages, num_kv_heads, "nvfp4", k_scale, v_scale
    )

    total_q = sum(q_lens)
    metadata, topk = _make_prefill_metadata(
        q_lens, seq_lens_list, block_table, num_kv_heads
    )

    layer_name = "model.layers.0.self_attn.attn"
    q_scale = 0.5
    layer = SimpleNamespace(
        layer_name=layer_name,
        topk_indices_buffer=topk,
        _q_scale_float=q_scale,
        _k_scale=k_scale,
        _v_scale=v_scale,
    )
    query_fp8 = (
        torch.randn(
            total_q, num_q_heads * HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        / q_scale
    ).to(torch.float8_e4m3fn)
    query = query_fp8.to(torch.bfloat16) * q_scale
    kv_reference = _q8kv4_kv_reference(kv_reference, k_scale, v_scale)
    common = dict(
        num_heads=num_q_heads,
        head_size=HEAD_DIM,
        scale=SM_SCALE,
        num_kv_heads=num_kv_heads,
        topk_blocks=TOPK,
        sparse_block_size=BLOCK_SIZE,
    )
    forward_context = ForwardContext(
        no_compile_layers={},
        attn_metadata={layer_name: metadata},
        slot_mapping={},
    )
    with override_forward_context(forward_context):
        expected = MiniMaxM3SparseTritonImpl(**common).forward(
            layer, query, kv_reference, torch.empty_like(query)
        )
        # As the model calls it for NVFP4: the fp8 q is the only query.
        actual = MiniMaxM3SparseMSANvfp4Impl(**common).forward(
            layer, query_fp8, kv_cache, torch.zeros_like(query)
        )
    current_platform.synchronize()
    _assert_close_fp8_prefill(actual, expected)


@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads"),
    [pytest.param(64, 4, id="tp1"), pytest.param(16, 1, id="tp4")],
)
def test_msa_prefill_reads_the_e4m3_query_over_an_fp8_cache(
    monkeypatch: pytest.MonkeyPatch,
    num_q_heads: int,
    num_kv_heads: int,
) -> None:
    """With CUTLASS decode on, FP8 prefill (incl. chunks over cached context)
    attends with the fp8 q the fused insert writes, not a BF16 copy, and
    matches Triton on the dequantized q."""
    torch.manual_seed(0)
    q_lens = [300, 128, 77]
    seq_lens_list = [300, 640, 1100]
    block_table, num_pages = _make_paged_layout(seq_lens_list)
    kv_cache = (
        torch.randn(
            num_pages,
            num_kv_heads,
            BLOCK_SIZE,
            2 * HEAD_DIM,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.5
    ).to(torch.float8_e4m3fn)
    metadata, topk = _make_prefill_metadata(
        q_lens, seq_lens_list, block_table, num_kv_heads
    )
    layer_name = "model.layers.0.self_attn.attn"
    q_scale = 0.5
    layer = SimpleNamespace(
        layer_name=layer_name,
        topk_indices_buffer=topk,
        _q_scale_float=q_scale,
    )
    query_fp8 = (
        torch.randn(
            sum(q_lens), num_q_heads * HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        / q_scale
    ).to(torch.float8_e4m3fn)
    query = query_fp8.to(torch.bfloat16) * q_scale
    common = dict(
        num_heads=num_q_heads,
        head_size=HEAD_DIM,
        scale=SM_SCALE,
        num_kv_heads=num_kv_heads,
        kv_cache_dtype="fp8",
        topk_blocks=TOPK,
        sparse_block_size=BLOCK_SIZE,
    )
    impl = MiniMaxM3SparseMSAImpl(**common, msa_decode_backend="cutlass")
    assert impl.use_cutlass_decode
    query_dtypes = _record_query_dtypes(monkeypatch, "sparse_atten_func")
    forward_context = ForwardContext(
        no_compile_layers={},
        attn_metadata={layer_name: metadata},
        slot_mapping={},
    )
    with override_forward_context(forward_context):
        expected = MiniMaxM3SparseTritonImpl(**common).forward(
            layer, query, kv_cache, torch.empty_like(query)
        )
        # As the model calls it: the fp8 q is the only query the insert wrote.
        actual = impl.forward(layer, query_fp8, kv_cache, torch.zeros_like(query))
    current_platform.synchronize()
    assert query_dtypes == [torch.float8_e4m3fn]
    _assert_close_fp8_prefill(actual, expected)


def test_nvfp4_kv_cache_never_takes_a_bf16_query() -> None:
    """NVFP4 attention always reads an E4M3 q on the CUTLASS Q8KV4 kernels, and
    a head layout either kernel cannot serve fails at init."""
    assert uses_q8kv4_decode(kv_cache_dtype="nvfp4", num_q_heads=16, num_kv_heads=1)
    assert not uses_q8kv4_decode(
        kv_cache_dtype="fp8_e4m3", num_q_heads=16, num_kv_heads=1
    )
    with pytest.raises(ValueError, match="Q8KV4"):
        uses_q8kv4_decode(kv_cache_dtype="nvfp4", num_q_heads=4, num_kv_heads=1)
    # 8 Q heads per KV head (TP8) decodes on Q8KV4, but Q8KV4 cannot prefill it.
    with pytest.raises(ValueError, match="CUTLASS Q8KV4 prefill"):
        MiniMaxM3SparseMSANvfp4Impl(
            num_heads=8,
            head_size=HEAD_DIM,
            scale=SM_SCALE,
            num_kv_heads=1,
            topk_blocks=TOPK,
            sparse_block_size=BLOCK_SIZE,
        )


@pytest.mark.parametrize(
    "architecture",
    ["MiniMaxM3SparseForCausalLM", "MiniMaxM3SparseForConditionalGeneration"],
)
def test_nvfp4_kv_cache_with_tp8_fails_at_config_time(architecture: str) -> None:
    """An NVFP4 KV cache needs 16 query heads per KV head on each rank: the config
    check rejects TP8 (8 per KV head) before the workers start; TP1/2/4 and other
    KV cache dtypes pass."""
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    def vllm_config(tensor_parallel_size: int, cache_dtype: str) -> SimpleNamespace:
        text_config = SimpleNamespace(num_attention_heads=64, num_key_value_heads=4)
        return SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=text_config),
            cache_config=SimpleNamespace(cache_dtype=cache_dtype),
            parallel_config=SimpleNamespace(tensor_parallel_size=tensor_parallel_size),
        )

    verify = MODELS_CONFIG_MAP[architecture].verify_and_update_config
    for tensor_parallel_size in (1, 2, 4):
        verify(vllm_config(tensor_parallel_size, "nvfp4"))
    verify(vllm_config(8, "fp8"))
    with pytest.raises(ValueError, match="NVFP4 KV cache with tensor_parallel_size=8"):
        verify(vllm_config(8, "nvfp4"))


@pytest.mark.parametrize(
    "architecture",
    ["MiniMaxM3SparseForCausalLM", "MiniMaxM3SparseForConditionalGeneration"],
)
def test_nvfp4_kv_cache_with_tp8_and_tp16_pads_at_config_time(
    architecture: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=1 accepts 8 (TP8) and 4 (TP16)
    query heads per KV head with an NVFP4 KV cache: the prefill pads to 16, and
    the Q8KV4 decode serves 8 or pads 4 to 8. More than 16 per KV head is still
    refused."""
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    monkeypatch.setenv("VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS", "1")

    def vllm_config(tensor_parallel_size: int, num_kv_heads: int = 4):
        text_config = SimpleNamespace(
            num_attention_heads=64, num_key_value_heads=num_kv_heads
        )
        return SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=text_config),
            cache_config=SimpleNamespace(cache_dtype="nvfp4"),
            parallel_config=SimpleNamespace(tensor_parallel_size=tensor_parallel_size),
        )

    verify = MODELS_CONFIG_MAP[architecture].verify_and_update_config
    for tensor_parallel_size in (1, 2, 4, 8, 16):
        verify(vllm_config(tensor_parallel_size))
    with pytest.raises(ValueError, match="NVFP4 KV cache with tensor_parallel_size=1"):
        verify(vllm_config(1, num_kv_heads=2))


@pytest.mark.parametrize("heads_per_kv", [8, 4], ids=["tp8", "tp16"])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_msa_prefill_nvfp4_padded_heads_match_unpadded(
    num_kv_heads: int,
    heads_per_kv: int,
    default_vllm_config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=1, a rank with 8 or 4 Q
    heads per KV head prefills on the Q8KV4 kernel through a zero-padded
    16-head query. Each part of a 16-head rank's heads (the two TP8 or four
    TP16 ranks that split a TP4 rank) comes out bitwise as the 16-head call
    computes it."""
    _skip_without_q8kv4_prefill(16 * num_kv_heads, num_kv_heads)
    torch.manual_seed(0)
    q_lens = [300, 128, 77]
    seq_lens_list = [300, 640, 1100]
    block_table, num_pages = _make_paged_layout(seq_lens_list)
    k_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    v_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    kv_cache, _ = _make_nvfp4_kv_cache(
        num_pages, num_kv_heads, "nvfp4", k_scale, v_scale
    )
    total_q = sum(q_lens)
    metadata, topk = _make_prefill_metadata(
        q_lens, seq_lens_list, block_table, num_kv_heads
    )
    layer_name = "model.layers.0.self_attn.attn"
    layer = SimpleNamespace(
        layer_name=layer_name,
        topk_indices_buffer=topk,
        _q_scale_float=1.0,
        _k_scale=k_scale,
        _v_scale=v_scale,
    )
    query16 = torch.randn(
        total_q, num_kv_heads, 16, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    ).to(torch.float8_e4m3fn)
    common = dict(
        head_size=HEAD_DIM,
        scale=SM_SCALE,
        num_kv_heads=num_kv_heads,
        topk_blocks=TOPK,
        sparse_block_size=BLOCK_SIZE,
    )
    forward_context = ForwardContext(
        no_compile_layers={},
        attn_metadata={layer_name: metadata},
        slot_mapping={},
    )
    with override_forward_context(forward_context):
        expected = MiniMaxM3SparseMSANvfp4Impl(
            num_heads=16 * num_kv_heads, **common
        ).forward(
            layer,
            query16.view(total_q, -1),
            kv_cache,
            torch.zeros(
                total_q,
                16 * num_kv_heads * HEAD_DIM,
                dtype=torch.bfloat16,
                device="cuda",
            ),
        )
        monkeypatch.setenv("VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS", "1")
        padded = MiniMaxM3SparseMSANvfp4Impl(
            num_heads=heads_per_kv * num_kv_heads, **common
        )
        assert (
            padded.prefill_pad_heads and padded.prefill_num_heads == 16 * num_kv_heads
        )
        assert not padded.supports_mxfp8_output
        for start in range(0, 16, heads_per_kv):
            part = slice(start, start + heads_per_kv)
            actual = padded.forward(
                layer,
                query16[:, :, part].reshape(total_q, -1),
                kv_cache,
                torch.full(
                    (total_q, heads_per_kv * num_kv_heads * HEAD_DIM),
                    float("nan"),
                    dtype=torch.bfloat16,
                    device="cuda",
                ),
            )
            current_platform.synchronize()
            want = expected.view(total_q, num_kv_heads, 16, HEAD_DIM)[:, :, part]
            assert torch.equal(
                actual.view(total_q, num_kv_heads, heads_per_kv, HEAD_DIM).view(
                    torch.int16
                ),
                want.view(torch.int16),
            )
    # Nothing writes the pad heads: they stay zero across calls and layers.
    assert padded._padded_prefill is not None
    assert not padded._padded_prefill.query[:, :, heads_per_kv:].view(torch.uint8).any()


@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_msa_decode_nvfp4_padded_heads_match_unpadded(
    num_kv_heads: int, default_vllm_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=1, a rank with 4 Q heads per
    KV head (TP16) decodes on the Q8KV4 kernel through a zero-padded 8-head
    query, planned for 8 heads. Each half of an 8-head rank's heads (the two
    TP16 ranks that split a TP8 rank) comes out bitwise as the 8-head call
    computes it, and rows past the batch are not written."""
    query_len = 4
    seq_lens_list = [257, 513, 1100]
    num_rows = len(seq_lens_list) * query_len
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device="cuda")
    block_table, num_pages = _make_paged_layout(seq_lens_list)
    k_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    v_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    kv_cache, _ = _make_nvfp4_kv_cache(
        num_pages, num_kv_heads, "nvfp4", k_scale, v_scale
    )
    topk = _make_topk(seq_lens_list, num_kv_heads, query_len)
    torch.manual_seed(0)
    query8 = torch.randn(
        num_rows, num_kv_heads, 8, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    ).to(torch.float8_e4m3fn)
    layer_name = "model.layers.0.self_attn.attn"
    layer = SimpleNamespace(
        layer_name=layer_name,
        topk_indices_buffer=topk,
        _q_scale_float=1.0,
        _k_scale=k_scale,
        _v_scale=v_scale,
    )
    msa_cutlass = prepare_decode_metadata(
        block_table,
        seq_lens,
        seq_lens.cpu(),
        query_len,
        num_q_heads=8 * num_kv_heads,
        num_kv_heads=num_kv_heads,
        page_size=BLOCK_SIZE,
        topk_blocks=TOPK,
        q8kv4=True,
        plan_cache=MSACutlassDecodePlanCache(),
    )
    metadata = MiniMaxM3SparseMetadata(
        seq_lens=seq_lens,
        max_seq_len=max(seq_lens_list),
        slot_mapping=torch.empty(num_rows, dtype=torch.int64, device="cuda"),
        num_actual_tokens=num_rows,
        num_decodes=len(seq_lens_list),
        num_decode_tokens=num_rows,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=MiniMaxM3SparseMSADecodeMetadata(
            seq_lens=seq_lens,
            block_table=block_table,
            decode_query_len=query_len,
            msa_cutlass=msa_cutlass,
        ),
    )
    common = dict(
        head_size=HEAD_DIM,
        scale=SM_SCALE,
        num_kv_heads=num_kv_heads,
        topk_blocks=TOPK,
        sparse_block_size=BLOCK_SIZE,
    )
    forward_context = ForwardContext(
        no_compile_layers={},
        attn_metadata={layer_name: metadata},
        slot_mapping={},
    )
    monkeypatch.setenv("VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS", "1")
    _skip_without_q8kv4_prefill(16 * num_kv_heads, num_kv_heads)
    with override_forward_context(forward_context):
        # 8 Q heads per KV head decode as they are (and prefill padded).
        unpadded = MiniMaxM3SparseMSANvfp4Impl(num_heads=8 * num_kv_heads, **common)
        assert not unpadded.decode_pad_heads
        expected = unpadded.forward(
            layer,
            query8.view(num_rows, -1),
            kv_cache,
            torch.zeros(
                num_rows,
                8 * num_kv_heads * HEAD_DIM,
                dtype=torch.bfloat16,
                device="cuda",
            ),
        )
        padded = MiniMaxM3SparseMSANvfp4Impl(num_heads=4 * num_kv_heads, **common)
        assert padded.decode_pad_heads
        assert padded.decode_num_heads == 8 * num_kv_heads
        assert not padded.supports_mxfp8_output
        for half in (slice(0, 4), slice(4, 8)):
            output = torch.full(
                (num_rows + 2, 4 * num_kv_heads * HEAD_DIM),
                float("nan"),
                dtype=torch.bfloat16,
                device="cuda",
            )
            query = torch.zeros(
                num_rows + 2,
                num_kv_heads,
                4,
                HEAD_DIM,
                dtype=torch.float8_e4m3fn,
                device="cuda",
            )
            query[:num_rows] = query8[:, :, half]
            padded.forward(layer, query.view(num_rows + 2, -1), kv_cache, output)
            current_platform.synchronize()
            want = expected.view(num_rows, num_kv_heads, 8, HEAD_DIM)[:, :, half]
            actual = output[:num_rows].view(num_rows, num_kv_heads, 4, HEAD_DIM)
            assert torch.equal(actual.view(torch.int16), want.view(torch.int16))
            assert output[num_rows:].isnan().all()


@pytest.mark.parametrize("chunk_tokens", [100, 256])
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads"),
    [pytest.param(64, 4, id="tp1"), pytest.param(16, 1, id="tp4")],
)
def test_msa_prefill_nvfp4_capped_workspace_chunks_match_one_launch(
    num_q_heads: int,
    num_kv_heads: int,
    chunk_tokens: int,
    default_vllm_config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VLLM_MINIMAX_M3_Q8KV4_PREFILL_CHUNK_TOKENS reserves the Q8KV4 prefill
    workspace for the cap, and the prefill then runs in the query-token chunks
    the metadata builder plans. A request cut by a chunk boundary keeps its
    earlier queries as KV context, so every query's output is bitwise the
    one-launch output."""
    from dataclasses import fields, replace

    from vllm.models.minimax_m3.nvidia.sparse_attention_msa import (
        MiniMaxM3SparseMSAPrefillMetadata,
    )

    _skip_without_q8kv4_prefill(num_q_heads, num_kv_heads)
    torch.manual_seed(0)
    q_lens = [300, 128, 77]
    seq_lens_list = [300, 640, 1100]
    block_table, num_pages = _make_paged_layout(seq_lens_list)
    k_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    v_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    kv_cache, _ = _make_nvfp4_kv_cache(
        num_pages, num_kv_heads, "nvfp4", k_scale, v_scale
    )
    total_q = sum(q_lens)
    metadata, topk = _make_prefill_metadata(
        q_lens, seq_lens_list, block_table, num_kv_heads
    )
    layer_name = "model.layers.0.self_attn.attn"
    layer = SimpleNamespace(
        layer_name=layer_name,
        topk_indices_buffer=topk,
        _q_scale_float=1.0,
        _k_scale=k_scale,
        _v_scale=v_scale,
    )
    query = torch.randn(
        total_q, num_q_heads * HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    ).to(torch.float8_e4m3fn)
    common = dict(
        num_heads=num_q_heads,
        head_size=HEAD_DIM,
        scale=SM_SCALE,
        num_kv_heads=num_kv_heads,
        topk_blocks=TOPK,
        sparse_block_size=BLOCK_SIZE,
    )

    def run(impl, md) -> torch.Tensor:
        forward_context = ForwardContext(
            no_compile_layers={}, attn_metadata={layer_name: md}, slot_mapping={}
        )
        with override_forward_context(forward_context):
            out = impl.forward(
                layer,
                query,
                kv_cache,
                torch.full(
                    (total_q, num_q_heads * HEAD_DIM),
                    float("nan"),
                    dtype=torch.bfloat16,
                    device="cuda",
                ),
            )
        current_platform.synchronize()
        return out

    expected = run(MiniMaxM3SparseMSANvfp4Impl(**common), metadata)

    monkeypatch.setenv("VLLM_MINIMAX_M3_Q8KV4_PREFILL_CHUNK_TOKENS", str(chunk_tokens))
    capped = MiniMaxM3SparseMSANvfp4Impl(**common)
    # One chunk's split partials fit the workspace; the MXFP8 output, written
    # for one launch per step, is not offered with the cap.
    assert capped._prefill_workspace is not None
    assert not capped.supports_mxfp8_output
    # The metadata builder's chunk plan for this batch (prefill only).
    qsl = [0, *torch.tensor(q_lens).cumsum(0).tolist()]
    chunks = MiniMaxM3SparseMSAMetadataBuilder._prefill_chunks(
        SimpleNamespace(prefill_chunk_tokens=chunk_tokens),  # type: ignore[arg-type]
        metadata.prefill,
        SimpleNamespace(
            num_reqs=len(q_lens),
            query_start_loc_cpu=torch.tensor(qsl, dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor(seq_lens_list, dtype=torch.int32),
        ),
        0,
    )
    assert [c.token_start for c in chunks] == list(range(0, total_q, chunk_tokens))
    # At least one request is cut by a chunk boundary.
    assert any(c.token_start not in qsl for c in chunks)
    prefill = metadata.prefill
    assert prefill is not None
    chunked = replace(
        metadata,
        prefill=MiniMaxM3SparseMSAPrefillMetadata(
            **{f.name: getattr(prefill, f.name) for f in fields(prefill)},
            chunks=chunks,
        ),
    )
    actual = run(capped, chunked)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_msa_triton_decode_fallback_reads_dequantized_query_fp8() -> None:
    """With CUTLASS decode on but not planned for the batch, the Triton decode
    fallback attends with the dequantized E4M3 query."""
    torch.manual_seed(0)
    num_q_heads, num_kv_heads, q_scale = 16, 1, 0.5
    seq_lens_list = [257, 513, 129]
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device="cuda")
    block_table, num_pages = _make_paged_layout(seq_lens_list)
    kv_cache = (
        torch.randn(
            num_pages,
            num_kv_heads,
            BLOCK_SIZE,
            2 * HEAD_DIM,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    num_tokens = len(seq_lens_list)
    metadata = MiniMaxM3SparseMetadata(
        seq_lens=seq_lens,
        max_seq_len=max(seq_lens_list),
        slot_mapping=torch.empty(num_tokens, dtype=torch.int64, device="cuda"),
        num_actual_tokens=num_tokens,
        num_decodes=num_tokens,
        num_decode_tokens=num_tokens,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=MiniMaxM3SparseMSADecodeMetadata(
            seq_lens=seq_lens,
            block_table=block_table,
            decode_query_len=1,
            msa_cutlass=None,
        ),
    )
    layer_name = "model.layers.0.self_attn.attn"
    layer = SimpleNamespace(
        layer_name=layer_name,
        topk_indices_buffer=_make_topk(seq_lens_list, num_kv_heads, 1),
        _q_scale_float=q_scale,
    )
    query_fp8 = torch.randn(
        num_tokens, num_q_heads * HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    ).to(torch.float8_e4m3fn)
    query = query_fp8.to(torch.bfloat16) * q_scale
    common = dict(
        num_heads=num_q_heads,
        head_size=HEAD_DIM,
        scale=SM_SCALE,
        num_kv_heads=num_kv_heads,
        kv_cache_dtype="fp8",
        topk_blocks=TOPK,
        sparse_block_size=BLOCK_SIZE,
    )
    impl = MiniMaxM3SparseMSAImpl(**common, msa_decode_backend="cutlass")
    assert impl.use_cutlass_decode
    forward_context = ForwardContext(
        no_compile_layers={},
        attn_metadata={layer_name: metadata},
        slot_mapping={},
    )
    with override_forward_context(forward_context):
        expected = MiniMaxM3SparseTritonImpl(**common).forward(
            layer, query, kv_cache, torch.empty_like(query)
        )
        actual = impl.forward(layer, query_fp8, kv_cache, torch.zeros_like(query))
    current_platform.synchronize()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
