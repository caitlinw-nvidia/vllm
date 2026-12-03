# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 with an NVFP4 KV cache at TP8 and TP16.

The CUTLASS Q8KV4 attention kernels serve 16 query heads per KV head in
prefill and 8 or 16 in decode. With VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=1 a
rank with fewer (TP8: 8, TP16: 4) runs them on each KV group's query heads
zero-padded to 16 in prefill and, below 8, to 8 in decode, and keeps the real
heads' outputs; TP1/2/4 (16 per KV head) pass the layer's own buffers as
before, and without the switch TP8 and TP16 are refused.

These tests need neither vLLM's dependencies nor a GPU: the modules under test
are loaded by path over stand-ins for the vLLM modules they import, and
stand-in kernels check what they are given the way the real ones do. That the
real kernels give the real heads the same values as the unpadded layouts is a
GPU property, checked on a GPU.
"""

import importlib.util
import itertools
import logging
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import distribution
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
NVIDIA = Path("vllm/models/minimax_m3/nvidia")
HEAD_DIM = 128
BLOCK_SIZE = 128
TOPK = 16
MAX_NUM_BATCHED_TOKENS = 256
# MiniMax-M3.1: 64 query heads over 4 KV heads. Per-rank (query, KV) heads.
RANK_HEADS = {1: (64, 4), 2: (32, 2), 4: (16, 1), 8: (8, 1), 16: (4, 1)}
# Per rank: (prefill, decode) query heads the kernels run, with
# VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=1.
KERNEL_HEADS = {1: (64, 64), 2: (32, 32), 4: (16, 16), 8: (16, 8), 16: (16, 8)}
# The ranks that need the switch.
PADDED_TPS = (8, 16)


def _source(relative: Path) -> Path:
    for path in (ROOT / relative, ROOT / "src" / relative):
        if path.is_file():
            return path
    # CI images that test the installed wheel
    return Path(distribution("vllm").locate_file(relative))


def _module(name: str, **attrs) -> ModuleType:
    module = ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _load(relative: Path, name: str, modules: dict[str, ModuleType]) -> ModuleType:
    """Load `relative` as module `name` with `modules` in `sys.modules`."""
    spec = importlib.util.spec_from_file_location(name, _source(relative))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up while the class is created.
    modules[name] = module
    saved = {key: sys.modules.get(key) for key in modules}
    sys.modules.update(modules)
    try:
        spec.loader.exec_module(module)
    finally:
        for key, old in saved.items():
            if old is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = old
    return module


class _Platform:
    """`current_platform` on an SM100-family CUDA GPU, or on ROCm."""

    rocm = False

    def is_cuda(self) -> bool:
        return not self.rocm

    def is_rocm(self) -> bool:
        return self.rocm

    def is_device_capability(self, capability) -> bool:
        return False

    def is_device_capability_family(self, family: int) -> bool:
        return not self.rocm and family == 100


class _Logger:
    """vLLM's logger API over a stdlib logger outside the `vllm` hierarchy, so
    caplog sees the records whatever vLLM's logging config says."""

    def __init__(self, name: str) -> None:
        self._logger = logging.getLogger(f"nvfp4_head_padding_test.{name}")

    def __getattr__(self, name: str):
        return getattr(self._logger, name)

    def info_once(self, msg: str, *args, scope: str = "local") -> None:
        self._logger.info(msg, *args)

    def warning_once(self, msg: str, *args, scope: str = "local") -> None:
        self._logger.warning(msg, *args)


@dataclass
class _PrefillMetadata:
    """`MiniMaxM3SparsePrefillMetadata`."""

    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    seq_lens: torch.Tensor
    context_lens: torch.Tensor
    block_table: torch.Tensor
    max_query_len: int
    max_seq_len: int
    total_kv_blocks: int
    query_req_id: torch.Tensor | None = None
    query_abs_pos: torch.Tensor | None = None


@dataclass
class _DecodeMetadata:
    """`MiniMaxM3SparseDecodeMetadata`."""

    seq_lens: torch.Tensor
    block_table: torch.Tensor
    decode_query_len: int
    query_start_loc: torch.Tensor | None = None
    token_to_req_indices: torch.Tensor | None = None


@dataclass
class _Metadata:
    """`MiniMaxM3SparseMetadata`."""

    seq_lens: torch.Tensor
    max_seq_len: int
    slot_mapping: torch.Tensor
    num_actual_tokens: int
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int
    num_prefill_tokens: int
    prefill: _PrefillMetadata | None = None
    decode: _DecodeMetadata | None = None


class _MetadataBuilder:
    """`MiniMaxM3SparseMetadataBuilder`; `build` returns `base_metadata`."""

    base_metadata: Any = None

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device) -> None:
        self.kv_cache_spec = kv_cache_spec

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        return self.base_metadata


class _SparseImpl:
    """The attributes `MiniMaxM3SparseImpl.__init__` sets that the MSA impls
    read."""

    def __init__(
        self,
        num_heads,
        head_size,
        scale,
        num_kv_heads=None,
        kv_cache_dtype="auto",
        *,
        topk_blocks,
        sparse_block_size,
        msa_decode_backend="triton",
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.topk_blocks = topk_blocks
        self.block_size = sparse_block_size


class _Kernels:
    """The fmha_sm100 entry points the NVFP4 impl reaches. Each applies the
    real kernel's input checks, records its call, and stands in for attention
    with an output head row equal to its own query row (7.0 for a zero row,
    so a padding head's output is never mistaken for a real one)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.decode: list[SimpleNamespace] = []
        self.prefill: list[SimpleNamespace] = []
        self.csr: list[dict] = []
        self.prefill_checks: list[tuple[int, int]] = []
        self.toolchain_blocker: str | None = None

    @staticmethod
    def _attend(q: torch.Tensor, out: torch.Tensor) -> None:
        out.copy_(q.to(out.dtype))
        out[(q.view(torch.uint8) == 0).all(dim=-1)] = 7.0

    def fmha_sm100(self, q, k, v, plan, *, kv_block_indexes, out, **kwargs):
        # run_decode: one contiguous E4M3 row of the planned heads per query
        # token, written to a BF16 output of the same shape.
        assert q.dtype == torch.float8_e4m3fn and q.is_contiguous()
        assert tuple(q.shape) == (kv_block_indexes.shape[0], plan.num_q_heads, 128)
        assert out.dtype == torch.bfloat16 and out.is_contiguous()
        assert out.shape == q.shape
        self.decode.append(
            SimpleNamespace(q=q.clone(), q_ptr=q.data_ptr(), out_ptr=out.data_ptr())
        )
        self._attend(q, out)
        return out, None

    def run_prefill(self, q, paged_kv_cache, kv_cache_sf, *, out, workspace, **kw):
        # run_prefill: a contiguous E4M3 q of 16 heads per KV head.
        assert q.dtype == torch.float8_e4m3fn and q.is_contiguous()
        assert q.shape[1] == 16 * paged_kv_cache[0].shape[1]
        assert out.is_contiguous() and out.shape == q.shape
        self.prefill.append(
            SimpleNamespace(
                q=q.clone(),
                q_ptr=q.data_ptr(),
                out_ptr=out.data_ptr(),
                workspace=workspace,
                schedule=kw["schedule"],
            )
        )
        self._attend(q, out)
        return out, None

    def build_k2q_csr(self, q2k, *args, **kwargs):
        self.csr.append(kwargs)
        return torch.zeros(1, dtype=torch.int32), None, SimpleNamespace()

    def plan_blocker(self, *, num_qo_heads, num_kv_heads, **kwargs) -> str | None:
        """MSA's Q8KV4 prefill planner check, as far as the head layout goes,
        then the device's toolchain."""
        self.prefill_checks.append((num_qo_heads, num_kv_heads))
        if num_kv_heads <= 0 or num_qo_heads != 16 * num_kv_heads:
            return (
                f"{num_qo_heads} Q heads over {num_kv_heads} KV heads "
                "(kernel: 16 per KV head)"
            )
        return self.toolchain_blocker


class _PrefillWorkspace:
    def __init__(self, device_index, *, partial_bytes=0, block_scale_shift=0):
        self.device_index = device_index
        self.reserved: list[tuple[int, int, int]] = []

    def split_buffers(self, topk, total_q, num_q_heads):
        self.reserved.append((topk, total_q, num_q_heads))


def _head_slot_views(k, v):
    return k[..., :64], k[..., 64:], v[..., :64], v[..., 64:]


class _Attention:
    """`MiniMaxM3SparseAttention`, as far as the MSA warmup reads it."""

    def __init__(self, **attrs) -> None:
        self.__dict__.update(attrs)


class _IndexerNvfp4:
    num_index_heads = 1


class _IndexerMSA:
    num_index_heads = 1


@pytest.fixture(scope="module")
def env() -> SimpleNamespace:
    """The modules under test, loaded over stand-ins, and the stand-ins."""
    platform = _Platform()
    kernels = _Kernels()
    state = SimpleNamespace(forward_context=None, vllm_config=None, warmups=[])
    # `vllm.envs`, as far as the modules under test read it (set per test).
    envs = _module("vllm.envs")

    def get_kv_quant_mode(kv_cache_dtype: str) -> SimpleNamespace:
        nvfp4 = kv_cache_dtype.startswith("nvfp4") and kv_cache_dtype != "nvfp4_ds_mla"
        return SimpleNamespace(is_nvfp4=nvfp4)

    class _Enum:
        LBHNC = "LBHNC"
        BLHNC = "BLHNC"

    def jit(fn):
        return fn

    third_party = "vllm.third_party.fmha_sm100"
    modules: dict[str, ModuleType] = {
        "vllm": _module("vllm", __path__=[], envs=envs),
        "vllm.envs": envs,
        "vllm.config": _module(
            "vllm.config",
            __path__=[],
            VllmConfig=object,
            get_current_vllm_config=lambda: state.vllm_config,
            utils=SimpleNamespace(config=lambda cls: cls),
        ),
        "vllm.config.attention": _module(
            "vllm.config.attention", MiniMaxM3MSADecodeBackend=str
        ),
        "vllm.config.cache": _module("vllm.config.cache", CacheDType=str),
        "vllm.config.diffusion": _module(
            "vllm.config.diffusion",
            DiffusionConfig=type("DiffusionConfig", (), {}),
            DiffusionModelOptions=type("DiffusionModelOptions", (), {}),
        ),
        "pydantic": _module("pydantic", Field=lambda default=None, **kwargs: default),
        "vllm.forward_context": _module(
            "vllm.forward_context", get_forward_context=lambda: state.forward_context
        ),
        "vllm.logger": _module("vllm.logger", init_logger=_Logger),
        "vllm.platforms": _module("vllm.platforms", current_platform=platform),
        "vllm.tracing": _module(
            "vllm.tracing", instrument=lambda span_name: lambda fn: fn
        ),
        "vllm.triton_utils": _module(
            "vllm.triton_utils",
            tl=SimpleNamespace(constexpr=int),
            triton=SimpleNamespace(jit=jit, cdiv=lambda a, b: -(-a // b)),
        ),
        "vllm.utils.math_utils": _module(
            "vllm.utils.math_utils", round_up=lambda x, m: -(-x // m) * m
        ),
        "vllm.utils.torch_utils": _module(
            "vllm.utils.torch_utils",
            get_dtype_size=lambda dtype: dtype.itemsize,
            nvfp4_kv_cache_full_dim=lambda head_size: head_size // 2 + head_size // 16,
        ),
        "vllm.v1.attention.backend": _module(
            "vllm.v1.attention.backend",
            AttentionLayer=object,
            CommonAttentionMetadata=object,
        ),
        "vllm.v1.kv_cache_interface": _module(
            "vllm.v1.kv_cache_interface",
            AttentionSpec=object,
            KVCacheLayout=_Enum,
            get_kv_quant_mode=get_kv_quant_mode,
        ),
        "vllm.models.minimax_m3.common.ops.sparse_attn": _module(
            "vllm.models.minimax_m3.common.ops.sparse_attn",
            SPARSE_BLOCK_SIZE=BLOCK_SIZE,
            minimax_m3_sparse_attn_decode=None,
        ),
        "vllm.models.minimax_m3.common.sparse_attention": _module(
            "vllm.models.minimax_m3.common.sparse_attention",
            MiniMaxM3SparseBackend=object,
            MiniMaxM3SparseDecodeMetadata=_DecodeMetadata,
            MiniMaxM3SparseImpl=_SparseImpl,
            MiniMaxM3SparseMetadata=_Metadata,
            MiniMaxM3SparseMetadataBuilder=_MetadataBuilder,
            MiniMaxM3SparsePrefillMetadata=_PrefillMetadata,
        ),
        "vllm.models.minimax_m3.nvidia.indexer_msa": _module(
            "vllm.models.minimax_m3.nvidia.indexer_msa",
            MiniMaxM3IndexerMSAImpl=_IndexerMSA,
        ),
        "vllm.models.minimax_m3.nvidia.indexer_nvfp4": _module(
            "vllm.models.minimax_m3.nvidia.indexer_nvfp4",
            MiniMaxM3IndexerNvfp4Impl=_IndexerNvfp4,
        ),
        "vllm.models.minimax_m3.nvidia.model": _module(
            "vllm.models.minimax_m3.nvidia.model", MiniMaxM3SparseAttention=_Attention
        ),
        "vllm.model_executor.warmup.attention_warmup": _module(
            "vllm.model_executor.warmup.attention_warmup",
            mixed_batch_attention_warmup=lambda worker: None,
        ),
        third_party: _module(
            third_party,
            __path__=[],
            warmup=lambda **kwargs: state.warmups.append(kwargs) or "built",
        ),
        f"{third_party}.api": _module(
            f"{third_party}.api", fmha_sm100=kernels.fmha_sm100
        ),
        f"{third_party}.nvfp4_kv": _module(
            f"{third_party}.nvfp4_kv", nvfp4_head_slot_views=_head_slot_views
        ),
        f"{third_party}.prefill_q8kv4": _module(
            f"{third_party}.prefill_q8kv4",
            PrefillWorkspace=_PrefillWorkspace,
            run_prefill=kernels.run_prefill,
        ),
        f"{third_party}.q8kv4_prefill_adapter": _module(
            f"{third_party}.q8kv4_prefill_adapter", _plan_blocker=kernels.plan_blocker
        ),
        f"{third_party}.sparse": _module(
            f"{third_party}.sparse", build_k2q_csr=kernels.build_k2q_csr
        ),
    }
    _load(
        NVIDIA / "prefill_memory.py",
        "vllm.models.minimax_m3.nvidia.prefill_memory",
        modules,
    )
    decode = _load(
        NVIDIA / "msa_cutlass_sparse_decode.py",
        "vllm.models.minimax_m3.nvidia.msa_cutlass_sparse_decode",
        modules,
    )
    msa = _load(
        NVIDIA / "sparse_attention_msa.py",
        "vllm.models.minimax_m3.nvidia.sparse_attention_msa",
        modules,
    )
    config = _load(
        Path("vllm/model_executor/models/config.py"),
        "vllm.model_executor.models.config",
        modules,
    )
    warmup = _load(
        Path("vllm/model_executor/warmup/minimax_m3_msa_warmup.py"),
        "vllm.model_executor.warmup.minimax_m3_msa_warmup",
        modules,
    )
    return SimpleNamespace(
        modules=modules,
        decode=decode,
        msa=msa,
        config=config,
        warmup=warmup,
        envs=envs,
        platform=platform,
        kernels=kernels,
        state=state,
    )


@pytest.fixture(autouse=True)
def _installed(env, monkeypatch) -> Iterator[None]:
    """The stand-ins in `sys.modules` for the lazy imports of each test."""
    for name, module in env.modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    env.platform.rocm = False
    env.envs.__dict__.update(
        VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=False,
        VLLM_MINIMAX_M3_Q8KV4_PREFILL_CHUNK_TOKENS=0,
        VLLM_MINIMAX_M3_INDEXER_SCORE_BUFFER_MB=0,
        VLLM_BATCH_INVARIANT=False,
    )
    env.kernels.reset()
    env.state.warmups.clear()
    env.state.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    env.msa._q8kv4_prefill_blocker.cache_clear()
    yield
    env.msa._q8kv4_prefill_blocker.cache_clear()


@pytest.fixture
def pad(env) -> None:
    """VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=1."""
    env.envs.VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS = True


def _nvfp4_impl(env, num_heads: int, num_kv_heads: int):
    """The NVFP4 impl of a rank with these heads. Its per-process reservations
    (padded prefill query and output) go to the CPU: there is no GPU here."""
    cuda_device = torch.device

    def device(kind, *args):
        return cuda_device("cpu") if kind == "cuda" else cuda_device(kind, *args)

    torch_on_cpu = SimpleNamespace(**{**vars(torch), "device": device})
    saved = env.msa.torch
    env.msa.torch = torch_on_cpu
    try:
        return env.msa.MiniMaxM3SparseMSANvfp4Impl(
            num_heads,
            HEAD_DIM,
            HEAD_DIM**-0.5,
            num_kv_heads,
            topk_blocks=TOPK,
            sparse_block_size=BLOCK_SIZE,
        )
    finally:
        env.msa.torch = saved


def _builder(env, num_heads: int, num_kv_heads: int, cache_dtype: str = "nvfp4"):
    """The MSA metadata builder of a rank with these heads."""
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                num_attention_heads=num_heads, index_topk_blocks=TOPK
            )
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        attention_config=SimpleNamespace(minimax_m3_msa_decode_backend="cutlass"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS),
    )
    return env.msa.MiniMaxM3SparseMSAMetadataBuilder(
        SimpleNamespace(num_kv_heads=num_kv_heads), [], vllm_config, "cpu"
    )


def test_decode_heads_follow_the_switch(env, pad) -> None:
    """With the switch, a rank with 4 Q heads per KV head decodes 8 (its 4 real
    heads and 4 zero heads per KV head); 8 and 16 decode as they are, and so
    does every layout without the switch."""
    num_heads = env.msa.q8kv4_decode_num_heads
    for tp, (heads, kv_heads) in RANK_HEADS.items():
        assert num_heads(heads, kv_heads) == KERNEL_HEADS[tp][1], f"TP{tp}"
    assert num_heads(8, 2) == 16
    assert num_heads(2, 1) == 2
    assert num_heads(6, 4) == 6
    env.envs.VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS = False
    for heads, kv_heads in RANK_HEADS.values():
        assert num_heads(heads, kv_heads) == heads


def test_q8kv4_decode_serves_padded_layouts(env, pad) -> None:
    """The Q8KV4 decode itself still takes 8 or 16 Q heads per KV head only:
    TP16 reaches it through the padded head count."""
    uses = env.decode.uses_q8kv4_decode
    for heads, kv_heads in RANK_HEADS.values():
        heads = env.msa.q8kv4_decode_num_heads(heads, kv_heads)
        assert uses(kv_cache_dtype="nvfp4", num_q_heads=heads, num_kv_heads=kv_heads)
    assert not uses(kv_cache_dtype="fp8_e4m3", num_q_heads=4, num_kv_heads=1)
    for heads, kv_heads in ((4, 1), (32, 1), (6, 4)):
        with pytest.raises(ValueError, match="Q8KV4"):
            uses(kv_cache_dtype="nvfp4", num_q_heads=heads, num_kv_heads=kv_heads)


@pytest.mark.parametrize(
    ("num_kv_heads", "num_heads", "padded_per_kv"),
    [(1, 4, 16), (1, 4, 8), (1, 8, 16), (2, 8, 16), (2, 4, 8), (4, 16, 16)],
)
def test_pad_and_copy_back_real_heads(
    env, num_kv_heads: int, num_heads: int, padded_per_kv: int
) -> None:
    """Each KV group's real heads lead its group of padded heads, bit for bit,
    and are followed by zero heads; only the real heads' rows are copied back,
    into the row range of the layer's output they belong to. The decode's
    padded query is a fresh buffer of 8 per KV head."""
    torch.manual_seed(0)
    rows, skip = 7, 3
    query = (torch.randn(skip + rows + 2, num_heads * HEAD_DIM) * 40).to(
        torch.float8_e4m3fn
    )
    q = query.view(-1, num_heads, HEAD_DIM)[skip : skip + rows]
    query_bytes = query.view(torch.uint8).clone()
    group = num_heads // num_kv_heads

    buffer = torch.zeros(
        rows, num_kv_heads, padded_per_kv, HEAD_DIM, dtype=torch.float8_e4m3fn
    )
    padded = env.msa._pad_prefill_query(q, buffer)
    padded_decode = (
        env.msa._padded_decode_query(q, num_kv_heads) if padded_per_kv == 8 else None
    )
    for out in (padded, padded_decode):
        if out is None:
            continue
        assert out.dtype == torch.float8_e4m3fn and out.is_contiguous()
        assert out.shape == (rows, num_kv_heads * padded_per_kv, HEAD_DIM)
        groups = out.view(torch.uint8).view(rows, num_kv_heads, padded_per_kv, -1)
        real = q.view(torch.uint8).view(rows, num_kv_heads, group, -1)
        assert torch.equal(groups[:, :, :group], real)
        assert not groups[:, :, group:].any()
    assert torch.equal(query.view(torch.uint8), query_bytes)

    output = torch.full((skip + rows + 2, num_heads * HEAD_DIM), float("nan"))
    output = output.to(torch.bfloat16)
    out = output.view(-1, num_heads, HEAD_DIM)[skip : skip + rows]
    padded_out = torch.randn(rows, num_kv_heads * padded_per_kv, HEAD_DIM)
    padded_out = padded_out.to(torch.bfloat16)
    if padded_per_kv == 16:
        env.msa._unpad_prefill_output(padded_out, out)
    else:
        env.msa._unpad_prefill_output(padded_out, out, padded_per_kv)
    expected = padded_out.view(rows, num_kv_heads, padded_per_kv, -1)[:, :, :group]
    assert torch.equal(out.reshape(rows, num_kv_heads, group, -1), expected)
    assert output[:skip].isnan().all() and output[skip + rows :].isnan().all()


@pytest.mark.parametrize(
    ("tp", "cache_dtype", "planned_heads"),
    [
        (1, "nvfp4", 64),
        (2, "nvfp4", 32),
        (4, "nvfp4", 16),
        (8, "nvfp4", 8),
        (16, "nvfp4", 8),
        (16, "fp8_e4m3", 4),
    ],
)
def test_builder_plans_the_heads_decode_runs(
    env, pad, monkeypatch, tp: int, cache_dtype: str, planned_heads: int
) -> None:
    """The metadata builder plans Q8KV4 decode for the padded head count (the
    q the impl hands the kernel); other caches plan the rank's heads."""
    heads, kv_heads = RANK_HEADS[tp]
    builder = _builder(env, heads, kv_heads, cache_dtype)
    assert builder.num_q_heads == planned_heads
    assert builder.q8kv4_decode == (cache_dtype == "nvfp4")

    batch = 16
    builder.base_metadata = SimpleNamespace(
        num_decodes=batch,
        prefill=None,
        decode=SimpleNamespace(
            block_table=torch.zeros(batch, 3, dtype=torch.int32),
            seq_lens=torch.full((batch,), 257, dtype=torch.int32),
            decode_query_len=4,
        ),
    )
    checked, prepared = [], []
    should_prepare = env.msa.should_prepare_decode_metadata
    monkeypatch.setattr(
        env.msa,
        "should_prepare_decode_metadata",
        lambda *args, **kwargs: (
            checked.append(kwargs) or should_prepare(*args, **kwargs)
        ),
    )
    monkeypatch.setattr(
        env.msa,
        "prepare_decode_metadata",
        lambda *args, **kwargs: prepared.append(kwargs) or "plan",
    )
    metadata = builder.build(
        0,
        SimpleNamespace(
            seq_lens_cpu_upper_bound=torch.full((batch,), 257, dtype=torch.int32)
        ),
    )
    assert metadata.decode.msa_cutlass == "plan"
    assert [kwargs["num_q_heads"] for kwargs in checked + prepared] == [
        planned_heads
    ] * 2
    assert prepared[0]["q8kv4"] == (cache_dtype == "nvfp4")


def test_builder_without_the_switch_refuses_tp16(env) -> None:
    """Without the switch nothing is padded: the builder of a TP16 rank with
    an NVFP4 cache fails as before, and TP8 plans its own 8 heads."""
    with pytest.raises(ValueError, match="Q8KV4"):
        _builder(env, *RANK_HEADS[16])
    assert _builder(env, *RANK_HEADS[8]).num_q_heads == 8


@pytest.mark.parametrize("tp", sorted(RANK_HEADS))
def test_nvfp4_impl_head_counts(env, pad, tp: int) -> None:
    """The NVFP4 impl runs each kernel on the padded head count, checks the
    prefill kernel for that count, and reserves the prefill split workspace for
    it: at TP8/TP16 the same workspace as TP4's. The padded ranks do not offer
    the MXFP8 output."""
    heads, kv_heads = RANK_HEADS[tp]
    impl = _nvfp4_impl(env, heads, kv_heads)
    prefill_heads, decode_heads = KERNEL_HEADS[tp]
    assert (impl.prefill_num_heads, impl.decode_num_heads) == (
        prefill_heads,
        decode_heads,
    )
    assert impl.prefill_pad_heads == (tp in PADDED_TPS)
    assert impl.decode_pad_heads == (tp == 16)
    assert impl.supports_mxfp8_output == (tp not in PADDED_TPS)
    assert env.kernels.prefill_checks == [(prefill_heads, kv_heads)]
    workspace = impl._prefill_workspace
    assert workspace.reserved == [(TOPK, MAX_NUM_BATCHED_TOKENS, prefill_heads)]
    if tp in PADDED_TPS:
        tp4 = _nvfp4_impl(env, *RANK_HEADS[4])
        assert tp4._prefill_workspace is workspace
        assert impl._padded_prefill is not None
        assert impl._padded_prefill.max_tokens == MAX_NUM_BATCHED_TOKENS
    else:
        assert impl._padded_prefill is None


@pytest.mark.parametrize("tp", PADDED_TPS)
def test_nvfp4_impl_without_the_switch_refuses_padded_ranks(env, tp: int) -> None:
    """Without the switch TP8 and TP16 are refused at init, as before: the
    Q8KV4 prefill serves 16 Q heads per KV head only."""
    with pytest.raises(ValueError, match="CUTLASS Q8KV4 prefill"):
        _nvfp4_impl(env, *RANK_HEADS[tp])


def test_nvfp4_impl_rejects_layouts_padding_cannot_serve(env, pad) -> None:
    """More than 16 Q heads per KV head fails at init, and so does a device
    the padded prefill kernel cannot run on."""
    with pytest.raises(ValueError, match="CUTLASS Q8KV4 prefill"):
        _nvfp4_impl(env, 32, 1)
    env.kernels.toolchain_blocker = "CUDA 13.4+ toolkit required"
    with pytest.raises(ValueError, match="Q8KV4 prefill.*CUDA 13.4"):
        _nvfp4_impl(env, 4, 1)


def _batch(num_heads: int, num_kv_heads: int, kinds: str, decode_heads: int):
    """A decode-first batch of `kinds` ("decode", "prefill" or "mixed") over an
    NVFP4 cache, with two trailing padding rows past the actual tokens."""
    torch.manual_seed(0)
    decode_reqs, decode_len = (3, 2) if kinds != "prefill" else (0, 1)
    prefill_lens = [5, 3] if kinds != "decode" else []
    nd = decode_reqs * decode_len
    num_tokens = nd + sum(prefill_lens)
    rows = num_tokens + 2
    query = (torch.randn(rows, num_heads * HEAD_DIM) * 40).to(torch.float8_e4m3fn)
    seq_lens = torch.full((max(decode_reqs, 1),), 300, dtype=torch.int32)
    prefill = None
    if prefill_lens:
        cu = torch.tensor([0, *itertools.accumulate(prefill_lens)], dtype=torch.int32)
        prefill = _PrefillMetadata(
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            seq_lens=torch.tensor(prefill_lens, dtype=torch.int32),
            context_lens=torch.zeros(len(prefill_lens), dtype=torch.int32),
            block_table=torch.zeros(len(prefill_lens), 1, dtype=torch.int32),
            max_query_len=max(prefill_lens),
            max_seq_len=max(prefill_lens),
            total_kv_blocks=len(prefill_lens),
        )
    metadata = _Metadata(
        seq_lens=seq_lens,
        max_seq_len=300,
        slot_mapping=torch.zeros(rows, dtype=torch.int64),
        num_actual_tokens=num_tokens,
        num_decodes=decode_reqs,
        num_decode_tokens=nd,
        num_prefills=len(prefill_lens),
        num_prefill_tokens=num_tokens - nd,
        prefill=prefill,
    )
    layer = SimpleNamespace(
        layer_name="model.layers.0.self_attn.attn",
        topk_indices_buffer=torch.zeros(rows, num_kv_heads, TOPK, dtype=torch.int32),
        _q_scale_float=1.0,
        _k_scale=torch.ones(()),
        _v_scale=torch.ones(()),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    kv_cache = torch.zeros(4, 2 * num_kv_heads, BLOCK_SIZE, 72, dtype=torch.uint8)
    output = torch.full((rows, num_heads * HEAD_DIM), float("nan"))
    return SimpleNamespace(
        nd=nd,
        num_tokens=num_tokens,
        decode_shape=(decode_reqs, decode_len, decode_heads),
        query=query,
        metadata=metadata,
        layer=layer,
        kv_cache=kv_cache,
        output=output.to(torch.bfloat16),
    )


def _forward(env, impl, batch, decode_heads: int) -> torch.Tensor:
    """Run `impl` on `batch` with a decode plan for `decode_heads` Q heads."""
    decode_reqs, decode_len, _ = batch.decode_shape
    if decode_reqs:
        batch.metadata.decode = env.msa.MiniMaxM3SparseMSADecodeMetadata(
            seq_lens=batch.metadata.seq_lens,
            block_table=torch.zeros(decode_reqs, 3, dtype=torch.int32),
            decode_query_len=decode_len,
            msa_cutlass=env.decode.MSACutlassDecodeMetadata(
                plan=SimpleNamespace(num_q_heads=decode_heads),
                page_table=torch.zeros(3 * decode_reqs, dtype=torch.int32),
            ),
        )
    env.state.forward_context = SimpleNamespace(
        attn_metadata={batch.layer.layer_name: batch.metadata}
    )
    return impl.forward(batch.layer, batch.query, batch.kv_cache, batch.output)


def _check_padded_calls(calls, q, rows_of_call, heads: int, num_kv_heads: int):
    """Each call's query is the padded `heads` of its rows of `q` (real heads
    first in each KV group, zero heads after); unpadded calls read `q` itself."""
    num_heads = q.shape[1]
    group = num_heads // num_kv_heads
    for call, rows in zip(calls, rows_of_call, strict=True):
        padded = call.q.view(torch.uint8).unflatten(1, (num_kv_heads, -1))
        assert padded.shape[2] == heads // num_kv_heads
        real = q[rows].view(torch.uint8).unflatten(1, (num_kv_heads, -1))
        if heads == num_heads:
            assert call.q_ptr == q[rows].data_ptr()
        assert torch.equal(padded[:, :, :group], real)
        assert not padded[:, :, group:].any()


@pytest.mark.parametrize("kinds", ["decode", "prefill", "mixed"])
@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads"),
    [pytest.param(*RANK_HEADS[16], id="tp16"), pytest.param(*RANK_HEADS[8], id="tp8")]
    + [
        pytest.param(8, 2, id="two-kv-groups-tp16"),
        pytest.param(16, 2, id="two-kv-groups-tp8"),
    ],
)
def test_nvfp4_forward_pads_each_kernel_side(
    env, pad, kinds: str, num_heads: int, num_kv_heads: int
) -> None:
    """Decode and prefill each hand their kernel the padded query (real heads
    first in each KV group, zero heads after), planned and scheduled for the
    padded head count, and only the real heads' outputs reach the layer's
    output rows; padding rows past the batch stay untouched."""
    builder = _builder(env, num_heads, num_kv_heads)
    impl = _nvfp4_impl(env, num_heads, num_kv_heads)
    batch = _batch(num_heads, num_kv_heads, kinds, builder.num_q_heads)
    nd, num_tokens = batch.nd, batch.num_tokens

    output = _forward(env, impl, batch, builder.num_q_heads)

    kernels = env.kernels
    q = batch.query.view(-1, num_heads, HEAD_DIM)
    if kinds != "prefill":
        assert builder.num_q_heads == impl.decode_num_heads
        _check_padded_calls(
            kernels.decode, q, [slice(0, nd)], impl.decode_num_heads, num_kv_heads
        )
    if kinds != "decode":
        _check_padded_calls(
            kernels.prefill,
            q,
            [slice(nd, num_tokens)],
            impl.prefill_num_heads,
            num_kv_heads,
        )
        assert [kwargs["qhead_per_kv"] for kwargs in kernels.csr] == [16]
        assert kernels.prefill[0].workspace is impl._prefill_workspace
    assert len(kernels.decode) == (kinds != "prefill")
    assert len(kernels.prefill) == (kinds != "decode")

    out = output.view(-1, num_heads, HEAD_DIM)
    assert torch.equal(out[:num_tokens], q[:num_tokens].to(torch.bfloat16))
    assert out[num_tokens:].isnan().all()


@pytest.mark.parametrize("tp", PADDED_TPS)
def test_nvfp4_forward_pads_each_capped_prefill_chunk(env, pad, tp: int) -> None:
    """With the prefill workspace capped (VLLM_MINIMAX_M3_Q8KV4_PREFILL_CHUNK_
    TOKENS), the padded query and output are reserved for the cap, and every
    chunk's launch reads its own rows padded, into the right output rows."""
    cap = 4
    env.envs.VLLM_MINIMAX_M3_Q8KV4_PREFILL_CHUNK_TOKENS = cap
    heads, kv_heads = RANK_HEADS[tp]
    builder = _builder(env, heads, kv_heads)
    impl = _nvfp4_impl(env, heads, kv_heads)
    assert impl._padded_prefill is not None
    assert impl._padded_prefill.max_tokens == cap
    assert impl._prefill_workspace.reserved == [(TOPK, cap, 16 * kv_heads)]
    batch = _batch(heads, kv_heads, "mixed", builder.num_q_heads)
    nd, num_tokens = batch.nd, batch.num_tokens
    qsl = torch.tensor([0, 2, 4, 6, 11, 14], dtype=torch.int32)
    builder.base_metadata = batch.metadata
    metadata = builder.build(
        0,
        SimpleNamespace(
            num_reqs=5,
            query_start_loc_cpu=qsl,
            seq_lens_cpu_upper_bound=torch.tensor(
                [300, 300, 300, 5, 3], dtype=torch.int32
            ),
        ),
    )
    chunks = metadata.prefill.chunks
    assert chunks is not None and len(chunks) > 1
    batch.metadata = metadata

    output = _forward(env, impl, batch, builder.num_q_heads)

    q = batch.query.view(-1, heads, HEAD_DIM)
    _check_padded_calls(
        env.kernels.prefill,
        q,
        [slice(nd + c.token_start, nd + c.token_end) for c in chunks],
        16 * kv_heads,
        kv_heads,
    )
    _check_padded_calls(
        env.kernels.decode, q, [slice(0, nd)], impl.decode_num_heads, kv_heads
    )
    out = output.view(-1, heads, HEAD_DIM)
    assert torch.equal(out[:num_tokens], q[:num_tokens].to(torch.bfloat16))
    assert out[num_tokens:].isnan().all()


@pytest.mark.parametrize("switch", [False, True])
def test_nvfp4_forward_tp4_passes_the_layer_buffers(
    env, monkeypatch, switch: bool
) -> None:
    """TP4 (16 Q heads per KV head) hands both kernels views of the layer's own
    query and output, as before padding existed, with or without the switch:
    nothing is padded or copied."""

    def never(*args, **kwargs):
        raise AssertionError("TP4 must not pad")

    env.envs.VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS = switch
    for name in ("_pad_prefill_query", "_unpad_prefill_output", "_padded_decode_query"):
        monkeypatch.setattr(env.msa, name, never)
    heads, kv_heads = RANK_HEADS[4]
    impl = _nvfp4_impl(env, heads, kv_heads)
    builder = _builder(env, heads, kv_heads)
    batch = _batch(heads, kv_heads, "mixed", builder.num_q_heads)
    nd = batch.nd

    output = _forward(env, impl, batch, builder.num_q_heads)

    (decode,), (prefill,) = env.kernels.decode, env.kernels.prefill
    query = batch.query.view(-1, heads, HEAD_DIM)
    out = output.view(-1, heads, HEAD_DIM)
    assert (decode.q_ptr, decode.out_ptr) == (query.data_ptr(), out.data_ptr())
    assert (prefill.q_ptr, prefill.out_ptr) == (
        query[nd].data_ptr(),
        out[nd].data_ptr(),
    )
    assert [kwargs["qhead_per_kv"] for kwargs in env.kernels.csr] == [16]
    assert torch.equal(out[: batch.num_tokens], query[: batch.num_tokens].to(out.dtype))


def test_prefill_csr_defaults_to_the_layer_heads(env) -> None:
    """The BF16/FP8 impl's prefill CSR keeps grouping the layer's own heads."""
    impl = object.__new__(env.msa.MiniMaxM3SparseMSAImpl)
    impl.num_heads, impl.num_kv_heads = 4, 1
    p = _PrefillMetadata(
        cu_seqlens_q=torch.zeros(2, dtype=torch.int32),
        cu_seqlens_k=torch.zeros(2, dtype=torch.int32),
        seq_lens=torch.zeros(1, dtype=torch.int32),
        context_lens=torch.zeros(1, dtype=torch.int32),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        max_query_len=1,
        max_seq_len=1,
        total_kv_blocks=1,
    )
    topk = torch.zeros(3, 1, TOPK, dtype=torch.int32)
    impl._build_prefill_csr(topk, 1, 3, p)
    impl._build_prefill_csr(topk, 1, 3, p, qhead_per_kv=16)
    assert [kwargs["qhead_per_kv"] for kwargs in env.kernels.csr] == [4, 16]


def _vllm_config(tp: int, cache_dtype: str, num_kv_heads: int = 4) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                num_attention_heads=64, num_key_value_heads=num_kv_heads
            )
        ),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
    )


@pytest.mark.parametrize(
    "architecture",
    ["MiniMaxM3SparseForCausalLM", "MiniMaxM3SparseForConditionalGeneration"],
)
def test_config_check_accepts_padded_ranks_with_the_switch(
    env, architecture: str
) -> None:
    """With the switch an NVFP4 KV cache runs at TP8 and TP16; without it
    both still fail before the workers start. TP1/2/4 and other KV cache dtypes
    pass either way, and more than 16 Q heads per KV head always fails."""
    verify = env.config.MODELS_CONFIG_MAP[architecture].verify_and_update_config
    for switch in (False, True):
        env.envs.VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS = switch
        for tp in (1, 2, 4):
            verify(_vllm_config(tp, "nvfp4"))
        verify(_vllm_config(16, "fp8"))
        for tp in PADDED_TPS:
            if switch:
                verify(_vllm_config(tp, "nvfp4"))
            else:
                with pytest.raises(
                    ValueError,
                    match=f"tensor_parallel_size={tp} yet.*8 or 4 with "
                    "VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=1",
                ):
                    verify(_vllm_config(tp, "nvfp4"))
        # 32 Q heads per KV head on every rank.
        with pytest.raises(ValueError, match="tensor_parallel_size=1 yet"):
            verify(_vllm_config(1, "nvfp4", num_kv_heads=2))


def _warmup_kwargs(tp: int) -> dict[str, Any]:
    """`fmha_sm100.warmup`'s arguments for a rank of MiniMax-M3.1 with NVFP4
    caches and three DSpark tokens, as one call builds them unpadded."""
    heads, kv_heads = RANK_HEADS[tp]
    return dict(
        kv_cache_dtype="nvfp4",
        index_cache_dtype="nvfp4",
        num_q_heads=heads,
        num_kv_heads=kv_heads,
        topk=TOPK,
        decode_query_lens=range(1, 5),
        num_index_heads=1,
        page_size=BLOCK_SIZE,
        decode_backend="q8kv4",
        block_scale_shift=0,
        sparse_decode=True,
        sparse_prefill=True,
        prefill_backend="q8kv4",
        device=torch.device("cuda", 0),
    )


@pytest.mark.parametrize("tp", sorted(RANK_HEADS))
def test_warmup_builds_each_side_at_its_padded_head_count(env, pad, tp: int) -> None:
    """The MSA warmup prebuilds the kernels at the head counts they run: one
    call for TP1/2/4 as before, and at TP8/TP16 decode (with the indexer, at
    the padded decode's 8 per KV head at TP16) and prefill (at 16 per KV head)
    separately, since `fmha_sm100.warmup` takes one count."""
    heads, kv_heads = RANK_HEADS[tp]
    module = _Attention(
        impl=_nvfp4_impl(env, heads, kv_heads),
        indexer=SimpleNamespace(impl=_IndexerNvfp4()),
        kv_cache_dtype="nvfp4",
        num_heads=heads,
        num_kv_heads=kv_heads,
        uses_mxfp8_attn_output=lambda: False,
    )
    worker = SimpleNamespace(
        vllm_config=env.state.vllm_config,
        get_model=lambda: SimpleNamespace(modules=lambda: [module]),
    )

    env.warmup.minimax_m3_msa_warmup(worker)

    base = _warmup_kwargs(tp)
    prefill_heads, decode_heads = KERNEL_HEADS[tp]
    if prefill_heads == decode_heads == heads:
        expected = [base]
    else:
        expected = [
            {**base, "num_q_heads": decode_heads, "sparse_prefill": False},
            {
                **base,
                "num_q_heads": prefill_heads,
                "sparse_decode": False,
                "index_cache_dtype": None,
            },
        ]
    assert env.state.warmups == expected


def test_warmup_of_an_fp8_cache_is_unpadded(env, pad) -> None:
    """Only the NVFP4 impl pads: an FP8 cache at TP16 warms up its 4 heads."""
    impl = object.__new__(env.msa.MiniMaxM3SparseMSAImpl)
    impl.topk_blocks, impl.block_size, impl.use_cutlass_decode = TOPK, BLOCK_SIZE, True
    module = _Attention(
        impl=impl,
        indexer=SimpleNamespace(impl=_IndexerMSA()),
        indexer_kv_dtype="fp8",
        kv_cache_dtype="fp8",
        num_heads=4,
        num_kv_heads=1,
    )
    kwargs = env.warmup._msa_prebuild_kwargs(env.state.vllm_config, module)
    assert kwargs["num_q_heads"] == 4
    assert kwargs["decode_backend"] == "kv_mode3"
    assert kwargs["sparse_prefill"] and kwargs["sparse_decode"]
    assert env.warmup._split_padded_prefill_kwargs(module, kwargs) is None
