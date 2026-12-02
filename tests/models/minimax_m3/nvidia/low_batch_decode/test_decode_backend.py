# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How `decode_backend` selects the MiniMax-M3 low-batch decode.

`decode_backend=low_batch` selects the low-batch decode (`low_batch_decode/`),
`latency_specialized` (or `--monokernel`) the specialized decode of
`specialized_decode/`, and `auto` neither. These tests check the selection and
the configuration checks on a tiny MiniMax-M3 at TP1 on any CUDA GPU; the
low-batch kernels need SM100/SM103 and are tested in `test_attention.py` and
`test_kernels.py`.
"""

import importlib
import pkgutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import MiniMaxM3VLConfig

from vllm.config import (
    CacheConfig,
    KernelConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="the MiniMax-M3 NVIDIA model"
)

PKG = "vllm.models.minimax_m3.nvidia.low_batch_decode"
# What the low-batch decode builds from; selecting it imports them.
BUILT_MODULES = (f"{PKG}.runtime.decode", f"{PKG}.attention", f"{PKG}.moe")
GPU_REQUIREMENT = "a B200/GB200 (SM100) or B300/GB300 (SM103) GPU"
# 4 sparse attention layers, 1 dense and 3 MoE layers. All sparse: the
# full-attention backend may not page 128-token blocks, which these need.
TINY = {
    "num_hidden_layers": 4,
    "hidden_size": 128,
    "intermediate_size": 128,
    "dense_intermediate_size": 256,
    "num_local_experts": 8,
    "num_experts_per_tok": 2,
    "num_attention_heads": 1,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "vocab_size": 256,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "max_position_embeddings": 4096,
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
    "layer_types": ["minimax_m3_sparse"] * 4,
    "index_n_heads": 1,
}
# The MoE shapes the low-batch FFN takes at TP1 (one TP4 rank of MiniMax-M3.1).
LOW_BATCH_FFN = {
    **TINY,
    "hidden_size": 6144,
    "intermediate_size": 768,
    "num_local_experts": 128,
    "num_experts_per_tok": 4,
}


def _gb_gpu() -> bool:
    return any(current_platform.is_device_capability(cap) for cap in (100, 103))


def _checkpoint(tmp_path_factory, name: str, text_config: dict) -> str:
    path = tmp_path_factory.mktemp(name)
    MiniMaxM3VLConfig(
        architectures=["MiniMaxM3SparseForCausalLM"], text_config=text_config
    ).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return _checkpoint(tmp_path_factory, "minimax_m3_tiny", TINY)


def _vllm_config(checkpoint: str, backend: str | None = None, **kwargs) -> VllmConfig:
    return VllmConfig(
        model_config=ModelConfig(checkpoint, dtype="bfloat16", max_model_len=4096),
        cache_config=CacheConfig(block_size=128),
        additional_config={} if backend is None else {"decode_backend": backend},
        **kwargs,
    )


def _build(checkpoint: str, backend: str | None):
    from vllm.models.minimax_m3.nvidia.model import MiniMaxM3SparseForCausalLM

    vllm_config = _vllm_config(checkpoint, backend)
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        return MiniMaxM3SparseForCausalLM(vllm_config=vllm_config, prefix="")


def test_selector_values():
    """The package's selector is on only for `low_batch`."""
    from vllm.models.minimax_m3.nvidia.low_batch_decode import (
        low_batch_decode_config,
    )

    for extra in (
        None,
        {},
        {"decode_backend": "auto"},
        {"decode_backend": "latency_specialized"},
    ):
        config = SimpleNamespace(additional_config=extra)
        assert low_batch_decode_config(config) is False
    with pytest.raises(ValueError, match="auto/latency_specialized/low_batch"):
        low_batch_decode_config(
            SimpleNamespace(additional_config={"decode_backend": "unknown"})
        )


def test_monokernel_conflicts_with_low_batch(checkpoint):
    """`--monokernel` means `latency_specialized`, so it refuses `low_batch`."""
    with pytest.raises(ValueError, match="--monokernel conflicts"):
        _vllm_config(
            checkpoint, "low_batch", kernel_config=KernelConfig(monokernel=True)
        )


def test_unsupported_reads_the_model_settings(tmp_path_factory, monkeypatch):
    """`unsupported` runs on a full config: the MoE shapes the low-batch FFN
    takes pass, MegaMoE is asked of the model's own setting, and the GPU check
    passes on SM100/SM103 only."""
    from vllm.models.minimax_m3.nvidia.low_batch_decode import unsupported

    checkpoint = _checkpoint(tmp_path_factory, "minimax_m3_ffn", LOW_BATCH_FFN)
    vllm_config = _vllm_config(checkpoint)
    missing = unsupported(vllm_config)
    assert not [need for need in missing if need.startswith("MoE layers")], missing
    assert (GPU_REQUIREMENT in missing) != _gb_gpu(), missing
    # The model's MegaMoE check refuses a checkpoint without NVFP4 experts.
    monkeypatch.setattr(vllm_config.kernel_config, "moe_backend", "deep_gemm_mega_moe")
    with pytest.raises(NotImplementedError, match="MegaMoE"):
        unsupported(vllm_config)


def test_model_imports_only_the_selector():
    """Importing the model imports the low-batch package's selector only."""
    code = (
        "import sys\n"
        "import vllm.models.minimax_m3.nvidia.model\n"
        f"print('loaded', [m for m in {BUILT_MODULES!r} if m in sys.modules])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert "loaded []" in out.splitlines(), out


def test_unknown_decode_backend(checkpoint):
    with pytest.raises(ValueError, match="auto/latency_specialized/low_batch"):
        _build(checkpoint, "unknown")


@pytest.mark.parametrize("backend", [None, "auto"])
def test_auto_builds_nothing(checkpoint, dist_init, backend):
    model = _build(checkpoint, backend)
    backbone = model.model
    assert backbone.low_batch_decode is None
    assert model.specialized_decode_config is None
    assert model.specialized_decode is None
    moes = [layer.block_sparse_moe for layer in backbone.layers if layer.is_moe_layer]
    sparse = [
        layer.self_attn
        for layer in backbone.layers
        if hasattr(layer.self_attn, "use_low_batch_attention")
    ]
    assert len(moes) == 3 and len(sparse) == 4
    for layer in backbone.layers:
        layer.process_weights_after_loading()
    for moe in moes:
        moe.process_weights_after_loading()
        assert moe.use_low_batch_ffn is False and moe.low_batch_ffn is None
    for attn in sparse:
        assert attn.use_low_batch_attention is False
        assert attn.low_batch_attention is None


def test_latency_specialized_is_not_low_batch(checkpoint, dist_init):
    """`latency_specialized` reaches the specialized decode's check only."""
    try:
        model = _build(checkpoint, "latency_specialized")
    except ValueError as e:
        assert str(e).startswith("decode_backend=latency_specialized needs"), e
    else:
        assert model.model.low_batch_decode is None


def test_low_batch_checks_the_deployment(checkpoint, dist_init):
    """`low_batch` raises with what the deployment misses: here the MoE shapes,
    and the GPU off SM100/SM103."""
    with pytest.raises(ValueError, match="^decode_backend=low_batch needs") as e:
        _build(checkpoint, "low_batch")
    assert "MoE layers of hidden size 6144" in str(e.value)
    assert (GPU_REQUIREMENT in str(e.value)) != _gb_gpu(), e.value


def _pass_the_deployment_checks(monkeypatch, deferring: bool = True) -> None:
    """Stub the deployment checks `low_batch` runs, so that it is selected on
    any GPU: no requirement missing, the fused MoE finalize available and,
    with `deferring`, every MoE layer but the last leaving its finalize to
    the next layer."""
    from vllm.models.minimax_m3.nvidia import low_batch_decode
    from vllm.models.minimax_m3.nvidia.model import MiniMaxM3Model
    from vllm.models.minimax_m3.nvidia.ops import finalize_allreduce_norm

    monkeypatch.setattr(low_batch_decode, "unsupported", lambda vllm_config: [])
    monkeypatch.setattr(
        finalize_allreduce_norm, "supports_fused_moe_finalize", lambda config: True
    )

    def init_fused_moe_finalize(self, vllm_config):
        moes = [layer.block_sparse_moe for layer in self.layers if layer.is_moe_layer]
        return moes[:-1] if deferring else []

    monkeypatch.setattr(
        MiniMaxM3Model, "_init_fused_moe_finalize", init_fused_moe_finalize
    )


def test_low_batch_builds_the_executor(checkpoint, dist_init, monkeypatch):
    """Once the deployment passes its checks, `low_batch` builds the executor
    over the backbone's layers, flags every sparse attention layer and the
    MoE layers that defer their finalize, and leaves #66324's specialized
    decode off."""
    from vllm.models.minimax_m3.nvidia.low_batch_decode import (
        low_batch_decode_config,
    )
    from vllm.models.minimax_m3.nvidia.low_batch_decode.runtime.decode import (
        LowBatchDecode,
    )

    _pass_the_deployment_checks(monkeypatch)
    assert low_batch_decode_config(_vllm_config(checkpoint, "low_batch")) is True
    model = _build(checkpoint, "low_batch")
    assert model.specialized_decode_config is None
    assert model.specialized_decode is None
    backbone = model.model
    executor = backbone.low_batch_decode
    assert isinstance(executor, LowBatchDecode)
    assert executor.layers == list(backbone.layers)
    moes = [layer.block_sparse_moe for layer in backbone.layers if layer.is_moe_layer]
    assert [moe.use_low_batch_ffn for moe in moes] == [True, True, False]
    assert len(executor.sparse) == 4
    assert all(attn.use_low_batch_attention for attn in executor.sparse)
    # Eager forwards (no FULL graph capture) run the stock layers.
    positions = torch.zeros(8, dtype=torch.int64, device="cuda")
    assert executor.plan(positions, None) is None
    # The tiny layers have neither the CUTLASS decode nor an NVFP4 index cache,
    # so they keep the stock attention; their experts are not the NVFP4
    # experts the low-batch FFN takes, so a flagged MoE layer refuses to load.
    for layer in backbone.layers:
        layer.process_weights_after_loading()
        assert layer.self_attn.low_batch_attention is None
    with pytest.raises(ValueError, match="low-batch FFN cannot take this MoE layer"):
        moes[0].process_weights_after_loading()
    moes[-1].process_weights_after_loading()
    assert moes[-1].low_batch_ffn is None
    # The backbone's hook builds the fused attention front only when asked.
    monkeypatch.delenv("VLLM_MINIMAX_M3_LOW_BATCH_FUSED_FRONT", raising=False)
    backbone.process_weights_after_loading()
    assert executor.front is None


def test_low_batch_needs_a_deferring_moe(checkpoint, dist_init, monkeypatch):
    _pass_the_deployment_checks(monkeypatch, deferring=False)
    with pytest.raises(ValueError, match="needs MoE layers whose finalize"):
        _build(checkpoint, "low_batch")


def test_import_every_module():
    pkg = importlib.import_module(PKG)
    names = [PKG] + [m.name for m in pkgutil.walk_packages(pkg.__path__, PKG + ".")]
    for name in names:
        importlib.import_module(name)
    from vllm.models.minimax_m3.nvidia.low_batch_decode.attention import (
        build_low_batch_attention,
    )

    if not _gb_gpu():
        # The GPU gate comes first: no layer attribute is read.
        assert build_low_batch_attention(object()) is None


def test_engine_without_decode_backend(checkpoint, vllm_runner):
    """The stock decode serves through the model with the low-batch hooks."""
    from vllm import SamplingParams

    with vllm_runner(
        checkpoint,
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        block_size=128,
        max_num_seqs=2,
        max_num_batched_tokens=4096,
        kv_cache_memory_bytes=64 * 1024 * 1024,
        enforce_eager=True,
        enable_prefix_caching=False,
        attention_config={"indexer_kv_dtype": "bf16"},
        generation_config="vllm",
    ) as runner:
        out = runner.llm.generate(
            [{"prompt_token_ids": [3 + i % 250 for i in range(600)]}],
            SamplingParams(temperature=0, max_tokens=4, ignore_eos=True),
            use_tqdm=False,
        )[0]
    assert len(out.outputs[0].token_ids) == 4
