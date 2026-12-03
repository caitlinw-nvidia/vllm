# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MiniMax-M3.1 specialized decode's deployment check: TP16 selects the W16
executor (`DecodeConfig.w16`) under its own requirements, and TP4 keeps its
rules.

A real TP16 `VllmConfig` needs vLLM's full config stack and a GPU platform,
so the deployments here are namespaces holding the fields the check reads,
and the package's `__init__.py` is loaded by path over stand-ins for the five
vLLM modules it imports.
"""

import enum
import importlib.util
import json
import logging
import sys
from importlib.metadata import distribution
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path("vllm/models/minimax_m3/nvidia/specialized_decode")
TP_CPU_GROUP = "tp-cpu-group"


def _source(relative: Path) -> Path:
    for path in (ROOT / relative, ROOT / "src" / relative):
        if path.is_file():
            return path
    # CI images that test the installed wheel
    return Path(distribution("vllm").locate_file(relative))


class CUDAGraphMode(enum.Enum):
    """vLLM's `CUDAGraphMode`, as far as the check reads it."""

    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = (FULL, NONE)
    FULL_AND_PIECEWISE = (FULL, PIECEWISE)

    def decode_mode(self) -> "CUDAGraphMode":
        return CUDAGraphMode(self.value[0]) if isinstance(self.value, tuple) else self

    def mixed_mode(self) -> "CUDAGraphMode":
        return CUDAGraphMode(self.value[1]) if isinstance(self.value, tuple) else self


class CompilationMode(enum.IntEnum):
    NONE = 0
    STOCK_TORCH_COMPILE = 1
    DYNAMO_TRACE_ONCE = 2
    VLLM_COMPILE = 3


class _Platform:
    capability = 103

    def is_cuda(self) -> bool:
        return True

    def is_device_capability(self, capability: int) -> bool:
        return capability == self.capability


def _load(relative: Path, name: str, stubs: dict[str, ModuleType]) -> ModuleType:
    """Load a module by path with `stubs` in `sys.modules` while it imports."""
    spec = importlib.util.spec_from_file_location(name, _source(relative))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up while the class is created.
    stubs = {**stubs, name: module}
    saved = {key: sys.modules.get(key) for key in stubs}
    sys.modules.update(stubs)
    try:
        spec.loader.exec_module(module)
    finally:
        for key, old in saved.items():
            if old is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = old
    return module


def _module(name: str, **attrs) -> ModuleType:
    module = ModuleType(name)
    module.__dict__.update(attrs)
    return module


@pytest.fixture(scope="module")
def sd() -> ModuleType:
    """`specialized_decode/__init__.py` over stand-in vLLM modules."""
    stubs = {
        "vllm.envs": _module(
            "vllm.envs",
            VLLM_BATCH_INVARIANT=False,
            VLLM_KV_CACHE_LAYOUT=None,
            VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=True,
        ),
        "vllm.config": _module(
            "vllm.config",
            CompilationMode=CompilationMode,
            CUDAGraphMode=CUDAGraphMode,
            VllmConfig=object,
        ),
        "vllm.distributed": _module(
            "vllm.distributed",
            get_tp_group=lambda: SimpleNamespace(cpu_group=TP_CPU_GROUP),
        ),
        "vllm.logger": _module(
            "vllm.logger",
            init_logger=lambda name: SimpleNamespace(
                info_once=logging.getLogger(name).info
            ),
        ),
        "vllm.platforms": _module("vllm.platforms", current_platform=_Platform()),
    }
    vllm = _module("vllm", __path__=[], **{k[5:]: v for k, v in stubs.items()})
    return _load(
        PACKAGE / "__init__.py", "_specialized_decode", {"vllm": vllm, **stubs}
    )


def _config(tp: int = 16, **changes) -> SimpleNamespace:
    """A deployment the executor for `tp` accepts, with `changes` applied
    (`section__field=value`, or `section=value`)."""
    w16 = tp == 16
    config = SimpleNamespace(
        additional_config={"decode_backend": "latency_specialized"},
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            world_size=tp,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            use_ubatching=False,
        ),
        attention_config=SimpleNamespace(
            indexer_kv_dtype="nvfp4" if w16 else "fp8",
            indexer_decode_cp=False,
            minimax_m3_indexer_cp=False,
        ),
        cache_config=SimpleNamespace(
            cache_dtype="nvfp4" if w16 else "fp8",
            block_size=128,
            num_gpu_blocks_override=8224 if w16 else None,
            kv_cache_layout=None,
        ),
        speculative_config=SimpleNamespace(
            method="dspark",
            num_speculative_tokens=3 if w16 else 7,
            enable_adaptive_verification=False,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64],
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8],
            mode=CompilationMode.NONE,
        ),
        quant_config=SimpleNamespace(
            get_name=lambda: "modelopt_mxfp8", moe_quant_algo="NVFP4"
        ),
        kernel_config=SimpleNamespace(
            moe_backend="auto", enable_flashinfer_autotune=None, enable_jit_warmup=False
        ),
        scheduler_config=SimpleNamespace(async_scheduling=True),
        model_config=SimpleNamespace(enable_sleep_mode=False, max_model_len=131072),
        lora_config=None,
        kv_transfer_config=None,
    )
    for key, value in changes.items():
        section, _, field = key.partition("__")
        if field:
            setattr(getattr(config, section), field, value)
        else:
            setattr(config, section, value)
    return config


@pytest.fixture
def tp_min(sd, monkeypatch):
    """Records the TP group MIN all-reduce; `.result` is the other ranks'."""
    calls = SimpleNamespace(result=1, groups=[])

    def all_reduce(tensor, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        calls.groups.append(group)
        tensor.clamp_(max=calls.result)

    dist = SimpleNamespace(all_reduce=all_reduce, ReduceOp=torch.distributed.ReduceOp)
    monkeypatch.setattr(sd, "dist", dist)
    return calls


def test_w16_deployment_selects_the_w16_executor(sd, tp_min):
    config = _config()
    assert sd.unsupported(config) == []
    assert sd.specialized_decode_config(config) == sd.DecodeConfig(
        cache_dtypes=sd.CacheDtypes(kv="nvfp4", index="nvfp4"),
        query_len=4,
        autotune=True,
        jit_warmup=False,
        step_rows=(4,),
        w16=True,
    )
    assert tp_min.groups == [TP_CPU_GROUP]


@pytest.mark.parametrize(
    "changes",
    [
        {"model_config__max_model_len": 8224 * 128},
        {"cache_config__num_gpu_blocks_override": 1},
        # A plane is the whole pool, past one request's 8,224 pages: up to the
        # kernels' int32 insert offsets.
        {"cache_config__num_gpu_blocks_override": 8225},
        {"cache_config__num_gpu_blocks_override": 116_508},
        {"cache_config__kv_cache_layout": "LBHNC"},
        {"compilation_config__cudagraph_mode": CUDAGraphMode.FULL_DECODE_ONLY},
        {"compilation_config__decode_cudagraph_capture_request_sizes": None},
        {
            "kv_transfer_config": SimpleNamespace(
                kv_connector="SimpleCPUOffloadConnector"
            )
        },
    ],
)
def test_w16_accepts(sd, changes):
    assert sd.unsupported(_config(**changes)) == []


@pytest.mark.parametrize(
    ("changes", "requirement"),
    [
        ({"parallel_config__world_size": 32}, "tensor parallel size 4 or 16"),
        ({"speculative_config": None}, "exactly 3 draft tokens"),
        ({"speculative_config__num_speculative_tokens": 7}, "exactly 3 draft"),
        ({"speculative_config__method": "mtp"}, "exactly 3 draft tokens"),
        ({"speculative_config__enable_adaptive_verification": True}, "exactly 3"),
        ({"cache_config__cache_dtype": "fp8"}, "an NVFP4 KV cache"),
        ({"cache_config__cache_dtype": "nvfp4_4over6"}, "an NVFP4 KV cache"),
        ({"attention_config__indexer_kv_dtype": "fp8"}, "an NVFP4 indexer cache"),
        ({"attention_config__indexer_decode_cp": True}, "an NVFP4 indexer cache"),
        (
            {"compilation_config__cudagraph_capture_sizes": [1, 2, 8, 16]},
            "one decode request of 4 rows",
        ),
        (
            {"compilation_config__decode_cudagraph_capture_request_sizes": [2, 4]},
            "one decode request of 4 rows",
        ),
        (
            {"compilation_config__cudagraph_mode": CUDAGraphMode.PIECEWISE},
            "FULL CUDA graphs for decode batches only",
        ),
        ({"cache_config__num_gpu_blocks_override": None}, "--num-gpu-blocks-override"),
        (
            {"cache_config__num_gpu_blocks_override": 116_509},
            "--num-gpu-blocks-override",
        ),
        ({"model_config__max_model_len": 8224 * 128 + 1}, "a max model length"),
        ({"cache_config__kv_cache_layout": "BLHNC"}, "per-layer-contiguous"),
        ({"model_config__enable_sleep_mode": True}, "no sleep mode"),
        ({"lora_config": SimpleNamespace()}, "no LoRA"),
    ],
)
def test_w16_refuses(sd, changes, requirement):
    (missing,) = sd.unsupported(_config(**changes))
    assert requirement in missing


@pytest.mark.parametrize(
    ("layout", "accepted"),
    [(None, True), ("LBHNC", True), ("HND", True), ("BLHNC", False)],
)
def test_w16_kv_cache_layout_env(sd, monkeypatch, layout, accepted):
    monkeypatch.setattr(sd.envs, "VLLM_KV_CACHE_LAYOUT", layout)
    missing = sd.unsupported(_config())
    assert ["per-layer-contiguous" in need for need in missing] == (
        [] if accepted else [True]
    )


def test_w16_needs_the_padded_attention_switch(sd, monkeypatch):
    monkeypatch.setattr(sd.envs, "VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS", False)
    (missing,) = sd.unsupported(_config())
    assert "VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=1" in missing
    assert sd.unsupported(_config(tp=4)) == []


def test_w16_needs_sm103(sd, monkeypatch):
    monkeypatch.setattr(sd.current_platform, "capability", 100)
    (missing,) = sd.unsupported(_config())
    assert "SM103" in missing
    assert sd.unsupported(_config(tp=4)) == []


def test_tp4_keeps_its_rules(sd, tp_min):
    config = _config(tp=4)
    assert sd.unsupported(config) == []
    assert sd.specialized_decode_config(config) == sd.DecodeConfig(
        cache_dtypes=sd.CacheDtypes(kv="fp8", index="fp8"),
        query_len=8,
        autotune=True,
        jit_warmup=False,
        step_rows=(1, 2, 4, 8, 16, 32, 64),
    )
    nvfp4 = _config(
        tp=4,
        cache_config__cache_dtype="nvfp4",
        attention_config__indexer_kv_dtype="nvfp4",
        speculative_config__num_speculative_tokens=3,
        cache_config__num_gpu_blocks_override=8224,
    )
    assert sd.unsupported(nvfp4) == [
        "an fp8 (E4M3) KV cache (--kv-cache-dtype fp8; not nvfp4 or bf16)",
        (
            "an fp8 (E4M3) indexer cache (--attention-config "
            '\'{"indexer_kv_dtype": "fp8"}\'; not nvfp4 or bf16), without indexer '
            "context parallelism"
        ),
    ]
    assert sd.cache_dtypes(nvfp4) is None


@pytest.mark.parametrize(
    ("tp", "switch", "cap"),
    [(4, "latency_specialized", 64), (16, "latency_specialized", 32), (4, "auto", 32)],
)
def test_fused_finalize_cap(sd, tp, switch, cap):
    """TP16's stock layers keep the stock MoE deferral cap: the W16 executor
    replaces every layer of its steps."""
    config = _config(tp=tp, additional_config={"decode_backend": switch})
    assert sd.fused_finalize_max_tokens(config, 32) == cap


def test_every_rank_raises_together(sd, tp_min):
    tp_min.result = 0
    with pytest.raises(ValueError, match="another tensor parallel rank"):
        sd.specialized_decode_config(_config())
    tp_min.result = 1
    with pytest.raises(ValueError, match="an NVFP4 KV cache"):
        sd.specialized_decode_config(_config(cache_config__cache_dtype="fp8"))


def test_w16_bounds_match_the_kernels(sd):
    buffers = _load(PACKAGE / "kernels/w16/_buffers.py", "_w16_buffers", {})
    assert (sd.W16_TP_SIZE, sd.W16_ROWS, sd.W16_MAX_PAGES, sd.W16_MAX_BLOCKS) == (
        buffers.WORLD,
        buffers.ROWS,
        buffers.MAX_PAGES,
        buffers.MAX_BLOCKS,
    )
    # The pool bound is the int32 insert offset of a KV plane's last byte.
    last_byte = (buffers.MAX_BLOCKS - 1) * buffers.KV_BLOCK_BYTES + (
        buffers.KV_BLOCK_BYTES - 1
    )
    assert last_byte <= 2**31 - 1 < last_byte + buffers.KV_BLOCK_BYTES
    registry = json.loads(_source(PACKAGE / "kernels/w16/kernels.json").read_text())
    paged = [b for b in registry["builds"].values() if "reference_build" in b]
    assert paged
    for build in paged:
        arguments = build["reference_build"]["arguments"]
        assert (arguments["rows"], arguments["max_pages"]) == (
            sd.W16_ROWS,
            sd.W16_MAX_PAGES,
        )


def test_stand_ins_match_vllm():
    config = pytest.importorskip("vllm.config")

    def modes(cls):
        return {m.name: (m.decode_mode().name, m.mixed_mode().name) for m in cls}

    assert modes(CUDAGraphMode) == modes(config.CUDAGraphMode)
    assert {m.name: m.value for m in CompilationMode} == {
        m.name: m.value for m in config.CompilationMode
    }
