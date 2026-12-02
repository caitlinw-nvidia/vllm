# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The W16 (TP16) decode executor on the CPU
(`specialized_decode/runtime/w16_decode.py`).

- Its step is `launch_order.json`'s "decode" (the launches of μLLM's W16
  official) without the control, sampler, DSpark and LM-head kernels and the
  five DSpark taps: the same kernels in the same order, every argument from the
  same earlier launch or external tensor, on the paged vLLM-cache builds.
- `run` issues that step through the real launchers (`kernels/w16/*/host.py`,
  their CUDA driver calls recorded instead of made): every kernel parameter
  gets the tensor, table, scalar or peer table the step names.
- The activation plan is PDL-safe, the aux hidden states are clones of the
  stock forward's residuals, `plan` runs W16 only for FULL captures of one
  4-row decode request on caches the kernels address, the build is collective
  and fails closed, and TP4 still builds its stage executor.

No GPU, CUDA driver or full vLLM install is needed. The package's modules load
from this tree by path under a private name; while they import, stand-ins
replace the vLLM modules they need (config, envs, logger, forward context,
distributed, platforms, sequence, the MRV2 model-state base), and two package
modules that pull in the TP4 kernels (`stock.py`, `peer_logits.py`) are
replaced for good. `kernels/__init__.py` and the TP4 `kernels/o_proj/
__init__.py` are not run.
"""

import ctypes
import dataclasses
import enum
import importlib
import importlib.util
import json
import logging
import math
import re
import sys
import types
from importlib.metadata import distribution
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.cpu_test

ROOT = Path(__file__).resolve().parents[3]
ALIAS = "_w16_decode_under_test"
PKG = f"{ALIAS}.specialized_decode"
#: Pages of a request (the block-table row the kernels index) and cache blocks.
PAGES = 32
BLOCKS = 8
LAYERS = 60
#: What the step kernels get as the capture stream.
STREAM = object()
#: Fake peer arena bases of the other ranks.
PEER_BASE = 0x7F00_0000_0000
#: The forward context `plan` reads (None: none available).
FORWARD = SimpleNamespace(context=None)


def _source(relative: str) -> Path:
    for path in (ROOT / relative, ROOT / "src" / relative):
        if path.exists():
            return path
    # CI images that test the installed wheel
    return Path(distribution("vllm").locate_file(relative))


SD = _source("vllm/models/minimax_m3/nvidia/specialized_decode")
W16_DIR = SD / "kernels" / "w16"


# ----------------------------------------------------------------------------- loader
class CUDAGraphMode(enum.Enum):
    """vLLM's `CUDAGraphMode`, as far as `captures_pure_decode` reads it."""

    NONE = 0
    PIECEWISE = 1
    FULL = 2


class CompilationMode(enum.IntEnum):
    NONE = 0
    STOCK_TORCH_COMPILE = 1


class _Logger(logging.LoggerAdapter):
    def info_once(self, *args, **kwargs):
        self.info(*args, **kwargs)

    def warning_once(self, *args, **kwargs):
        self.warning(*args, **kwargs)


class _DefaultModelState:
    """MRV2's `DefaultModelState`, as far as the specialized one uses it: its
    hooks record their calls and return what the stock model state would."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        self.vllm_config = vllm_config
        self.device = device
        self.stock_calls: list[tuple] = []

    def custom_sampler(self, sampler):
        self.stock_calls.append(("custom_sampler", sampler))
        return None

    def add_request(self, req_index, new_req_data):
        self.stock_calls.append(("add_request", req_index))

    def apply_staged_writes(self):
        self.stock_calls.append(("apply_staged_writes",))

    def prepare_attn(self, *args, **kwargs):
        self.stock_calls.append(("prepare_attn", args, kwargs))
        return {"stock metadata": True}

    def compute_sample_logits(self, hidden_states):
        self.stock_calls.append(("compute_sample_logits", hidden_states))
        return "stock logits"


def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _package(name: str, path: Path) -> types.ModuleType:
    """`name` as a package over `path`, without running its `__init__.py`."""
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__package__ = name
    sys.modules[name] = module
    return module


def _no_tp_group():
    raise AssertionError("the tests give the executor its TP group")


def _vllm_stubs() -> dict[str, types.ModuleType]:
    """The vLLM modules the package's modules import, while they import."""
    return {
        "vllm.config": _module(
            "vllm.config",
            CUDAGraphMode=CUDAGraphMode,
            CompilationMode=CompilationMode,
            VllmConfig=object,
        ),
        "vllm.envs": _module(
            "vllm.envs", VLLM_BATCH_INVARIANT=False, VLLM_KV_CACHE_LAYOUT=None
        ),
        "vllm.logger": _module(
            "vllm.logger",
            init_logger=lambda name: _Logger(logging.getLogger(name), {}),
        ),
        "vllm.forward_context": _module(
            "vllm.forward_context",
            get_forward_context=lambda: FORWARD.context,
            is_forward_context_available=lambda: FORWARD.context is not None,
        ),
        "vllm.distributed": _module("vllm.distributed", get_tp_group=_no_tp_group),
        "vllm.platforms": _module("vllm.platforms", current_platform=None),
        "vllm.sequence": _module("vllm.sequence", IntermediateTensors=dict),
        "vllm.v1.worker.gpu.mm.encoder_cache": _module(
            "vllm.v1.worker.gpu.mm.encoder_cache", EncoderCache=object
        ),
        "vllm.v1.worker.gpu.model_states.default": _module(
            "vllm.v1.worker.gpu.model_states.default",
            DefaultModelState=_DefaultModelState,
        ),
    }


def _drop_alias() -> None:
    for key in [k for k in sys.modules if k == ALIAS or k.startswith(ALIAS + ".")]:
        del sys.modules[key]


@pytest.fixture(scope="module")
def env():
    """The package's modules from this tree under `PKG`."""
    stubs = _vllm_stubs()
    saved = {key: sys.modules.get(key) for key in stubs}
    sys.modules.update(stubs)
    try:
        _package(ALIAS, SD.parent)
        spec = importlib.util.spec_from_file_location(
            PKG, SD / "__init__.py", submodule_search_locations=[str(SD)]
        )
        assert spec is not None and spec.loader is not None
        sd = importlib.util.module_from_spec(spec)
        sys.modules[PKG] = sd
        spec.loader.exec_module(sd)
        _package(f"{PKG}.kernels", SD / "kernels")
        _package(f"{PKG}.kernels.o_proj", SD / "kernels" / "o_proj")
        # The TP4 stock stages and peer logits (CUDA ops, Triton): not exercised.
        sys.modules[f"{PKG}.stock"] = _module(f"{PKG}.stock", stock_stages=None)
        sys.modules[f"{PKG}.peer_logits"] = _module(
            f"{PKG}.peer_logits",
            peer_logits=None,
            peer_logits_unsupported=lambda lm_head, processor: "a test stand-in",
        )

        def load(name: str) -> types.ModuleType:
            return importlib.import_module(f"{PKG}.{name}")

        modules = SimpleNamespace(
            sd=sd,
            w16=load("runtime.w16_decode"),
            decode=load("runtime.decode"),
            model_state=load("runtime.model_state"),
            comm=load("kernels._comm"),
            arch=load("kernels._arch"),
            buffers=load("kernels.w16._buffers"),
            launch=load("kernels.w16._launch"),
            nvrtc=load("kernels.w16.nvrtc"),
            attention_host=load("kernels.w16.attention.host"),
            attention_weights=load("kernels.w16.attention.weights"),
            comm_host=load("kernels.w16.comm.host"),
            gemv_host=load("kernels.w16.gemv.host"),
            gemv_weights=load("kernels.w16.gemv.weights"),
            moe_host=load("kernels.w16.moe.host"),
            moe_weights=load("kernels.w16.moe.weights"),
            allreduce_host=load("kernels.w16.allreduce.host"),
            step_host=load("kernels.w16.step.host"),
            glue_weights=load("kernels.w16.glue.weights"),
            step_verify=load("kernels.w16.step.verify"),
            sampler_host=load("kernels.w16.sampler.host"),
            control_host=load("kernels.w16.control.host"),
            lm_head_host=load("kernels.w16.lm_head.host"),
            verify_hooks=load("runtime.w16_verify"),
        )
    except BaseException:
        _drop_alias()
        raise
    finally:
        for key, old in saved.items():
            if old is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = old
    try:
        yield modules
    finally:
        _drop_alias()


# ----------------------------------------------------------------------------- model
def _caches(blocks: int = BLOCKS) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Every layer's NVFP4 KV and index-K planes in vLLM's LBHNC layout: one
    backing buffer, all main planes, then all index planes."""
    main, index = 2 * 128 * 72, 128 * 72
    backing = torch.zeros(LAYERS * blocks * (main + index), dtype=torch.uint8)
    kv = [
        backing[i * blocks * main : (i + 1) * blocks * main].view(blocks, 2, 128, 72)
        for i in range(LAYERS)
    ]
    base = LAYERS * blocks * main
    index_k = [
        backing[base + i * blocks * index : base + (i + 1) * blocks * index].view(
            blocks, 128, 72
        )
        for i in range(LAYERS)
    ]
    return kv, index_k


def _backbone(kv, index_k, aux=(4, 18, 32, 46, 60)) -> SimpleNamespace:
    """`MiniMaxM3Model` at TP16, as far as the executor reads it."""
    norm = SimpleNamespace(variance_epsilon=1e-6)
    layers = []
    for i in range(LAYERS):
        name = f"model.layers.{i}.self_attn.attn"
        attn = SimpleNamespace(
            layer_name=name,
            indexer=SimpleNamespace(
                index_cache=SimpleNamespace(
                    prefix=f"{name}.index_cache", kv_cache=index_k[i]
                )
            ),
            kv_cache=kv[i],
            num_heads=4,
            num_kv_heads=1,
            head_dim=128,
            hidden_size=6144,
            _k_scale_float=1.0,
            _v_scale_float=1.0,
        )
        layers.append(
            SimpleNamespace(
                self_attn=attn,
                is_moe_layer=i >= 3,
                input_layernorm=norm,
                post_attention_layernorm=norm,
            )
        )
    return SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=LAYERS,
        aux_hidden_state_layers=tuple(aux),
        config=SimpleNamespace(),
        use_mega_moe=False,
    )


def _metadata(backbone, table: torch.Tensor, slots: torch.Tensor) -> dict:
    """A FULL capture's attention metadata of one 4-row decode request, every
    layer in one KV cache group (one block table, one slot mapping)."""
    metadata = {}
    for layer in backbone.layers:
        attn = layer.self_attn
        metadata[attn.layer_name] = SimpleNamespace(
            num_prefills=0,
            num_decodes=1,
            num_decode_tokens=4,
            decode=SimpleNamespace(block_table=table[:1], decode_query_len=4),
            slot_mapping=slots[:4],
        )
        metadata[attn.indexer.index_cache.prefix] = SimpleNamespace(
            num_prefills=0, slot_mapping=slots[:4]
        )
    return metadata


def _config(env, w16: bool = True):
    sd = env.sd
    dtype = "nvfp4" if w16 else "fp8"
    return sd.DecodeConfig(
        cache_dtypes=sd.CacheDtypes(kv=dtype, index=dtype),
        query_len=4 if w16 else 8,
        autotune=False,
        jit_warmup=False,
        step_rows=(4,) if w16 else (1, 2, 4, 8),
        w16=w16,
    )


def _views(count: int, shape: tuple[int, ...], dtype: torch.dtype) -> list:
    """`count` distinct contiguous tensors over one storage, 16 bytes apart
    (overlapping: nothing reads or writes them here)."""
    size = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
    base = torch.empty(size + 16 * count, dtype=torch.uint8)
    return [base[16 * i : 16 * i + size].view(dtype).view(shape) for i in range(count)]


def _weights(env) -> list:
    """Every layer's W16 operands at the packers' shapes (contents unread)."""
    aw, mw, gw = env.attention_weights, env.moe_weights, env.gemv_weights
    e4m3, u8, f32 = torch.float8_e4m3fn, torch.uint8, torch.float32
    n, m, d = LAYERS, LAYERS - 3, 3
    qkv_w, qkv_s = _views(n, (1408, 6144), e4m3), _views(n, (1408, 192), u8)
    gamma = _views(n, (4, 128), f32)
    o_w, o_s = _views(n, (6144, 512), e4m3), _views(n, (6144, 16), u8)
    gains = _views(2 * n, (6144,), f32)
    fold, gate = _views(m, (128, 512), f32), _views(m, (128, 384), f32)
    bias, gs13, gs2 = (_views(m, (128,), f32) for _ in range(3))
    pages = (mw.EXPERTS, mw.TILES, mw.STAGES, mw.PAGE_BYTES)
    up, down = (
        _views(m, pages, u8),
        _views(m, (mw.EXPERTS, mw.BANDS, mw.PAGE_BYTES), u8),
    )
    shared_up = _views(m, (mw.TILES, mw.SHARED_STAGES, mw.SHARED_PAGE_BYTES), u8)
    shared_down = _views(m, (mw.BANDS, 2, mw.SHARED_PAGE_BYTES), u8)
    gu_w, gu_s = _views(d, (1536, 6144), e4m3), _views(d, (1536, 192), u8)
    dn_w, dn_s = _views(d, (6144, 768), e4m3), _views(d, (6144, 24), u8)
    out = []
    for i in range(LAYERS):
        attention = aw.AttentionWeights(qkv_w[i], qkv_s[i], gamma[i], o_w[i], o_s[i])
        common = (i, attention, gains[2 * i], gains[2 * i + 1])
        if i < 3:
            out.append(
                env.w16.W16LayerWeights(
                    *common,
                    gate_up=gw.GemvWeights(gu_w[i], gu_s[i]),
                    down=gw.GemvWeights(dn_w[i], dn_s[i]),
                )
            )
        else:
            j = i - 3
            out.append(
                env.w16.W16LayerWeights(
                    *common,
                    route=aw.RouteWeights(fold[j], gate[j], bias[j]),
                    experts=mw.ExpertPages(up[j], down[j], gs13[j], gs2[j]),
                    shared=mw.SharedPages(shared_up[j], shared_down[j]),
                )
            )
    return out


def _transport(env, rank: int):
    """A 16-rank peer transport whose arena is a CPU tensor (the other ranks'
    bases are addresses nothing dereferences)."""

    class Transport(env.comm.PeerTransport):
        kind = "test"

        def __init__(self) -> None:
            capacity = env.buffers.arena_bytes(("lo",))
            super().__init__(rank, 16, capacity)
            raw = torch.zeros(capacity + 256, dtype=torch.uint8)
            offset = -raw.data_ptr() % 256
            self.arena = raw[offset : offset + capacity]
            self.barriers = 0

        def _base_ptrs(self):
            return tuple(
                self.arena.data_ptr() if r == rank else PEER_BASE + (r << 32)
                for r in range(16)
            )

        def _local_tensor(self):
            return self.arena

        def barrier(self) -> None:
            self.barriers += 1

    return Transport()


class World:
    """One rank's executor assembled over the real launchers, with every CUDA
    driver call (kernel load, TMA encode, launch) recorded instead of made. A
    recorded launch stands in for its kernel's writes: its results hold its
    index, negated in every other result (`_written`)."""

    def __init__(
        self, env, monkeypatch, rank: int, aux=(4, 18, 32, 46, 60), verify=False
    ):
        self.env, self.rank = env, rank
        self.records: list[SimpleNamespace] = []
        self.maps: dict[int, tuple] = {}
        launch = env.launch
        monkeypatch.setattr(
            launch,
            "kernel",
            lambda build, symbol, shared_memory_bytes=0: SimpleNamespace(
                build=build, symbol=symbol
            ),
        )
        monkeypatch.setattr(launch, "encode_tiled_u8", self._encode)
        monkeypatch.setattr(launch, "launch", self._launch)
        monkeypatch.setattr(
            env.attention_host,
            "_load",
            lambda plan: SimpleNamespace(build=plan.build, symbol=plan.symbol),
        )
        monkeypatch.setattr(env.moe_host, "_allow_non_portable_cluster", lambda h: None)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
        monkeypatch.setattr(env.w16, "_stream", lambda: STREAM)
        monkeypatch.setattr(env.w16, "_capturing", lambda: True)
        self.transport = _transport(env, rank)
        self.buffers = env.buffers.allocate(self.transport, "cpu", graphs=("lo",))
        self.weights = _weights(env)
        self.final_gain = torch.zeros(6144)
        self.kernels = env.w16.bind_kernels(self.weights, self.final_gain, self.buffers)
        self.rope = torch.zeros(PAGES * 128, 64, dtype=torch.bfloat16)
        self.kv, self.index_k = _caches()
        self.backbone = _backbone(self.kv, self.index_k, aux)
        self.executor = env.w16.W16Decode(self.backbone, _config(env), None)
        self.verify = _verify(env, self.buffers, rank) if verify else None
        self.executor._assemble(
            self.kernels,
            self.buffers,
            self.rope,
            PAGES,
            rank,
            "cpu",
            verify=self.verify,
        )
        self.executor.ready = True
        self.executor.verify = verify
        self.program = self.executor.program
        self.input_ids = torch.arange(7, 11, dtype=torch.int32)
        self.table = torch.zeros(2, PAGES + 3, dtype=torch.int32)
        self.slots = torch.full((16,), -1, dtype=torch.int64)
        self.metadata = _metadata(self.backbone, self.table, self.slots)
        self.positions = torch.arange(1000, 1004)
        self.hidden = torch.randn(4, 6144).to(torch.bfloat16)
        self.static = self._static()

    def _static(self) -> dict[str, torch.Tensor]:
        """The step's static externs by `launch_order.json` name, from this
        test's own tensors."""
        state = self.buffers.state
        out = {
            "control": state["control"],
            "words.token_sample.state": state["token_sample_state"],
            "rope_table": self.rope,
            "final_norm": self.final_gain,
        }
        for w in self.weights:
            i, a = w.layer_id, w.attention
            p = f"layers.{i}"
            out.update(
                {
                    f"{p}.attention.qkv_w": a.qkv_w,
                    f"{p}.attention.qkv_s": a.qkv_s,
                    f"{p}.attention.head_gamma": a.head_gamma,
                    f"{p}.attention.o_w": a.o_w,
                    f"{p}.attention.o_s": a.o_s,
                    f"norm.{i}.input": w.input_gain,
                    f"norm.{i}.post": w.post_gain,
                    f"words.{p}.att_front.front_flags": state["front_flags"][i],
                    f"{p}.attn_arrivals": state["attn_arrivals"][i],
                }
            )
            if i < 3:
                out.update(
                    {
                        f"{p}.ffn.gate_up_w": w.gate_up.w,
                        f"{p}.ffn.gate_up_s": w.gate_up.s,
                        f"{p}.ffn.down_w": w.down.w,
                        f"{p}.ffn.down_s": w.down.s,
                    }
                )
            else:
                out.update(
                    {
                        f"{p}.ffn.route_fold": w.route.route_fold,
                        f"{p}.ffn.route_gate": w.route.route_gate,
                        f"{p}.ffn.router_bias": w.route.router_bias,
                        f"{p}.experts.up_pages": w.experts.up_pages,
                        f"{p}.experts.down_pages": w.experts.down_pages,
                        f"{p}.experts.gs13": w.experts.gs13,
                        f"{p}.experts.gs2": w.experts.gs2,
                        f"{p}.ffn.shared_up_pages": w.shared.shared_up_pages,
                        f"{p}.ffn.shared_down_pages": w.shared.shared_down_pages,
                    }
                )
        return out

    def _encode(self, base, dims, strides, box, swizzle_128b=False):
        arg = self.env.launch.raw(bytes(128))
        self.maps[id(arg)] = (arg, base)
        return arg

    def _launch(
        self,
        handle,
        grid,
        block,
        args,
        shared_memory_bytes=0,
        cluster=None,
        pdl=True,
        stream=None,
    ):
        index = len(self.records)
        self.records.append(
            SimpleNamespace(
                handle=handle,
                grid=grid,
                block=block,
                args=list(args),
                smem=shared_memory_bytes,
                cluster=cluster,
                pdl=pdl,
                stream=stream,
            )
        )
        for slot, t in enumerate(self.program[index].results.values()):
            value = _written(index, slot)
            t.fill_(abs(value) % 256 if t.dtype == torch.uint8 else value)

    def plan(self, metadata=None, positions=None, mode=CUDAGraphMode.FULL):
        FORWARD.context = SimpleNamespace(
            attn_metadata=self.metadata if metadata is None else metadata,
            cudagraph_runtime_mode=mode,
        )
        if self.verify is not None:
            self.executor.bind_input_ids(self.input_ids)
        try:
            return self.executor.plan(
                self.positions if positions is None else positions, None
            )
        finally:
            FORWARD.context = None

    def run(self):
        step = self.plan()
        assert step is not None
        return step, step.run(self.hidden, self.positions)

    def resolve(self, launch, name: str) -> torch.Tensor:
        """`launch`'s input `name`, from this test's own tensors."""
        src = launch.inputs[name]
        if isinstance(src, self.env.w16.FromLaunch):
            return self.program[src.launch].results[src.result]
        fixed = {
            "positions": self.positions,
            "hidden_states": self.hidden,
            "block_table": self.table[0, :PAGES],
            "input_ids": self.input_ids,
        }
        if self.verify is not None:
            fixed.update(self.verify.externs())
        if src.name in fixed:
            return fixed[src.name]
        prefix, layer, plane = (src.name.split(".") + ["", ""])[:3]
        if prefix == "layers" and plane in ("kv", "index_k"):
            return (self.kv if plane == "kv" else self.index_k)[int(layer)]
        return self.static[src.name]


def _written(index: int, slot: int) -> int:
    """What the recorded launch `index` writes into its `slot`-th result."""
    return -index if slot % 2 else index


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.data_ptr() == b.data_ptr()
        and a.shape == b.shape
        and a.dtype == b.dtype
        and a.stride() == b.stride()
    )


# ------------------------------------------------------------------------ launch order
#: The paged vLLM-cache builds that run in place of the served attention builds.
PAGED = {
    ("attention/front_msa", "mm3c.att_front_s3a_msa"): (
        "attention/front_msa_vllm_ik",
        "mm3c.att_front_s3a_msa_vllm_ik",
    ),
    ("attention/back", "mm3c.katt_b_publish"): (
        "attention/back_vllm_kv",
        "mm3c.katt_b_publish",
    ),
    ("attention/back_route", "mm3c.katt_b_publish_route_otag"): (
        "attention/back_route_vllm_kv",
        "mm3c.katt_b_publish_route_otag",
    ),
}
#: (producer entry, consumer input) -> the producer result the input is
#: (`launch_order.json` names the producing launch only).
TAKES = {
    ("mm3.prologue", "normed"): "normed",
    ("mm3.prologue", "residual"): "residual",
    ("mm3.allreduce_gemma", "normed"): "normed",
    ("mm3.allreduce_gemma", "residual"): "residual_out",
    ("mm3.allreduce_moe_gemma", "normed"): "normed",
    ("mm3.allreduce_moe_gemma", "residual"): "residual_out",
    ("mm3c.att_front_s3a_msa", "lists"): "lists",
    ("mm3c.att_front_s3a_msa", "scores"): "scores",
    ("mm3c.att_front_s3a_msa", "q"): "q",
    ("mm3c.katt_b_publish", "token"): "sel",
    ("mm3c.katt_b_publish_route_otag", "token"): "sel",
    ("mm3c.kcomm_receive", "x"): "normed",
    ("mm3c.kcomm_receive", "residual"): "residual_out",
    ("mm3.mxfp8_gemv.staged", "gu"): "y",
    ("mm3.mxfp8_gemv.staged", "partial"): "y",
    ("mm3.swiglu_oai", "x"): "h",
    ("mm3c.kcomm_receive_route_q_row", "xq"): "xq",
    ("mm3c.kcomm_receive_route_q_row", "xq_scale"): "xq_scale",
    ("mm3c.kcomm_receive_route_q_row", "ids"): "ids",
    ("mm3c.kcomm_receive_route_q_row", "weights"): "weights",
    ("mm3c.kcomm_receive_route_q_row", "residual"): "residual_out",
    ("mm3c.moe_ffn_q_row", "y"): "y",
    ("mm3c.moe_ffn_q_row", "shared"): "shared",
}
DROPPED = ("control", "sampler", "dspark")


def _decode_order() -> tuple[list[dict], int, list[dict]]:
    """`launch_order.json`'s decode, the index of its LM head, and the target
    layers' launches the executor keeps."""
    order = json.loads((W16_DIR / "launch_order.json").read_text())["decode"]
    head = next(i for i, e in enumerate(order) if e["build"] == "lm_head/lm_head")
    kept = [e for e in order[:head] if e["build"].split("/")[0] not in DROPPED]
    return order, head, kept


def _launch_order_mismatches(env, program, order, kept) -> list[str]:
    """How a step's launches differ from `kept` (kernel, entry, attributes,
    per-argument provenance, results); the input norm stands in for the
    prologue (decode[0])."""
    w16 = env.w16
    table = w16.Extern("block_table")
    paged_inputs = {
        PAGED[("attention/front_msa", "mm3c.att_front_s3a_msa")]: {
            "kv_table": table,
            "ik_table": table,
        },
        PAGED[("attention/back", "mm3c.katt_b_publish")]: {"kv_table": table},
        PAGED[("attention/back_route", "mm3c.katt_b_publish_route_otag")]: {
            "kv_table": table
        },
    }
    problems = []
    if [tuple(x.kernel) for x in program[:2]] != [w16.STEP_START, w16.INPUT_NORM]:
        problems.append("the step does not start with the step start and input norm")
    layers = program[2:]
    if len(layers) != len(kept):
        return [*problems, f"{len(layers)} layer launches, launch_order {len(kept)}"]
    index = {0: 1, **{e["i"]: k + 2 for k, e in enumerate(kept)}}
    entry = {e["i"]: e["entry"] for e in order}
    for launch, e in zip(layers, kept):
        where = f"{launch.label} (decode[{e['i']}])"
        kernel = PAGED.get((e["build"], e["entry"]), (e["build"], e["entry"]))
        if tuple(launch.kernel) != kernel:
            problems.append(f"{where}: kernel {tuple(launch.kernel)}, not {kernel}")
            continue
        attrs = {k: v for k, v in e["attrs"].items() if k != "arena"}
        if dict(launch.attrs) != attrs:
            problems.append(f"{where}: attributes {dict(launch.attrs)} != {attrs}")
        for name, ref in e["inputs"].items():
            if "from_launch" in ref:
                producer = ref["from_launch"]
                want = w16.FromLaunch(index[producer], TAKES[(entry[producer], name)])
            else:
                want = w16.Extern(ref["extern"])
            if launch.inputs.get(name) != want:
                problems.append(
                    f"{where}: {name} = {launch.inputs.get(name)}, not {want}"
                )
        extra = {n: s for n, s in launch.inputs.items() if n not in e["inputs"]}
        if extra != paged_inputs.get(kernel, {}):
            problems.append(f"{where}: extra inputs {extra}")
        if set(launch.results) != set(e["results"]):
            problems.append(f"{where}: results {sorted(launch.results)}")
    return problems


def test_step_is_launch_order_without_the_dropped_kernels(env, monkeypatch):
    """The step's launches are decode's target-layer launches: rank 0's
    attributes, the same producer or extern for every input, the paged builds'
    block tables as the only additions."""
    order, head, kept = _decode_order()
    dropped = [e["entry"] for e in order[:head] if e["build"].split("/")[0] in DROPPED]
    assert dropped == ["mm3.prologue"] + ["mm3d.dspark_tap"] * 5
    assert len(kept) == 3 * 7 + 57 * 5
    # Everything from the LM head on is the head, the sampler and the DSpark draft.
    assert not any(
        ref.get("extern", "").startswith("layers.")
        for e in order[head:]
        for ref in e["inputs"].values()
    )
    world = World(env, monkeypatch, rank=0)
    assert _launch_order_mismatches(env, world.program, order, kept) == []
    # Every extern is bound to the tensor of that name.
    executor = world.executor
    assert executor.externs.keys() == world.static.keys()
    for name, tensor in world.static.items():
        assert _same(executor.externs[name], tensor), name


def test_launch_order_check_catches_miswiring(env, monkeypatch):
    """The comparison above is not vacuous."""
    order, _, kept = _decode_order()
    world = World(env, monkeypatch, rank=0)
    w16 = env.w16
    program = list(world.program)
    back = next(x for x in program if x.kernel == w16.BACK_ROUTE and x.layer == 17)
    swapped = dict(back.inputs)
    swapped["lists"], swapped["scores"] = swapped["scores"], swapped["lists"]
    bad = program.copy()
    bad[back.index] = dataclasses.replace(back, inputs=swapped)
    assert len(_launch_order_mismatches(env, bad, order, kept)) == 2
    front = next(x for x in program if x.kernel == w16.FRONT and x.layer == 9)
    stale = {**front.inputs, "normed": w16.FromLaunch(front.index - 6, "normed")}
    bad = program.copy()
    bad[front.index] = dataclasses.replace(front, inputs=stale)
    assert _launch_order_mismatches(env, bad, order, kept)
    rank1 = dataclasses.replace(back, attrs={**back.attrs, "rank": 1})
    bad = program.copy()
    bad[back.index] = rank1
    assert _launch_order_mismatches(env, bad, order, kept)
    assert _launch_order_mismatches(env, program[:-1], order, kept)


# ----------------------------------------------------------------------------- run
#: Parameter order of the hand-written kernels (their `host.py` docstrings).
HAND_WRITTEN = {
    "mm3.mxfp8_gemv.staged": ("w_map", "s_map", "x", "w_scales", "y", "stage"),
    # lm_head/lm_head.cu and control/cycle_control.cu (their host.py docstrings).
    "mm3.lm_head_logits": (
        "x",
        "weight",
        "logits",
        "tiles_per_cta",
        "stage_warps",
        "stages",
    ),
    "mm3.cycle_commit": (
        "rowstats",
        "control",
        "token_log",
        "argmax_log",
        "sampling",
        "accept_rates",
        "counters",
        "draft_in",
        "sel",
        "pos1",
        "pos2",
        "pos3",
        "capacity",
    ),
    "mm3.swiglu_oai": ("gu", "h"),
    "mm3.allreduce_gemma": (
        "partial",
        "residual",
        "gamma",
        "residual_out",
        "normed",
        "sum_out",
        "peers",
        "local",
        "rank",
        "buffer",
    ),
    "mm3.allreduce_moe_gemma": (
        "y",
        "route_weights",
        "shared",
        "residual",
        "gamma",
        "residual_out",
        "normed",
        "sum_out",
        "peers",
        "local",
        "rank",
        "buffer",
        "top_k",
    ),
}


def _parameters(env, kernel) -> tuple[str, ...]:
    if kernel.entry in HAND_WRITTEN:
        return HAND_WRITTEN[kernel.entry]
    if kernel.build.startswith("step/"):
        builds = (*env.step_host.BUILDS, *env.step_verify.BUILDS)
        return {b.name: b for b in builds}[kernel.build].parameters
    spec = env.nvrtc.KernelBuild(kernel.build).spec["launch"]
    return tuple(p["name"] for p in spec["parameters"])


def _expected(world, launch) -> dict[str, tuple]:
    """Every kernel parameter of `launch` by name: the tensor (its address), TMA
    map base, scalar or peer table the step gives it."""
    env, w16, rank = world.env, world.env.w16, world.rank

    def arg(name):
        return ("ptr", world.resolve(launch, name).data_ptr())

    def out(name):
        return ("ptr", launch.results[name].data_ptr())

    def tmap(name):
        return ("map", world.resolve(launch, name).data_ptr())

    null = ("ptr", 0)
    b = world.buffers
    ar_peers, ar_local = b.peers("lo", "ar"), b.local("lo", "ar")
    k = launch.kernel
    if k == w16.STEP_START:
        return {n: arg(n) for n in ("positions", "control", "epoch")}
    if k == w16.VERIFY_DRAFTS:
        return {
            "positions": arg("positions"),
            "input_ids": arg("input_ids"),
            "token_log": arg("token_log"),
            "capacity": ("i32", world.verify.token_log.shape[0]),
        }
    if k == w16.LM_HEAD:
        plan = world.verify.lm_head.plan
        return {
            "x": arg("normed"),
            "weight": arg("w"),
            "logits": out("logits"),
            "tiles_per_cta": ("i32", plan.tiles_per_cta),
            "stage_warps": ("i32", plan.stage_warps),
            "stages": ("i32", plan.stages),
        }
    if k == w16.TOKEN_SAMPLE:
        return {
            "Logits": arg("logits"),
            "Control": arg("control"),
            "TokenLog": arg("token_log"),
            "Sampling": arg("sampling"),
            "State": arg("state"),
            "RowStats": out("rowstats"),
            "peer_rank": ("i32", rank),
            "peers": ("u64s", b.peers("lo", "sampler")),
        }
    if k == w16.CYCLE_COMMIT:
        expect = {n: arg(n) for n in HAND_WRITTEN["mm3.cycle_commit"][:7]}
        expect.update({n: out(n) for n in ("draft_in", "sel", "pos1", "pos2", "pos3")})
        expect["capacity"] = ("i32", world.verify.token_log.shape[0])
        return expect
    if k == w16.VERIFY_OUTPUTS:
        return {"draft_in": arg("draft_in"), "sel": arg("sel"), "out": out("packed")}
    if k == w16.INPUT_NORM:
        return {
            "hidden": arg("hidden"),
            "gamma": arg("gamma"),
            "residual": out("residual"),
            "normed": out("normed"),
        }
    if k == w16.FRONT:
        return {
            "IndexK": arg("index_k"),
            "IkTable": arg("ik_table"),
            "W": tmap("qkv_w"),
            "S": tmap("qkv_s"),
            "Iq": null,
            "Qkv": null,
            "Normed": arg("normed"),
            "Control": arg("control"),
            "Rope": arg("rope_table"),
            "Gamma": arg("gamma"),
            "Kv": arg("kv"),
            "KvTable": arg("kv_table"),
            "IndexKW": arg("index_k"),
            "Flags": arg("front_flags"),
            "Scores": out("scores"),
            "Lists": out("lists"),
            "Q": out("q"),
            "Trace": null,
            "pages": ("i32", PAGES),
            "head": ("i32", rank // 4),
            "modulus": ("i32", 1),
            "residue": ("i32", 0),
            "rows": ("i32", 4),
            "limit": ("i32", PAGES * 128),
        }
    if k in (w16.BACK, w16.BACK_ROUTE):
        workspace = ("ptr", b.state["katt_b_o"].data_ptr())
        expect = {
            "KV": arg("kv"),
            "KvTable": arg("kv_table"),
            "W": tmap("w"),
            "Lists": arg("lists"),
            "Scores": arg("scores"),
            "Q": arg("q"),
            "Control": arg("control"),
            "S": arg("s"),
            "Arrivals": arg("arrivals"),
            "Sel": out("sel"),
            "O": workspace,
            "O32": workspace,
            "Y": null,
            "Trace": null,
            "pages": ("i32", PAGES),
            "scale_log2": ("f32", env.attention_host.SCALE_LOG2),
            "rank": ("i32", rank),
            "publish_buffer": ("i32", 0),
            "peers": ("u64s", ar_peers),
        }
        if k == w16.BACK_ROUTE:
            expect.update(
                {
                    "Residual": arg("residual"),
                    "RouteFold": arg("route_fold"),
                    "RouteGate": arg("route_gate"),
                    "route_peers": ("u64s", b.peers("lo", "route")),
                    "Epoch": arg("epoch"),
                    "ordinal": ("i32", launch.layer),
                    "OWords": ("ptr", b.local("lo", "otag")),
                }
            )
        return expect
    if k in (w16.RECEIVE, w16.RECEIVE_ROUTE):
        expect = {
            "Residual": arg("residual"),
            "Gamma": arg("gamma"),
            "ResidualOut": out("residual_out"),
            "Normed": out("normed"),
            "Sum": out("sum"),
            "local": ("ptr", ar_local),
            "buffer": ("i32", 0),
            "tap": ("i32", 0),
        }
        if k == w16.RECEIVE_ROUTE:
            expect.update(
                {
                    "Bias": arg("bias"),
                    "Ids": out("ids"),
                    "Weights": out("weights"),
                    "XqWords": out("xq"),
                    "XqBytes": out("xq"),
                    "XqScale": out("xq_scale"),
                    "route_local": ("ptr", b.local("lo", "route")),
                }
            )
        return expect
    if k == w16.EXPERTS:
        return {
            "Xn": arg("xq"),
            "Ids": arg("ids"),
            "UpPages": arg("up_pages"),
            "DownPages": arg("down_pages"),
            "Gs13": arg("gs13"),
            "Gs2": arg("gs2"),
            "Y": out("y"),
            "Trace": null,
            "SharedUp": arg("shared_up_pages"),
            "SharedDown": arg("shared_down_pages"),
            "Shared": out("shared"),
            "XqScale": arg("xq_scale"),
            **{name: ("f32", 1.0) for name in ("a13", "a2", "g13", "g2")},
        }
    if k in (w16.GATE_UP, w16.DOWN):
        split = env.gemv_host.GemvPlan.of(k.build).split
        return {
            "w_map": tmap("w"),
            "s_map": tmap("s") if split > 1 else ("null_map",),
            "x": arg("x"),
            "w_scales": arg("s"),
            "y": out("y"),
            "stage": ("i32", 1),
        }
    if k == w16.SWIGLU:
        return {"gu": arg("gu"), "h": out("h")}
    common = {
        "gamma": arg("gamma"),
        "residual": arg("residual"),
        "residual_out": out("residual_out"),
        "normed": out("normed"),
        "sum_out": null,
        "peers": ("u64s", ar_peers),
        "local": ("ptr", ar_local),
        "rank": ("i32", rank),
        "buffer": ("i32", 1),
    }
    if k == w16.ALLREDUCE:
        return {**common, "partial": arg("partial")}
    assert k == w16.ALLREDUCE_MOE, k
    return {
        **common,
        "y": arg("y"),
        "route_weights": arg("weights"),
        "shared": arg("shared"),
        "top_k": ("i32", 4),
    }


def _mismatch(world, arg, expected) -> bool:
    kind, *value = expected
    storage = arg.storage
    if kind == "map":
        entry = world.maps.get(id(arg))
        return entry is None or entry[1] != value[0]
    if kind == "null_map":
        return id(arg) in world.maps or bytes(storage) != bytes(128)
    if kind == "u64s":
        return not isinstance(storage, ctypes.Array) or list(storage) != value[0]
    ctype = {"ptr": ctypes.c_uint64, "i32": ctypes.c_int32, "f32": ctypes.c_float}
    return not isinstance(storage, ctype[kind]) or storage.value != value[0]


@pytest.mark.parametrize("rank", [13, 6])
def test_run_launches_every_kernel_parameter_as_planned(env, monkeypatch, rank):
    """`run` issues the step in order through the real launchers, and each
    kernel parameter is what the step names: the right tensor, TMA map,
    scalar, block table or peer table (other ranks: other heads and peers)."""
    world = World(env, monkeypatch, rank=rank)
    step, output = world.run()
    program = world.program
    assert len(world.records) == len(program) == 2 + 306
    problems = []
    for launch, record in zip(program, world.records):
        build = getattr(record.handle, "build", None)
        build = getattr(build, "name", build)
        if build != launch.kernel.build:
            problems.append(f"{launch.label}: launched {build}")
            continue
        if not record.pdl:
            problems.append(f"{launch.label}: launched without PDL")
        names = _parameters(env, launch.kernel)
        expected = _expected(world, launch)
        assert set(expected) == set(names), launch.label
        if len(record.args) != len(names):
            problems.append(f"{launch.label}: {len(record.args)} arguments")
            continue
        for name, arg in zip(names, record.args):
            if _mismatch(world, arg, expected[name]):
                problems.append(f"{launch.label}: parameter {name}")
        if launch.kernel.build.startswith(("attention/", "comm/", "moe/")):
            spec = env.nvrtc.KernelBuild(launch.kernel.build).spec["launch"]
            block = record.block
            block = block if isinstance(block, tuple) else (block, 1, 1)
            smem = spec["shared_memory_bytes"]
            if block != tuple(spec["block"]) or record.smem != smem:
                problems.append(f"{launch.label}: block {block}, smem {record.smem}")
    assert problems == []
    # The step kernels run on the captured stream; the layer kernels on the
    # launchers' default (the current stream).
    assert [r.stream for r in world.records[:2]] == [STREAM, STREAM]
    assert all(r.stream is None for r in world.records[2:])
    # The output: layer 59's all-reduce's normed rows (the final norm), and the
    # DSpark aux hidden states.
    hidden, aux = output
    assert hidden is program[-1].results["normed"]
    assert program[-1].inputs["gamma"] == env.w16.Extern("final_norm")
    assert len(aux) == 5
    # The step's caches are the layers' own planes and the request's row.
    for i in range(LAYERS):
        assert step.caches.kv[i] is world.kv[i]
        assert step.caches.index_k[i] is world.index_k[i]
    assert _same(step.caches.table, world.table[0, :PAGES])


# ----------------------------------------------------------------------------- PDL
def test_activation_plan_is_pdl_safe(env, monkeypatch):
    """No launch writes a buffer it reads, or one of the three launches before
    it reads or writes (those may run beside it under PDL), and no buffer is
    overwritten before its last reader; the layers' sets alternate."""
    world = World(env, monkeypatch, rank=0)
    w16 = env.w16
    program = world.program
    assert w16.plan_conflicts(program) == []
    # The step start writes control[0], which every front and back reads before
    # its grid wait: one full kernel (the input norm) separates it from the
    # first of them, layer 0's front.
    readers = [i for i, x in enumerate(program) if "control" in x.inputs]
    assert program[0].kernel == w16.STEP_START and readers[0] == 0
    assert program[1].kernel == w16.INPUT_NORM and readers[1] == 2
    assert program[2].kernel == w16.FRONT and program[2].layer == 0
    # Ping-pong: each layer's input and intermediates live in set L % 2.
    fronts = [x for x in program if x.kernel == w16.FRONT]
    q = [x.results["q"].data_ptr() for x in fronts]
    assert q[0::2] == [q[0]] * 30 and q[1::2] == [q[1]] * 30 and q[0] != q[1]
    # A single residual buffer (layer 3's all-reduce writing the residual its
    # back and receive read) is caught, as are an in-place write and a result
    # read after it was overwritten.
    reduce3 = next(x for x in program if x.kernel == w16.ALLREDUCE_MOE and x.layer == 3)
    back3 = next(x for x in program if x.kernel == w16.BACK_ROUTE and x.layer == 3)
    receive3 = program[back3.index + 1]
    layer_input = world.resolve(back3, "residual")
    bad = list(program)
    bad[reduce3.index] = dataclasses.replace(
        reduce3, results={**reduce3.results, "residual_out": layer_input}
    )
    found = w16.plan_conflicts(bad)
    assert any("may still run beside it" in p for p in found)
    bad = list(program)
    bad[receive3.index] = dataclasses.replace(
        receive3,
        results={**receive3.results, "residual_out": layer_input},
    )
    assert any("over its own input" in p for p in w16.plan_conflicts(bad))
    experts3 = program[receive3.index + 1]
    bad = list(program)
    bad[experts3.index] = dataclasses.replace(
        experts3, results={**experts3.results, "shared": receive3.results["weights"]}
    )
    found = w16.plan_conflicts(bad)
    assert any(f"before {reduce3.label} reads it (weights)" in p for p in found)


def test_plan_conflicts_rules(env):
    """`plan_conflicts` on a toy chain that reuses its first buffer."""
    w16 = env.w16
    a, b, c, d, e, f = (torch.zeros(4) for _ in range(6))

    def launch(i, inputs, results):
        return w16.W16Launch(
            i, w16.SWIGLU, None, {}, inputs, results, lambda arg, out: None
        )

    chain = [launch(0, {}, {"y": a})]
    for i, t in enumerate((b, c, d, e), start=1):
        chain.append(launch(i, {"x": w16.FromLaunch(i - 1, "y")}, {"y": t}))
    # Launch 5 reuses `a`: its last reader (1) is four launches back.
    chain.append(launch(5, {"x": w16.FromLaunch(4, "y")}, {"y": a[:2]}))
    assert w16.plan_conflicts(chain) == []
    assert w16.plan_conflicts(chain, window=4)
    late = [*chain, launch(6, {"x": w16.FromLaunch(0, "y")}, {"y": f})]
    assert any("before #6" in p for p in w16.plan_conflicts(late))
    own = [*chain[:5], launch(5, {"x": w16.FromLaunch(4, "y")}, {"y": e})]
    assert any("over its own input" in p for p in w16.plan_conflicts(own))


# ----------------------------------------------------------------------------- aux
def test_aux_hidden_states_are_clones_of_the_stock_residuals(env, monkeypatch):
    """Aux hidden state k is a clone of the residual stream entering layer k
    (k = 0: the embedding, through the input norm's copy; the end layer: the
    residual after layer 59); ids outside the layers are skipped, as in the
    stock forward. The aux layers' inputs have buffers of their own, so every
    clone is taken after the last launch, outside the PDL chain."""
    aux = (60, 0, 4, 18, 32, 46, 61)
    world = World(env, monkeypatch, rank=2, aux=aux)
    w16 = env.w16
    program = world.program
    reduces = [x for x in program if x.kernel in (w16.ALLREDUCE, w16.ALLREDUCE_MOE)]
    assert [x.layer for x in reduces] == list(range(LAYERS))
    taps = world.executor.aux_taps(aux)
    assert [t.layer for t in taps] == [0, 4, 18, 32, 46, 60]
    assert taps[0].source == w16.FromLaunch(1, "residual")
    for tap in taps[1:]:
        producer = reduces[tap.layer - 1]
        assert tap.source == w16.FromLaunch(producer.index, "residual_out")
    assert all(tap.after == len(program) - 1 for tap in taps)
    # The residual the stock forward clones is the pre-norm one layer k reads.
    for tap in taps[1:-1]:
        back = next(
            x for x in program if x.kernel == w16.BACK_ROUTE and x.layer == tap.layer
        )
        assert back.inputs["residual"] == tap.source
    _, (hidden, states) = world.run()
    _check_clones(program, taps, states)
    final = program[-1]
    assert torch.equal(
        hidden, _bf16(_written(final.index, list(final.results).index("normed")))
    )


def test_aux_layers_the_build_did_not_see_are_cloned_after_their_producer(
    env, monkeypatch
):
    """An aux layer whose input shares the ping-pong buffers (the build saw
    other aux layers) is cloned right after the launch that produced it,
    before the buffer is reused."""
    world = World(env, monkeypatch, rank=2, aux=())
    world.backbone.aux_hidden_state_layers = (5, 60)
    program = world.program
    taps = world.executor.aux_taps((5, 60))
    reduce4 = next(
        x for x in program if x.kernel == env.w16.ALLREDUCE_MOE and x.layer == 4
    )
    assert taps[0].source == env.w16.FromLaunch(reduce4.index, "residual_out")
    assert taps[0].after == reduce4.index
    assert taps[1].after == len(program) - 1
    _, (_, states) = world.run()
    _check_clones(program, taps, states)


def _check_clones(program, taps, states) -> None:
    """Each aux state is a new tensor holding what its producer wrote into that
    result (`_written`), though later launches may have reused the buffer."""
    assert len(states) == len(taps)
    for tap, state in zip(taps, states):
        source = program[tap.source.launch].results[tap.source.result]
        assert state.shape == (4, 6144) and state.dtype == torch.bfloat16
        assert state.data_ptr() != source.data_ptr()
        producer = program[tap.source.launch]
        slot = list(producer.results).index(tap.source.result)
        assert torch.equal(state, _bf16(_written(producer.index, slot))), tap


def _bf16(value: int) -> torch.Tensor:
    return torch.tensor(float(value)).to(torch.bfloat16).expand(4, 6144)


# ----------------------------------------------------------------------------- plan
@pytest.fixture
def gated(env, monkeypatch):
    """An executor whose build agreed (no launchers needed to plan) over a
    model with LBHNC caches, and a capture of one 4-row decode request."""
    kv, index_k = _caches()
    backbone = _backbone(kv, index_k)
    executor = env.w16.W16Decode(backbone, _config(env), None)
    executor.ready, executor.pages = True, PAGES
    monkeypatch.setattr(env.w16, "_capturing", lambda: True)
    table = torch.zeros(2, PAGES, dtype=torch.int32)
    slots = torch.full((16,), -1, dtype=torch.int64)
    return SimpleNamespace(
        executor=executor,
        backbone=backbone,
        metadata=_metadata(backbone, table, slots),
        positions=torch.arange(4),
        table=table,
    )


def _plan(g, metadata=None, positions=None, mode=CUDAGraphMode.FULL, pp=None):
    FORWARD.context = SimpleNamespace(
        attn_metadata=g.metadata if metadata is None else metadata,
        cudagraph_runtime_mode=mode,
    )
    try:
        return g.executor.plan(g.positions if positions is None else positions, pp)
    finally:
        FORWARD.context = None


def test_plan_binds_the_capture_caches(gated):
    step = _plan(gated)
    assert step is not None and step.rows == 4 and step.executor is gated.executor
    for i, layer in enumerate(gated.backbone.layers):
        assert step.caches.kv[i] is layer.self_attn.kv_cache
        assert step.caches.index_k[i] is layer.self_attn.indexer.index_cache.kv_cache
    assert _same(step.caches.table, gated.table[0])


def _attn(g, layer=7):
    return g.backbone.layers[layer].self_attn


def _main(g, layer=7):
    return g.metadata[_attn(g, layer).layer_name]


def _index(g, layer=7):
    return g.metadata[_attn(g, layer).indexer.index_cache.prefix]


#: Steps the stock layers run, silently (not W16's shape).
STOCK_STEPS = {
    "not built": lambda g: setattr(g.executor, "ready", False),
    "PP tensors": lambda g: dict(pp={}),
    "8 rows": lambda g: dict(positions=torch.arange(8)),
    "M-RoPE positions": lambda g: dict(positions=torch.zeros(3, 4, dtype=torch.long)),
    "no forward context": lambda g: "no context",
    "eager": lambda g: "eager",
    "PIECEWISE": lambda g: dict(mode=CUDAGraphMode.PIECEWISE),
    "a prefill": lambda g: setattr(_index(g, 30), "num_prefills", 1),
    "no index-cache metadata": lambda g: g.metadata.pop(
        _attn(g, 59).indexer.index_cache.prefix
    ),
    "two requests": lambda g: (
        setattr(_main(g), "num_decodes", 2),
        setattr(_main(g).decode, "decode_query_len", 2),
    ),
    "one row a request": lambda g: setattr(_main(g, 0).decode, "decode_query_len", 1),
}


@pytest.mark.parametrize("case", STOCK_STEPS)
def test_plan_leaves_other_steps_to_the_stock_layers(env, gated, monkeypatch, case):
    change = STOCK_STEPS[case](gated)
    kwargs = change if isinstance(change, dict) else {}
    if change == "eager":
        monkeypatch.setattr(env.w16, "_capturing", lambda: False)
    if change == "no context":
        assert gated.executor.plan(gated.positions, None) is None
    else:
        assert _plan(gated, **kwargs) is None
    assert gated.executor._refusals == set()


def _strided_planes(g, layer=11) -> None:
    """BLHNC: block-outermost, so a layer's plane is strided."""
    backing = torch.zeros(BLOCKS, LAYERS, 2, 128, 72, dtype=torch.uint8)
    _attn(g, layer).kv_cache = backing[:, layer]


def _too_many_blocks(g, layer=0) -> None:
    attn = _attn(g, layer)
    # One past the kernels' int32 insert offsets (a plane is the whole pool, so
    # 8,225 blocks, past one request's pages, is fine).
    attn.kv_cache = torch.zeros(1, 2, 128, 72, dtype=torch.uint8).expand(
        116_509, 2, 128, 72
    )
    attn.indexer.index_cache.kv_cache = torch.zeros(
        1, 128, 72, dtype=torch.uint8
    ).expand(116_509, 128, 72)


#: Captures W16 refuses (logged once): the kernels cannot address these caches.
REFUSED_CACHES = {
    "BLHNC planes": (_strided_planes, "not contiguous per layer"),
    "116,509 blocks": (_too_many_blocks, "at most 116508"),
    "fp8 planes": (
        lambda g: setattr(
            _attn(g, 3), "kv_cache", torch.zeros(8, 1, 128, 256, dtype=torch.uint8)
        ),
        "uint8 [blocks, *(2, 128, 72)]",
    ),
    "index blocks differ": (
        lambda g: setattr(
            _attn(g, 5).indexer.index_cache,
            "kv_cache",
            torch.zeros(BLOCKS + 1, 128, 72, dtype=torch.uint8),
        ),
        "index-K blocks",
    ),
    "two KV cache groups": (
        lambda g: setattr(_index(g, 20), "slot_mapping", torch.zeros(4)),
        "not in its KV cache group",
    ),
    "per-layer block tables": (
        lambda g: setattr(
            _main(g, 40).decode, "block_table", torch.zeros(1, PAGES, dtype=torch.int32)
        ),
        "share one block table",
    ),
    "narrow block table": (
        lambda g: [
            setattr(g.metadata[a.self_attn.layer_name].decode, "block_table", narrow)
            for narrow in [torch.zeros(1, PAGES - 1, dtype=torch.int32)]
            for a in g.backbone.layers
        ],
        "rows of 32 pages",
    ),
    "K global scale": (
        lambda g: setattr(_attn(g, 12), "_k_scale_float", 0.5),
        "global scales",
    ),
}


@pytest.mark.parametrize("case", REFUSED_CACHES)
def test_plan_fails_closed_on_caches_the_kernels_cannot_address(gated, case):
    change, reason = REFUSED_CACHES[case]
    change(gated)
    assert _plan(gated) is None
    assert _plan(gated) is None
    refusals = gated.executor._refusals
    assert len(refusals) == 1 and reason in next(iter(refusals)), refusals


# ----------------------------------------------------------------------------- build
PHASES = ("_check", "_allocate_peer_memory", "_compile", "_bind", "_check_residency")


@pytest.mark.parametrize("failure", [None, *PHASES, "another rank"])
def test_build_agrees_after_every_phase_and_fails_closed(env, monkeypatch, failure):
    """Every phase is followed by a MIN agreement over the TP group; a
    failure on this rank or another stops the build on every rank, before the
    next phase, and W16 stays off (the stock layers run). A build that
    passed agrees on the verify's request last (one all-reduce on every rank,
    asked or not)."""
    monkeypatch.delenv("W16_VERIFY", raising=False)
    kv, index_k = _caches()
    executor = env.w16.W16Decode(_backbone(kv, index_k), _config(env), None)
    calls = []
    group = SimpleNamespace(rank_in_group=5, world_size=16)
    monkeypatch.setattr(env.w16, "_tp_group", lambda: group)
    monkeypatch.setattr(
        executor,
        "_min_over_ranks",
        lambda *flags: calls.append(f"request {flags}") or flags,
    )
    for phase in PHASES:

        def run(*args, phase=phase):
            calls.append(phase)
            if phase == failure:
                raise RuntimeError(f"{phase} failed here")

        monkeypatch.setattr(executor, phase, run)

    def all_ranks(ok):
        calls.append(f"agree {ok}")
        # "another rank": this rank's compile passed, another rank's failed.
        return ok and not (failure == "another rank" and calls[-2] == "_compile")

    released = []
    monkeypatch.setattr(executor, "_all_ranks", all_ranks)
    monkeypatch.setattr(executor, "_release", lambda: released.append(True))
    executor.warm_up(SimpleNamespace())
    executor.warm_up(SimpleNamespace())  # idempotent
    if failure is None:
        assert executor.ready and not released and not executor.verify
        assert calls == [x for p in PHASES for x in (p, "agree True")] + [
            "request (False, True)"
        ]
        return
    assert not executor.ready and released == [True]
    stop = PHASES.index("_compile" if failure == "another rank" else failure)
    expected = [x for p in PHASES[:stop] for x in (p, "agree True")]
    ok = failure == "another rank"
    assert calls == [*expected, PHASES[stop], f"agree {ok}"]
    assert _plan_without_build(executor) is None


def _plan_without_build(executor):
    FORWARD.context = SimpleNamespace(attn_metadata={}, cudagraph_runtime_mode=None)
    try:
        return executor.plan(torch.arange(4), None)
    finally:
        FORWARD.context = None


def _deployment(max_model_len=PAGES * 128, block_size=128):
    return SimpleNamespace(
        cache_config=SimpleNamespace(block_size=block_size),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )


#: Deployments the phase-0 check refuses, and what it names.
DEPLOYMENTS = {
    "TP4": (lambda ctx: setattr(ctx.group, "world_size", 4), "16 ranks"),
    "B200": (lambda ctx: setattr(ctx, "capability", (10, 0)), "sm_103a"),
    "old NVRTC": (lambda ctx: setattr(ctx, "nvrtc", (13, 1)), "NVRTC 13.1"),
    "K = 7": (lambda ctx: setattr(ctx, "query_len", 8), "8 rows a request"),
    "block 64": (
        lambda ctx: setattr(ctx, "deployment", _deployment(block_size=64)),
        "block size",
    ),
    "8,225 pages": (
        lambda ctx: setattr(ctx, "deployment", _deployment(8225 * 128)),
        "8225 KV pages",
    ),
    "dense layer 3": (
        lambda ctx: setattr(ctx.backbone.layers[3], "is_moe_layer", False),
        "dense MLPs",
    ),
    "8 query heads": (
        lambda ctx: setattr(ctx.backbone.layers[0].self_attn, "num_heads", 8),
        "4 query heads",
    ),
    "eps 1e-5": (
        lambda ctx: setattr(
            ctx.backbone.layers[9],
            "input_layernorm",
            SimpleNamespace(variance_epsilon=1e-5),
        ),
        "epsilon",
    ),
    "MegaMoE": (lambda ctx: setattr(ctx.backbone, "use_mega_moe", True), "MegaMoE"),
}


@pytest.mark.parametrize("case", [None, *DEPLOYMENTS])
def test_deployment_check(env, monkeypatch, case):
    kv, index_k = _caches()
    ctx = SimpleNamespace(
        group=SimpleNamespace(rank_in_group=0, world_size=16),
        capability=(10, 3),
        nvrtc=(13, 4),
        query_len=4,
        deployment=_deployment(),
        backbone=_backbone(kv, index_k),
    )
    if case is not None:
        DEPLOYMENTS[case][0](ctx)
    config = dataclasses.replace(_config(env), query_len=ctx.query_len)
    executor = env.w16.W16Decode(ctx.backbone, config, None)
    executor._group = ctx.group
    required = []

    def select_nvrtc(min_version):
        required.append(min_version)
        if ctx.nvrtc < min_version:
            raise env.nvrtc.NvrtcError(f"NVRTC {ctx.nvrtc[0]}.{ctx.nvrtc[1]} is old")
        return ctx.nvrtc

    monkeypatch.setattr(env.nvrtc, "select_nvrtc", select_nvrtc)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: ctx.capability)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    if case is None:
        executor._check(ctx.deployment)
        assert executor.pages == PAGES and required == [(13, 4)]
        return
    with pytest.raises(RuntimeError) as error:
        executor._check(ctx.deployment)
    assert DEPLOYMENTS[case][1] in str(error.value)


@pytest.mark.parametrize("named", [True, False], ids=["W16_NVRTC_LIB", "toolkit"])
def test_deployment_check_finds_a_new_enough_nvrtc(env, monkeypatch, tmp_path, named):
    """Nothing in a server calls `use_nvrtc`: with `cuda.bindings` on the NVRTC
    13.0 of PyTorch's CUDA wheels, phase 0 passes on the 13.4 NVRTC that
    `W16_NVRTC_LIB` names or, unnamed, the CUDA toolkit's, which the compiles
    then load."""
    nvrtc = env.nvrtc
    (tmp_path / "include").mkdir()
    (tmp_path / "include" / "cuda.h").touch()
    (tmp_path / "lib64").mkdir()
    toolkit = tmp_path / "lib64" / "libnvrtc.so.13"
    toolkit.touch()
    library = "/opt/nvrtc-13.4/lib/libnvrtc.so.13" if named else str(toolkit)
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    if named:
        monkeypatch.setenv("W16_NVRTC_LIB", library)
    else:
        monkeypatch.delenv("W16_NVRTC_LIB", raising=False)
    # The module is shared by the tests: its choice is undone afterwards.
    monkeypatch.setattr(nvrtc, "_library", None)
    # NVRTC versions by library; None: the one cuda.bindings loads.
    versions = {None: (13, 0), library: (13, 4)}
    monkeypatch.setattr(
        nvrtc,
        "nvrtc_version",
        lambda lib=None: versions[None if lib is None else str(lib)],
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 3))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    kv, index_k = _caches()
    executor = env.w16.W16Decode(_backbone(kv, index_k), _config(env), None)
    executor._group = SimpleNamespace(rank_in_group=0, world_size=16)
    executor._check(_deployment())
    assert nvrtc.nvrtc_library() == library


def test_peer_memory_is_the_lo_graph_arena_and_state(env, monkeypatch):
    """Phase 1: one symmetric-memory transport of the 16 ranks sized for the lo
    graph's slices, `_buffers.allocate` in its fixed order (otag 0xFF), the
    rank-local state zeroed, then a barrier."""
    kv, index_k = _caches()
    executor = env.w16.W16Decode(_backbone(kv, index_k), _config(env), None)
    executor._group = SimpleNamespace(device_group="device", cpu_group="cpu")
    executor.rank, executor._device = 9, "cpu"
    made = []

    def make_transport(kind, **kwargs):
        made.append((kind, kwargs))
        made.append(_transport(env, kwargs["rank"]))
        return made[-1]

    monkeypatch.setattr(env.comm, "make_transport", make_transport)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    executor._allocate_peer_memory()
    (kind, kwargs), transport = made
    assert kind == "symm_mem"
    assert kwargs == dict(
        group="device",
        cpu_group="cpu",
        rank=9,
        world=16,
        capacity=env.buffers.arena_bytes(("lo",)),
    )
    buffers = executor._buffers
    lo = buffers.arenas["lo"]
    assert list(buffers.arenas) == ["lo"]
    assert list(lo) == ["ar", "route", "sampler", "otag", "markov"]
    assert [b.name for b in lo.values()] == [f"w16.lo.{n}" for n in lo]
    assert bool((lo["otag"].local == 0xFF).all()) and not lo["ar"].local.any()
    for name in ("control", "token_sample_state", "attn_arrivals", "front_flags"):
        assert not buffers.state[name].any()
    assert transport.barriers == 1


def test_bind_takes_the_glue_operands_and_loads_the_step_kernels(env, monkeypatch):
    """Phase 3 over the real glue and step modules (the packers' outputs stand
    in): every gain is `1 + w` of the backbone's own norm, layer 0's input gain
    also feeds the input norm and the final norm's closes layer 59, the RoPE
    table is the glue's for the model config at the step's pages, and the step
    kernels load at build with the layer kernels, outside capture."""
    rank = 6
    world = World(env, monkeypatch, rank=rank)
    executor, weights = world.executor, world.weights
    backbone = executor.backbone
    generator = torch.Generator().manual_seed(0)

    def norm() -> SimpleNamespace:
        weight = torch.randn(6144, generator=generator).to(torch.bfloat16)
        return SimpleNamespace(weight=weight, variance_epsilon=1e-6)

    ids = {}
    for i, layer in enumerate(backbone.layers):
        ids[id(layer)] = i
        layer.input_layernorm, layer.post_attention_layernorm = norm(), norm()
        setattr(layer, "mlp" if i < 3 else "block_sparse_moe", SimpleNamespace(i=i))
    backbone.norm = norm()
    # MiniMax-M3.1's text config after `patch_rope_parameters`.
    backbone.config = SimpleNamespace(
        head_dim=128,
        rotary_dim=64,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.5,
        },
    )
    routes = []

    def route_weights(layer, r, o_proj=None):
        w = weights[ids[id(layer)]]
        routes.append(
            r == rank and o_proj[0] is w.attention.o_w and o_proj[1] is w.attention.o_s
        )
        return w.route

    aw, mw = env.attention_weights, env.moe_weights
    monkeypatch.setattr(
        aw, "attention_weights", lambda layer, r: weights[ids[id(layer)]].attention
    )
    monkeypatch.setattr(aw, "route_weights", route_weights)
    monkeypatch.setattr(mw, "expert_pages", lambda moe: weights[moe.i].experts)
    monkeypatch.setattr(mw, "shared_pages", lambda moe: weights[moe.i].shared)
    monkeypatch.setattr(
        mw,
        "dense_ffn_weights",
        lambda mlp: (weights[mlp.i].gate_up, weights[mlp.i].down),
    )
    loads = []
    monkeypatch.setattr(
        env.step_host.StepKernel, "load", lambda self: loads.append(self.symbol)
    )
    monkeypatch.setattr(env.w16, "_load_kernels", lambda: loads.append("layers"))
    executor._buffers, executor._device = world.buffers, "cpu"
    executor.rank, executor.pages = rank, PAGES
    executor._bind()

    assert loads == ["w16_step_start", "w16_input_norm", "layers"]
    assert routes == [True] * 57
    externs = executor.externs
    for i, layer in enumerate(backbone.layers):
        for which, n in (
            ("input", layer.input_layernorm),
            ("post", layer.post_attention_layernorm),
        ):
            assert torch.equal(externs[f"norm.{i}.{which}"], n.weight.float() + 1.0)
    assert torch.equal(externs["final_norm"], backbone.norm.weight.float() + 1.0)
    assert executor._kernels.input_norm.gamma is externs["norm.0.input"]
    assert executor.program[-1].inputs["gamma"] == env.w16.Extern("final_norm")
    rope = externs["rope_table"]
    assert tuple(rope.shape) == (PAGES * 128, 64)
    want = env.glue_weights.cos_sin_table(PAGES * 128, 64, 1e7, "cpu")
    assert torch.equal(rope, want)


def test_residency_check_covers_the_spinning_grids(env, monkeypatch):
    """Phase 4: the front and backs (their CTAs wait on each other) and the
    receives and all-reduces (their row clusters poll the peers) must fit on
    the device at once, or the build fails closed."""
    grids = {g.name: g for g in env.w16.spinning_grids()}
    shape = {
        n: (g.ctas, g.threads, g.cluster, g.shared_bytes) for n, g in grids.items()
    }
    assert shape == {
        "mm3c.att_front_s3a_msa_vllm_ik": (112, 512, 16, 231168),
        "mm3c.katt_b_publish": (96, 288, 16, 136576),
        "mm3c.katt_b_publish_route_otag": (96, 288, 16, 144896),
        "mm3c.kcomm_receive": (32, 96, 8, 1152),
        "mm3c.kcomm_receive_route_q_row": (32, 128, 8, 1280),
        "mm3.allreduce_gemma": (32, 96, 8, 0),
        "mm3.allreduce_moe_gemma": (32, 96, 8, 0),
    }
    kv, index_k = _caches()
    executor = env.w16.W16Decode(_backbone(kv, index_k), _config(env), None)
    monkeypatch.setattr(
        env.launch, "kernel", lambda build, symbol, smem=0: SimpleNamespace(function=1)
    )
    monkeypatch.setattr(
        env.w16, "max_active_clusters", lambda f, g: g.ctas // g.cluster
    )
    executor._check_residency()
    monkeypatch.setattr(
        env.w16,
        "max_active_clusters",
        lambda f, g: g.ctas // g.cluster - (g.name == "mm3c.katt_b_publish"),
    )
    with pytest.raises(env.arch.ResidencyError, match="katt_b_publish: 96 CTAs"):
        executor._check_residency()


# ----------------------------------------------------------------------------- TP4
def test_tp4_selection_and_warm_up_are_unchanged(env, monkeypatch):
    """Without `DecodeConfig.w16` the target builds the TP4 stage executor
    exactly as before and the model state warms its stages up; with it, the W16
    executor, whose warm-up is its collective build."""
    decode, w16 = env.decode, env.w16
    made = []

    def init(self, backbone, config, lm_head):
        made.append((backbone, config, lm_head))

    monkeypatch.setattr(decode.SpecializedDecode, "__init__", init)
    kv, index_k = _caches()
    backbone, lm_head = _backbone(kv, index_k), object()
    tp4 = decode.SpecializedDecode.for_target(
        backbone, _config(env, w16=False), lm_head
    )
    assert type(tp4) is decode.SpecializedDecode
    assert made == [(backbone, _config(env, w16=False), lm_head)]
    tp16 = decode.SpecializedDecode.for_target(backbone, _config(env), lm_head)
    assert type(tp16) is w16.W16Decode and len(made) == 1
    assert tp16.backbone is backbone and tp16.lm_head is lm_head and tp16.max_rows == 4

    model_state = env.model_state
    for executor, stage_warm_up in ((tp4, True), (tp16, False)):
        calls = []
        monkeypatch.setattr(
            model_state,
            "warm_up",
            lambda d, c, calls=calls: calls.append(("stages", d)),
        )
        monkeypatch.setattr(
            executor,
            "warm_up",
            lambda c, calls=calls: calls.append(("w16", c)),
            raising=False,
        )
        vllm_config = SimpleNamespace(speculative_config=None)
        model = SimpleNamespace(
            build_specialized_decode=lambda executor=executor: executor,
            lm_head=None,
            logits_processor=None,
        )
        state = model_state.MiniMaxM3SpecializedDecodeModelState(
            vllm_config, model, None, "cpu"
        )
        assert state.decode is executor
        want = ("stages", executor) if stage_warm_up else ("w16", vllm_config)
        assert calls == [want]


# ------------------------------------------------------------------ in-graph verify
def _verify(env, buffers, rank: int, synthetic: bool = True):
    """One rank's in-graph verify (`W16Verify`) at the build's shapes on CPU
    tensors, over the real launchers (their kernels recorded, never loaded)."""
    i32 = torch.int32
    capacity = PAGES * 128 + env.w16.LOG_SLACK

    def zeros(*shape, dtype=i32):
        return torch.zeros(shape, dtype=dtype)

    token_log, argmax_log = zeros(capacity), zeros(capacity)
    sampling = torch.tensor(
        env.control_host.sampling_words(0.0, 1.0, 0, synthetic), dtype=i32
    )
    state = zeros(2)
    rates = torch.tensor(env.w16.conditional_rates([1.0, 0.88, 0.0]))
    counters = zeros(16)
    head = env.lm_head_host.LmHeadLogits(torch.empty(12512, 6144, dtype=torch.bfloat16))
    return env.w16.W16Verify(
        drafts=env.step_verify.VerifyDrafts(token_log),
        lm_head=head,
        sampler=env.sampler_host.TokenSample(
            buffers.peers("lo", "sampler"), rank, state
        ),
        commit=env.control_host.CycleCommit(
            buffers.state["control"], token_log, argmax_log, sampling, rates, counters
        ),
        outputs=env.step_verify.VerifyOutputs(),
        token_log=token_log,
        argmax_log=argmax_log,
        sampling=sampling,
        state=state,
        accept_rates=rates,
        counters=counters,
        logits=zeros(4, 12512, dtype=torch.float32),
        rowstats=zeros(4, 8),
        draft_in=zeros(4),
        sel=zeros(1),
        pos1=zeros(16),
        pos2=zeros(16),
        pos3=zeros(16),
        packed=zeros(env.step_verify.PACKED_WORDS),
        synthetic=synthetic,
    )


def test_verify_program_wraps_the_layers_with_the_verify(env, monkeypatch):
    """With the in-graph verify the step is the drafts' scatter, the same
    layer launches, then μLLM's LM head, token sampler and cycle commit and the
    output packing, wired through each other's results; the PDL plan stays
    clean and the sampler's state is its own, not the shared epoch."""
    w16 = env.w16
    world = World(env, monkeypatch, rank=6, verify=True)
    plain = World(env, monkeypatch, rank=6)
    program, final = world.program, world.executor._final
    assert len(program) == len(plain.program) + 5 == 313
    assert program[0].kernel == w16.VERIFY_DRAFTS
    assert [x.kernel for x in program[1:3]] == [w16.STEP_START, w16.INPUT_NORM]
    assert [x.kernel for x in program[-4:]] == [
        w16.LM_HEAD,
        w16.TOKEN_SAMPLE,
        w16.CYCLE_COMMIT,
        w16.VERIFY_OUTPUTS,
    ]
    assert final == len(program) - 5 and program[final].kernel == w16.ALLREDUCE_MOE
    # The layers are exactly the program without the verify, one launch later.
    assert [(x.kernel, x.layer, dict(x.attrs)) for x in program[1:-4]] == [
        (x.kernel, x.layer, dict(x.attrs)) for x in plain.program
    ]
    for ours, theirs in zip(program[1:-4], plain.program):
        for name, src in ours.inputs.items():
            other = theirs.inputs[name]
            if isinstance(src, w16.FromLaunch):
                assert src == w16.FromLaunch(other.launch + 1, other.result)
            else:
                assert src == other
    head, sample, commit, outputs = program[-4:]
    assert head.inputs == {
        "normed": w16.FromLaunch(final, "normed"),
        "w": w16.Extern("lm_head"),
    }
    assert sample.inputs["logits"] == w16.FromLaunch(head.index, "logits")
    assert sample.inputs["state"] == w16.Extern(w16.VERIFY_STATE)
    assert commit.inputs["rowstats"] == w16.FromLaunch(sample.index, "rowstats")
    assert outputs.inputs == {
        "draft_in": w16.FromLaunch(commit.index, "draft_in"),
        "sel": w16.FromLaunch(commit.index, "sel"),
    }
    assert sample.attrs == {"rank": 6, "vocab_valid": 12504, "candidates": 256}
    assert w16.plan_conflicts(program) == []
    state = world.executor.externs[w16.VERIFY_STATE]
    assert state is world.verify.state
    assert state.data_ptr() != world.buffers.state["token_sample_state"].data_ptr()
    # The sampler reads the token log and control word 0 before its grid wait:
    # both are written by the step's first two launches.
    writers = {"token_log": 0, "control": 1}
    for name, index in writers.items():
        assert sample.index - index > w16.PDL_WINDOW
        assert name in program[index].inputs


@pytest.mark.parametrize("rank", [13, 6])
def test_verify_run_launches_every_kernel_parameter_as_planned(env, monkeypatch, rank):
    """`run` issues the verify's launches through the real launchers with the
    tensors, scalars and peer table the step names (and the layers' launches
    as without the verify); the outputs and aux clones are unchanged."""
    w16 = env.w16
    world = World(env, monkeypatch, rank=rank, verify=True)
    step, output = world.run()
    assert step.input_ids is world.input_ids
    program = world.program
    assert len(world.records) == len(program) == 313
    problems = []
    for launch, record in zip(program, world.records):
        build = getattr(record.handle, "build", None)
        build = getattr(build, "name", build)
        if build != launch.kernel.build:
            problems.append(f"{launch.label}: launched {build}")
            continue
        if not record.pdl:
            problems.append(f"{launch.label}: launched without PDL")
        names = _parameters(env, launch.kernel)
        expected = _expected(world, launch)
        assert set(expected) == set(names), launch.label
        if len(record.args) != len(names):
            problems.append(f"{launch.label}: {len(record.args)} arguments")
            continue
        for name, arg in zip(names, record.args):
            if _mismatch(world, arg, expected[name]):
                problems.append(f"{launch.label}: parameter {name}")
    assert problems == []
    records = {x.kernel: r for x, r in zip(program, world.records)}
    spec = env.nvrtc.KernelBuild("sampler/token_sampler").spec["launch"]
    sample = records[w16.TOKEN_SAMPLE]
    assert (sample.grid, sample.block, sample.smem) == (
        4,
        spec["block"][0],
        spec["shared_memory_bytes"],
    )
    commit = records[w16.CYCLE_COMMIT]
    assert (commit.grid, commit.block, commit.smem) == (1, 32, 0)
    plan = world.verify.lm_head.plan
    head = records[w16.LM_HEAD]
    assert (head.grid, head.block, head.smem) == (plan.ctas, 544, plan.shared_bytes)
    # The glue kernels run on the captured stream, like the step kernels.
    assert world.records[0].stream is STREAM and world.records[-1].stream is STREAM
    hidden, aux = output
    assert hidden is program[world.executor._final].results["normed"]
    assert len(aux) == 5
    # Every aux clone is taken after the last launch, of its producer's buffer.
    for tap in world.executor.aux_taps(world.backbone.aux_hidden_state_layers):
        assert tap.after == len(program) - 1


def test_verify_plan_needs_the_step_token_ids(env, monkeypatch, caplog):
    """A capture whose forward bound no int32 token ids runs the stock layers
    (and says why) rather than a verify without drafts; the capture that
    serves decides `verify_captured`, eager and PIECEWISE forwards do not."""
    world = World(env, monkeypatch, rank=2, verify=True)
    executor = world.executor

    def plan(input_ids, mode=CUDAGraphMode.FULL):
        executor.bind_input_ids(input_ids)
        FORWARD.context = SimpleNamespace(
            attn_metadata=world.metadata, cudagraph_runtime_mode=mode
        )
        try:
            return executor.plan(world.positions, None)
        finally:
            FORWARD.context = None

    with caplog.at_level(logging.WARNING):
        assert plan(None) is None
    assert not executor.verify_captured
    assert any("no step token ids" in r for r in executor._refusals)
    assert plan(world.input_ids.long()) is None
    step = plan(world.input_ids)
    assert step is not None and step.input_ids is world.input_ids
    assert executor.verify_captured
    monkeypatch.setattr(env.w16, "_capturing", lambda: False)
    assert plan(world.input_ids) is None
    assert executor.verify_captured
    # Without the verify, a step needs no token ids.
    plain = World(env, monkeypatch, rank=2)
    monkeypatch.setattr(env.w16, "_capturing", lambda: True)
    plain.executor.bind_input_ids(None)
    FORWARD.context = SimpleNamespace(
        attn_metadata=plain.metadata, cudagraph_runtime_mode=CUDAGraphMode.FULL
    )
    try:
        step = plain.executor.plan(plain.positions, None)
    finally:
        FORWARD.context = None
    assert step is not None and step.input_ids is None
    assert not plain.executor.verify_captured


VERIFY_PHASES = ("_check_verify", "_compile_verify", "_bind_verify")


@pytest.mark.parametrize("failure", [None, *VERIFY_PHASES, "another rank"])
def test_verify_build_agrees_and_only_turns_the_verify_off(env, monkeypatch, failure):
    """With W16_VERIFY=1 the verify's phases run after the layers' build, each
    followed by the MIN agreement; a failure here or on another rank keeps W16
    on with the program it had before the verify."""
    monkeypatch.setenv("W16_VERIFY", "1")
    kv, index_k = _caches()
    executor = env.w16.W16Decode(_backbone(kv, index_k), _config(env), None)
    assert executor.verify_requested and not executor.verify
    group = SimpleNamespace(rank_in_group=5, world_size=16)
    monkeypatch.setattr(env.w16, "_tp_group", lambda: group)
    calls = []
    for phase in PHASES:
        monkeypatch.setattr(executor, phase, lambda *a, p=phase: calls.append(p))
    executor.program = ["layers"]

    for phase in VERIFY_PHASES:

        def run(*args, phase=phase):
            calls.append(phase)
            if phase == "_bind_verify":
                executor.program = ["layers", "verify"]
                executor.verify_state = SimpleNamespace(synthetic=True)
            if phase == failure:
                raise RuntimeError(f"{phase} failed here")

        monkeypatch.setattr(executor, phase, run)

    def all_ranks(ok):
        calls.append(f"agree {ok}")
        return ok and not (failure == "another rank" and calls[-2] == "_bind_verify")

    monkeypatch.setattr(executor, "_all_ranks", all_ranks)
    monkeypatch.setattr(
        executor,
        "_min_over_ranks",
        lambda *flags: calls.append(f"request {flags}") or flags,
    )
    executor.warm_up(SimpleNamespace())
    assert executor.ready
    layers = [x for p in PHASES for x in (p, "agree True")]
    layers.append("request (True, False)")
    if failure is None:
        assert executor.verify and executor.program == ["layers", "verify"]
        assert calls == layers + [x for p in VERIFY_PHASES for x in (p, "agree True")]
        return
    assert not executor.verify and executor.verify_state is None
    assert executor.program == ["layers"]
    stop = VERIFY_PHASES.index("_bind_verify" if failure == "another rank" else failure)
    done = [x for p in VERIFY_PHASES[:stop] for x in (p, "agree True")]
    ok = failure == "another rank"
    assert calls == layers + done + [VERIFY_PHASES[stop], f"agree {ok}"]


def test_verify_is_off_by_default_and_reads_the_switch(env, monkeypatch):
    kv, index_k = _caches()
    for value, on in (
        (None, False),
        ("0", False),
        ("1", True),
        ("on", True),
        ("2", False),
    ):
        if value is None:
            monkeypatch.delenv("W16_VERIFY", raising=False)
        else:
            monkeypatch.setenv("W16_VERIFY", value)
        executor = env.w16.W16Decode(_backbone(kv, index_k), _config(env), None)
        assert executor.verify_requested is on, value
        assert not executor.verify and executor.verify_state is None


@pytest.mark.parametrize(
    "here, others",
    [(True, (True,) * 15), (True, (True,) * 14 + (False,)), (False, (True,) * 15)]
    + [(False, (False,) * 15)],
)
def test_verify_request_is_agreed_across_ranks(env, monkeypatch, caplog, here, others):
    """W16_VERIFY is read per process: after the layers' build every rank,
    asked or not, joins one all-reduce of the request; only a request on
    every rank enters the verify's collective phases, and ranks that differ
    all keep W16 without it (and say so)."""
    if here:
        monkeypatch.setenv("W16_VERIFY", "1")
    else:
        monkeypatch.delenv("W16_VERIFY", raising=False)
    kv, index_k = _caches()
    executor = env.w16.W16Decode(_backbone(kv, index_k), _config(env), None)
    group = SimpleNamespace(rank_in_group=3, world_size=16)
    monkeypatch.setattr(env.w16, "_tp_group", lambda: group)
    for phase in PHASES:
        monkeypatch.setattr(executor, phase, lambda *a: None)
    monkeypatch.setattr(executor, "_all_ranks", lambda ok: ok)
    reduced = []

    def min_over_ranks(*flags):
        # This rank's (asked, not asked) and every other rank's, MIN by word.
        ranks = [flags] + [(o, not o) for o in others]
        reduced.append(flags)
        return tuple(all(r[i] for r in ranks) for i in range(len(flags)))

    monkeypatch.setattr(executor, "_min_over_ranks", min_over_ranks)
    built = []
    monkeypatch.setattr(executor, "_build_verify", lambda c: built.append(c) or True)
    with caplog.at_level(logging.WARNING):
        executor.warm_up(SimpleNamespace())
    assert executor.ready and reduced == [(here, not here)]
    every = here and all(others)
    assert executor.verify is every and bool(built) is every
    assert executor.verify_requested is every
    differs = [r for r in caplog.records if "differs across ranks" in str(r.msg)]
    assert bool(differs) is (not every and (here or any(others))), differs


def test_min_over_ranks_is_one_cpu_all_reduce(env, monkeypatch):
    """`_min_over_ranks`: one MIN all-reduce of all its flags over the TP
    group's CPU group (`_all_ranks` is its one-flag case)."""
    import torch.distributed as dist

    kv, index_k = _caches()
    executor = env.w16.W16Decode(_backbone(kv, index_k), _config(env), None)
    executor._group = SimpleNamespace(cpu_group="cpu group")
    calls = []

    def all_reduce(tensor, op=None, group=None):
        calls.append((tensor.tolist(), op, group))
        tensor.copy_(torch.tensor([0, 1, 0][: tensor.numel()], dtype=tensor.dtype))

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    assert executor._min_over_ranks(True, True, False) == (False, True, False)
    assert executor._all_ranks(True) is False
    assert calls == [
        ([1, 1, 0], dist.ReduceOp.MIN, "cpu group"),
        ([1], dist.ReduceOp.MIN, "cpu group"),
    ]


VERIFY_CHECKS = {
    "two slots": (
        lambda c: setattr(c.scheduler_config, "max_num_seqs", 2),
        "--max-num-seqs 1",
    ),
    "vocabulary": (
        lambda c: setattr(c.model_config, "vocab", 151936),
        "vocabulary 151936",
    ),
    "rates": (
        lambda c: setattr(
            c.speculative_config, "synthetic_acceptance_rates", [1.0, 0.5]
        ),
        "synthetic acceptance rates",
    ),
    "fp8 head": (
        lambda c: setattr(
            c, "head", torch.empty(12504, 6144, dtype=torch.float8_e4m3fn)
        ),
        "BF16 vocabulary shard",
    ),
}


@pytest.mark.parametrize("case", [None, "real", *VERIFY_CHECKS])
def test_verify_check(env, case):
    """The verify's phase 0: one decode slot, the sampler's vocabulary, the
    acceptance mode and vLLM's conditional synthetic rates, a BF16 head."""
    kv, index_k = _caches()
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        model_config=SimpleNamespace(vocab=200064),
        speculative_config=SimpleNamespace(
            rejection_sample_method="synthetic",
            synthetic_acceptance_rates=[1.0, 0.88, 0.0],
        ),
        head=torch.empty(12504, 6144, dtype=torch.bfloat16),
    )
    config.model_config.get_vocab_size = lambda: config.model_config.vocab
    if case == "real":
        config.speculative_config.rejection_sample_method = "block"
    elif case is not None:
        VERIFY_CHECKS[case][0](config)
    executor = env.w16.W16Decode(
        _backbone(kv, index_k), _config(env), SimpleNamespace(weight=config.head)
    )
    if case in VERIFY_CHECKS:
        with pytest.raises(RuntimeError, match=VERIFY_CHECKS[case][1]):
            executor._check_verify(config)
        return
    executor._check_verify(config)
    synthetic, rates = executor._verify_mode
    if case == "real":
        assert not synthetic and rates == [0.0, 0.0, 0.0]
    else:
        assert synthetic and rates == pytest.approx([1.0, 0.88, 0.0])


def test_bind_verify_builds_the_verify_over_the_layers(env, monkeypatch):
    """`_bind_verify`: the logs with slack past the longest position, greedy
    sampling words until a request writes its own, the synthetic rates, the
    rank's packed head shard, the sampler on the lo arena's `sampler` slice,
    every kernel loaded at build, and the program re-assembled with the verify."""
    w16 = env.w16
    world = World(env, monkeypatch, rank=9)
    executor = world.executor
    loaded = []
    monkeypatch.setattr(
        env.launch,
        "kernel",
        lambda build, symbol, shared_memory_bytes=0: SimpleNamespace(
            build=build, symbol=symbol, function=loaded.append((build, symbol))
        ),
    )
    for cls in (env.step_verify.VerifyDrafts, env.step_verify.VerifyOutputs):
        monkeypatch.setattr(
            cls, "load", lambda self: loaded.append(self._kernel.symbol) or self
        )
    head = torch.zeros(12504, 6144, dtype=torch.bfloat16)
    head[3, 0] = 1.0
    executor.lm_head = SimpleNamespace(weight=head)
    executor._device, executor._rope = "cpu", world.rope
    executor._verify_mode = (True, [1.0, 0.88, 0.0])
    executor._bind_verify()
    verify = executor.verify_state
    assert verify is not None and verify.synthetic
    capacity = PAGES * 128 + w16.LOG_SLACK
    assert verify.token_log.shape == verify.argmax_log.shape == (capacity,)
    words = env.control_host.sampling_words(0.0, 1.0, 0, True)
    assert verify.sampling.tolist() == words
    assert verify.accept_rates.tolist() == pytest.approx([1.0, 0.88, 0.0])
    assert verify.lm_head.w.shape == (12512, 6144) and verify.lm_head.w[3, 0] == 1.0
    assert not verify.lm_head.w[12504:].any()
    assert verify.sampler.peers == tuple(world.buffers.peers("lo", "sampler"))
    assert verify.sampler.rank == 9
    assert verify.commit.control is world.buffers.state["control"]
    assert verify.commit.capacity == capacity
    assert "w16_verify_drafts" in loaded and "w16_verify_outputs" in loaded
    assert ("sampler/token_sampler", "kernel_mm3_token_sample") in loaded
    assert ("control/cycle_control", "mm3_cycle_commit") in loaded
    assert ("lm_head/lm_head", "mm3_lm_head_logits") in loaded
    assert (
        len(executor.program) == 313 and executor.program[0].kernel == w16.VERIFY_DRAFTS
    )


# ------------------------------------------------------- in-graph verify: vLLM side
def _input_batch(**changes):
    """One 4-token decode request with 3 drafts in slot 0 (MRV2's InputBatch,
    as far as the verify reads it)."""
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=4,
        num_tokens_after_padding=4,
        num_draft_tokens=3,
        has_prefill=False,
        has_structured_output_reqs=False,
        idx_mapping_np=np.array([0], dtype=np.int32),
    )
    for key, value in changes.items():
        setattr(batch, key, value)
    return batch


def _target_groups(world):
    """The target's attention groups (one group of every layer)."""
    names = [layer.self_attn.layer_name for layer in world.backbone.layers]
    return [[SimpleNamespace(layer_names=names)]]


def _sampler(temperature=1.0, top_p=0.95, seed=-3):
    states = SimpleNamespace(
        temperature=SimpleNamespace(np=np.array([temperature], dtype=np.float32)),
        top_p=SimpleNamespace(np=np.array([top_p], dtype=np.float32)),
        seeds=SimpleNamespace(np=np.array([seed], dtype=np.int64)),
    )
    return SimpleNamespace(sampling_states=states)


@pytest.fixture
def served(env, monkeypatch):
    """A rank whose W16 step was captured with the verify, its hooks, and
    vLLM's RejectionSampler / SamplerOutput as recording stand-ins."""
    world = World(env, monkeypatch, rank=4, verify=True)
    world.run()
    assert world.executor.verify_captured
    stock = []

    class RejectionSampler:
        def __init__(self, sampler, spec_config, device):
            self.sampler, self.spec_config, self.device = sampler, spec_config, device
            self.enable_adaptive_verification = False

        def __call__(self, logits, input_batch, draft_logits=None):
            stock.append((logits, input_batch, draft_logits))
            return "stock output"

    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.worker.gpu.spec_decode.rejection_sampler",
        _module("rejection_sampler", RejectionSampler=RejectionSampler),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.worker.gpu.sample.output",
        _module("output", SamplerOutput=lambda **kw: SimpleNamespace(**kw)),
    )
    hooks = env.verify_hooks.W16VerifyHooks(world.executor, 200064)
    sampler = _sampler()
    config = SimpleNamespace(speculative_config=SimpleNamespace(method="dspark"))
    _, rejection = hooks.custom_sampler(sampler, config, "cpu")
    return SimpleNamespace(
        world=world, hooks=hooks, rejection=rejection, stock=stock, sampler=sampler
    )


def test_verify_hooks_serve_a_w16_step_from_the_graph(env, served):
    """A FULL replay of the verified W16 step: no LM head (a dummy nobody
    reads), and the rejection sampler returns the graph's packed result (a
    copy) as vLLM's SamplerOutput; the next step is decided afresh."""
    hooks, world = served.hooks, served.world
    hooks.add_request(0, SimpleNamespace(temperature=1.0, top_p=0.95))
    hooks.begin_step(_input_batch(), CUDAGraphMode.FULL, _target_groups(world), False)
    assert hooks.pending
    hidden = torch.zeros(4, 6144, dtype=torch.bfloat16)
    logits = hooks.logits(hidden)
    assert logits.shape == (4, 200064) and logits.dtype == torch.bfloat16
    packed = world.verify.packed
    packed.view(torch.int64)[:4] = torch.tensor([11, 12, 99, -1])
    packed[8], packed[12] = 3, 1
    output = served.rejection("ignored logits", _input_batch())
    assert served.stock == [] and not hooks.pending and hooks.served == 1
    assert hooks.steps == 1 and not hooks.fallbacks
    assert output.sampled_token_ids.tolist() == [[11, 12, 99, -1]]
    assert output.sampled_token_ids.dtype == torch.int64
    assert output.num_sampled.tolist() == [3] and output.num_rejected.tolist() == [1]
    assert output.num_sampled.dtype == output.num_rejected.dtype == torch.int32
    assert output.logprobs_tensors is None and output.num_nans is None
    # A copy: the next replay may overwrite the graph's words while the output is
    # still being copied to the host.
    assert output.sampled_token_ids.data_ptr() != packed.data_ptr()
    packed.zero_()
    assert output.num_sampled.tolist() == [3]
    # The next call without a served step is vLLM's own verification.
    assert hooks.logits(hidden) is None
    assert served.rejection("logits", "batch", "draft") == "stock output"
    assert served.stock == [("logits", "batch", "draft")]


STOCK_VERIFY_STEPS = {
    "capture": dict(for_capture=True),
    "PIECEWISE": dict(mode=CUDAGraphMode.PIECEWISE),
    "eager": dict(mode=CUDAGraphMode.NONE),
    "two requests": dict(batch=dict(num_reqs=2)),
    "one token": dict(batch=dict(num_tokens=1, num_tokens_after_padding=4)),
    "no drafts": dict(batch=dict(num_draft_tokens=0)),
    "structured output": dict(batch=dict(has_structured_output_reqs=True)),
    "a prompt's last token with placeholder drafts": dict(batch=dict(has_prefill=True)),
    "another slot": dict(batch=dict(idx_mapping_np=np.array([1]))),
    "top-k": dict(params=dict(top_k=40)),
    "penalties": dict(params=dict(repetition_penalty=1.1)),
    "logprobs": dict(params=dict(logprobs=5)),
    "min tokens": dict(params=dict(min_tokens=8)),
    "not captured": dict(captured=False),
    "real verification at T > 0": dict(real=True),
}


@pytest.mark.parametrize("case", STOCK_VERIFY_STEPS)
def test_verify_hooks_leave_other_steps_to_vllm(env, served, case):
    """Captures, non-FULL forwards, other batch shapes, unsupported sampling,
    a graph captured without the verify, and sampled requests under real
    verification all keep vLLM's LM head and rejection sampler."""
    spec = STOCK_VERIFY_STEPS[case]
    hooks, world = served.hooks, served.world
    params = SimpleNamespace(temperature=1.0, top_p=0.95, **spec.get("params", {}))
    hooks.add_request(0, params)
    if spec.get("captured") is False:
        world.executor.verify_captured = False
    if spec.get("real"):
        hooks.synthetic = False
    hooks.begin_step(
        _input_batch(**spec.get("batch", {})),
        spec.get("mode", CUDAGraphMode.FULL),
        _target_groups(world),
        spec.get("for_capture", False),
    )
    assert not hooks.pending
    assert hooks.logits(torch.zeros(4, 6144)) is None
    assert served.rejection("logits", "batch") == "stock output"
    # A FULL replay is a W16 step left to vLLM for a reason; captures and other
    # forwards are not W16 steps.
    counted = case not in ("capture", "PIECEWISE", "eager")
    assert hooks.steps == int(counted) and hooks.served == 0
    assert sum(hooks.fallbacks.values()) == int(counted)


def test_verify_hooks_ignore_the_drafters_attention_and_serve_greedy_real(env, served):
    hooks, world = served.hooks, served.world
    hooks.add_request(0, SimpleNamespace(temperature=0.0, top_p=1.0))
    hooks.synthetic = False
    served.sampler.sampling_states.temperature.np[0] = 0.0
    hooks.begin_step(_input_batch(), CUDAGraphMode.FULL, _target_groups(world), False)
    assert hooks.pending
    drafter = [[SimpleNamespace(layer_names=["model.dspark.layers.0.attn"])]]
    hooks.begin_step(_input_batch(), CUDAGraphMode.NONE, drafter, False)
    assert hooks.pending


def test_verify_hooks_write_a_new_requests_sampling_words(env, served, monkeypatch):
    """After the sampler drew a new request's seed, its temperature, top-p and
    seed become the verify's sampling words (once per new request), which the
    executor copies into its own device words in stream order."""
    hooks, world = served.hooks, served.world
    words = env.control_host.sampling_words(1.0, 0.95, -3, True)
    world.executor.write_sampling(words)
    assert world.verify.sampling.tolist() == words
    with pytest.raises(ValueError):
        world.executor.write_sampling(words[:4])
    written = []
    monkeypatch.setattr(world.executor, "write_sampling", written.append)
    hooks.apply_staged_writes()
    assert written == []
    hooks.add_request(0, SimpleNamespace(temperature=1.0, top_p=0.95))
    hooks.apply_staged_writes()
    hooks.apply_staged_writes()
    assert written == [words]


def _steps_lines(caplog):
    return [r.getMessage() for r in caplog.records if "verify steps:" in r.getMessage()]


def test_verify_hooks_count_and_report_the_served_share(env, served, caplog):
    """Every FULL W16 step is served or left to vLLM for a reason; each rank
    logs the cumulative line at the first FULL W16 step at least REPORT_S
    after the last line (the steps before it complete), in the form the kit's
    AX_W16_VERIFY_SHARE step parses."""
    hooks, world = served.hooks, served.world
    clock = [1000.0]
    hooks._clock = lambda: clock[0]
    groups = _target_groups(world)

    def step(mode=CUDAGraphMode.FULL, for_capture=False):
        hooks.begin_step(_input_batch(), mode, groups, for_capture)
        if hooks.pending:
            served.rejection("logits", _input_batch())

    with caplog.at_level(logging.INFO):
        hooks.add_request(0, SimpleNamespace(temperature=1.0, top_p=0.95))
        step()  # 1: served; nothing to report before it
        assert _steps_lines(caplog) == [] and (hooks.steps, hooks.served) == (1, 1)
        step()  # 2: step 1's line first
        first = (
            "MiniMax-M3.1 W16 verify steps: served 1 of 1 FULL W16 steps "
            "(100.00%); fallback: none."
        )
        assert _steps_lines(caplog) == [first]
        hooks.add_request(0, SimpleNamespace(temperature=1.0, top_p=0.95, top_k=40))
        for _ in range(3):  # 3-5: top-k, within REPORT_S of the last line
            step()
        step(CUDAGraphMode.PIECEWISE)  # a prefill: not a W16 step
        step(for_capture=True)  # a capture: not a W16 step
        assert len(_steps_lines(caplog)) == 1 and (hooks.steps, hooks.served) == (5, 2)
        assert dict(hooks.fallbacks) == {"top-k": 3}
        clock[0] += env.verify_hooks.REPORT_S
        step()  # 6: steps 1-5
        line = _steps_lines(caplog)[-1]
        assert line == (
            "MiniMax-M3.1 W16 verify steps: served 2 of 5 FULL W16 steps "
            "(40.00%); fallback: 3 x top-k."
        )
        clock[0] += 1.0
        step()
        assert len(_steps_lines(caplog)) == 2
        hooks.report()  # on demand: steps 1-7
        assert _steps_lines(caplog)[-1].startswith(
            "MiniMax-M3.1 W16 verify steps: served 2 of 7 FULL W16 steps (28.57%); "
            "fallback: 5 x top-k"
        )
    found = re.search(r"verify steps: served ([0-9]+) of ([0-9]+)", line)
    assert found is not None and found.groups() == ("2", "5")


def test_verify_hooks_name_the_most_common_fallbacks(env, served):
    hooks = served.hooks
    hooks.fallbacks.update({"top-k": 7, "logprobs": 2, "slot 1": 1})
    hooks.fallbacks.update({"min-p": 3, "structured output": 5, "penalties": 1})
    assert hooks._fallback_text() == (
        "7 x top-k, 5 x structured output, 3 x min-p, 2 x logprobs and 2 more reasons"
    )


def _flagging_sampler(*, may_mask=False, own_mask=False, budget=None):
    """A vLLM sampler after its `add_request` of slot 0, as far as
    `sampler_problem` reads it."""
    sampler = _sampler()
    sampler.may_mask_logits = np.array([may_mask])
    sampler.sampling_states.masks_logits = lambda slot: own_mask
    if budget is not None:
        enabled, used = budget
        sampler.thinking_budget_state = SimpleNamespace(
            enabled=enabled, use_thinking_budget=np.array([used])
        )
    return sampler


SAMPLER_FLAGS = {
    "nothing flagged": (dict(), ""),
    "the request's own top-p mask": (dict(may_mask=True, own_mask=True), ""),
    "a logits processor": (dict(may_mask=True), "a logits processor"),
    "a thinking budget": (
        dict(may_mask=True, budget=(True, True)),
        "a thinking budget",
    ),
    "no budget for this request": (dict(budget=(True, False)), ""),
    "no thinking-budget support": (dict(budget=(False, True)), ""),
}


@pytest.mark.parametrize("case", SAMPLER_FLAGS)
def test_sampler_problem(env, case):
    """What vLLM's sampler flagged for the slot after its own `add_request`:
    a thinking budget, or a logits processor that would edit the logits of a
    request whose own top-k / top-p / min-p mask nothing."""
    kwargs, want = SAMPLER_FLAGS[case]
    assert env.verify_hooks.sampler_problem(_flagging_sampler(**kwargs), 0) == want


def test_verify_hooks_read_the_samplers_own_flags(env, served, monkeypatch):
    """A request whose fields pass `sampling_problem` but which vLLM's sampler
    flagged (here a logits processor on a greedy request) keeps vLLM's
    samplers; its sampling words are written all the same."""
    hooks, world = served.hooks, served.world
    served.sampler.may_mask_logits = np.array([True])
    served.sampler.sampling_states.masks_logits = lambda slot: False
    written = []
    monkeypatch.setattr(world.executor, "write_sampling", written.append)
    hooks.add_request(0, SimpleNamespace(temperature=0.0, top_p=1.0))
    assert hooks.problems[0] == ""
    hooks.apply_staged_writes()
    assert hooks.problems[0] == "a logits processor" and len(written) == 1
    hooks.begin_step(_input_batch(), CUDAGraphMode.FULL, _target_groups(world), False)
    assert not hooks.pending and dict(hooks.fallbacks) == {"a logits processor": 1}


class LogitBiasState:
    """Stand-ins named as vLLM's built-in logits processors."""


class PenaltiesState:
    pass


class BadWordsState:
    pass


class PluginProcessor:
    pass


BUILTIN = [LogitBiasState(), PenaltiesState(), BadWordsState()]
REFUSALS = {
    "vLLM's own processors": (dict(logits_processors=BUILTIN), ""),
    "a plugin's processor": (
        dict(logits_processors=[*BUILTIN, PluginProcessor()]),
        "the logits processors PluginProcessor",
    ),
    "a sampling mask": (dict(return_sampling_mask=True), "a sampling mask"),
    "NaN counting": (dict(compute_nans=True), "NaN counting"),
}


@pytest.mark.parametrize("case", REFUSALS)
def test_sampler_refusal(env, case):
    fields, want = REFUSALS[case]
    sampler = SimpleNamespace(**fields)
    refusal = env.verify_hooks.sampler_refusal(sampler)
    assert refusal.startswith(want) and bool(refusal) == bool(want), refusal


def test_verify_hooks_leave_every_step_to_a_sampler_they_cannot_read(
    env, served, caplog
):
    """A deployment whose sampler has a processor the verify cannot read
    keeps every W16 step on vLLM's samplers, says so, and counts them."""
    hooks, world = served.hooks, served.world
    sampler = _sampler()
    sampler.logits_processors = [*BUILTIN, PluginProcessor()]
    config = SimpleNamespace(speculative_config=SimpleNamespace(method="dspark"))
    with caplog.at_level(logging.WARNING):
        hooks.custom_sampler(sampler, config, "cpu")
    assert hooks.refusal == "the logits processors PluginProcessor"
    assert any("vLLM samples every W16 step" in str(r.msg) for r in caplog.records)
    hooks.add_request(0, SimpleNamespace(temperature=0.0, top_p=1.0))
    hooks.begin_step(_input_batch(), CUDAGraphMode.FULL, _target_groups(world), False)
    assert not hooks.pending and hooks.steps == 1
    assert dict(hooks.fallbacks) == {"the logits processors PluginProcessor": 1}


def _verify_deployment(**model):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(rejection_sample_method="synthetic"),
        model_config=SimpleNamespace(**model),
        parallel_config=SimpleNamespace(),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
    )


VERIFY_DEPLOYMENTS = {
    "the speed screen's": (dict(), ""),
    "a sampling mask": (
        dict(return_sampling_mask=True),
        "a sampling mask in the output",
    ),
    "configured processors": (dict(logits_processors=["m:P"]), "custom logits"),
    "masked token ids": (dict(masked_token_ids=[3]), "masked token ids"),
}


@pytest.mark.parametrize("case", VERIFY_DEPLOYMENTS)
def test_deployment_problem(env, case):
    fields, want = VERIFY_DEPLOYMENTS[case]
    problem = env.verify_hooks.deployment_problem(_verify_deployment(**fields), "")
    assert problem.startswith(want) and bool(problem) == bool(want), problem


def test_model_state_hooks_are_stock_without_the_verify(env, monkeypatch):
    """With W16_VERIFY unset the specialized model state's sampler, request,
    attention and logits hooks are the default model state's."""
    monkeypatch.delenv("W16_VERIFY", raising=False)
    kv, index_k = _caches()
    executor = env.w16.W16Decode(_backbone(kv, index_k), _config(env), None)
    monkeypatch.setattr(executor, "warm_up", lambda c: None, raising=False)
    model = SimpleNamespace(
        build_specialized_decode=lambda: executor, lm_head=None, logits_processor=None
    )
    state = env.model_state.MiniMaxM3SpecializedDecodeModelState(
        SimpleNamespace(speculative_config=None), model, None, "cpu"
    )
    assert state._verify is None
    assert state.custom_sampler("sampler") is None
    state.add_request(0, SimpleNamespace(sampling_params=None))
    state.apply_staged_writes()
    metadata = state.prepare_attn(
        "batch", "mode", "bt", "sm", "groups", "kv", for_capture=True
    )
    assert metadata == {"stock metadata": True}
    assert state.compute_sample_logits("hidden") == "stock logits"
    assert [c[0] for c in state.stock_calls] == [
        "custom_sampler",
        "add_request",
        "apply_staged_writes",
        "prepare_attn",
        "compute_sample_logits",
    ]
    assert state.stock_calls[3][1:] == (
        ("batch", "mode", "bt", "sm", "groups", "kv"),
        {"for_capture": True},
    )


def test_model_state_withdraws_the_verify_for_unsupported_deployments(env, monkeypatch):
    """A deployment the verify cannot serve keeps W16 without it: the request
    is withdrawn before the collective build, on every rank alike."""
    monkeypatch.setenv("W16_VERIFY", "1")
    kv, index_k = _caches()
    executor = env.w16.W16Decode(_backbone(kv, index_k), _config(env), None)
    seen = []
    monkeypatch.setattr(
        executor,
        "warm_up",
        lambda c: seen.append(executor.verify_requested),
        raising=False,
    )
    model = SimpleNamespace(
        build_specialized_decode=lambda: executor, lm_head=None, logits_processor=None
    )
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            rejection_sample_method="fly", num_speculative_tokens=0
        ),
        model_config=SimpleNamespace(),
        parallel_config=SimpleNamespace(),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
    )
    monkeypatch.setattr(env.model_state, "peer_logits_unsupported", lambda h, p: "")
    monkeypatch.setattr(
        env.model_state,
        "peer_logits",
        lambda *a: SimpleNamespace(warm_up=lambda: None),
    )
    state = env.model_state.MiniMaxM3SpecializedDecodeModelState(
        config, model, None, "cpu"
    )
    assert seen == [False] and state._verify is None


SAMPLING = {
    "AgentX (generation config)": (dict(temperature=1.0, top_p=0.95), ""),
    "greedy": (dict(temperature=0.0, top_p=1.0, top_k=-1), ""),
    "top-k of the vocabulary": (dict(top_k=200064), ""),
    "top-k": (dict(top_k=40), "top-k"),
    "min-p": (dict(min_p=0.1), "min-p"),
    "presence": (dict(presence_penalty=0.5), "penalties"),
    "logit bias": (dict(logit_bias={3: 1.0}), "logit bias"),
    "bad words": (dict(bad_words=["x"]), "bad words"),
    "min tokens": (dict(min_tokens=1), "min tokens"),
    "prompt logprobs": (dict(prompt_logprobs=1), "logprobs"),
    "json": (dict(structured_outputs=object()), "structured output"),
    "thinking budget": (dict(thinking_token_budget=100), "a thinking budget"),
    "NaN temperature": (dict(temperature=float("nan")), "temperature"),
    "top-p 0": (dict(top_p=0.0), "top-p"),
}


@pytest.mark.parametrize("case", SAMPLING)
def test_sampling_problem(env, case):
    fields, want = SAMPLING[case]
    params = SimpleNamespace(**{"temperature": 1.0, "top_p": 1.0, **fields})
    problem = env.verify_hooks.sampling_problem(params, 200064)
    assert problem.startswith(want) and bool(problem) == bool(want), problem
