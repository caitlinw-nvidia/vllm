# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused residual add + input norm + MXFP8 quantize of a TP-1 MiniMax-M3
layer (VLLM_MINIMAX_M3_DEP_FUSED_NORM) on the CPU.

These tests check which layers take it (the switch, its SM107 + MegaMoE
default and every gate), that a failed JIT build keeps the stock norm, and
that the real `MiniMaxM3DecoderLayer.forward_input_norm` hands qkv_proj the
kernel's MXFP8 activation only where it applies. The kernel's bytes are
tested in tests/kernels/test_minimax_m3_dep_fused_norm.py.
"""

from types import SimpleNamespace as NS

import pytest
import torch

import vllm.models.minimax_m3.nvidia.model as m
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

ENV = "VLLM_MINIMAX_M3_DEP_FUSED_NORM"
HIDDEN = 6144


def _use(
    monkeypatch,
    *,
    env: str | None = None,
    moe_backend: str = "deep_gemm_mega_moe",
    sm107: bool = True,
    sm100_family: bool = True,
    is_mtp_block: bool = False,
    is_sparse_attention_layer: bool = True,
    tp_size: int = 1,
    pp_size: int = 1,
    dtype: torch.dtype = torch.bfloat16,
    qkv_mxfp8: bool = True,
    hidden_size: int = HIDDEN,
    build_error: Exception | None = None,
) -> tuple[bool, int]:
    """`_use_dep_fused_input_norm` for one layer; returns it and the number
    of builds it asked for."""
    from vllm.models.minimax_m3.nvidia.ops import dep_fused_norm

    if env is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, env)
    monkeypatch.setattr(m, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(
        m.current_platform,
        "is_device_capability_family",
        lambda capability, *args, **kwargs: sm100_family and capability == 100,
    )
    monkeypatch.setattr(
        m.current_platform,
        "is_device_capability",
        lambda capability, *args, **kwargs: sm107 and capability in ((10, 7), 107),
    )
    monkeypatch.setattr(m, "_consumes_mxfp8_128x4", lambda linear: qkv_mxfp8)
    builds: list[int] = []

    def build() -> None:
        builds.append(1)
        if build_error is not None:
            raise build_error

    monkeypatch.setattr(dep_fused_norm, "build", build)
    vllm_config = NS(
        parallel_config=NS(pipeline_parallel_size=pp_size),
        model_config=NS(dtype=dtype),
        kernel_config=NS(moe_backend=moe_backend),
    )
    used = m._use_dep_fused_input_norm(
        vllm_config,  # type: ignore[arg-type]
        NS(hidden_size=hidden_size),  # type: ignore[arg-type]
        is_mtp_block,
        is_sparse_attention_layer,
        torch.nn.Identity(),
    )
    return used, len(builds)


@pytest.mark.parametrize(
    "env, moe_backend, sm107, expected",
    [
        # unset: on with MegaMoE on SM107 only
        (None, "deep_gemm_mega_moe", True, True),
        (None, "deep_gemm_mega_moe", False, False),
        (None, "auto", True, False),
        # 1 turns it on elsewhere in the SM100 family, 0 turns it off
        ("1", "auto", False, True),
        ("0", "deep_gemm_mega_moe", True, False),
    ],
)
def test_switch_and_default(monkeypatch, env, moe_backend, sm107, expected):
    used, builds = _use(monkeypatch, env=env, moe_backend=moe_backend, sm107=sm107)
    assert used is expected
    # The kernel is built only for a layer that will run it.
    assert builds == int(expected)


@pytest.mark.parametrize(
    "gate",
    [
        dict(is_mtp_block=True),
        dict(is_sparse_attention_layer=False),
        dict(tp_size=2),
        dict(pp_size=2),
        dict(dtype=torch.float16),
        dict(sm100_family=False, sm107=False),
        dict(qkv_mxfp8=False),
        dict(hidden_size=4096),
    ],
    ids=[
        "mtp-block",
        "dense-attention",
        "tp2",
        "pp2",
        "fp16",
        "not-sm100-family",
        "qkv-not-mxfp8",
        "hidden-4096",
    ],
)
@pytest.mark.parametrize("env", [None, "1"])
def test_layers_outside_the_kernel_keep_the_stock_norm(monkeypatch, gate, env):
    used, builds = _use(monkeypatch, env=env, **gate)
    assert not used and builds == 0


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("MiniMax-M3 fused input norm: JIT build failed"),
        OSError("read-only file system"),
    ],
)
def test_a_failed_build_keeps_the_stock_norm(monkeypatch, error):
    """The kernel is JIT-built with nvcc; where that fails (no CUDA toolkit in
    the image, say) the default-on SM107 layer keeps the stock norm and one
    warning says why."""
    warnings: list[str] = []
    monkeypatch.setattr(
        m.logger,
        "warning_once",
        lambda msg, *args, **kwargs: warnings.append(msg % args),
    )
    used, builds = _use(monkeypatch, build_error=error)
    assert not used and builds == 1
    (message,) = warnings
    assert "fused input norm is unavailable" in message and str(error) in message


class _Norm(torch.nn.Module):
    """The input norm, recording its calls."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(HIDDEN))
        self.variance_epsilon = 1e-6
        self.calls: list[bool] = []

    def forward(self, hidden, residual=None, mxfp8=False):
        self.calls.append(mxfp8)
        return hidden if residual is None else (hidden, residual)


def _layer(monkeypatch, dep_fused_input_norm: bool | None, qkv_mxfp8: bool = True):
    from vllm.models.minimax_m3.nvidia.ops import dep_fused_norm

    fused_calls: list[tuple] = []

    def norm_quant(tag, x, residual, weight, eps, *, mx, pre=1):
        fused_calls.append((tag, x, residual, weight, eps, mx, pre))

    monkeypatch.setattr(dep_fused_norm, "norm_quant", norm_quant)
    monkeypatch.setattr(m, "_consumes_mxfp8_128x4", lambda linear: qkv_mxfp8)
    monkeypatch.setattr(
        m,
        "fused_allreduce_gemma_rms_norm",
        lambda hidden, residual, norm: pytest.fail("no all-reduce norm at TP 1"),
    )
    layer = object.__new__(m.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.__dict__.update(
        layer_id=3,
        fuse_input_allreduce=False,
        input_norm_mxfp8_at_tp1=False,
        use_sequence_parallel=False,
        self_attn=NS(qkv_proj=object()),
    )
    layer.input_layernorm = _Norm()
    if dep_fused_input_norm is not None:
        layer.dep_fused_input_norm = dep_fused_input_norm
    return layer, fused_calls


@pytest.mark.parametrize("num_tokens", [1, 129])
def test_forward_input_norm_hands_qkv_proj_the_kernels_mxfp8(monkeypatch, num_tokens):
    layer, fused_calls = _layer(monkeypatch, dep_fused_input_norm=True)
    hidden = torch.zeros(num_tokens, HIDDEN, dtype=torch.bfloat16)
    residual = torch.zeros(num_tokens, HIDDEN, dtype=torch.bfloat16)
    out, out_residual = layer.forward_input_norm(hidden, residual)
    assert not layer.input_layernorm.calls
    ((tag, x, res, weight, eps, (q, sf), pre),) = fused_calls
    assert (tag, pre) == ("L3.pre", 1)
    assert x is hidden and res is residual
    assert weight is layer.input_layernorm.weight and eps == 1e-6
    # The kernel adds into the residual in place.
    assert out_residual is residual
    assert isinstance(out, QuantizedActivation)
    assert out.quant_key == kMxfp8Dynamic and out.orig_dtype == torch.bfloat16
    assert out.data is q and out.scale is sf
    assert q.shape == (num_tokens, HIDDEN) and q.dtype == torch.float8_e4m3fn
    # UE8M0 scales, rows padded to the 128-row swizzle tile.
    assert sf.dtype == torch.uint8
    assert sf.numel() == -(-num_tokens // 128) * 128 * HIDDEN // 32


@pytest.mark.parametrize(
    "dep_fused_input_norm, has_residual, qkv_mxfp8",
    [
        # the first layer has no residual to add yet
        (True, False, True),
        # qkv_proj stopped taking MXFP8 after construction (a LoRA wrapper)
        (True, True, False),
        # off, or a layer built without the attribute (class default)
        (False, True, True),
        (None, True, True),
    ],
)
def test_forward_input_norm_keeps_the_stock_norm(
    monkeypatch, dep_fused_input_norm, has_residual, qkv_mxfp8
):
    layer, fused_calls = _layer(monkeypatch, dep_fused_input_norm, qkv_mxfp8)
    hidden = torch.zeros(4, HIDDEN, dtype=torch.bfloat16)
    residual = torch.zeros(4, HIDDEN, dtype=torch.bfloat16) if has_residual else None
    out, _ = layer.forward_input_norm(hidden, residual)
    assert not fused_calls
    assert layer.input_layernorm.calls == [qkv_mxfp8]
    assert out is hidden
