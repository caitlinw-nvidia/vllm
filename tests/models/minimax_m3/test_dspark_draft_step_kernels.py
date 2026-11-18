# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MiniMax-M3.1 DSpark draft step's opt-in stages:

- VLLM_MINIMAX_M3_DSPARK_SHARDED_CONTEXT_FC=1: the context fc split over the
  TP ranks (FP32 partials, one all-reduce, one rounding) against the
  replicated GEMM, and when it stays replicated.
- VLLM_MINIMAX_M3_DSPARK_NORM_MXFP8=1: a draft norm writes its linear's MXFP8
  input only when that linear takes it.
- Neither engages next to the specialized decode's drafter.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

import vllm.distributed
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.minimax_m3.common import dspark
from vllm.platforms import current_platform

HIDDEN = 256


def _model(fc_weight: torch.Tensor, **fc) -> SimpleNamespace:
    fc = SimpleNamespace(
        quant_method=fc.get("quant_method", UnquantizedLinearMethod()),
        weight=fc_weight,
        bias=fc.get("bias"),
        input_size=fc_weight.shape[1],
    )
    return SimpleNamespace(model=SimpleNamespace(use_aux_hidden_state=True, fc=fc))


def test_activation_dtype():
    x = torch.zeros(2, 4, dtype=torch.bfloat16)
    assert dspark._activation_dtype(x) is torch.bfloat16
    quantized = QuantizedActivation.__new__(QuantizedActivation)
    object.__setattr__(quantized, "orig_dtype", torch.float16)
    assert dspark._activation_dtype(quantized) is torch.float16


def test_sharded_context_fc_unsupported():
    weight = torch.zeros(HIDDEN, 5 * HIDDEN, dtype=torch.bfloat16)
    unsupported = dspark._ShardedContextFc.unsupported
    assert unsupported(_model(weight), 4) is None
    assert unsupported(_model(weight), 1) == "a single TP rank"
    assert unsupported(_model(weight, quant_method=object()), 4)
    assert unsupported(_model(weight.float()), 4)
    assert unsupported(_model(weight, bias=torch.zeros(HIDDEN)), 4)
    assert unsupported(_model(weight), 3)  # 1280 input features over 3 ranks
    model = _model(weight)
    model.model.use_aux_hidden_state = False
    assert unsupported(model, 4) == "no context fc"


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
@pytest.mark.parametrize("rows", [1, 7, 64, 65])
def test_sharded_context_fc_matches_the_replicated_gemm(monkeypatch, rows):
    """Each rank's FP32 partial over its 1/TP of the input features, summed by
    the all-reduce and rounded once, is the replicated GEMM up to the order of
    the FP32 sum; batches above 64 rows run the replicated GEMM."""
    tp = 4
    gen = torch.Generator(device="cuda").manual_seed(rows)
    weight = (torch.randn(HIDDEN, 5 * HIDDEN, generator=gen, device="cuda") * 0.05).to(
        torch.bfloat16
    )
    x = torch.randn(rows, 5 * HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
    model = _model(weight)
    stock_calls = []

    def stock(hidden):
        stock_calls.append(hidden.shape[0])
        return torch.nn.functional.linear(hidden, weight)

    partials = []

    def all_reduce(partial):
        assert partial.dtype is torch.float32
        partials.append(partial)
        return partial

    monkeypatch.setattr(
        vllm.distributed, "tensor_model_parallel_all_reduce", all_reduce
    )
    for rank in range(tp):
        dspark._ShardedContextFc(model, stock, tp, rank)(x)
    want = torch.mm(x, weight.t(), out_dtype=torch.float32)
    if rows > dspark._ShardedContextFc.MAX_ROWS:
        assert stock_calls == [rows] * tp and not partials
        return
    assert not stock_calls and len(partials) == tp
    got = torch.stack(partials).sum(0)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(
        got.to(torch.bfloat16), want.to(torch.bfloat16), rtol=1e-2, atol=1e-2
    )


class _Norm(nn.Module):
    def forward(self, x, residual=None, mxfp8=False):
        return ("mxfp8" if mxfp8 else "bf16", residual)


@pytest.mark.parametrize(
    ("dtype", "takes_mxfp8", "has_consumer", "fused"),
    [
        (torch.bfloat16, True, True, True),
        (torch.bfloat16, False, True, False),
        (torch.float32, True, True, False),  # not the linear's dtype
        (torch.bfloat16, True, False, False),  # no single linear reader
    ],
)
def test_draft_norm_writes_mxfp8_only_for_its_linear(
    dtype, takes_mxfp8, has_consumer, fused
):
    linear = SimpleNamespace(params_dtype=torch.bfloat16)
    status = {"total": 1, "first": {}}
    norm = _Norm()
    norm.forward = dspark._DraftNormMxfp8(  # type: ignore[method-assign]
        "layers.0.input_layernorm",
        norm,
        lambda: linear if has_consumer else None,
        lambda consumer: takes_mxfp8,
        status,
    )
    x = torch.zeros(3, 8, dtype=dtype)
    out, residual = norm(x, "res")
    assert out == ("mxfp8" if fused else "bf16") and residual == "res"
    assert status["first"] == {"layers.0.input_layernorm": fused}
    # A caller that already asks for MXFP8 keeps it.
    assert norm(x, None, mxfp8=True)[0] == "mxfp8"


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
@pytest.mark.parametrize("switch", ["SHARDED_CONTEXT_FC", "NORM_MXFP8"])
def test_no_effect_next_to_the_specialized_decode_drafter(monkeypatch, switch):
    monkeypatch.setenv(f"VLLM_MINIMAX_M3_DSPARK_{switch}", "1")
    model = SimpleNamespace(_specialized_decode_drafter=True)
    stock = object()
    model.combine_hidden_states = stock
    dspark.MiniMaxM3DSparkForCausalLM._attach_draft_step_kernels(
        model, SimpleNamespace()
    )
    assert model.combine_hidden_states is stock


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
def test_sharded_context_fc_stays_replicated_at_tp1(monkeypatch):
    monkeypatch.setenv("VLLM_MINIMAX_M3_DSPARK_SHARDED_CONTEXT_FC", "1")
    monkeypatch.delenv("VLLM_MINIMAX_M3_DSPARK_NORM_MXFP8", raising=False)
    monkeypatch.setattr(
        dspark, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    )
    model = _model(torch.zeros(HIDDEN, 5 * HIDDEN, dtype=torch.bfloat16))
    stock = object()
    model.combine_hidden_states = stock
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(draft_tensor_parallel_size=None)
    )
    dspark.MiniMaxM3DSparkForCausalLM._attach_draft_step_kernels(model, config)
    assert model.combine_hidden_states is stock
