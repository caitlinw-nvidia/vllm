# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MINIMAX_M3_INPUT_NORM_MXFP8 on the CPU.

At TP 1 the switch sends a layer whose input norm completes the previous FFN's
deferred all-reduce (a no-op there) to the unfused norm, which writes
qkv_proj's MXFP8 input. These tests parse it and run the real
`MiniMaxM3DecoderLayer.forward_input_norm` with the norms replaced by
recorders, checking which norm each layer takes and that the default path is
unchanged.
"""

from types import SimpleNamespace as NS

import pytest
import torch

import vllm.models.minimax_m3.nvidia.model as m

ENV = "VLLM_MINIMAX_M3_INPUT_NORM_MXFP8"


@pytest.mark.parametrize(
    "value, tp_size, expected",
    [
        (None, 1, False),
        ("0", 1, False),
        ("1", 1, True),
        # the input norm keeps its fused all-reduce at TP > 1
        ("1", 2, False),
        ("1", 8, False),
    ],
)
def test_switch(monkeypatch, value, tp_size, expected):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    monkeypatch.setattr(m, "get_tensor_model_parallel_world_size", lambda: tp_size)
    assert m._input_norm_mxfp8_at_tp1() is expected


def _layer(monkeypatch, fuse_input_allreduce: bool, input_norm_mxfp8_at_tp1: bool):
    norm_calls, fused_calls = [], []

    def input_layernorm(hidden, residual=None, mxfp8=False):
        norm_calls.append(mxfp8)
        return hidden if residual is None else (hidden, residual)

    def fused_allreduce_gemma_rms_norm(hidden, residual, norm):
        fused_calls.append(norm)
        return hidden, residual

    monkeypatch.setattr(
        m, "fused_allreduce_gemma_rms_norm", fused_allreduce_gemma_rms_norm
    )
    # qkv_proj takes FlashInfer's 128x4-swizzled MXFP8 input
    monkeypatch.setattr(m, "_consumes_mxfp8_128x4", lambda linear: True)
    layer = object.__new__(m.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.__dict__.update(
        fuse_input_allreduce=fuse_input_allreduce,
        input_norm_mxfp8_at_tp1=input_norm_mxfp8_at_tp1,
        use_sequence_parallel=False,
        self_attn=NS(qkv_proj=object()),
        input_layernorm=input_layernorm,
    )
    return layer, norm_calls, fused_calls


@pytest.mark.parametrize(
    "fuse_input_allreduce, switch, has_residual, expect_fused",
    [
        # default: a layer after a deferring FFN fuses the all-reduce
        (True, False, True, True),
        # the switch at TP 1: the unfused norm writes MXFP8
        (True, True, True, False),
        # the first layer (no residual yet) and non-deferring layers are as
        # before, with or without the switch
        (True, True, False, False),
        (True, False, False, False),
        (False, True, True, False),
        (False, False, True, False),
    ],
)
def test_forward_input_norm_routes(
    monkeypatch, fuse_input_allreduce, switch, has_residual, expect_fused
):
    layer, norm_calls, fused_calls = _layer(monkeypatch, fuse_input_allreduce, switch)
    hidden = torch.zeros(4, 8)
    residual = torch.zeros(4, 8) if has_residual else None
    layer.forward_input_norm(hidden, residual)
    assert len(fused_calls) == int(expect_fused)
    # the unfused norm writes qkv_proj's MXFP8 input
    assert norm_calls == ([] if expect_fused else [True])
