# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MINIMAX_M3_QKV_FUSED_EPILOGUE_SMALL_M on the CPU.

The switch makes the fused QKV+indexer epilogue run batches of up to
SMALL_M_ROWS tokens on its small-M tile config. These tests parse it and run
the real `MiniMaxM3SparseAttention._qkv_proj_fused_epilogue` with the CuTe-DSL
kernel replaced by a recorder, checking that the layer's choice reaches the
kernel wrapper. The small-M config's outputs are checked against the default
configs, bit for bit, by test_qkv_index_fused_epilogue.py (SM100).
"""

from types import SimpleNamespace as NS

import pytest
import torch

import vllm.models.minimax_m3.nvidia.model as m
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

ENV = "VLLM_MINIMAX_M3_QKV_FUSED_EPILOGUE_SMALL_M"
NQ, NKV, NIQ, HD, HIDDEN = 64, 4, 4, 128, 6144


@pytest.mark.parametrize(
    "value, supported, expected",
    [
        (None, True, False),
        ("0", True, False),
        ("1", True, True),
        # a layer that cannot run the fused epilogue ignores the switch
        ("1", False, False),
    ],
)
def test_small_m_switch(monkeypatch, value, supported, expected):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert m._qkv_fused_epilogue_small_m(supported) is expected


@pytest.mark.parametrize("small_m", [False, True])
def test_fused_epilogue_passes_small_m(monkeypatch, small_m):
    pytest.importorskip("cutlass")
    import vllm.models.minimax_m3.nvidia.ops.qkv_index_fused_epilogue as op

    calls = []
    monkeypatch.setattr(
        op,
        "minimax_m3_qkv_index_fused_epilogue",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    n = (NQ + 2 * NKV + NIQ + 1) * HD
    norm = NS(weight=torch.ones(HD), variance_epsilon=1e-6)
    attn = object.__new__(m.MiniMaxM3SparseAttention)
    torch.nn.Module.__init__(attn)
    attn.__dict__.update(
        hidden_size=HIDDEN,
        qkv_fused_epilogue_small_m=small_m,
        qkv_proj=NS(
            weight=torch.zeros(n, HIDDEN, dtype=torch.float8_e4m3fn),
            weight_scale=torch.zeros(n * HIDDEN // 32, dtype=torch.uint8),
        ),
        rotary_emb=NS(cos_sin_cache=torch.zeros(8, 64)),
        q_norm=norm,
        k_norm=norm,
        index_q_norm=norm,
        index_k_norm=norm,
        kv_cache=torch.zeros(1),
        indexer=NS(index_cache=NS(kv_cache=torch.zeros(1))),
        _q_scale_float=1.0,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    num_tokens = 8
    hidden = QuantizedActivation(
        data=torch.zeros(num_tokens, HIDDEN, dtype=torch.float8_e4m3fn),
        scale=torch.zeros(128 * HIDDEN // 32, dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((num_tokens, HIDDEN)),
        quant_key=kMxfp8Dynamic,
    )
    q = torch.empty(num_tokens, NQ * HD, dtype=torch.float8_e4m3fn)
    index_q = torch.empty(num_tokens, NIQ * HD, dtype=torch.float8_e4m3fn)
    slots = torch.arange(num_tokens)
    m.MiniMaxM3SparseAttention._qkv_proj_fused_epilogue(
        attn, hidden, torch.zeros(num_tokens), q, index_q, slots, slots
    )
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] is hidden.data and args[1] is hidden.scale
    assert kwargs["small_m"] is small_m
    assert kwargs["q_fp8_out"] is q and kwargs["q_out"] is None
