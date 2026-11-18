# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MINIMAX_M3_MSA_MXFP8_OUTPUT on the CPU.

With the switch, the NVFP4 KV cache's MSA Q8KV4 kernels write o_proj's MXFP8
input. These tests parse it and run the real `MiniMaxM3SparseAttention.forward`
with the compiled insert, attention and o_proj replaced by recorders, checking
that o_proj gets the MXFP8 activation the kernels write (E4M3 data and 128x4
swizzled UE8M0 scales) only while it takes that input, and BF16 otherwise.
The kernels' MXFP8 output itself needs MSA kernels with vllm-project/MSA#49.
"""

from types import SimpleNamespace as NS

import pytest
import torch

import vllm.models.minimax_m3.nvidia.model as m
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.minimax_m3.nvidia.sparse_attention_msa import (
    MiniMaxM3SparseMSABaseImpl,
    MiniMaxM3SparseMSANvfp4Impl,
)

ENV = "VLLM_MINIMAX_M3_MSA_MXFP8_OUTPUT"
NQ, NKV, NIQ, HD, BS, NB, HIDDEN = 64, 4, 4, 128, 128, 4, 6144


@pytest.mark.parametrize("value, expected", [(None, False), ("0", False), ("1", True)])
def test_switch(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert m._msa_mxfp8_output_requested() is expected


def test_only_the_nvfp4_impl_writes_mxfp8():
    assert MiniMaxM3SparseMSANvfp4Impl.supports_mxfp8_output
    assert not getattr(MiniMaxM3SparseMSABaseImpl, "supports_mxfp8_output", False)


@pytest.mark.parametrize(
    "requested, impl_offers, kernels_have_it, expected, warning",
    [
        (False, True, True, False, None),
        (True, True, True, True, None),
        (True, False, True, False, "only the NVFP4 KV cache"),
        # MSA kernels without vllm-project/MSA#49, such as the pinned ones.
        (True, True, False, False, "vllm-project/MSA#49"),
    ],
)
def test_switch_declines_where_it_cannot_take_effect(
    monkeypatch, requested, impl_offers, kernels_have_it, expected, warning
):
    """Where the switch cannot take effect the layer keeps the BF16 output and
    one warning says why, instead of the MSA kernels failing on a keyword
    they do not take."""
    from vllm.models.minimax_m3.nvidia import msa_cutlass_sparse_decode as decode

    if requested:
        monkeypatch.setenv(ENV, "1")
    else:
        monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(decode, "msa_supports_mxfp8_output", lambda: kernels_have_it)
    warnings: list[str] = []
    monkeypatch.setattr(
        m.logger,
        "warning_once",
        lambda msg, *args, **kwargs: warnings.append(msg % args),
    )
    impl = NS(supports_mxfp8_output=impl_offers)
    assert m._msa_mxfp8_output_enabled(impl) is expected
    if warning is None:
        assert not warnings
    else:
        (message,) = warnings
        assert warning in message
        if not kernels_have_it:
            assert "cmake/external_projects/fmha_sm100.cmake" in message


def test_switch_on_the_installed_msa_kernels(monkeypatch):
    """The switch takes effect exactly when the installed MSA package has the
    MXFP8 output (vllm-project/MSA#49); probing it never raises."""
    from vllm.models.minimax_m3.nvidia import msa_cutlass_sparse_decode as decode

    monkeypatch.setenv(ENV, "1")
    impl = NS(supports_mxfp8_output=True)
    assert m._msa_mxfp8_output_enabled(impl) is decode.msa_supports_mxfp8_output()


def _layer(monkeypatch, msa_mxfp8_output: bool, o_proj_mxfp8: bool = True):
    monkeypatch.setattr(m, "_consumes_mxfp8_128x4", lambda linear: o_proj_mxfp8)
    monkeypatch.setattr(
        m.ops, "fused_minimax_m3_qknorm_rope_kv_insert", lambda *a, **k: None
    )
    attn = object.__new__(m.MiniMaxM3SparseAttention)
    torch.nn.Module.__init__(attn)
    norm = NS(weight=torch.ones(HD), variance_epsilon=1e-6)
    o_proj_inputs, mxfp8_calls = [], []

    def o_proj(x):
        o_proj_inputs.append(x)
        return torch.zeros(1), None

    def run_attention_mxfp8(query, index_query, output_data, output_scale):
        mxfp8_calls.append((query, index_query, output_data, output_scale))
        return output_data

    attn.__dict__.update(
        layer_name="l0.attn",
        use_qkv_fused_epilogue=False,
        num_heads=NQ,
        num_kv_heads=NKV,
        num_idx_heads=NIQ,
        q_size=NQ * HD,
        index_q_size=NIQ * HD,
        hidden_size=HIDDEN,
        kv_cache=torch.zeros((NB, 2 * NKV, BS, 72), dtype=torch.uint8),
        kv_cache_dtype="nvfp4",
        use_nvfp4_kv=True,
        _k_scale=torch.tensor(1.0),
        _v_scale=torch.tensor(1.0),
        _q_scale_float=1.0,
        impl=NS(use_cutlass_decode=True),
        rotary_emb=NS(cos_sin_cache=torch.zeros(8, 64), rotary_dim=64),
        q_norm=norm,
        k_norm=norm,
        index_q_norm=norm,
        index_k_norm=norm,
        indexer=NS(
            index_cache=NS(
                prefix="l0.idx",
                kv_cache=torch.zeros((NB, BS, 72), dtype=torch.uint8),
                query_dtype=torch.float8_e4m3fn,
            )
        ),
        msa_mxfp8_output=msa_mxfp8_output,
        use_sequence_parallel=False,
        qkv_proj=lambda h: (
            torch.zeros(h.shape[0], (NQ + 2 * NKV + NIQ + 1) * HD, dtype=h.dtype),
            None,
        ),
        o_proj=o_proj,
        _run_attention=lambda q, iq, out: out,
        _run_attention_mxfp8=run_attention_mxfp8,
    )
    return attn, o_proj_inputs, mxfp8_calls


def _forward(monkeypatch, attn, num_tokens):
    slots = torch.arange(num_tokens) % (NB * BS)
    monkeypatch.setattr(
        m,
        "get_forward_context",
        lambda: NS(slot_mapping={"l0.attn": slots, "l0.idx": slots}),
    )
    hidden = torch.zeros(num_tokens, HIDDEN, dtype=torch.bfloat16)
    m.MiniMaxM3SparseAttention.forward(attn, torch.zeros(num_tokens), hidden)


@pytest.mark.parametrize("num_tokens", [1, 8, 128, 129])
def test_o_proj_takes_the_kernels_mxfp8(monkeypatch, num_tokens):
    attn, o_proj_inputs, mxfp8_calls = _layer(monkeypatch, msa_mxfp8_output=True)
    assert attn.uses_mxfp8_attn_output()
    _forward(monkeypatch, attn, num_tokens)
    assert len(mxfp8_calls) == 1 and len(o_proj_inputs) == 1
    qa = o_proj_inputs[0]
    assert isinstance(qa, QuantizedActivation)
    assert qa.quant_key == kMxfp8Dynamic
    assert qa.orig_dtype == torch.bfloat16
    assert qa.orig_shape == (num_tokens, NQ * HD)
    assert qa.data.shape == (num_tokens, NQ * HD)
    assert qa.data.dtype == torch.float8_e4m3fn
    # one UE8M0 scale per 32 values, rows padded to the 128-row swizzle tile
    assert qa.scale.dtype == torch.uint8
    assert qa.scale.numel() == -(-num_tokens // 128) * 128 * NQ * HD // 32
    # the kernels write exactly the tensors o_proj reads
    _, _, data, scale = mxfp8_calls[0]
    assert data is qa.data and scale is qa.scale


@pytest.mark.parametrize(
    "msa_mxfp8_output, o_proj_mxfp8", [(False, True), (True, False)]
)
def test_o_proj_keeps_bf16(monkeypatch, msa_mxfp8_output, o_proj_mxfp8):
    attn, o_proj_inputs, mxfp8_calls = _layer(
        monkeypatch, msa_mxfp8_output, o_proj_mxfp8
    )
    assert not attn.uses_mxfp8_attn_output()
    _forward(monkeypatch, attn, 8)
    assert not mxfp8_calls
    (x,) = o_proj_inputs
    assert isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16
    assert x.shape == (8, NQ * HD)


def test_not_under_sequence_parallelism(monkeypatch):
    attn, _, _ = _layer(monkeypatch, msa_mxfp8_output=True)
    attn.use_sequence_parallel = True
    assert not attn.uses_mxfp8_attn_output()
