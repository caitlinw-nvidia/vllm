# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The PDL-launched qkv GEMM of MiniMax-M3's sparse attention at TP 1
(VLLM_MINIMAX_M3_DEP_QKV_PDL_PREFETCH) on the CPU.

These tests check which layers get it (the switch, its SM107 + MegaMoE
default and every gate) and that the real `MiniMaxM3SparseAttention.forward`
runs qkv_proj whenever it declines a call. The GEMM's bytes are tested in
tests/kernels/quantization/test_minimax_m3_pdl_mxfp8_gemm.py.
"""

from types import SimpleNamespace as NS

import pytest
import torch

import vllm.models.minimax_m3.nvidia.model as m
from tests.models.minimax_m3.test_msa_mxfp8_output import (
    HD,
    HIDDEN,
    NIQ,
    NKV,
    NQ,
    _forward,
)
from tests.models.minimax_m3.test_msa_mxfp8_output import _layer as _attention

ENV = "VLLM_MINIMAX_M3_DEP_QKV_PDL_PREFETCH"


def _make(
    monkeypatch,
    *,
    env: str | None = None,
    moe_backend: str = "deep_gemm_mega_moe",
    tp_size: int = 1,
    cutedsl_mxfp8: bool = True,
    sm107: bool = True,
):
    """`_make_dep_qkv_pdl_gemm` for one qkv_proj, with the GEMM replaced by a
    recorder; returns what it made."""
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutedslMxfp8LinearKernel,
    )
    from vllm.models.minimax_m3.nvidia.ops import pdl_mxfp8_gemm

    if env is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, env)
    monkeypatch.setattr(
        m,
        "get_current_vllm_config",
        lambda: NS(kernel_config=NS(moe_backend=moe_backend)),
    )
    monkeypatch.setattr(
        m.current_platform,
        "is_device_capability",
        lambda capability, *args, **kwargs: sm107 and capability in ((10, 7), 107),
    )
    monkeypatch.setattr(
        pdl_mxfp8_gemm,
        "PdlQkvMxfp8Gemm",
        lambda layer, frac: NS(layer=layer, frac=frac),
    )
    kernel = (
        object.__new__(FlashInferCutedslMxfp8LinearKernel)
        if cutedsl_mxfp8
        else object()
    )
    qkv_proj = torch.nn.Module()
    qkv_proj.quant_method = NS(kernel=kernel)
    gemm = m._make_dep_qkv_pdl_gemm(qkv_proj, tp_size)
    assert gemm is None or gemm.layer is qkv_proj
    return gemm


@pytest.mark.parametrize(
    "env, moe_backend, expected",
    [
        # unset: an L2 prefetch of a quarter of the weight with MegaMoE only
        (None, "deep_gemm_mega_moe", 0.25),
        (None, "auto", None),
        ("-1", "deep_gemm_mega_moe", 0.25),
        # an explicit fraction applies with any MoE backend; 0 turns it off
        ("0.5", "auto", 0.5),
        ("0", "deep_gemm_mega_moe", None),
    ],
)
def test_switch_and_default(monkeypatch, env, moe_backend, expected):
    gemm = _make(monkeypatch, env=env, moe_backend=moe_backend)
    assert (None if gemm is None else gemm.frac) == expected


@pytest.mark.parametrize(
    "gate",
    [dict(tp_size=2), dict(tp_size=8), dict(cutedsl_mxfp8=False), dict(sm107=False)],
    ids=["tp2", "tp8", "other-linear-kernel", "not-sm107"],
)
@pytest.mark.parametrize("env", [None, "0.25"])
def test_layers_outside_the_gemm_keep_qkv_proj(monkeypatch, gate, env):
    assert _make(monkeypatch, env=env, **gate) is None


QKV_WIDTH = (NQ + 2 * NKV + NIQ + 1) * HD


def _layer_with_pdl_gemm(monkeypatch, pdl_output: bool | None):
    """A sparse attention layer whose PDL qkv GEMM returns its output, or
    declines (None); `pdl_output=None` leaves the class default (no GEMM)."""
    attn, _, _ = _attention(monkeypatch, msa_mxfp8_output=False)
    qkv_proj_calls: list[torch.Tensor] = []
    pdl_calls: list[torch.Tensor] = []

    def qkv_proj(hidden):
        qkv_proj_calls.append(hidden)
        return torch.zeros(hidden.shape[0], QKV_WIDTH, dtype=hidden.dtype), None

    def qkv_pdl_gemm(hidden):
        pdl_calls.append(hidden)
        if not pdl_output:
            return None
        return torch.zeros(hidden.shape[0], QKV_WIDTH, dtype=hidden.dtype)

    attn.__dict__["qkv_proj"] = qkv_proj
    if pdl_output is not None:
        attn.__dict__["qkv_pdl_gemm"] = qkv_pdl_gemm
    return attn, qkv_proj_calls, pdl_calls


@pytest.mark.parametrize(
    "pdl_output, expect_pdl, expect_qkv_proj",
    [
        # the PDL GEMM ran: qkv_proj does not run
        (True, 1, 0),
        # it declined the call (autotuning, capture staging, a cuBLASLt M...)
        (False, 1, 1),
        # no PDL GEMM, or a layer object without the attribute (class default)
        (None, 0, 1),
    ],
)
def test_forward_runs_qkv_proj_when_the_pdl_gemm_declines(
    monkeypatch, pdl_output, expect_pdl, expect_qkv_proj
):
    attn, qkv_proj_calls, pdl_calls = _layer_with_pdl_gemm(monkeypatch, pdl_output)
    _forward(monkeypatch, attn, 8)
    assert len(pdl_calls) == expect_pdl
    assert len(qkv_proj_calls) == expect_qkv_proj
    assert all(h.shape == (8, HIDDEN) for h in pdl_calls + qkv_proj_calls)
