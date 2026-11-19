# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mode Q of the TRT-LLM NVFP4 MoE: per-token FC1 input, static FC2 input.

MiniMax-M3.1 is QAT'd with a per-token FC1 input scale and a fixed FC2 input
scale of 1/16. `VLLM_NVFP4_MOE_STATIC_FC2_SCALE=1` runs that recipe on
FlashInfer TRT-LLM (`per_token_scale_gemm2=False`); the default keeps the
per-token FC2 requantization (mode F). All tests run on the host with a fake
FlashInfer.
"""

import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.experts import trtllm_nvfp4_moe
from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
    TrtLlmNvFp4ExpertsModular,
    TrtLlmNvFp4ExpertsMonolithic,
)
from vllm.model_executor.layers.fused_moe.localized_weights import (
    localized_moe_ineligibility,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    make_nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    compressed_tensors_moe_w4a4_nvfp4 as ct,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    has_flashinfer_trtllm_static_fc2_scale,
)

from .test_trtllm_nvfp4_moe_localized import (
    LOCALIZED_KWARGS,
    TOPK,
    E,
    H,
    _checkpoint,
    _fake_resources,
    _layer,
    _moe_config,
    _prepare_layer,
    _shards,
    host_prep,  # noqa: F401
)

FC2_SCALE = 1.0 / 16.0
# The limit matches _moe_config's swiglu_limit.
SWIGLU = dict(limit=7.0, alpha=1.702, beta=1.0)
_UNSET = object()


class _ModeQRecorder:
    """A FlashInfer MoE op stand-in that takes `per_token_scale_gemm2`."""

    def __init__(self, result=None):
        self.calls: list[dict] = []
        self.result = result

    def __call__(
        self,
        *,
        localized_weights=_UNSET,
        localized_streams=_UNSET,
        localized_sm_count=_UNSET,
        localized_allow_nonlocalized=_UNSET,
        autotune_use_cuda_graph=_UNSET,
        per_token_scale_gemm2=_UNSET,
        **kwargs,
    ):
        kwargs.update(
            (name, value)
            for name, value in (
                ("localized_weights", localized_weights),
                ("localized_streams", localized_streams),
                ("localized_sm_count", localized_sm_count),
                ("localized_allow_nonlocalized", localized_allow_nonlocalized),
                ("autotune_use_cuda_graph", autotune_use_cuda_graph),
                ("per_token_scale_gemm2", per_token_scale_gemm2),
            )
            if value is not _UNSET
        )
        self.calls.append(kwargs)
        return self.result


def _localized_op(
    *,
    localized_weights=None,
    localized_streams=None,
    localized_sm_count=None,
    localized_allow_nonlocalized=None,
    autotune_use_cuda_graph=None,
    **kwargs,
):
    """A localized FlashInfer MoE op stand-in without the mode-Q flag."""


def _install_flashinfer(monkeypatch, *, mode_q_api: bool = True):
    """A fake `flashinfer` whose MoE ops do or do not take the mode-Q flag."""
    module: Any = types.ModuleType("flashinfer")
    fused_moe: Any = types.ModuleType("flashinfer.fused_moe")
    if mode_q_api:
        fused_moe.trtllm_fp4_block_scale_moe = _ModeQRecorder()
        fused_moe.trtllm_fp4_block_scale_routed_moe = _ModeQRecorder()
    else:
        fused_moe.trtllm_fp4_block_scale_moe = _localized_op
        fused_moe.trtllm_fp4_block_scale_routed_moe = _localized_op
    module.fused_moe = fused_moe
    monkeypatch.setitem(sys.modules, "flashinfer", module)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", fused_moe)
    return fused_moe


# --- Localization admission -------------------------------------------------


@pytest.mark.parametrize(
    "per_token,static_fc2,mode_q_api,expect",
    [
        pytest.param(False, False, True, None, id="static-fc1"),
        pytest.param(True, False, True, "static FC2", id="mode-F"),
        pytest.param(True, True, True, None, id="mode-Q"),
    ],
)
def test_admission_allows_mode_q_only(
    monkeypatch, per_token, static_fc2, mode_q_api, expect
):
    _install_flashinfer(monkeypatch, mode_q_api=mode_q_api)
    assert has_flashinfer_trtllm_static_fc2_scale() is mode_q_api
    reason = localized_moe_ineligibility(
        _layer(),
        _fake_resources(),
        per_token_activation=per_token,
        static_fc2_input_scale=static_fc2,
    )
    if expect is None:
        assert reason is None
    else:
        assert reason is not None and expect in reason


def test_mode_q_layer_is_sharded(monkeypatch, host_prep):  # noqa: F811
    """A mode-Q layer gets per-domain shards through the TRT-LLM prepare."""
    _install_flashinfer(monkeypatch)
    layer = _layer()
    _prepare_layer_mode_q(layer, _checkpoint(1536))
    assert len(layer.localized_shards) == 2
    assert len(host_prep.shard_shuffles) == 4


def test_mode_q_layer_needs_flashinfer_mode_q(monkeypatch, host_prep):  # noqa: F811
    _install_flashinfer(monkeypatch, mode_q_api=False)
    layer = _layer()
    _prepare_layer_mode_q(layer, _checkpoint(1536))
    assert getattr(layer, "localized_shards", None) is None
    assert not host_prep.shard_shuffles


def test_static_fc2_probe_needs_both_ops(monkeypatch):
    fused_moe = _install_flashinfer(monkeypatch)
    fused_moe.trtllm_fp4_block_scale_routed_moe = (
        lambda *, localized_weights=None, **kwargs: None
    )
    assert has_flashinfer_trtllm_static_fc2_scale() is False


def test_mode_f_layer_runs_full_width(monkeypatch, host_prep):  # noqa: F811
    _install_flashinfer(monkeypatch)
    layer = _layer()
    _prepare_layer(layer, _checkpoint(1536), per_token_activation=True)
    assert getattr(layer, "localized_shards", None) is None
    assert not host_prep.shard_shuffles


def _prepare_layer_mode_q(layer, ck):
    from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
        prepare_nvfp4_moe_layer_for_fi_or_cutlass,
    )

    ones = torch.ones(ck.w2.size(0))
    return prepare_nvfp4_moe_layer_for_fi_or_cutlass(
        NvFp4MoeBackend.FLASHINFER_TRTLLM,
        layer,
        torch.cat([ck.gate, ck.up], dim=1),
        torch.cat([ck.gate_scale, ck.up_scale], dim=1).view(torch.float8_e4m3fn),
        *(ones, ones, ck.w2, ck.w2_scale.view(torch.float8_e4m3fn), ones, ones),
        is_act_and_mul=True,
        per_token_activation=True,
        static_fc2_input_scale=True,
    )


# --- Experts: scale folding and FlashInfer kwargs ---------------------------


def _make_experts(
    monkeypatch, experts_cls, *, static_fc2, res=None, shards=None, e=E, seed=0
):
    """Experts built from the CT method's mode-Q scales, after the post-load hook."""
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: "cpu")
    monkeypatch.setattr(trtllm_nvfp4_moe, "get_localized_resources", lambda: res)
    g = torch.Generator().manual_seed(seed)
    # Per-expert weight dequant scales, as 1 / weight_global_scale.
    w13_scale_2 = 1.0 / (600.0 + 17000.0 * torch.rand(e, generator=g))
    w2_scale_2 = 1.0 / (600.0 + 17000.0 * torch.rand(e, generator=g))
    a13 = torch.ones(e)
    a2 = torch.full((e,), FC2_SCALE if static_fc2 else 1.0)
    moe_config = _moe_config(
        e,
        trtllm_nvfp4_moe.RoutingMethodType.Renormalize,
        max_num_tokens=8192,
        swiglu_alpha=SWIGLU["alpha"],
        swiglu_beta=SWIGLU["beta"],
    )
    moe_config.intermediate_size_per_partition = 1536
    no_scale = torch.zeros(1, dtype=torch.uint8)
    quant_config = make_nvfp4_moe_quant_config(
        backend=NvFp4MoeBackend.FLASHINFER_TRTLLM,
        w13_scale=no_scale,
        w2_scale=no_scale,
        w13_scale_2=w13_scale_2.clone(),
        w2_scale_2=w2_scale_2.clone(),
        a13_scale=a13,
        a2_scale=a2,
    )
    experts = experts_cls(
        moe_config=moe_config,
        quant_config=quant_config,
        per_token_activation=True,
        static_fc2_input_scale=static_fc2,
    )
    layer = _layer()
    # The quant config aliases the layer's scale_2 tensors, as in the CT method.
    layer.w13_weight_scale_2 = quant_config.g1_alphas
    layer.w2_weight_scale_2 = quant_config.g2_alphas
    layer.w13_input_scale, layer.w2_input_scale = a13, a2
    if shards is not None:
        layer.localized_shards = shards
    experts.process_weights_after_loading(layer)
    return experts, layer, w13_scale_2, w2_scale_2


def test_mode_q_folds_static_fc2_scale(monkeypatch):
    """g1_scale_c carries 1/a2 = 16 and g2_alphas carries a2 = 1/16."""
    experts, layer, w13_scale_2, w2_scale_2 = _make_experts(
        monkeypatch, TrtLlmNvFp4ExpertsModular, static_fc2=True
    )
    q = experts.quant_config
    torch.testing.assert_close(q.g1_alphas, w13_scale_2)
    torch.testing.assert_close(q.g2_alphas, w2_scale_2 * FC2_SCALE)
    torch.testing.assert_close(experts.g1_scale_c, w13_scale_2 / FC2_SCALE)
    torch.testing.assert_close(layer.gemm1_clamp_limit, SWIGLU["limit"] / w13_scale_2)
    torch.testing.assert_close(layer.gemm1_beta, SWIGLU["beta"] / w13_scale_2)


def _kernel_mode_q(experts, x0, x1, w2_raw, s_t, *, token_scale_first=True):
    """Host model of the TRT-LLM mode-Q expert for one expert `e = 0`.

    FC1 epilogue (raw-accumulator units for clamp and beta, as folded by
    TrtLlmNvFp4ExpertsBase): s_t scales the accumulator, then
    out = scaleC * (clamp(up) + beta) * g * sigmoid(alpha * g),
    g = scaleGate * min(gate, clamp), and `out` is the FC2 input that is
    NVFP4-quantized with global scale 1. FC2 output = g2_alphas * (W2 @ out).
    """
    e = 0
    clamp = experts.gemm1_clamp_limit[e]
    beta = experts.gemm1_beta[e]
    alpha = experts.gemm1_alpha[e]
    if token_scale_first:
        x0, x1 = s_t[:, None] * x0, s_t[:, None] * x1
    gate = torch.clamp(x0, max=clamp)
    up = torch.clamp(x1, min=-clamp, max=clamp)
    if not token_scale_first:
        gate, up = s_t[:, None] * gate, s_t[:, None] * up
    g = experts.quant_config.g1_alphas[e] * gate
    glu = g * torch.sigmoid(alpha * g)
    fc2_in = experts.g1_scale_c[e] * (up + beta) * glu
    out = experts.quant_config.g2_alphas[e] * (fc2_in @ w2_raw.T)
    return fc2_in, out


def test_mode_q_fold_math_matches_true_units(monkeypatch):
    """The kernel's FC2 input is h / a2 and its output is W2 @ h, where h is
    SwiGLU-OAI of the true FC1 output s_t * w13_scale_2 * acc."""
    experts, _, w13_scale_2, w2_scale_2 = _make_experts(
        monkeypatch, TrtLlmNvFp4ExpertsModular, static_fc2=True
    )
    g = torch.Generator().manual_seed(1)
    t, i, h_dim = 64, 32, 48
    x0 = torch.randn(t, i, generator=g, dtype=torch.float64) / w13_scale_2[0]
    x1 = torch.randn(t, i, generator=g, dtype=torch.float64) / w13_scale_2[0]
    # Token scales spread around 1 so the clamp binds on some tokens only.
    s_t = torch.exp(2.0 * torch.randn(t, generator=g, dtype=torch.float64))
    w2_raw = torch.randn(h_dim, i, generator=g, dtype=torch.float64)

    gate_true = s_t[:, None] * w13_scale_2[0] * x0
    up_true = s_t[:, None] * w13_scale_2[0] * x1
    gate_true = torch.clamp(gate_true, max=SWIGLU["limit"])
    up_true = torch.clamp(up_true, min=-SWIGLU["limit"], max=SWIGLU["limit"])
    h = (
        (up_true + SWIGLU["beta"])
        * gate_true
        * torch.sigmoid(SWIGLU["alpha"] * gate_true)
    )
    y_true = h @ (w2_scale_2[0] * w2_raw).T
    assert (s_t[:, None] * w13_scale_2[0] * x0 > SWIGLU["limit"]).any()

    # The registered scales are FP32, so the fold is exact to FP32 rounding.
    tol = dict(rtol=1e-5, atol=1e-5)
    fc2_in, y = _kernel_mode_q(experts, x0, x1, w2_raw, s_t)
    torch.testing.assert_close(fc2_in, h / FC2_SCALE, **tol)
    torch.testing.assert_close(y, y_true, **tol)

    # Negative control: the folded clamp is wrong if s_t came after it.
    _, y_late = _kernel_mode_q(experts, x0, x1, w2_raw, s_t, token_scale_first=False)
    assert not torch.allclose(y_late, y_true, **tol)


def _dispatch(monkeypatch, experts_cls, *, static_fc2, tokens=3, **make_kwargs):
    fused_moe = _install_flashinfer(monkeypatch)
    if experts_cls is TrtLlmNvFp4ExpertsModular:
        op = fused_moe.trtllm_fp4_block_scale_routed_moe
    else:
        op = fused_moe.trtllm_fp4_block_scale_moe
    op.result = [torch.zeros((tokens, H), dtype=torch.bfloat16)]
    monkeypatch.setattr(trtllm_nvfp4_moe, "activation_to_flashinfer_int", lambda a: 7)
    monkeypatch.setattr(
        FusedMoEConfig, "should_defer_moe_finalize", lambda self, n: False
    )
    s_t = torch.arange(1, tokens + 1, dtype=torch.float32)

    def per_token_quant(x):
        return (
            torch.zeros((x.shape[0], H // 2), dtype=torch.uint8),
            torch.zeros((x.shape[0], H // 16), dtype=torch.uint8),
            s_t,
        )

    monkeypatch.setattr(
        trtllm_nvfp4_moe, "quantize_nvfp4_per_token_input", per_token_quant
    )
    experts, *_ = _make_experts(
        monkeypatch, experts_cls, static_fc2=static_fc2, **make_kwargs
    )
    common = dict(
        hidden_states=torch.zeros((tokens, H), dtype=torch.bfloat16),
        w1=torch.zeros((E, 3072, H // 2), dtype=torch.uint8),
        w2=torch.zeros((E, H, 768), dtype=torch.uint8),
        activation=trtllm_nvfp4_moe.MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        global_num_experts=E,
        expert_map=None,
        a1q_scale=None,
        apply_router_weight_on_input=False,
    )
    if experts_cls is TrtLlmNvFp4ExpertsModular:
        experts.apply(
            output=torch.empty((tokens, H), dtype=torch.bfloat16),
            topk_weights=torch.full((tokens, TOPK), 1.0 / TOPK),
            topk_ids=torch.zeros((tokens, TOPK), dtype=torch.int32),
            a2_scale=None,
            workspace13=None,
            workspace2=None,
            expert_tokens_meta=None,
            **common,
        )
    else:
        experts.apply(
            router_logits=torch.zeros((tokens, E)),
            e_score_correction_bias=torch.zeros(E),
            routed_scaling_factor=2.0,
            **common,
        )
    [call] = op.calls
    return experts, call, s_t


EXPERTS = [TrtLlmNvFp4ExpertsModular, TrtLlmNvFp4ExpertsMonolithic]


@pytest.mark.parametrize("experts_cls", EXPERTS)
def test_mode_f_call_is_stock(monkeypatch, experts_cls):
    """Default mode F passes no mode flag, so FlashInfer keeps its default."""
    experts, call, s_t = _dispatch(monkeypatch, experts_cls, static_fc2=False)
    assert "per_token_scale_gemm2" not in call
    assert call["per_token_scale"] is s_t
    assert torch.equal(call["output1_scale_scalar"], experts.quant_config.g1_alphas)


@pytest.mark.parametrize("localized", [False, True], ids=["full", "localized"])
@pytest.mark.parametrize("experts_cls", EXPERTS)
def test_mode_q_call_sets_fc2_static(monkeypatch, experts_cls, localized):
    """Mode Q adds only per_token_scale_gemm2=False to the mode-F call, and
    the folded scales; localization adds its own kwargs on top."""
    _, stock, _ = _dispatch(monkeypatch, experts_cls, static_fc2=False)
    extra = dict(res=_fake_resources(), shards=_shards()) if localized else {}
    experts, call, s_t = _dispatch(monkeypatch, experts_cls, static_fc2=True, **extra)
    assert call["per_token_scale_gemm2"] is False
    assert call["per_token_scale"] is s_t
    expected = {"per_token_scale_gemm2"} | (LOCALIZED_KWARGS if localized else set())
    assert set(call) - set(stock) == expected
    assert set(stock) - set(call) == set()
    q = experts.quant_config
    torch.testing.assert_close(call["output1_scale_scalar"], q.g1_alphas / FC2_SCALE)
    torch.testing.assert_close(
        call["output2_scale_scalar"], stock["output2_scale_scalar"] * FC2_SCALE
    )


# --- Compressed-tensors method: mode selection and scale plumbing ----------


def _method(per_token=True, scale=FC2_SCALE, backend=None):
    method = object.__new__(ct.CompressedTensorsW4A4Nvfp4MoEMethod)
    method.per_token_activation = per_token
    method.moe = SimpleNamespace(is_act_and_mul=True, qat_fc2_input_scale=scale)
    method.nvfp4_backend = backend or NvFp4MoeBackend.FLASHINFER_TRTLLM
    method.use_a16 = False
    return method


@pytest.mark.parametrize(
    "env,per_token,scale,backend,mode_q_api,expect",
    [
        pytest.param("0", True, FC2_SCALE, None, True, False, id="default-off"),
        pytest.param("1", True, FC2_SCALE, None, True, True, id="mode-Q"),
        pytest.param("1", False, FC2_SCALE, None, True, False, id="static-fc1"),
        pytest.param("1", True, None, None, True, False, id="no-model-scale"),
        pytest.param(
            "1",
            True,
            FC2_SCALE,
            NvFp4MoeBackend.FLASHINFER_CUTEDSL,
            True,
            ValueError,
            id="cutedsl",
        ),
        pytest.param("1", True, FC2_SCALE, None, False, ValueError, id="old-fi"),
    ],
)
def test_mode_selection(
    monkeypatch, env, per_token, scale, backend, mode_q_api, expect
):
    monkeypatch.setenv("VLLM_USE_LOCALITY_DOMAINS", "1")
    monkeypatch.setenv("VLLM_NVFP4_MOE_STATIC_FC2_SCALE", env)
    _install_flashinfer(monkeypatch, mode_q_api=mode_q_api)
    method = _method(per_token, scale, backend)
    if expect is ValueError:
        with pytest.raises(ValueError):
            method._use_static_fc2_input_scale()
    else:
        assert method._use_static_fc2_input_scale() is expect


def test_mode_q_needs_locality_domains(monkeypatch):
    """Mode Q is part of the locality-domain MoE: without
    VLLM_USE_LOCALITY_DOMAINS=1 the FC2 flag is ignored and mode F runs."""
    monkeypatch.delenv("VLLM_USE_LOCALITY_DOMAINS", raising=False)
    monkeypatch.setenv("VLLM_NVFP4_MOE_STATIC_FC2_SCALE", "1")
    _install_flashinfer(monkeypatch)
    assert _method()._use_static_fc2_input_scale() is False


@pytest.mark.parametrize("static_fc2", [False, True], ids=["mode-F", "mode-Q"])
def test_ct_method_forwards_mode_and_scales(monkeypatch, static_fc2):
    """The CT method hands per_token_activation and the mode to the kernel
    format conversion and the kernel, with a13 = 1 and a2 = 1/16 in mode Q."""
    method = _method()
    method.static_fc2_input_scale = static_fc2
    method.experts_cls = object
    converted: list[dict] = []
    kernels: list[dict] = []

    def convert(**kw):
        converted.append(kw)
        return tuple(
            kw[k]
            for k in (
                "w13",
                "w13_scale",
                "w13_scale_2",
                "a13_scale",
                "w2",
                "w2_scale",
                "w2_scale_2",
                "a2_scale",
            )
        )

    def make_kernel(**kw):
        kernels.append(kw)
        return SimpleNamespace(
            fused_experts=SimpleNamespace(
                keep_constants=lambda layer: None,
                process_weights_after_loading=lambda layer: None,
            )
        )

    monkeypatch.setattr(ct, "convert_to_nvfp4_moe_kernel_format", convert)
    monkeypatch.setattr(ct, "make_nvfp4_moe_kernel", make_kernel)
    method.get_fused_moe_quant_config = lambda layer: None

    layer = torch.nn.Module()
    params = {
        "w13_weight_packed": torch.zeros(E, 64, 16, dtype=torch.uint8),
        "w2_weight_packed": torch.zeros(E, 32, 16, dtype=torch.uint8),
        "w13_weight_scale": torch.zeros(E, 64, 2, dtype=torch.uint8),
        "w2_weight_scale": torch.zeros(E, 32, 2, dtype=torch.uint8),
        "w13_weight_global_scale": torch.full((E, 2), 1000.0),
        "w2_weight_global_scale": torch.full((E,), 2000.0),
        # The checkpoint's placeholder input scales.
        "w13_input_global_scale": torch.ones(E, 2),
        "w2_input_global_scale": torch.ones(E),
    }
    for name, t in params.items():
        layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))
    layer._expert_routing_tables = lambda: None

    method.process_weights_after_loading(layer)
    [kw] = converted
    assert kw["per_token_activation"] is True
    assert kw["static_fc2_input_scale"] is static_fc2
    assert torch.equal(kw["a13_scale"], torch.ones(E, 2))
    assert torch.equal(
        kw["a2_scale"], torch.full((E,), FC2_SCALE if static_fc2 else 1.0)
    )
    [mk_kw] = kernels
    assert mk_kw["per_token_activation"] is True
    assert mk_kw["static_fc2_input_scale"] is static_fc2
