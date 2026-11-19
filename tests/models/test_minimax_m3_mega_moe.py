# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1 on the DeepGEMM NVFP4 MegaMoE layer: gating, the checkpoint
adapter, and the fused block against a dequantized reference."""

import gc
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    DeepGemmMegaMoEExperts,
)
from vllm.models.minimax_m3.nvidia.mega_moe import (
    MEGA_MOE_FC2_INPUT_SCALE,
    MiniMaxM3MegaMoEExperts,
    redirect_fused_shared_experts,
    set_mega_moe_eplb_parameters,
    use_mega_moe,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="NVFP4 MegaMoE requires CUDA"
)


def _vllm_config(moe_backend: str, moe_quant_algo: str | None):
    return SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
        quant_config=SimpleNamespace(moe_quant_algo=moe_quant_algo),
        parallel_config=SimpleNamespace(enable_expert_parallel=True),
    )


@pytest.mark.parametrize(
    ("moe_backend", "moe_quant_algo", "expected"),
    [
        ("auto", "NVFP4", False),
        ("deep_gemm_mega_moe", "NVFP4", True),
        ("deep_gemm_mega_moe", None, NotImplementedError),
    ],
)
def test_mega_moe_is_gated_on_nvfp4_checkpoints(moe_backend, moe_quant_algo, expected):
    """MegaMoE is opt-in and refuses checkpoints whose experts are not NVFP4."""
    vllm_config = _vllm_config(moe_backend, moe_quant_algo)
    if expected is NotImplementedError:
        with pytest.raises(NotImplementedError, match="NVFP4 routed experts"):
            use_mega_moe(vllm_config)
    else:
        assert use_mega_moe(vllm_config) is expected


@pytest.mark.parametrize(
    ("enable_eplb", "moe_backend", "num_moe_layers"),
    [
        (True, "deep_gemm_mega_moe", 2),
        (False, "deep_gemm_mega_moe", 0),
        (True, "auto", 0),
    ],
)
def test_mega_moe_eplb_registers_the_mega_moe_layers(
    enable_eplb, moe_backend, num_moe_layers
):
    """EPLB moves the MegaMoE experts only: with EPLB off or on another
    backend no layer is registered, which leaves EPLB off for the model."""
    experts = SimpleNamespace(num_experts=10, num_local_experts=5)
    moe_layer = SimpleNamespace(
        is_moe_layer=True, block_sparse_moe=SimpleNamespace(experts=experts)
    )
    layers = [SimpleNamespace(is_moe_layer=False), moe_layer, moe_layer]
    vllm_config = _vllm_config(moe_backend, "NVFP4")
    vllm_config.parallel_config.enable_eplb = enable_eplb
    model = SimpleNamespace(config=SimpleNamespace(num_local_experts=8))
    set_mega_moe_eplb_parameters(model, layers, vllm_config)
    assert model.num_moe_layers == num_moe_layers
    assert model.moe_layers == [experts] * num_moe_layers
    assert model.num_logical_experts == model.num_routed_experts == 8
    if num_moe_layers:
        assert (model.num_physical_experts, model.num_local_physical_experts) == (
            10,
            5,
        )
        assert model.num_redundant_experts == 2
    else:
        assert model.num_physical_experts == 8
        assert model.num_redundant_experts == 0


def _load_checkpoint(moe, tensors: dict[str, torch.Tensor]) -> None:
    """Load one MegaMoE block's tensors as `MiniMaxM3SparseForCausalLM` does."""
    model = SimpleNamespace(layers=[SimpleNamespace(block_sparse_moe=moe)])
    weights = redirect_fused_shared_experts(tensors.items(), model)
    prefix = "layers.0.block_sparse_moe.experts."
    weights = ((name.removeprefix(prefix), tensor) for name, tensor in weights)
    loaded = set(moe.experts.load_weights(weights))
    assert loaded == {name for name, _ in moe.experts.named_parameters()}


def _fuse_experts(
    checkpoint: dict[str, torch.Tensor], prefix: str, num_experts: int
) -> dict[str, torch.Tensor]:
    """The Transformers v5 layout: `[E, ...]` experts, gate rows before up.

    Gate and up share one global scale per expert."""

    def stack(name: str, *shard_ids: str) -> torch.Tensor:
        def expert(e: int) -> torch.Tensor:
            shards = [checkpoint[f"{prefix}.experts.{e}.{s}.{name}"] for s in shard_ids]
            return torch.cat([torch.atleast_1d(shard) for shard in shards])

        return torch.stack([expert(e) for e in range(num_experts)])

    fused = {k: v for k, v in checkpoint.items() if ".experts." not in k}
    gate_up, down = f"{prefix}.experts.gate_up_proj", f"{prefix}.experts.down_proj"
    for name in ("weight_packed", "weight_scale"):
        fused[f"{gate_up}.{name}"] = stack(name, "w1", "w3")
        fused[f"{down}.{name}"] = stack(name, "w2")
    for name in ("weight_global_scale", "input_global_scale"):
        fused[f"{gate_up}.{name}"] = stack(name, "w1")
        fused[f"{down}.{name}"] = stack(name, "w2")
    shared = f"{prefix}.shared_experts"
    for name in ("weight", "weight_scale"):
        gate, up = (fused.pop(f"{shared}.{p}.{name}") for p in ("gate_proj", "up_proj"))
        fused[f"{shared}.gate_up_proj.{name}"] = torch.cat([gate, up])
    return fused


def _mega_moe_block(
    num_experts=8, top_k=2, hidden_size=512, intermediate_size=256, num_redundant=0
):
    """An SM100 MiniMax-M3.1 MoE block on MegaMoE with an MXFP8 shared expert."""
    if not current_platform.is_device_capability_family(100):
        pytest.skip("DeepGEMM NVFP4 MegaMoE requires SM100")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.kernel import KernelConfig
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
    from vllm.models.minimax_m3.nvidia.model import MiniMaxM3MoE

    config = SimpleNamespace(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        num_experts_per_tok=top_k,
        scoring_func="sigmoid",
        routed_scaling_factor=2.0,
        hidden_act="swigluoai",
        swiglu_limit=7.0,
        swiglu_alpha=1.702,
    )
    quant_config = ModelOptMxFp8Config(
        is_checkpoint_mxfp8_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
        moe_quant_algo="NVFP4",
    )
    vllm_config = VllmConfig(
        kernel_config=KernelConfig(moe_backend="deep_gemm_mega_moe")
    )
    vllm_config.scheduler_config.max_num_batched_tokens = 256
    vllm_config.parallel_config.eplb_config.num_redundant_experts = num_redundant
    with set_current_vllm_config(vllm_config), torch.device("cuda"):
        moe = MiniMaxM3MoE(
            config,
            layer_id=0,
            quant_config=quant_config,
            prefix="layers.0.block_sparse_moe",
            use_mega_moe=True,
        )
    assert isinstance(moe.experts, MiniMaxM3MegaMoEExperts)
    return moe, config


@pytest.mark.parametrize("fused", [True, False])
def test_mega_moe_allocates_the_shared_expert_once(dist_init, monkeypatch, fused):
    """The block builds a real shared MLP only when MegaMoE does not fuse it
    (e.g. an older DeepGEMM); a fused layer owns the only copy, and building
    the block leaves no discarded weights for the garbage collector."""
    if not fused:
        monkeypatch.setattr(
            DeepGemmMegaMoEExperts,
            "_kernel_fuses_shared_experts",
            lambda self, spec: False,
        )
    gc.collect()
    gc.disable()
    try:
        moe, _ = _mega_moe_block()
        allocated = torch.accelerator.memory_allocated()
        gc.collect()
    finally:
        gc.enable()
    assert torch.accelerator.memory_allocated() == allocated
    assert moe.experts.has_fused_shared_experts is fused
    assert (moe.shared_experts is None) is fused
    assert all(param.is_cuda for param in moe.parameters())


def _load_random_checkpoint(moe, config, fused_checkpoint: bool = False):
    """Load random NVFP4 routed experts and an MXFP8 shared expert into `moe`
    from a compressed-tensors checkpoint; return their dequantized weights."""
    from vllm.third_party.deep_gemm.utils import (
        cast_back_from_fp8,
        per_token_cast_to_fp8,
    )
    from vllm.third_party.deep_gemm.utils.nvfp4 import (
        cast_back_from_nvfp4,
        per_token_cast_to_nvfp4,
    )

    num_experts = config.num_local_experts
    hidden_size, intermediate_size = config.hidden_size, config.intermediate_size

    def nvfp4(n, k):
        weight = torch.randn(n, k, device="cuda") * k**-0.5
        global_scale = weight.abs().max().item() / (6 * 448)
        packed, sf = per_token_cast_to_nvfp4(weight, global_scale)
        dequant = cast_back_from_nvfp4(packed, sf, global_scale)
        return (
            packed.view(torch.uint8),
            sf.view(torch.float8_e4m3fn),
            torch.tensor(1 / global_scale),
            dequant,
        )

    def mxfp8(n, k):
        weight = torch.randn(n, k, device="cuda") * k**-0.5
        fp8, sf = per_token_cast_to_fp8(weight, use_ue8m0=True, gran_k=32)
        ue8m0 = (sf.view(torch.int32) >> 23).to(torch.uint8)
        return fp8, ue8m0, cast_back_from_fp8(fp8, sf, gran_k=32)

    prefix = "layers.0.block_sparse_moe"
    checkpoint: dict[str, torch.Tensor] = {}
    ref_w13, ref_w2 = [], []
    for e in range(num_experts):
        w13 = nvfp4(2 * intermediate_size, hidden_size)
        w2 = nvfp4(hidden_size, intermediate_size)
        for shard_id, rows, (packed, sf, global_scale, _) in (
            ("w1", slice(0, intermediate_size), w13),
            ("w3", slice(intermediate_size, None), w13),
            ("w2", slice(None), w2),
        ):
            name = f"{prefix}.experts.{e}.{shard_id}"
            checkpoint[f"{name}.weight_packed"] = packed[rows]
            checkpoint[f"{name}.weight_scale"] = sf[rows]
            checkpoint[f"{name}.weight_global_scale"] = global_scale
            # A placeholder the block must ignore.
            checkpoint[f"{name}.input_global_scale"] = torch.tensor(0.25)
        ref_w13.append(w13[3])
        ref_w2.append(w2[3])
    shared_ref = {}
    for proj, (n, k) in (
        ("gate_proj", (intermediate_size, hidden_size)),
        ("up_proj", (intermediate_size, hidden_size)),
        ("down_proj", (hidden_size, intermediate_size)),
    ):
        fp8, ue8m0, shared_ref[proj] = mxfp8(n, k)
        checkpoint[f"{prefix}.shared_experts.{proj}.weight"] = fp8
        checkpoint[f"{prefix}.shared_experts.{proj}.weight_scale"] = ue8m0
    if fused_checkpoint:
        checkpoint = _fuse_experts(checkpoint, prefix, num_experts)
    _load_checkpoint(moe, checkpoint)
    return ref_w13, ref_w2, shared_ref


@pytest.mark.parametrize(
    ("fused_checkpoint", "num_redundant"), [(False, 0), (True, 0), (False, 2)]
)
@pytest.mark.parametrize("num_tokens", [1, 45, 200])
def test_mega_moe_block_matches_the_qat_reference(
    dist_init, num_tokens, fused_checkpoint, num_redundant
):
    """A MiniMax-M3.1 MoE block on MegaMoE fuses its MXFP8 shared expert and,
    loaded from a compressed-tensors checkpoint, reproduces the QAT recipe:
    per-token FC1 input scales and the fixed FC2 input scale on the unweighted
    SwiGLU output. Routing weights scale the BF16 expert outputs in combine.
    Per-expert and Transformers v5 fused (RL weight sync) experts load alike,
    and every EPLB replica of a logical expert gets its weights."""
    from vllm.third_party.deep_gemm.utils import (
        cast_back_from_fp8,
        per_token_cast_to_fp8,
    )
    from vllm.third_party.deep_gemm.utils.nvfp4 import (
        cast_back_from_nvfp4,
        per_token_cast_to_nvfp4,
    )

    torch.manual_seed(0)
    moe, config = _mega_moe_block(num_redundant=num_redundant)
    assert moe.experts.has_fused_shared_experts and moe.shared_experts is None
    num_experts, top_k = config.num_local_experts, config.num_experts_per_tok
    hidden_size = config.hidden_size
    clamp, alpha, beta = config.swiglu_limit, config.swiglu_alpha, 1.0

    ref_w13, ref_w2, shared_ref = _load_random_checkpoint(moe, config, fused_checkpoint)
    # A replica holds its logical expert's bytes (physical p is p % logical).
    assert moe.experts.num_experts == num_experts + num_redundant
    for p in range(num_experts, num_experts + num_redundant):
        for param in (moe.experts.w13_weight, moe.experts.w2_weight_scale):
            assert torch.equal(param[p], param[p % num_experts])

    # Rows span six decades, which one tensor-wide input scale cannot cover.
    x = (
        torch.randn(num_tokens, hidden_size, device="cuda")
        * torch.logspace(-4, 2, num_tokens, device="cuda")[:, None]
    ).to(torch.bfloat16)
    scores = torch.randn(num_tokens, num_experts, device="cuda").sigmoid()
    topk_weights, topk_ids = scores.topk(top_k, dim=-1)
    topk_weights *= config.routed_scaling_factor / topk_weights.sum(-1, keepdim=True)
    out = moe.experts(x, topk_weights, topk_ids)

    def activation(h):
        gate, up = h.to(torch.bfloat16).float().chunk(2, dim=-1)
        gate = gate.clamp(max=clamp)
        up = up.clamp(-clamp, clamp)
        return gate * torch.sigmoid(alpha * gate) * (up + beta)

    def fp8_round_trip(h):
        return cast_back_from_fp8(
            *per_token_cast_to_fp8(h, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True),
            gran_k=32,
            use_packed_ue8m0=True,
        )

    x_scales = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 2688
    x_ref = cast_back_from_nvfp4(*per_token_cast_to_nvfp4(x.float() / x_scales))
    x_ref *= x_scales
    ref = torch.zeros(num_tokens, hidden_size, device="cuda")
    for e in range(num_experts):
        rows, slots = torch.where(topk_ids == e)
        if rows.numel() == 0:
            continue
        mid = activation(x_ref[rows] @ ref_w13[e].T)
        mid = cast_back_from_nvfp4(
            *per_token_cast_to_nvfp4(mid, MEGA_MOE_FC2_INPUT_SCALE),
            MEGA_MOE_FC2_INPUT_SCALE,
        )
        expert_out = (mid @ ref_w2[e].T).to(torch.bfloat16).float()
        ref.index_add_(0, rows, topk_weights[rows, slots, None] * expert_out)
    shared_w13 = torch.cat([shared_ref["gate_proj"], shared_ref["up_proj"]])
    shared_mid = fp8_round_trip(activation(fp8_round_trip(x) @ shared_w13.T))
    ref += (shared_mid @ shared_ref["down_proj"].T).to(torch.bfloat16).float()

    assert torch.isfinite(out).all()
    # Per row: a missing per-token scale would only show in the small rows.
    row_error = (out.float() - ref).norm(dim=-1) / ref.norm(dim=-1)
    assert row_error.max() < 0.02, row_error


def _route_and_forward(moe, x: torch.Tensor) -> torch.Tensor:
    return moe.experts.route_and_forward(
        x,
        moe.gate,
        moe.e_score_correction_bias.data,
        moe.routed_scaling_factor,
        shared_experts=moe.shared_experts,
    )


_STAGING_FLAGS = (
    "VLLM_MEGAMOE_STAGING_OVERLAP",
    "VLLM_MEGAMOE_NVFP4_ROW_STAGING",
    "VLLM_MEGAMOE_FUSED_ROUTING",
)


def _clear_staging_flag_caches() -> None:
    from vllm.model_executor.layers.fused_moe import prepare_megamoe as pm

    pm.megamoe_staging_overlap_enabled.cache_clear()
    pm.nvfp4_row_staging_enabled.cache_clear()
    pm.megamoe_fused_routing_enabled.cache_clear()


@pytest.mark.parametrize(
    "flags",
    [
        ("VLLM_MEGAMOE_STAGING_OVERLAP",),
        ("VLLM_MEGAMOE_NVFP4_ROW_STAGING", "VLLM_MEGAMOE_FUSED_ROUTING"),
        _STAGING_FLAGS,
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 45, 200])
def test_mega_moe_staging_flags_change_no_output_byte(
    dist_init, monkeypatch, num_tokens, flags
):
    """MiniMax-M3's MegaMoE staging options (the hidden states staged on the
    aux stream beside the router GEMM, the row-block staging kernel, and the
    router's split-K reduction, top-k and staging in one kernel) leave the
    block output unchanged. This small block's router runs another GEMM tier,
    so the fused routing declines here and the stock chain runs;
    test_mega_moe_fused_routing_runs_and_changes_no_output_byte runs it."""
    torch.manual_seed(0)
    moe, config = _mega_moe_block()
    _load_random_checkpoint(moe, config)
    moe.gate.weight.data.normal_()
    moe.e_score_correction_bias.data.normal_(std=0.1)
    x = (
        torch.randn(num_tokens, config.hidden_size, device="cuda")
        * torch.logspace(-2, 1, num_tokens, device="cuda")[:, None]
    ).to(torch.bfloat16)

    def run(enabled: tuple[str, ...]) -> torch.Tensor:
        for flag in _STAGING_FLAGS:
            if flag in enabled:
                monkeypatch.setenv(flag, "1")
            else:
                monkeypatch.delenv(flag, raising=False)
        _clear_staging_flag_caches()
        try:
            out = _route_and_forward(moe, x)
            torch.accelerator.synchronize()
            return out
        finally:
            _clear_staging_flag_caches()

    ref = run(())
    out = run(flags)
    assert torch.isfinite(ref).all()
    assert torch.equal(out, ref)


# MiniMax-M3.1's router shape: GateLinear((6144, 128)) runs the fp32 router
# GEMM tier, whose split-K partials the fused routing takes.
_M31_ROUTER = dict(hidden_size=6144, num_experts=128, top_k=8)


def _m31_router_block(num_redundant: int = 0):
    """A MegaMoE block at MiniMax-M3.1's router shape with random weights."""
    moe, config = _mega_moe_block(**_M31_ROUTER, num_redundant=num_redundant)
    _load_random_checkpoint(moe, config)
    moe.gate.weight.data.normal_(std=config.hidden_size**-0.5)
    moe.e_score_correction_bias.data.normal_(std=0.1)
    return moe, config


@pytest.mark.parametrize(
    ("capture", "num_redundant"),
    [(False, 0), (True, 0), (True, 2)],
    ids=["plain", "capture_fn", "eplb"],
)
@pytest.mark.parametrize("num_tokens", [1, 45, 200])
def test_mega_moe_fused_routing_runs_and_changes_no_output_byte(
    dist_init, monkeypatch, num_tokens, capture, num_redundant
):
    """With VLLM_MEGAMOE_FUSED_ROUTING=1 at MiniMax-M3.1's router shape, the
    block takes forward(routing=...): one kernel reduces the router GEMM's
    split-K partials, selects the top-k and stages the inputs. The output is
    the stock chain's bytes, and a capture_fn (expert-load recording) gets the
    stock chain's logical top-k ids, with and without EPLB replicas."""
    from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe as dgmm

    torch.manual_seed(0)
    moe, config = _m31_router_block(num_redundant)
    x = (
        torch.randn(num_tokens, config.hidden_size, device="cuda")
        * torch.logspace(-2, 1, num_tokens, device="cuda")[:, None]
    ).to(torch.bfloat16)
    fused_calls: list[int] = []
    route_and_stage = dgmm.route_and_stage_megamoe_nvfp4

    def spy(*args, **kwargs):
        fused_calls.append(num_tokens)
        return route_and_stage(*args, **kwargs)

    monkeypatch.setattr(dgmm, "route_and_stage_megamoe_nvfp4", spy)
    captured: list[torch.Tensor] = []
    if capture:
        moe.experts.capture_fn = lambda ids: captured.append(ids.clone().long())

    def run(fused: bool) -> torch.Tensor:
        for flag in ("VLLM_MEGAMOE_NVFP4_ROW_STAGING", "VLLM_MEGAMOE_FUSED_ROUTING"):
            if fused:
                monkeypatch.setenv(flag, "1")
            else:
                monkeypatch.delenv(flag, raising=False)
        _clear_staging_flag_caches()
        try:
            out = _route_and_forward(moe, x)
            torch.accelerator.synchronize()
            return out
        finally:
            _clear_staging_flag_caches()

    ref = run(False)
    assert not fused_calls
    out = run(True)
    assert fused_calls == [num_tokens]
    assert torch.isfinite(ref).all()
    assert torch.equal(out, ref)
    if capture:
        assert len(captured) == 2
        assert torch.equal(captured[1], captured[0])


@pytest.mark.parametrize("num_tokens", [1, 45, 200])
def test_mega_moe_pdl_router_top_k_changes_no_output_byte(
    dist_init, monkeypatch, num_tokens
):
    """On SM107 the MegaMoE router's top-k runs the PDL copy of topkGating by
    default (VLLM_MINIMAX_M3_DEP_TOPK_PDL) at MiniMax-M3.1's 128 experts; the
    block output is the stock kernel's."""
    from vllm.models.minimax_m3.nvidia.ops import pdl_topk

    if not current_platform.is_device_capability((10, 7)):
        pytest.skip("the PDL router top-k runs on SM107 only")
    torch.manual_seed(0)
    moe, config = _m31_router_block()
    x = torch.randn(num_tokens, config.hidden_size, device="cuda").to(torch.bfloat16)
    pdl_calls: list[int] = []
    pdl_topk_sigmoid = pdl_topk.pdl_topk_sigmoid

    def spy(*args, **kwargs):
        pdl_calls.append(num_tokens)
        return pdl_topk_sigmoid(*args, **kwargs)

    monkeypatch.setattr(pdl_topk, "pdl_topk_sigmoid", spy)
    outputs = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("VLLM_MINIMAX_M3_DEP_TOPK_PDL", enabled)
        outputs.append(_route_and_forward(moe, x))
    # Only the default (=1) run took the PDL kernel.
    assert pdl_calls == [num_tokens]
    assert torch.equal(outputs[0], outputs[1])


def test_mega_moe_router_top_k_falls_back_when_the_pdl_op_cannot_build(
    monkeypatch,
):
    """The PDL top-k is on by default on SM107 and JIT-built with nvcc on first
    use. Where that build fails (no CUDA toolkit in the image, say), the
    router runs the stock fused_topk_bias, and the build is not retried."""
    from vllm.models.minimax_m3.nvidia import mega_moe
    from vllm.models.minimax_m3.nvidia.ops import pdl_topk

    builds: list[int] = []

    def failing_build() -> None:
        builds.append(1)
        raise RuntimeError("Error building extension: nvcc: not found")

    monkeypatch.setattr(pdl_topk, "_loaded", False)
    monkeypatch.setattr(pdl_topk, "_load_error", None)
    monkeypatch.setattr(pdl_topk, "_ensure_loaded", failing_build)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda *args, **kwargs: True
    )
    monkeypatch.setenv("VLLM_MINIMAX_M3_DEP_TOPK_PDL", "1")
    stock: list[dict] = []

    def fused_topk_bias(**kwargs):
        stock.append(kwargs)
        return "weights", "ids"

    monkeypatch.setattr(mega_moe, "fused_topk_bias", fused_topk_bias)
    experts = SimpleNamespace(top_k=8)
    logits = torch.zeros(3, 128)
    for _ in range(2):
        assert mega_moe.MiniMaxM3MegaMoEExperts.route(
            experts,  # type: ignore[arg-type]
            torch.zeros(3, 16),
            logits,
            torch.zeros(128),
            2.5,
        ) == ("weights", "ids")
    assert builds == [1]
    assert len(stock) == 2 and stock[0]["gating_output"] is logits


@pytest.mark.parametrize("num_tokens", [1, 45])
def test_mega_moe_dp_pad_changes_no_output_byte(dist_init, monkeypatch, num_tokens):
    """VLLM_MEGAMOE_DP_PAD=1 runs the experts at the DP maximum's token count,
    with the padded rows unrouted; the rows of this rank are unchanged."""
    from vllm.forward_context import ForwardContext, override_forward_context

    torch.manual_seed(0)
    moe, config = _mega_moe_block()
    _load_random_checkpoint(moe, config)
    num_experts, top_k = config.num_local_experts, config.num_experts_per_tok
    x = torch.randn(num_tokens, config.hidden_size, device="cuda").to(torch.bfloat16)
    scores = torch.randn(num_tokens, num_experts, device="cuda").sigmoid()
    topk_weights, topk_ids = scores.topk(top_k, dim=-1)
    ref = moe.experts(x, topk_weights, topk_ids)

    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=SimpleNamespace(
            num_tokens_across_dp_cpu=torch.tensor([num_tokens, num_tokens + 77])
        ),
    )
    monkeypatch.setenv("VLLM_MEGAMOE_DP_PAD", "1")
    assert moe.experts._dp_padded_num_tokens(num_tokens) == num_tokens  # no context
    with override_forward_context(context):
        assert moe.experts._dp_padded_num_tokens(num_tokens) == num_tokens + 77
        out = moe.experts(x, topk_weights, topk_ids)
    assert out.shape == ref.shape
    assert torch.equal(out, ref)
