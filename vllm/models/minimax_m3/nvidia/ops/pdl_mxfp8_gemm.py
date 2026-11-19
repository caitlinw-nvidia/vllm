# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PDL-launched MXFP8 GEMM for the MiniMax-M3.1 DEP qkv projection.

Same math, tactic and operands as `mm_mxfp8(backend="cute-dsl")` on SM107
(FlashInferCutedslMxfp8LinearKernel), but the kernel (pdl_mxfp8_gemm_sm107.py)
is launched with programmatic stream serialization: before
`griddepcontrol.wait` each CTA only bulk-prefetches its slice of the first
`VLLM_MINIMAX_M3_DEP_QKV_PDL_PREFETCH` fraction of the (never written) weight into
L2, and it fires `launch_dependents` right after its own wait.
"""

from collections.abc import Callable
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.utils.flashinfer import is_flashinfer_autotuning

logger = init_logger(__name__)

# (device, tactic, out_dtype) -> compiled kernel
_COMPILED: dict[tuple, Callable[..., Any]] = {}


def _freeze(t):
    return tuple(_freeze(v) for v in t) if isinstance(t, (list, tuple)) else t


def _compile(tactic, out_dtype, sf_m, sf_n, sf_k):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr
    from flashinfer.cute_dsl.utils import (
        get_max_active_clusters,
        torch_to_cutlass_dtype,
    )
    from flashinfer.gemm.gemm_base import (
        _SM107_MXFP8_MMA_INST_SHAPE_K,
        _SM107_MXFP8_MMA_TILER_K,
    )

    from .pdl_mxfp8_gemm_sm107 import PdlSm107BlockScaledPersistentDenseGemmKernel

    mma_tiler_mn, cluster_shape_mn, swap_ab, mma_inst_shape_m = tactic
    gemm = PdlSm107BlockScaledPersistentDenseGemmKernel(
        32,
        (mma_inst_shape_m, mma_tiler_mn[1], _SM107_MXFP8_MMA_INST_SHAPE_K),
        (mma_tiler_mn[0], mma_tiler_mn[1], _SM107_MXFP8_MMA_TILER_K),
        cluster_shape_mn,
    )
    mac = get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1])
    sym_m, sym_k, sym_n = cute.sym_int(), cute.sym_int(), cute.sym_int()
    ab = cutlass.Float8E4M3FN
    c_dt = torch_to_cutlass_dtype(out_dtype)
    a = cute.runtime.make_fake_compact_tensor(
        ab, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16
    )
    b = cute.runtime.make_fake_compact_tensor(
        ab, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16
    )
    if swap_ab:
        c = cute.runtime.make_fake_compact_tensor(
            c_dt, (sym_n, sym_m), stride_order=(0, 1), assumed_align=16
        )
    else:
        c = cute.runtime.make_fake_compact_tensor(
            c_dt, (sym_m, sym_n), stride_order=(1, 0), assumed_align=16
        )
    sfa = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
    sfb = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
    alpha = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (1,), assumed_align=4
    )
    pdl_args = cute.runtime.make_fake_compact_tensor(
        cutlass.Int64, (2,), assumed_align=8
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    # Same compile options as flashinfer's _make_blockscaled_gemm_compile_fn.
    return cute.compile(
        gemm.wrapper,
        a,
        b,
        c,
        sf_m,
        sf_n,
        sf_k,
        1,
        sfa,
        sfb,
        alpha,
        pdl_args,
        mac,
        stream,
        swap_ab,
        options="--opt-level 2 --enable-tvm-ffi",
    )


def _stock_tactic(a, b, a_sf, b_sf, out, out_dtype):
    """The tactic mm_mxfp8(backend="cute-dsl") picks for these operands (tuned
    cache entry or its untuned selector), or None when it would not run the
    SM107 CuTe-DSL kernel, or whose FlashInfer lacks the internals it reads."""
    try:
        from flashinfer.gemm.gemm_base import (
            _MM_MXFP8_CUTE_DSL_TUNING_CONFIG,
            DEFAULT_WORKSPACE_SIZE,
            AutoTuner,
            _cute_dsl_gemm_mxfp8_sm107_runner,
            _get_cache_buf,
            _select_sm107_mm_mxfp8_cute_dsl_tactic,
            _use_sm107_mxfp8_cute_dsl,
            get_compute_capability,
            get_device_sm_count,
        )
    except ImportError as e:
        logger.warning_once(
            "MiniMax-M3 PDL qkv GEMM is off: this FlashInfer lacks the SM107 "
            "MXFP8 GEMM internals it reuses (%s).",
            e,
        )
        return None

    major, minor = get_compute_capability(a.device)
    if not _use_sm107_mxfp8_cute_dsl(major, minor, a, b, out):
        return None
    ws = _get_cache_buf("mm_mxfp8_workspace", DEFAULT_WORKSPACE_SIZE, a.device)
    inputs = [a, b, a_sf, b_sf, out_dtype, out, ws]
    _, tactic = AutoTuner.get().choose_one(
        custom_op="mxfp8_gemm",
        runners=[_cute_dsl_gemm_mxfp8_sm107_runner(out_dtype)],
        tuning_config=_MM_MXFP8_CUTE_DSL_TUNING_CONFIG,
        inputs=inputs,
    )
    if tactic is None or tactic == -1:
        tactic = _select_sm107_mm_mxfp8_cute_dsl_tactic(
            a.shape[0], b.shape[1], a.shape[1], get_device_sm_count(a.device)
        )
    return tactic


class PdlQkvMxfp8Gemm:
    """Drop-in for `qkv_proj(x)` on a FlashInferCutedslMxfp8LinearKernel layer.

    `__call__` returns None whenever the stock path must run (autotuning, a
    cuBLASLt-routed M, a non-SM107 dispatch, args not yet staged during graph
    capture); the caller then calls the layer as before.
    """

    def __init__(self, layer: torch.nn.Module, prefetch_fraction: float) -> None:
        self.layer = layer
        self.frac = min(max(float(prefetch_fraction), 0.0), 1.0)
        self.kernel = layer.quant_method.kernel
        self.over_cublaslt = envs.VLLM_MINIMAX_M3_DEP_QKV_PDL_OVER_CUBLASLT
        self._args: torch.Tensor | None = None
        self._args_key: tuple | None = None
        self.last_tactic: tuple | None = None

    def _pdl_args(self, weight: torch.Tensor) -> torch.Tensor | None:
        key = (weight.data_ptr(), weight.device)
        if self._args_key != key:
            if torch.cuda.is_current_stream_capturing():
                return None
            K, N = weight.shape
            nbytes = int(N * K * self.frac) // 16 * 16
            self._args = torch.tensor(
                [weight.data_ptr(), nbytes], dtype=torch.int64, device=weight.device
            )
            self._args_key = key
        return self._args

    def __call__(self, x: torch.Tensor | QuantizedActivation) -> torch.Tensor | None:
        layer = self.layer
        if getattr(layer, "bias", None) is not None or is_flashinfer_autotuning():
            return None
        weight, weight_scale = layer.weight, layer.weight_scale  # [K, N] col-major
        K, N = weight.shape
        if layer.output_size_per_partition != N:
            return None  # N padded for the kernel: the stock path slices it
        qa = as_quantized_activation(x, kMxfp8Dynamic)
        if qa is not None:
            a, a_sf = qa.data, qa.scale
            out_dtype, input_shape = qa.orig_dtype, qa.orig_shape
            if 0 < self.kernel.cublaslt_min_m <= a.shape[0] and not self.over_cublaslt:
                return None  # stock routes this pre-quantized M to cuBLASLt too
        else:
            assert isinstance(x, torch.Tensor)
            out_dtype, input_shape = layer.params_dtype, x.shape
            M = x.numel() // K
            if 0 < self.kernel.cublaslt_min_m <= M and not self.over_cublaslt:
                return None  # stock routes this M to cuBLASLt
            a, a_sf = mxfp8_e4m3_quantize(x.view(-1, K), is_sf_swizzled_layout=True)
        if out_dtype not in (torch.bfloat16, torch.float16):
            return None
        pdl_args = self._pdl_args(weight)
        if pdl_args is None:
            return None
        M = a.shape[0]
        out = torch.empty((M, N), dtype=out_dtype, device=a.device)
        # Looked up per call, as the stock path does: an autotune pass may change
        # it after warmup.
        tactic = _stock_tactic(a, weight, a_sf, weight_scale, out, out_dtype)
        self.last_tactic = tactic
        if tactic is None:
            return None
        mma_tiler_mn, cluster_shape_mn, swap_ab, mma_inst_shape_m = tactic
        if swap_ab:
            km, kn = N, M
            ka, kb, ksa, ksb = weight.T, a, weight_scale, a_sf
            launch_out = out.as_strided(out.shape, (1, out.shape[0]))
        else:
            km, kn = M, N
            ka, kb, ksa, ksb = a, weight.T, a_sf, weight_scale
            launch_out = out
        sf_m, sf_n, sf_k = (km + 127) // 128, (kn + 127) // 128, (K // 32 + 3) // 4
        ckey = (a.device.index, _freeze(tactic), out_dtype)
        fn = _COMPILED.get(ckey)
        if fn is None:
            fn = _compile(tactic, out_dtype, sf_m, sf_n, sf_k)
            _COMPILED[ckey] = fn
            logger.info_once(
                "MiniMax M3 DEP: PDL qkv MXFP8 GEMM (L2 prefetch %.2f)", self.frac
            )
        from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _prepare_alpha_for_launch

        fn(
            ka,
            kb,
            launch_out,
            sf_m,
            sf_n,
            sf_k,
            ksa.data_ptr(),
            ksb.data_ptr(),
            _prepare_alpha_for_launch(None, a.device),
            pdl_args,
        )
        return out.view(*input_shape[:-1], N)
