# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PDL copy of vLLM's sigmoid topkGating for the MiniMax-M3.1 MegaMoE router:
same math and outputs as `vllm_topk_sigmoid`; the correction bias is read
before `griddepcontrol.wait` and `launch_dependents` fires right after it.

The op loads from `_pdl_topk_ops.so` next to this file when a build staged it
(`build_pdl_ops`), else JIT-builds it once into the vLLM cache.
"""

import hashlib
import os

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "csrc", "pdl_topk_sigmoid.cu"
)
_PREBUILT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_pdl_topk_ops.so")
_loaded = False
# Why the op could not be built or loaded; the stock top-k runs instead.
_load_error: str | None = None


def _arch_flags(sm: str | None) -> list[str]:
    if sm is None:
        major, minor = torch.cuda.get_device_capability()
        sm = f"{major}{minor}" + ("a" if major >= 9 else "")
    return [f"-gencode=arch=compute_{sm},code=sm_{sm}"]


def _src_tag() -> str:
    with open(_SRC, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def build_pdl_ops(build_dir: str, sm: str | None = None) -> str:
    """Compile the extension into `build_dir` (for `sm`, e.g. "107a", default:
    the current device); returns the .so path. A build may stage the result
    as `_pdl_topk_ops.so` and `minimax_m3_pdl_ops.so.src` as
    `_pdl_topk_ops.so.src` next to this file (a prebuilt is used only when its
    source tag matches)."""
    from torch.utils.cpp_extension import load

    os.makedirs(build_dir, exist_ok=True)
    load(
        name="minimax_m3_pdl_ops",
        sources=[_SRC],
        build_directory=build_dir,
        extra_cuda_cflags=["-O3", "-std=c++20", *_arch_flags(sm)],
        extra_cflags=["-O3", "-std=c++20"],
        is_python_module=False,
        verbose=False,
    )
    with open(os.path.join(build_dir, "minimax_m3_pdl_ops.so.src"), "w") as f:
        f.write(_src_tag())
    return os.path.join(build_dir, "minimax_m3_pdl_ops.so")


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    tag = _src_tag()
    try:
        with open(_PREBUILT + ".src") as f:
            prebuilt_ok = f.read().strip() == tag
    except OSError:
        prebuilt_ok = False  # a prebuilt without a source tag cannot be matched
    if prebuilt_ok and os.path.exists(_PREBUILT):
        torch.ops.load_library(_PREBUILT)
    else:
        major, minor = torch.cuda.get_device_capability()
        bd = os.path.join(
            envs.VLLM_CACHE_ROOT, "minimax_m3_pdl_ops", f"{tag}-sm{major}{minor}"
        )
        # torch's build baton serializes concurrent builders (one per DP rank)
        so = build_pdl_ops(bd)
        torch.ops.load_library(so)
    _loaded = True
    logger.info_once("MiniMax-M3: PDL topk_sigmoid router kernel loaded.")


def _available() -> bool:
    """Build or load the op once; False (logged once) when it cannot be built,
    e.g. on an image without the CUDA toolkit headers."""
    global _load_error
    if _loaded:
        return True
    if _load_error is not None:
        return False
    try:
        _ensure_loaded()
    except Exception as e:  # noqa: BLE001 - keep the stock top-k without the op
        _load_error = (str(e).strip().splitlines() or [type(e).__name__])[-1]
        logger.warning(
            "MiniMax-M3 PDL router top-k is unavailable, using the stock top-k: %s",
            _load_error[-300:],
        )
        return False
    return True


def supports(gating_output: torch.Tensor, scoring_func: str) -> bool:
    from vllm.platforms import current_platform

    # the prebuilt op is sm_107a SASS only: default-on must not reach other GPUs
    return (
        current_platform.is_device_capability((10, 7))
        and scoring_func == "sigmoid"
        and gating_output.dtype == torch.float32
        and gating_output.is_contiguous()
        and gating_output.shape[-1] in (128, 256)
        and _available()
    )


def pdl_topk_sigmoid(
    gating_output: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    is_padding: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`fused_topk_bias(scoring_func="sigmoid")` through the PDL kernel copy:
    fp32 weights and int32 ids, `[M, topk]`; padded rows route to -1."""
    _ensure_loaded()
    M = gating_output.shape[0]
    dev = gating_output.device
    topk_weights = torch.empty(M, topk, dtype=torch.float32, device=dev)
    topk_ids = torch.empty(M, topk, dtype=torch.int32, device=dev)
    token_expert_indices = torch.empty(M, topk, dtype=torch.int32, device=dev)
    torch.ops.minimax_m3_pdl.topk_sigmoid(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        renormalize,
        e_score_correction_bias,
        routed_scaling_factor,
        is_padding,
    )
    return topk_weights, topk_ids
