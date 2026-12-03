# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the first two kernels of a W16 decode step in vLLM
(`step_start.cu`, `input_norm.cu`).

The original W16 step starts with its prologue (`mm3.prologue`: token gather,
embedding copy, layer 0's Gemma input norm), and the per-step device state
its layers read comes from the end of its previous step: the cycle commit
writes the committed length `control[0]`, the token sampler advances the
epoch word. In vLLM the model has embedded the step's tokens before the
executor runs, the runner has written the positions before the graph
replays, and the previous step may have been sampled by vLLM, so the
executor launches, at the head of every captured W16 step and in this order:

1. `StepStart` (`w16_step_start`): `control[0] = int32(positions[0])`, the
   position of verify row 0, and the epoch word advanced once with the token
   sampler's wrap rule (`epoch + 1`, 0 in place of `0xFFFFFFFE`);
2. `InputNorm` (`w16_input_norm`): `residual = hidden` (vLLM's embedding
   output, bit for bit) and `normed` = layer 0's Gemma input norm of it, with
   mm3_prologue's arithmetic (`_gemma_norm.h`'s cluster reduction order);
3. the layer-0 front (`attention/host.py`) on `normed`; the layer-0 receive
   (`comm/host.py`) takes `residual`.

Kernel signatures:

    w16_step_start(const long long* positions, int32_t* control,
                   uint32_t* epoch)
    w16_input_norm(const __nv_bfloat16* hidden, const float* gamma,
                   __nv_bfloat16* residual, __nv_bfloat16* normed)

Ordering (PDL). Both kernels launch with programmatic stream serialization
and wait on their grid dependency before touching any activation or state.
The attention fronts and backs read `control[0]` before their own grid
wait, so the step-start write must be complete when the layer-0 front
launches: `InputNorm` is the one full kernel in between, and it triggers its
dependents only after its own wait, which returns only after the step-start
grid completed. So the executor launches `StepStart` and `InputNorm`
back to back, then the layer-0 front; never the front directly after
`StepStart`. `InputNorm` writes its outputs after its wait, when every
earlier kernel of the stream has completed.

Both run inside the CUDA graph capture of the step (on the capture's
stream), on every rank, once per step: the epoch must advance identically on
every rank (`_buffers.TOKEN_SAMPLE_STATE`), so no rank may launch `StepStart`
eagerly on its own.

Builds. These kernels are vLLM's (not reference builds), so `kernels.json` does
not list them: `STEP_START` and `INPUT_NORM` record each build's `.cu`, shape
defines and kernel parameters, and `cubin` compiles a build through
`nvrtc.compile_build` with `nvrtc.py`'s option set for hand-written kernels
(`sm_103a`, `-std=c++17 -default-device`, the shims, this folder's headers).
NVRTC 13.1 or newer compiles them. Constructing a launcher touches no GPU;
`load()` compiles and loads its kernel for the current device and belongs in
the executor's build (outside capture), so a failure is a build failure.

Operands (per rank; every tensor preallocated, fixed addresses under capture):

=================  ==================  =======================================
operand            shape, dtype        contents
=================  ==================  =======================================
`positions`        [rows] i64          vLLM's positions (only word 0 is read)
`control`          [16] i32            `_buffers.CONTROL` (word 0 written)
`epoch`            [>= 1] i32          `_buffers.TOKEN_SAMPLE_STATE` (word 0)
`hidden`           [4, 6144] bf16      vLLM's embedding output of the step
`gamma`            [6144] f32          `1 + w` of layer 0's input_layernorm
                                       (`glue.weights.NormGains.input[0]`)
`residual_out`     [4, 6144] bf16      the residual entering layer 0
`normed_out`       [4, 6144] bf16      the layer-0 front's input
=================  ==================  =======================================
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import torch

from .. import _launch, nvrtc
from .._buffers import CONTROL_WORDS, HIDDEN, ROWS

#: `ControlWord.COMMITTED_LEN`: the control word the attention kernels
#: read (the position of verify row 0).
COMMITTED_LEN = 0
#: The token sampler's epoch wrap: word 0 takes the values 0 .. 0xFFFFFFFD.
EPOCH_WRAP = 0xFFFFFFFE
#: `_gemma_norm.h` `kNormCluster`: one 8-CTA cluster per row.
NORM_CLUSTER = 8
#: Threads of the input norm's CTAs (8 values each, 8 CTAs a row): 96.
NORM_THREADS = HIDDEN // (8 * NORM_CLUSTER)
#: One warp; thread 0 does the step start's work.
STEP_START_THREADS = 32


@dataclass(frozen=True)
class StepBuild(nvrtc.KernelBuild):
    """One NVRTC build of this folder: a `.cu` under the W16 root, its shape
    `#define`s and its kernel's parameter names in signature order."""

    file: str
    defines: tuple[str, ...]
    symbol: str
    parameters: tuple[str, ...]

    @property
    def spec(self) -> dict:
        """The build in `kernels.json`'s form, as far as
        `nvrtc.KernelBuild.options` reads it: hand-written, no extra nvcc
        options."""
        return {
            "file": self.file,
            "compiler": "hand-written",
            "defines": list(self.defines),
            "nvcc_options": [],
            "kernel_symbols": [self.symbol],
        }

    def source(self) -> str:
        """Shape defines + the `.cu` file (`nvrtc.KernelBuild.source`'s form;
        no pinned hash: these sources are not the reference build's)."""
        defines = "".join(f"{d}\n" for d in self.defines)
        return defines + (nvrtc.ROOT / self.file).read_text()


STEP_START = StepBuild(
    name="step/step_start",
    file="step/step_start.cu",
    defines=(f"#define MM3_CW_COMMITTED_LEN {COMMITTED_LEN}",),
    symbol="w16_step_start",
    parameters=("positions", "control", "epoch"),
)
INPUT_NORM = StepBuild(
    name="step/input_norm",
    file="step/input_norm.cu",
    defines=(f"#define MM3_HIDDEN {HIDDEN}",),
    symbol="w16_input_norm",
    parameters=("hidden", "gamma", "residual", "normed"),
)
BUILDS: tuple[StepBuild, ...] = (STEP_START, INPUT_NORM)

_lock = threading.Lock()
_cubins: dict[str, bytes] = {}
_kernels: dict[str, StepKernel] = {}


def cubin(build: StepBuild) -> bytes:
    """The build's cubin, compiled with NVRTC once per process; raises
    `nvrtc.CompileError` with NVRTC's log."""
    with _lock:
        if build.name not in _cubins:
            _cubins[build.name] = nvrtc.compile_build(build)
        return _cubins[build.name]


class StepKernel:
    """A step build's kernel function, compiled and loaded into the current
    device's CUDA context by `load` (or on first use), once per device.
    `_launch.launch` takes it as it takes a `_launch.KernelHandle`
    (`function`, `symbol`)."""

    def __init__(self, build: StepBuild) -> None:
        self.build = build
        self.symbol = build.symbol
        self._loaded: dict[int, tuple[object, object]] = {}

    @property
    def function(self):
        device = torch.accelerator.current_device_index()
        if device not in self._loaded:
            code = cubin(self.build)
            with _lock:
                if device not in self._loaded:
                    self._loaded[device] = nvrtc.load_function(code, self.symbol)
        return self._loaded[device][1]

    def load(self) -> None:
        """Compile (NVRTC) and load the kernel for the current device. Call
        it at build, outside CUDA graph capture: raises `nvrtc.CompileError`
        or `RuntimeError` there instead of at the first launch."""
        self.function  # noqa: B018


def kernel(build: StepBuild) -> StepKernel:
    """The process's handle of `build` (nothing is compiled or loaded until
    its first launch)."""
    with _lock:
        if build.name not in _kernels:
            _kernels[build.name] = StepKernel(build)
        return _kernels[build.name]


def _check(
    t: torch.Tensor, name: str, shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    """Operand check: rank, extents (-1: any), dtype, contiguous,
    16-byte aligned."""
    extents_ok = t.dim() == len(shape) and all(
        e < 0 or t.shape[i] == e for i, e in enumerate(shape)
    )
    if not extents_ok or t.dtype != dtype:
        raise ValueError(
            f"{name}: {t.dtype} {tuple(t.shape)}, expected {dtype} {shape} "
            "(-1: any extent)"
        )
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if t.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned")


def _disjoint(named: dict[str, torch.Tensor]) -> None:
    """No two of the tensors share a byte."""
    spans = sorted(
        (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size(), name)
        for name, t in named.items()
    )
    for (_, end, a), (start, _, b) in zip(spans, spans[1:]):
        if start < end:
            raise ValueError(f"{a} and {b} overlap")


def _arguments(build: StepBuild, **named: torch.Tensor) -> list[_launch.Arg]:
    """Pointer arguments, which must name exactly the kernel's parameters in
    signature order."""
    if tuple(named) != build.parameters:
        raise RuntimeError(
            f"{build.name}: arguments {tuple(named)} do not match the kernel's "
            f"parameters {build.parameters}"
        )
    return [_launch.ptr(t) for t in named.values()]


class StepStart:
    """`w16_step_start` bound to this rank's control words and epoch word.

    `control` is int32 [16] (`_buffers.CONTROL`, word 0 written); `epoch` is
    the int32 state whose word 0 is the epoch (`_buffers.TOKEN_SAMPLE_STATE`,
    the same tensor the routed backs take as `Epoch`), zeroed once at
    allocation and never reset per request.
    """

    def __init__(self, control: torch.Tensor, epoch: torch.Tensor) -> None:
        _check(control, "control", (CONTROL_WORDS,), torch.int32)
        _check(epoch, "epoch", (-1,), torch.int32)
        if epoch.shape[0] < 1:
            raise ValueError("epoch needs word 0 (the shared epoch)")
        _disjoint({"control": control, "epoch": epoch})
        self.control = control
        self.epoch = epoch
        self._kernel = kernel(STEP_START)

    def load(self) -> StepStart:
        """Compile and load the kernel now (at build, outside capture)."""
        self._kernel.load()
        return self

    def launch(
        self, positions: torch.Tensor, stream: torch.cuda.Stream | None = None
    ) -> None:
        """Write `control[0] = int32(positions[0])` and advance the epoch
        once, on `stream` (default: the current stream). `positions` is
        vLLM's int64 positions of the step's rows (the runner's persistent
        buffer); only its first element is read, at run time."""
        if positions.dtype != torch.int64 or positions.dim() != 1:
            raise ValueError(
                f"positions: {positions.dtype} {tuple(positions.shape)}, "
                "expected int64 [rows]"
            )
        if positions.shape[0] < 1 or positions.data_ptr() % 8:
            raise ValueError("positions must hold an 8-byte aligned row 0")
        _launch.launch(
            self._kernel,
            grid=1,
            block=STEP_START_THREADS,
            args=_arguments(
                STEP_START,
                positions=positions,
                control=self.control,
                epoch=self.epoch,
            ),
            pdl=True,
            stream=stream,
        )


class InputNorm:
    """`w16_input_norm` bound to layer 0's input-norm gain: `gamma` fp32
    [6144], `1 + w` of layer 0's `input_layernorm`
    (`glue.weights.NormGains.input[0]`, extern `norm.0.input`)."""

    def __init__(self, gamma: torch.Tensor) -> None:
        _check(gamma, "gamma", (HIDDEN,), torch.float32)
        self.gamma = gamma
        self._kernel = kernel(INPUT_NORM)

    def load(self) -> InputNorm:
        """Compile and load the kernel now (at build, outside capture)."""
        self._kernel.load()
        return self

    def launch(
        self,
        hidden: torch.Tensor,
        normed_out: torch.Tensor,
        residual_out: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """`residual_out = hidden` and `normed_out` = layer 0's Gemma input
        norm of it, on `stream` (default: the current stream). All three are
        bf16 [4, 6144], contiguous, 16-byte aligned and disjoint; `hidden` is
        vLLM's embedding output of the step's rows."""
        rows = {
            "hidden": hidden,
            "normed_out": normed_out,
            "residual_out": residual_out,
        }
        for name, t in rows.items():
            _check(t, name, (ROWS, HIDDEN), torch.bfloat16)
        _disjoint(rows)
        _launch.launch(
            self._kernel,
            grid=(NORM_CLUSTER, ROWS, 1),
            block=NORM_THREADS,
            args=_arguments(
                INPUT_NORM,
                hidden=hidden,
                gamma=self.gamma,
                residual=residual_out,
                normed=normed_out,
            ),
            cluster=(NORM_CLUSTER, 1, 1),
            pdl=True,
            stream=stream,
        )


__all__ = [
    "BUILDS",
    "COMMITTED_LEN",
    "EPOCH_WRAP",
    "INPUT_NORM",
    "InputNorm",
    "STEP_START",
    "StepBuild",
    "StepKernel",
    "StepStart",
    "cubin",
    "kernel",
]
