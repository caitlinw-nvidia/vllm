# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load a W16 kernel build onto the GPU and launch it from Python.

Every W16 kernel is a plain CUDA kernel in an NVRTC cubin (`nvrtc.py`). This
module holds what each kernel folder's `host.py` shares:

- `KernelHandle`: one build's kernel function in the current CUDA context,
  compiled once per process and build, with its dynamic shared memory opted in;
- `launch`: `cuLaunchKernelEx` on the current torch stream with an optional
  thread-block cluster and programmatic dependent launch (every W16 kernel
  waits on `griddepcontrol.wait`, so PDL is on by default), legal inside CUDA
  graph capture;
- `Arg` builders for by-value parameters (pointers, 32/64-bit scalars,
  `CUtensorMap`s) and `encode_tiled_u8` for the TMA maps several kernels take.

Arguments are passed in the kernel's own parameter order; each `host.py`
states that order next to the kernel signature it mirrors.
"""

from __future__ import annotations

import ctypes
import threading
from dataclasses import dataclass
from functools import cached_property

import torch

from . import nvrtc

_lock = threading.Lock()
_cubins: dict[str, bytes] = {}
_handles: dict[tuple[str, str, int], KernelHandle] = {}


def _cu():
    from cuda.bindings import driver

    return driver


def _check(result, what: str):
    cu = _cu()
    err, *rest = result if isinstance(result, tuple) else (result,)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{what} failed: {err}")
    if not rest:
        return None
    return rest[0] if len(rest) == 1 else tuple(rest)


def cubin(build: str) -> bytes:
    """The build's cubin, compiled with NVRTC once per process."""
    with _lock:
        if build not in _cubins:
            _cubins[build] = nvrtc.compile_build(nvrtc.KernelBuild(build))
        return _cubins[build]


def defines(build: str) -> dict[str, int]:
    """The build's integer shape `#define`s (`kernels.json`); others are skipped."""
    out = {}
    for line in nvrtc.KernelBuild(build).spec["defines"]:
        _, name, value = line.split(None, 2)
        try:
            out[name] = int(value, 0)
        except ValueError:  # e.g. lm_head's MM3_KEY_ROUNDING fp32
            continue
    return out


@dataclass
class KernelHandle:
    """One kernel function of a build, loaded into the current CUDA context."""

    build: str
    symbol: str
    shared_memory_bytes: int = 0

    @cached_property
    def _loaded(self):
        cu = _cu()
        module = _check(cu.cuModuleLoadData(cubin(self.build)), "cuModuleLoadData")
        function = _check(
            cu.cuModuleGetFunction(module, self.symbol.encode()),
            f"cuModuleGetFunction({self.symbol})",
        )
        if self.shared_memory_bytes > 48 * 1024:
            attr = cu.CUfunction_attribute
            _check(
                cu.cuFuncSetAttribute(
                    function,
                    attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    self.shared_memory_bytes,
                ),
                "cuFuncSetAttribute(max dynamic shared memory)",
            )
        return module, function

    @property
    def function(self):
        return self._loaded[1]


def kernel(build: str, symbol: str, shared_memory_bytes: int = 0) -> KernelHandle:
    """The cached handle of `symbol` in `build` for the current device."""
    key = (build, symbol, torch.accelerator.current_device_index())
    with _lock:
        if key not in _handles:
            _handles[key] = KernelHandle(build, symbol, shared_memory_bytes)
        return _handles[key]


# ----------------------------------------------------------------------------- args
class Arg:
    """One by-value kernel parameter: a ctypes object whose bytes are passed."""

    __slots__ = ("storage",)

    def __init__(self, storage) -> None:
        self.storage = storage

    @property
    def address(self) -> int:
        return ctypes.addressof(self.storage)


def ptr(t: torch.Tensor | int | None) -> Arg:
    """A device pointer parameter (a tensor's data pointer, an int, or null)."""
    if t is None:
        return Arg(ctypes.c_uint64(0))
    return Arg(ctypes.c_uint64(t if isinstance(t, int) else t.data_ptr()))


def i32(v: int) -> Arg:
    return Arg(ctypes.c_int32(v))


def u32(v: int) -> Arg:
    return Arg(ctypes.c_uint32(v))


def i64(v: int) -> Arg:
    return Arg(ctypes.c_int64(v))


def u64(v: int) -> Arg:
    return Arg(ctypes.c_uint64(v))


def f32(v: float) -> Arg:
    return Arg(ctypes.c_float(v))


def raw(data: bytes, align: int = 64) -> Arg:
    """An opaque by-value struct (e.g. a `CUtensorMap`, 128 bytes, 64-aligned)."""
    buf = (ctypes.c_uint8 * (len(data) + align))()
    off = (-ctypes.addressof(buf)) % align
    view = (ctypes.c_uint8 * len(data)).from_buffer(buf, off)
    ctypes.memmove(view, data, len(data))
    view._keepalive = buf  # type: ignore[attr-defined]
    return Arg(view)


def u64_array(values) -> Arg:
    """A by-value array of 64-bit words (e.g. a per-rank peer base table)."""
    vals = list(values)
    return Arg((ctypes.c_uint64 * len(vals))(*vals))


def encode_tiled_u8(
    base: int,
    dims: list[int],
    strides: list[int],
    box: list[int],
    swizzle_128b: bool = False,
) -> Arg:
    """A uint8 TMA map (innermost dimension first), as the reference build
    encodes it: element strides 1, no interleave, L2 promotion 256 B, no OOB fill.
    `strides` are the byte strides of dimensions 1.. (len(dims) - 1)."""
    cu = _cu()
    rank = len(dims)
    swz = cu.CUtensorMapSwizzle
    tmap = _check(
        cu.cuTensorMapEncodeTiled(
            cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
            rank,
            base,
            [cu.cuuint64_t(d) for d in dims],
            [cu.cuuint64_t(s) for s in strides],
            [cu.cuuint32_t(b) for b in box],
            [cu.cuuint32_t(1)] * rank,
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            swz.CU_TENSOR_MAP_SWIZZLE_128B
            if swizzle_128b
            else swz.CU_TENSOR_MAP_SWIZZLE_NONE,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        ),
        "cuTensorMapEncodeTiled",
    )
    return raw(bytes((ctypes.c_uint8 * 128).from_address(tmap.getPtr())))


def null_tensor_map() -> Arg:
    return raw(bytes(128))


# ----------------------------------------------------------------------------- launch
def launch(
    handle: KernelHandle,
    grid: tuple[int, int, int] | int,
    block: tuple[int, int, int] | int,
    args: list[Arg],
    shared_memory_bytes: int = 0,
    cluster: tuple[int, int, int] | int | None = None,
    pdl: bool = True,
    stream: torch.cuda.Stream | None = None,
) -> None:
    """Launch `handle` on `stream` (default: the current torch stream)."""
    cu = _cu()
    g = (grid, 1, 1) if isinstance(grid, int) else grid
    b = (block, 1, 1) if isinstance(block, int) else block
    s = stream or torch.cuda.current_stream()

    config = cu.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = g
    config.blockDimX, config.blockDimY, config.blockDimZ = b
    config.sharedMemBytes = shared_memory_bytes
    config.hStream = cu.CUstream(s.cuda_stream)
    attrs = []
    if cluster is not None:
        c = (cluster, 1, 1) if isinstance(cluster, int) else cluster
        a = cu.CUlaunchAttribute()
        a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = c
        attrs.append(a)
    if pdl:
        ids = cu.CUlaunchAttributeID
        a = cu.CUlaunchAttribute()
        a.id = ids.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a.value.programmaticStreamSerializationAllowed = 1
        attrs.append(a)
    config.attrs = attrs
    config.numAttrs = len(attrs)

    pointers = (ctypes.c_void_p * max(1, len(args)))(*[a.address for a in args])
    _check(
        cu.cuLaunchKernelEx(config, handle.function, ctypes.addressof(pointers), 0),
        f"cuLaunchKernelEx({handle.symbol})",
    )


__all__ = [
    "Arg",
    "KernelHandle",
    "cubin",
    "defines",
    "encode_tiled_u8",
    "f32",
    "i32",
    "i64",
    "kernel",
    "launch",
    "null_tensor_map",
    "ptr",
    "raw",
    "u32",
    "u64",
    "u64_array",
]
