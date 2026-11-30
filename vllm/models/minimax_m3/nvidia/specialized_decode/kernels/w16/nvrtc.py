# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile and load the W16 kernels with NVRTC.

`kernels.json` lists the 24 builds by name (`<type>/<kernel>`, e.g.
`attention/front_msa`, `gemv/mxfp8_gemv_n1536_k6144`). A build is its `.cu`
file under the type folder plus, for the hand-written kernels, the shape
`#define`s placed in front of it (one `.cu` can serve several builds: the four
MXFP8 GEMV shapes share `gemv/mxfp8_gemv.cu`). Each compiles for `sm_103a`
with one of two option sets:

- Cake-generated: Cake's own NVRTC options, `-std=c++17 -default-device
  --device-int128`, the CUDA include paths and the build's Cake options from
  `launch.toolchain.compile_options` (the two comm receive kernels'
  `--fmad=false`: without it NVRTC fuses their multiply-adds, which changes
  rounding).
- Hand-written (built with nvcc in μLLM): `-std=c++17 -default-device`, the
  `shim/` headers (`<cstdint>`, `<stdint.h>`, `<stdlib.h>`: NVRTC has no host C
  library) with `shim/mullm_nvrtc_prelude.h` pre-included (`INFINITY`, `NAN`),
  this folder as the include root (`_lamport.h`, `gemv/mx.h`, ...), and the
  build's nvcc options minus `-lineinfo` (line tables only).

This module imports nothing from vLLM, so it can be loaded by path to check
the builds without importing vLLM.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCH = "sm_103a"
CAKE_OPTIONS = ("-std=c++17", "-default-device", "--device-int128")
_DROPPED_NVCC_OPTIONS = ("-lineinfo", "-std=c++17")


@cache
def registry() -> dict:
    return json.loads((ROOT / "kernels.json").read_text())


@dataclass(frozen=True)
class KernelBuild:
    """One build of `kernels.json`, e.g. `attention/front_msa`."""

    name: str

    @property
    def spec(self) -> dict:
        return registry()["builds"][self.name]

    @property
    def is_cake(self) -> bool:
        return self.spec["compiler"] == "cake"

    @property
    def symbols(self) -> list[str]:
        return self.spec["kernel_symbols"]

    @property
    def served_sha256(self) -> str:
        """SHA-256 of the cubin the M3.1 W16 c16 official loaded."""
        return self.spec["served_device_sha256"]

    def source(self) -> str:
        """Shape defines + the `.cu` file: the source μLLM compiled, with its
        `#include` lines pointing at this folder's headers."""
        defines = "".join(f"{d}\n" for d in self.spec["defines"])
        text = defines + (ROOT / self.spec["file"]).read_text()
        if hashlib.sha256(text.encode()).hexdigest() != self.spec["source_sha256"]:
            raise RuntimeError(f"{self.name}: source does not match kernels.json")
        return text

    def options(self, cuda_include: Path | None = None) -> list[str]:
        inc = cuda_include or cuda_include_dir()
        cuda = [f"-I{inc}", f"-I{inc / 'cccl'}"]
        if self.is_cake:
            extra = self.spec["launch"]["toolchain"].get("compile_options") or []
            return [f"--gpu-architecture={ARCH}", *CAKE_OPTIONS, *cuda, *extra]
        shim = ROOT / "shim"
        extra = [
            o for o in self.spec["nvcc_options"] if o not in _DROPPED_NVCC_OPTIONS
        ]
        return [
            f"--gpu-architecture={ARCH}",
            "-std=c++17",
            "-default-device",
            f"-I{shim}",
            f"--pre-include={shim / 'mullm_nvrtc_prelude.h'}",
            f"-I{ROOT}",
            *cuda,
            *extra,
        ]


def builds() -> list[KernelBuild]:
    """Every build of `kernels.json`, sorted by name."""
    return [KernelBuild(name) for name in registry()["builds"]]


def cuda_include_dir() -> Path:
    """The CUDA toolkit include directory (`cuda.h`, `cccl/`) NVRTC reads.

    `CUDA_HOME`, then `CUDA_PATH`, then `/usr/local/cuda`.
    """
    for base in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if base and (Path(base) / "include" / "cuda.h").is_file():
            return Path(base) / "include"
    return Path("/usr/local/cuda/include")


class CompileError(RuntimeError):
    pass


def compile_build(
    build: KernelBuild,
    cuda_include: Path | None = None,
    libnvrtc: str | None = None,
) -> bytes:
    """Compile one build to a cubin; raises `CompileError` with NVRTC's log."""
    name = build.name.replace("/", "__") + ".cu"
    cubin, log = _nvrtc_compile(
        build.source(), name, build.options(cuda_include), libnvrtc
    )
    if cubin is None:
        raise CompileError(f"{build.name}:\n{log[-4000:]}")
    return cubin


def matches_served(build: KernelBuild, cubin: bytes) -> bool:
    return hashlib.sha256(cubin).hexdigest() == build.served_sha256


def load_function(cubin: bytes, symbol: str):
    """Load a cubin into the current CUDA context and return the kernel handle.

    Returns `(module, function)`; keep `module` alive while the function is used.
    """
    from cuda.bindings import driver as cu

    err, module = cu.cuModuleLoadData(cubin)
    _check(cu, err, "cuModuleLoadData")
    err, function = cu.cuModuleGetFunction(module, symbol.encode())
    _check(cu, err, f"cuModuleGetFunction({symbol})")
    return module, function


def _check(cu, err, what: str) -> None:
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{what} failed: {err}")


def _nvrtc_compile(
    source: str, name: str, options: list[str], libnvrtc: str | None
) -> tuple[bytes | None, str]:
    opts = [o.encode() for o in options]
    if libnvrtc is None:
        try:
            from cuda.bindings import nvrtc
        except ImportError:
            libnvrtc = "libnvrtc.so"
        else:
            _, prog = nvrtc.nvrtcCreateProgram(
                source.encode(), name.encode(), 0, [], []
            )
            try:
                res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
                _, size = nvrtc.nvrtcGetProgramLogSize(prog)
                log = b" " * size
                nvrtc.nvrtcGetProgramLog(prog, log)
                text = log.rstrip(b"\0 ").decode(errors="replace")
                if res[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                    return None, text
                _, size = nvrtc.nvrtcGetCUBINSize(prog)
                cubin = b" " * size
                nvrtc.nvrtcGetCUBIN(prog, cubin)
                return bytes(cubin), text
            finally:
                nvrtc.nvrtcDestroyProgram(prog)
    lib, prog = ctypes.CDLL(libnvrtc), ctypes.c_void_p()
    if lib.nvrtcCreateProgram(
        ctypes.byref(prog), source.encode(), name.encode(), 0, None, None
    ):
        return None, "nvrtcCreateProgram failed"
    try:
        argv = (ctypes.c_char_p * len(opts))(*opts)
        rc = lib.nvrtcCompileProgram(prog, len(opts), argv)
        size = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(prog, log)
        text = log.value.decode(errors="replace")
        if rc:
            return None, text
        lib.nvrtcGetCUBINSize(prog, ctypes.byref(size))
        cubin = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetCUBIN(prog, cubin)
        return cubin.raw, text
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
