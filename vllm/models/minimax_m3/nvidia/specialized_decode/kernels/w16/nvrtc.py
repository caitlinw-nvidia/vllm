# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile and load the W16 kernels with NVRTC.

`kernels.json` lists the builds by name (`<type>/<kernel>`, e.g.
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

The NVRTC that compiles is the library a call names
(`compile_build(..., libnvrtc=...)`), else `nvrtc_library()` for every compile
that names none (`_launch.cubin`'s included): the one `use_nvrtc(path)` named,
else the one the `W16_NVRTC_LIB` environment variable names (the deployment's
knob), each loaded by that path, else the one `cuda.bindings` loads.
`cuda.bindings` takes an NVRTC already loaded in the process, or a CUDA wheel's
such as PyTorch's, before the toolkit's, and it can be older.
`select_nvrtc(MIN_NVRTC_VERSION)` runs before any build: it reads the version
(`nvrtcVersion`) of the NVRTC compiles would load, keeps a named library, and
replaces an older `cuda.bindings` NVRTC with the CUDA toolkit's
(`cuda_toolkit_dir()`, whose headers the builds include) when that one is new
enough. An NVRTC that is still too old fails there, with an error naming what
it read and the knob, instead of as a ptxas error in one build.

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
#: The oldest NVRTC that compiles every build: 13.4, the official's toolkit.
#: The two `vllm_ik` fronts need it (PTX QMUL4), and NVRTC 13.1's ptxas already
#: rejects the `attention/back*` builds' `cvt` forms.
MIN_NVRTC_VERSION = (13, 4)
#: The environment variable naming the NVRTC library the compiles load (a path,
#: or a name `dlopen` resolves), e.g. a CUDA 13.4 toolkit's
#: `lib64/libnvrtc.so.13`: the deployment's knob, read by `nvrtc_library`.
NVRTC_LIBRARY_ENV = "W16_NVRTC_LIB"
# The library compiles load without `cuda.bindings`.
_FALLBACK_LIBRARY = "libnvrtc.so"
# The NVRTC `use_nvrtc` named; None: `NVRTC_LIBRARY_ENV`'s, else the one
# `cuda.bindings` loads.
_library: str | None = None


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
    def served_sha256(self) -> str | None:
        """SHA-256 of the cubin the M3.1 W16 c16 official loaded; None for a
        build it did not launch (the paged `vllm_*` attention builds, whose
        `mullm_build` records μLLM's own cubin instead)."""
        return self.spec.get("served_device_sha256")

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
        extra = [o for o in self.spec["nvcc_options"] if o not in _DROPPED_NVCC_OPTIONS]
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


def cuda_toolkit_dir() -> Path:
    """The CUDA toolkit the builds compile against: `CUDA_HOME`, then
    `CUDA_PATH` (the first with `include/cuda.h`), then `/usr/local/cuda`.

    NVRTC reads its headers (`cuda_include_dir`), and `select_nvrtc` falls back
    to its NVRTC.
    """
    for base in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if base and (Path(base) / "include" / "cuda.h").is_file():
            return Path(base)
    return Path("/usr/local/cuda")


def cuda_include_dir() -> Path:
    """The CUDA toolkit include directory (`cuda.h`, `cccl/`) NVRTC reads:
    `cuda_toolkit_dir()`'s."""
    return cuda_toolkit_dir() / "include"


class CompileError(RuntimeError):
    pass


class NvrtcError(CompileError):
    """No NVRTC loads, or the one the compile path loads is too old."""


def use_nvrtc(libnvrtc: str | os.PathLike[str] | None) -> None:
    """Compile every later build whose caller names no NVRTC with this library
    (a path, or a name `dlopen` resolves) instead of the one `W16_NVRTC_LIB`
    names or `cuda.bindings` loads; None goes back to those."""
    global _library
    _library = None if libnvrtc is None else os.fspath(libnvrtc)


def nvrtc_library() -> str | None:
    """The NVRTC library a compile that names none loads: the one `use_nvrtc`
    named, else the one the `W16_NVRTC_LIB` environment variable names, else
    None (the one `cuda.bindings` loads)."""
    if _library is not None:
        return _library
    return os.environ.get(NVRTC_LIBRARY_ENV) or None


def nvrtc_version(libnvrtc: str | os.PathLike[str] | None = None) -> tuple[int, int]:
    """`(major, minor)` of the NVRTC `compile_build` compiles with when given
    `libnvrtc` (default: `nvrtc_library()`), read with `nvrtcVersion` from that
    library itself."""
    lib = _resolve(libnvrtc)
    if lib is None:
        bindings = _bindings()
        if bindings is not None:
            try:
                err, major, minor = bindings.nvrtcVersion()
            except Exception as error:  # cuda.bindings found no NVRTC to load
                raise NvrtcError(f"cuda.bindings loads no NVRTC: {error}") from error
            if err != bindings.nvrtcResult.NVRTC_SUCCESS:
                raise NvrtcError(f"nvrtcVersion failed: {err}")
            return int(major), int(minor)
        lib = _FALLBACK_LIBRARY
    major, minor = ctypes.c_int(), ctypes.c_int()
    rc = _open(lib).nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    if rc:
        raise NvrtcError(f"{lib}: nvrtcVersion failed ({rc})")
    return major.value, minor.value


def require_nvrtc(
    min_version: tuple[int, int],
    libnvrtc: str | os.PathLike[str] | None = None,
) -> tuple[int, int]:
    """Check, before compiling, that the NVRTC the compile path loads (as
    `nvrtc_version` reads it) is at least `min_version`, e.g.
    `MIN_NVRTC_VERSION`, and return its `(major, minor)`; `select_nvrtc` may
    also choose another library.

    Raises `NvrtcError` if no NVRTC loads, or if it is older: the error names
    the library and how to name another (`W16_NVRTC_LIB`).
    """
    lib = _resolve(libnvrtc)
    version = nvrtc_version(lib)
    needed = tuple(min_version)
    if version >= needed:
        return version
    raise NvrtcError(_too_old(needed, f"{_describe(lib)} is {_dotted(version)}"))


def select_nvrtc(min_version: tuple[int, int]) -> tuple[int, int]:
    """Choose the NVRTC every later compile that names none loads, for builds
    that need `min_version` (e.g. `MIN_NVRTC_VERSION`), and return its
    `(major, minor)`. Call it before compiling.

    A library `nvrtc_library()` names (`use_nvrtc`, `W16_NVRTC_LIB`) is kept
    and must be new enough. Otherwise the one `cuda.bindings` loads is kept if
    it is new enough; if it is older or none loads, the CUDA toolkit's
    `lib64/libnvrtc.so.<major>` (`cuda_toolkit_dir()`) is named with
    `use_nvrtc` if that one is new enough.

    Raises:
        NvrtcError: No NVRTC it may choose is `min_version` or newer; the error
            names what it read and `W16_NVRTC_LIB`.

    """
    needed = tuple(min_version)
    if nvrtc_library() is not None:
        return require_nvrtc(needed)
    toolkit = cuda_toolkit_dir() / "lib64" / f"libnvrtc.so.{needed[0]}"
    found: list[str] = []
    for lib in (None, toolkit):
        if lib is not None and not lib.is_file():
            found.append(f"there is no {lib}")
            continue
        try:
            version = nvrtc_version(lib)
        except NvrtcError as error:
            found.append(str(error))
            continue
        if version >= needed:
            if lib is not None:
                use_nvrtc(lib)
            return version
        found.append(f"{_describe(lib)} is {_dotted(version)}")
    raise NvrtcError(_too_old(needed, ", and ".join(found)))


def compile_build(
    build: KernelBuild,
    cuda_include: Path | None = None,
    libnvrtc: str | os.PathLike[str] | None = None,
) -> bytes:
    """Compile one build to a cubin; raises `CompileError` with NVRTC's log.

    `libnvrtc` names the NVRTC library to compile with (default:
    `nvrtc_library()`, else the one `cuda.bindings` loads).
    """
    lib = _resolve(libnvrtc)
    name = build.name.replace("/", "__") + ".cu"
    cubin, log = _nvrtc_compile(build.source(), name, build.options(cuda_include), lib)
    if cubin is None:
        try:
            compiler = "NVRTC {}.{}".format(*nvrtc_version(lib))
        except NvrtcError:
            compiler = "NVRTC of unknown version"
        raise CompileError(f"{build.name} ({compiler}):\n{log[-4000:]}")
    return cubin


def matches_served(build: KernelBuild, cubin: bytes) -> bool:
    """Whether `cubin` is the cubin the official loaded, byte for byte; False
    for a build the official did not launch (`served_sha256` None)."""
    served = build.served_sha256
    return served is not None and hashlib.sha256(cubin).hexdigest() == served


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


def _resolve(libnvrtc: str | os.PathLike[str] | None) -> str | None:
    return nvrtc_library() if libnvrtc is None else os.fspath(libnvrtc)


def _describe(lib: str | os.PathLike[str] | None) -> str:
    """The NVRTC `nvrtc_version(lib)` reads, for an error message."""
    if lib is not None:
        return f"NVRTC library {os.fspath(lib)!r}"
    if _bindings() is not None:
        return "the NVRTC cuda.bindings loads"
    return f"NVRTC library {_FALLBACK_LIBRARY!r}"


def _too_old(needed: tuple[int, ...], found: str) -> str:
    mapped = ", ".join(_mapped_nvrtc()) or "none found"
    return (
        f"The W16 kernels need NVRTC {_dotted(needed)} or newer, but {found} "
        f"(libnvrtc mapped in this process: {mapped}). Name one with "
        f"{NVRTC_LIBRARY_ENV}=<path> on every rank, e.g. a CUDA "
        f"{_dotted(needed)}+ toolkit's lib64/libnvrtc.so.{needed[0]}."
    )


def _bindings():
    """`cuda.bindings.nvrtc`, or None without `cuda.bindings`."""
    try:
        from cuda.bindings import nvrtc
    except ImportError:
        return None
    return nvrtc


def _open(lib: str):
    try:
        return ctypes.CDLL(lib)
    except OSError as error:
        raise NvrtcError(f"cannot load NVRTC library {lib!r}: {error}") from error


def _mapped_nvrtc() -> list[str]:
    """The `libnvrtc.so*` files mapped in this process (Linux), sorted."""
    try:
        with open("/proc/self/maps") as maps:
            paths = {line.split()[-1] for line in maps if "/libnvrtc.so" in line}
    except OSError:
        return []
    return sorted(paths)


def _dotted(version: tuple[int, ...]) -> str:
    return ".".join(str(v) for v in version)


def _nvrtc_compile(
    source: str, name: str, options: list[str], libnvrtc: str | None
) -> tuple[bytes | None, str]:
    opts = [o.encode() for o in options]
    if libnvrtc is None:
        nvrtc = _bindings()
        if nvrtc is None:
            libnvrtc = _FALLBACK_LIBRARY
        else:
            _, prog = nvrtc.nvrtcCreateProgram(
                source.encode(), name.encode(), 0, [], []
            )
            try:
                res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
                # NVRTC writes into the buffers it is given: mutable ones. An empty
                # log is 1 byte, and `b" " * 1` is CPython's shared `b" "`, which
                # the write would corrupt for the whole process.
                _, size = nvrtc.nvrtcGetProgramLogSize(prog)
                log = bytearray(size)
                nvrtc.nvrtcGetProgramLog(prog, log)
                text = log.rstrip(b"\0 ").decode(errors="replace")
                if res[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                    return None, text
                _, size = nvrtc.nvrtcGetCUBINSize(prog)
                cubin = bytearray(size)
                nvrtc.nvrtcGetCUBIN(prog, cubin)
                return bytes(cubin), text
            finally:
                nvrtc.nvrtcDestroyProgram(prog)
    lib, prog = _open(libnvrtc), ctypes.c_void_p()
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
