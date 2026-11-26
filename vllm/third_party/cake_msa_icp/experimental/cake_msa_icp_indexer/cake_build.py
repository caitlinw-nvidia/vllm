"""Library loader of the vendored Cake MSA ICP indexer package: NVRTC + a host C++ compiler, no nvcc.

Replaces FlashInfer's ``cake_build.py`` (which compiles ``csrc/*_kernel.cu`` + ``*_binding.cu`` with nvcc through
FlashInfer's JIT). Each library ``<library>_<arch>`` ships as ``programs/<library>_<arch>/``:

- ``kernel.cu``   the device translation unit (rye.cuda.generate_kernel),
- ``launcher.cc`` the tvm-ffi host launcher (rye.cuda.generate_host_launcher): driver API only, the cubin embedded,
- ``meta.json``   the full NVRTC options, the cubin symbol name.

Build: kernel.cu --NVRTC--> cubin; launcher.cc + the cubin (``.incbin``) --c++--> .so; ``tvm_ffi.load_module``.
The cache key covers sources, options, arch, NVRTC and tvm-ffi versions and is computed before compiling, so a warm
start compiles nothing. A file lock serializes builds of one library across processes (ranks).

Same public surface the registry uses: :func:`library_path`, :func:`load_library`, :func:`jit_specs`, plus
:func:`prebuilt_path` and :func:`build_all`.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import fcntl
import functools
import hashlib
import json
import os
import pathlib
from typing import Any

_PACKAGE = pathlib.Path(__file__).parent
_PROGRAMS = _PACKAGE / "programs"

# The launcher exports ``__tvm_ffi_launch``; the registry's records call ``ffi_entry`` = ``run`` (the nvcc
# binding's name). Export the same function under both names rather than editing the records.
_RUN_ALIAS = (
    "\n// The registry records name the entry `run`.\n"
    'extern "C" TVM_FFI_DLL_EXPORT int __tvm_ffi_run(void*, const TVMFFIAny* args, int32_t num_args, '
    "TVMFFIAny* result) { return CallFfi(Launch, args, num_args, result); }\n"
)


def _cache_root() -> pathlib.Path:
    """``$VLLM_CACHE_ROOT/cake_msa_icp`` (vLLM's cache directory)."""
    from vllm import envs

    return pathlib.Path(envs.VLLM_CACHE_ROOT) / "cake_msa_icp"


def _dir(name: str) -> pathlib.Path:
    d = _PROGRAMS / name
    if not (d / "meta.json").is_file():
        raise KeyError(f"{name!r} is not a library of {_PROGRAMS}")
    return d


@functools.cache
def _nvrtc_version() -> str:
    from cuda.bindings import nvrtc

    err, major, minor = nvrtc.nvrtcVersion()
    return f"{major}.{minor}"


@functools.cache
def _include_dirs() -> tuple[str, ...]:
    import cuda.pathfinder as pf

    out = []
    for comp in ("cudart", "cccl"):
        d = pf.find_nvidia_header_directory(comp)
        if d is None:
            raise RuntimeError(f"cake_msa_icp: no CUDA {comp} headers found (install nvidia-cuda-runtime / -cccl)")
        out.append(d)
    return tuple(out)


@functools.cache
def _libcuda() -> str:
    import cuda.pathfinder as pf

    return pf.load_nvidia_dynamic_lib("cuda").abs_path


def _check(res, what):
    from cuda.bindings import nvrtc

    err, *rest = res if isinstance(res, tuple) else (res,)
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"NVRTC {what}: {err}")
    return rest[0] if len(rest) == 1 else rest


def _nvrtc(src: str, name: str, arch: str, options: list[str]) -> tuple[bytes, str]:
    from cuda.bindings import nvrtc

    opts = [f"--gpu-architecture={arch}", *options, *(f"-I{d}" for d in _include_dirs())]
    prog = _check(nvrtc.nvrtcCreateProgram(src.encode(), f"{name}.cu".encode(), 0, [], []), "create")
    try:
        res = nvrtc.nvrtcCompileProgram(prog, len(opts), [o.encode() for o in opts])
        size = _check(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
        log = b" " * size
        _check(nvrtc.nvrtcGetProgramLog(prog, log), "log")
        log_text = log.decode(errors="replace").strip("\x00 \n")
        if res[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"NVRTC failed for {name} ({arch}):\n{log_text}")
        size = _check(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
        cubin = b" " * size
        _check(nvrtc.nvrtcGetCUBIN(prog, cubin), "cubin")
        return cubin, log_text
    finally:
        nvrtc.nvrtcDestroyProgram(prog)


def _embed(symbol: str, cubin: pathlib.Path) -> str:
    """Assembly that embeds ``cubin`` (read when this file is compiled) as tvm-ffi's cubin symbols."""
    sym = f"__tvm_ffi__cubin_{symbol}"
    lines = ['.pushsection .rodata.cake_cubin, "a"', ".balign 64", f".globl {sym}", f".hidden {sym}", f"{sym}:",
             f'.incbin "{cubin}"', f".globl {sym}_end", f".hidden {sym}_end", f"{sym}_end:", ".popsection"]
    body = "\n".join('  "' + line.replace('"', '\\"') + '\\n"' for line in lines)
    return "__asm__(\n" + body + ");\n"


def _key(name: str) -> tuple[str, dict, str, str]:
    import tvm_ffi

    d = _dir(name)
    meta = json.loads((d / "meta.json").read_text())
    kernel = (d / "kernel.cu").read_text()
    launcher = (d / "launcher.cc").read_text() + _RUN_ALIAS
    h = hashlib.sha256()
    for part in (kernel, launcher, json.dumps(meta["nvrtc_options"]), meta["arch"], _nvrtc_version(),
                 tvm_ffi.__version__, "loader-1"):
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()[:20], meta, kernel, launcher


@contextlib.contextmanager
def _lock(path: pathlib.Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _so_path(name: str) -> pathlib.Path:
    key, *_ = _key(name)
    return _cache_root() / f"{name}-{key}" / f"{name}.so"


def library_path(name: str) -> pathlib.Path:
    """The built library of ``name`` (built now when the cache lacks it)."""
    key, meta, kernel, launcher = _key(name)
    out = _cache_root() / f"{name}-{key}"
    so = out / f"{name}.so"
    if so.is_file():
        return so
    with _lock(out.with_suffix(".lock")):
        if so.is_file():
            return so
        import tvm_ffi.cpp

        tmp = out.with_name(out.name + f".tmp{os.getpid()}")
        tmp.mkdir(parents=True, exist_ok=True)
        cubin, log = _nvrtc(kernel, name, meta["arch"], meta["nvrtc_options"])
        (tmp / "kernel.cubin").write_bytes(cubin)
        (tmp / "nvrtc.log").write_text(log)
        (tmp / "launcher.cc").write_text(launcher)
        (tmp / "cubin.cc").write_text(_embed(meta["cubin_name"], (tmp / "kernel.cubin").resolve()))
        built = tvm_ffi.cpp.build(name[:60], cpp_files=[str(tmp / "launcher.cc"), str(tmp / "cubin.cc")],
                                  extra_include_paths=list(_include_dirs()), extra_ldflags=[_libcuda()],
                                  build_directory=str(tmp))
        os.replace(built, tmp / f"{name}.so")
        os.replace(tmp, out)  # atomic publish of the whole directory
    return so


prebuilt_path = library_path


def load_library(name: str) -> Any:
    """The loaded tvm-ffi module of ``name`` (built through NVRTC on first use)."""
    import tvm_ffi

    return tvm_ffi.load_module(str(library_path(name)))


def names_of(arch: str) -> list[str]:
    return sorted(p.name for p in _PROGRAMS.glob(f"*_{arch}") if (p / "meta.json").is_file())


def build_all(arch: str, workers: int | None = None) -> dict[str, str]:
    """Build every ``arch`` library in parallel (a warm-up step); returns name -> path."""
    names = names_of(arch)
    with concurrent.futures.ThreadPoolExecutor(workers or min(16, os.cpu_count() or 4)) as ex:
        return dict(zip(names, (str(p) for p in ex.map(library_path, names))))


def jit_specs(arch: str) -> list[Any]:
    """No FlashInfer JIT specs on this path: :func:`build_all` is the warm-up."""
    return []
