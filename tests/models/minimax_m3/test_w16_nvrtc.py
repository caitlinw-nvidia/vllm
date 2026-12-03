# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The W16 kernels' NVRTC loader (`kernels/w16/nvrtc.py`): the served-cubin
check on builds the reference build did not launch, the NVRTC library a compile
loads (`use_nvrtc`, the deployment's `VLLM_W16_NVRTC_LIB`), and the version
check and choice before compiling (`require_nvrtc`, `select_nvrtc`).

The loader is loaded by path; of vLLM it imports `vllm.envs`, and with it
the `vllm` package. The NVRTC libraries and `cuda.bindings` the choice reads
are stand-ins reporting a version, except in the last test.
"""

import hashlib
import importlib.util
import sys
from importlib.metadata import distribution
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[3]
NVRTC = Path("vllm/models/minimax_m3/nvidia/specialized_decode/kernels/w16/nvrtc.py")
BUILD = "mlp/swiglu_oai"


@pytest.fixture
def nvrtc(monkeypatch) -> ModuleType:
    """A fresh loader per test: the NVRTC it compiles with is module state,
    and the environment's `VLLM_W16_NVRTC_LIB` is cleared."""
    monkeypatch.delenv("VLLM_W16_NVRTC_LIB", raising=False)
    path = next(
        (p for p in (ROOT / NVRTC, ROOT / "src" / NVRTC) if p.is_file()),
        None,
    ) or Path(distribution("vllm").locate_file(NVRTC))
    spec = importlib.util.spec_from_file_location("_w16_nvrtc", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up while the class is created.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


class _Library:
    """An NVRTC shared library as `ctypes` sees it, as far as the version."""

    def __init__(self, major: int, minor: int):
        self.version = major, minor

    def nvrtcVersion(self, major, minor) -> int:
        major._obj.value, minor._obj.value = self.version
        return 0


class _Bindings:
    """`cuda.bindings.nvrtc` as far as the version of the NVRTC it loads; None:
    it finds none."""

    class nvrtcResult:
        NVRTC_SUCCESS = 0

    def __init__(self, version: tuple[int, int] | None):
        self.version = version

    def nvrtcVersion(self) -> tuple[int, int, int]:
        if self.version is None:
            raise RuntimeError("Failure finding libnvrtc.so")
        return (self.nvrtcResult.NVRTC_SUCCESS, *self.version)


def _toolkit(root: Path, monkeypatch, nvrtc: bool = True) -> Path:
    """A CUDA toolkit at `root` (`CUDA_HOME`), with or without its NVRTC file;
    returns that file's path."""
    (root / "include").mkdir(parents=True)
    (root / "include" / "cuda.h").touch()
    (root / "lib64").mkdir()
    lib = root / "lib64" / "libnvrtc.so.13"
    if nvrtc:
        lib.touch()
    monkeypatch.setenv("CUDA_HOME", str(root))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    return lib


def _libraries(versions: dict[str, tuple[int, int]]):
    """`_open` over NVRTC libraries of these versions, by path; any other
    library fails the test."""

    def open_(lib: str) -> _Library:
        assert lib in versions, f"loaded {lib}"
        return _Library(*versions[lib])

    return open_


def test_unlaunched_builds_have_no_served_cubin(nvrtc):
    builds = nvrtc.builds()
    unserved = {b.name for b in builds if b.served_sha256 is None}
    # The paged attention builds, the only ones the reference build did not launch.
    assert unserved == {b.name for b in builds if "_vllm_" in b.name}
    for build in builds:
        assert not nvrtc.matches_served(build, b"not a cubin")


def test_matches_served(nvrtc, monkeypatch):
    spec = {"served_device_sha256": hashlib.sha256(b"cubin").hexdigest()}
    monkeypatch.setattr(nvrtc, "registry", lambda: {"builds": {"x/y": spec}})
    assert nvrtc.matches_served(nvrtc.KernelBuild("x/y"), b"cubin")
    assert not nvrtc.matches_served(nvrtc.KernelBuild("x/y"), b"cubin2")


def test_use_nvrtc_names_the_compile_library(nvrtc, monkeypatch):
    used = []

    def compile_(source, name, options, libnvrtc):
        used.append(libnvrtc)
        return b"cubin", ""

    monkeypatch.setattr(nvrtc, "_nvrtc_compile", compile_)
    build = nvrtc.KernelBuild(BUILD)
    nvrtc.compile_build(build)
    nvrtc.use_nvrtc(Path("/opt/cuda-13.4/lib64/libnvrtc.so.13"))
    assert nvrtc.nvrtc_library() == "/opt/cuda-13.4/lib64/libnvrtc.so.13"
    nvrtc.compile_build(build)
    nvrtc.compile_build(build, libnvrtc="libnvrtc.so.13")
    nvrtc.use_nvrtc(None)
    nvrtc.compile_build(build)
    assert used == [None, "/opt/cuda-13.4/lib64/libnvrtc.so.13", "libnvrtc.so.13", None]


@pytest.mark.parametrize("version", [(13, 4), (13, 5), (14, 0)])
def test_require_nvrtc_accepts(nvrtc, monkeypatch, version):
    opened = []
    monkeypatch.setattr(
        nvrtc, "_open", lambda lib: opened.append(lib) or _Library(*version)
    )
    nvrtc.use_nvrtc("libnvrtc-13.4.so")
    assert nvrtc.require_nvrtc(nvrtc.MIN_NVRTC_VERSION) == version
    assert opened == ["libnvrtc-13.4.so"]


def test_require_nvrtc_names_an_old_library(nvrtc, monkeypatch):
    monkeypatch.setattr(nvrtc, "_open", lambda lib: _Library(13, 0))
    with pytest.raises(nvrtc.NvrtcError) as error:
        nvrtc.require_nvrtc((13, 4), libnvrtc="torch-wheel/libnvrtc.so.13")
    message = str(error.value)
    assert "need NVRTC 13.4 or newer" in message
    assert "'torch-wheel/libnvrtc.so.13' is 13.0" in message
    # The deployment's knob: a server cannot call `use_nvrtc`.
    assert "VLLM_W16_NVRTC_LIB=<path>" in message


def _recording_compile(used: list):
    def compile_(source, name, options, libnvrtc):
        used.append(libnvrtc)
        return b"cubin", ""

    return compile_


def test_env_names_the_compile_library(nvrtc, monkeypatch):
    """`VLLM_W16_NVRTC_LIB`, the deployment's knob (nothing in a server calls
    `use_nvrtc`), names the NVRTC the choice reads and every compile loads;
    `use_nvrtc` takes precedence over it."""
    named = "/opt/cuda-13.4/lib64/libnvrtc.so.13"
    used = []
    monkeypatch.setattr(nvrtc, "_nvrtc_compile", _recording_compile(used))
    monkeypatch.setattr(nvrtc, "_open", _libraries({named: (13, 4)}))
    monkeypatch.setenv("VLLM_W16_NVRTC_LIB", named)
    assert nvrtc.nvrtc_library() == named
    assert nvrtc.select_nvrtc(nvrtc.MIN_NVRTC_VERSION) == (13, 4)
    build = nvrtc.KernelBuild(BUILD)
    nvrtc.compile_build(build)
    nvrtc.use_nvrtc("libnvrtc-other.so")
    nvrtc.compile_build(build)
    nvrtc.use_nvrtc(None)
    nvrtc.compile_build(build)
    assert used == [named, "libnvrtc-other.so", named]


@pytest.mark.parametrize("loaded", [(13, 0), None], ids=["old", "none"])
def test_select_nvrtc_falls_back_to_the_toolkit(nvrtc, monkeypatch, tmp_path, loaded):
    """`cuda.bindings` loads the NVRTC 13.0 of PyTorch's CUDA wheels (or finds
    none), the CUDA toolkit's is 13.4: every compile loads the toolkit's, by
    path."""
    lib = str(_toolkit(tmp_path, monkeypatch))
    used = []
    monkeypatch.setattr(nvrtc, "_bindings", lambda: _Bindings(loaded))
    monkeypatch.setattr(nvrtc, "_open", _libraries({lib: (13, 4)}))
    monkeypatch.setattr(nvrtc, "_nvrtc_compile", _recording_compile(used))
    assert nvrtc.select_nvrtc(nvrtc.MIN_NVRTC_VERSION) == (13, 4)
    assert nvrtc.nvrtc_library() == lib
    nvrtc.compile_build(nvrtc.KernelBuild(BUILD))
    assert used == [lib]


def test_select_nvrtc_keeps_a_new_enough_loaded_nvrtc(nvrtc, monkeypatch, tmp_path):
    """The NVRTC `cuda.bindings` loads stays when it is new enough; the
    toolkit's is not loaded."""
    _toolkit(tmp_path, monkeypatch)
    monkeypatch.setattr(nvrtc, "_bindings", lambda: _Bindings((13, 5)))
    monkeypatch.setattr(nvrtc, "_open", _libraries({}))
    assert nvrtc.select_nvrtc(nvrtc.MIN_NVRTC_VERSION) == (13, 5)
    assert nvrtc.nvrtc_library() is None


def test_select_nvrtc_keeps_a_named_library(nvrtc, monkeypatch, tmp_path):
    """The NVRTC the deployment names is the one it compiles with: an old one
    fails rather than being replaced by the toolkit's."""
    toolkit = str(_toolkit(tmp_path, monkeypatch))
    named = "torch-wheel/libnvrtc.so.13"
    monkeypatch.setenv("VLLM_W16_NVRTC_LIB", named)
    monkeypatch.setattr(nvrtc, "_bindings", lambda: _Bindings((13, 4)))
    monkeypatch.setattr(nvrtc, "_open", _libraries({named: (13, 0), toolkit: (13, 4)}))
    with pytest.raises(nvrtc.NvrtcError, match=f"{named!r} is 13.0"):
        nvrtc.select_nvrtc(nvrtc.MIN_NVRTC_VERSION)
    assert nvrtc.nvrtc_library() == named


@pytest.mark.parametrize("toolkit", [None, (13, 1)], ids=["missing", "old"])
def test_select_nvrtc_names_what_it_read_and_the_knob(
    nvrtc, monkeypatch, tmp_path, toolkit
):
    """No NVRTC new enough: nothing is chosen, and the error names the one
    `cuda.bindings` loads, the toolkit's (missing or old) and the knob."""
    lib = _toolkit(tmp_path, monkeypatch, nvrtc=toolkit is not None)
    monkeypatch.setattr(nvrtc, "_bindings", lambda: _Bindings((13, 0)))
    versions = {str(lib): toolkit} if toolkit else {}
    monkeypatch.setattr(nvrtc, "_open", _libraries(versions))
    with pytest.raises(nvrtc.NvrtcError) as error:
        nvrtc.select_nvrtc(nvrtc.MIN_NVRTC_VERSION)
    message = str(error.value)
    assert "need NVRTC 13.4 or newer" in message
    assert "the NVRTC cuda.bindings loads is 13.0" in message
    if toolkit is None:
        assert f"there is no {lib}" in message
    else:
        assert f"{str(lib)!r} is 13.1" in message
    assert "VLLM_W16_NVRTC_LIB=<path>" in message
    assert nvrtc.nvrtc_library() is None


def test_compile_error_names_the_nvrtc(nvrtc, monkeypatch):
    monkeypatch.setattr(nvrtc, "_open", lambda lib: _Library(13, 0))
    monkeypatch.setattr(
        nvrtc, "_nvrtc_compile", lambda *args: (None, "ptxas fatal: cvt")
    )
    with pytest.raises(nvrtc.CompileError, match=r"\(NVRTC 13\.0\):\nptxas fatal"):
        nvrtc.compile_build(nvrtc.KernelBuild(BUILD), libnvrtc="libnvrtc.so.13")


def test_compile_with_the_loaded_nvrtc(nvrtc):
    """A real compile through `cuda.bindings`' NVRTC, which leaves the
    process's shared bytes objects alone, then through a library named by its
    soname (the `use_nvrtc` path, through `ctypes`)."""
    pytest.importorskip("cuda.bindings.nvrtc")
    try:
        version = nvrtc.nvrtc_version()
    except nvrtc.NvrtcError as error:
        pytest.skip(str(error))
    if not (nvrtc.cuda_include_dir() / "cuda.h").is_file():
        pytest.skip("no CUDA toolkit headers")
    major, minor = version
    assert nvrtc.require_nvrtc(version) == version
    with pytest.raises(nvrtc.NvrtcError, match=f"is {major}.{minor} "):
        nvrtc.require_nvrtc((major + 1, 0))
    # New enough: the choice keeps it.
    assert nvrtc.select_nvrtc(version) == version
    assert nvrtc.nvrtc_library() is None
    build = nvrtc.KernelBuild(BUILD)
    # NVRTC writes its log (here empty: one byte) into a buffer of its own, not
    # into CPython's shared one-byte `b" "`, which every later `b" "` reads. (A
    # call: the compiler folds `b" "[0]` to a constant.)
    space = ord(b" ")
    cubin = nvrtc.compile_build(build)
    assert cubin[:4] == b"\x7fELF"
    assert ord(b" ") == space
    # dlopen resolves the soname to the loaded NVRTC of that name.
    nvrtc.use_nvrtc(f"libnvrtc.so.{major}")
    by_name = nvrtc.compile_build(build)
    assert by_name[:4] == b"\x7fELF"
    if nvrtc.nvrtc_version() == version:
        assert by_name == cubin
