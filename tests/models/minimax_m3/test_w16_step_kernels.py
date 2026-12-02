# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the W16 step-start and input-norm kernels
(`specialized_decode/kernels/w16/step/`): both `.cu` sources compile with
NVRTC through `nvrtc.py`'s option set, the launchers pass what the kernels
declare, and (with `nvdisasm`) the compiled code orders its memory accesses
around the grid-dependency wait as the step's PDL chain needs and does the
same floating-point work as μLLM's `mm3_prologue`.

The W16 modules are loaded from this tree by path under a private package
name, without importing vLLM; the compile cases need `cuda.bindings` and the
CUDA headers (`CUDA_HOME`, `CUDA_PATH` or `/usr/local/cuda`), no GPU.
"""

import collections
import importlib
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

KERNELS = (
    Path(__file__).resolve().parents[3]
    / "vllm/models/minimax_m3/nvidia/specialized_decode/kernels"
)
ALIAS = "_w16_kernels_under_test"
#: Floating-point SASS opcodes besides `F*`: the norm's arithmetic and shuffles.
_FP_OPCODES = ("MUFU", "SHFL", "HFMA2", "HADD2", "HMUL2")


def _package(name: str, path: Path) -> None:
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module


def _w16(module: str) -> types.ModuleType:
    """`kernels/w16/<module>` of this tree under the private package name."""
    _package(ALIAS, KERNELS)
    _package(f"{ALIAS}.o_proj", KERNELS / "o_proj")
    _package(f"{ALIAS}.w16", KERNELS / "w16")
    for sub in ("allreduce", "attention", "comm", "gemv", "glue", "step"):
        _package(f"{ALIAS}.w16.{sub}", KERNELS / "w16" / sub)
    return importlib.import_module(f"{ALIAS}.w16.{module}")


@pytest.fixture(scope="module")
def host():
    return _w16("step.host")


@pytest.fixture(scope="module")
def nvrtc():
    module = _w16("nvrtc")
    pytest.importorskip("cuda.bindings.nvrtc")
    if not (module.cuda_include_dir() / "cuda.h").is_file():
        pytest.skip(f"no CUDA headers at {module.cuda_include_dir()}")
    return module


# ----------------------------------------------------------------------------- compile
def test_builds_use_the_hand_written_option_set(host):
    """The step builds compile with exactly the options of the exported
    μLLM prologue build (`control/step_control`: hand-written, its nvcc
    options all dropped)."""
    nv = _w16("nvrtc")
    include = Path("/opt/cuda/include")
    prologue = nv.KernelBuild("control/step_control").options(include)
    for build in host.BUILDS:
        assert build.options(include) == prologue
        assert build.symbols == [build.symbol]


@pytest.mark.parametrize("name", ["step/step_start", "step/input_norm"])
def test_builds_compile_with_nvrtc(host, nvrtc, name):
    build = {b.name: b for b in host.BUILDS}[name]
    cubin = host.cubin(build)
    assert cubin[:4] == b"\x7fELF"
    assert b"\0" + build.symbol.encode() + b"\0" in cubin


def test_kernel_signatures_match_the_launchers(host):
    """Each `.cu`'s `extern "C"` kernel takes the host's parameters, in
    order."""
    for build in host.BUILDS:
        text = (KERNELS / "w16" / build.file).read_text()
        start = text.index(f" {build.symbol}(", text.index('extern "C"'))
        start += len(build.symbol) + 2
        signature = text[start : text.index(")", start)]
        names = tuple(p.split()[-1] for p in signature.split(","))
        assert names == build.parameters, build.name


def test_constants_follow_mullm(host):
    """The committed-length word and the epoch wrap are μLLM's."""
    spec = json.loads((KERNELS / "w16" / "kernels.json").read_text())["builds"]
    defines = spec["control/step_control"]["defines"]
    assert f"#define MM3_CW_COMMITTED_LEN {host.COMMITTED_LEN}" in defines
    sampler = (KERNELS / "w16" / "sampler" / "token_sampler.cu").read_text()
    assert f"if (next_launch == {host.EPOCH_WRAP}u)" in sampler
    step_start = (KERNELS / "w16" / "step" / "step_start.cu").read_text()
    assert f"kEpochWrap = 0x{host.EPOCH_WRAP:08X}U" in step_start


# ----------------------------------------------------------------------------- launch
@pytest.fixture
def launches(host, monkeypatch):
    """Record `_launch.launch` instead of launching (no GPU)."""
    calls = []

    def record(handle, grid, block, args, **kwargs):
        calls.append(dict(handle=handle, grid=grid, block=block, args=args, **kwargs))

    monkeypatch.setattr(host._launch, "launch", record)
    return calls


def _pointers(args) -> list[int]:
    return [a.storage.value for a in args]


def test_step_start_launch(host, launches):
    control = torch.zeros(16, dtype=torch.int32)
    epoch = torch.zeros(2, dtype=torch.int32)
    positions = torch.arange(4, dtype=torch.int64) + 1000
    host.StepStart(control, epoch).launch(positions)
    (call,) = launches
    assert call["handle"] is host.kernel(host.STEP_START)
    assert call["handle"].symbol == "w16_step_start"
    assert (call["grid"], call["block"]) == (1, 32)
    assert call["pdl"] is True and call.get("cluster") is None
    assert call["stream"] is None
    assert _pointers(call["args"]) == [
        positions.data_ptr(),
        control.data_ptr(),
        epoch.data_ptr(),
    ]


def test_input_norm_launch(host, launches):
    gamma = torch.ones(6144)
    hidden, normed, residual = (
        torch.zeros(4, 6144, dtype=torch.bfloat16) for _ in "abc"
    )
    host.InputNorm(gamma).launch(hidden, normed, residual, stream="s")
    (call,) = launches
    assert call["handle"] is host.kernel(host.INPUT_NORM)
    assert call["handle"].symbol == "w16_input_norm"
    assert (call["grid"], call["block"]) == ((8, 4, 1), 96)
    assert call["cluster"] == (8, 1, 1) and call["pdl"] is True
    assert call.get("shared_memory_bytes", 0) == 0 and call["stream"] == "s"
    # Kernel order: hidden, gamma, residual, normed.
    assert _pointers(call["args"]) == [
        hidden.data_ptr(),
        gamma.data_ptr(),
        residual.data_ptr(),
        normed.data_ptr(),
    ]


def test_launchers_refuse_bad_operands(host, launches):
    control = torch.zeros(16, dtype=torch.int32)
    epoch = torch.zeros(2, dtype=torch.int32)
    for bad_control, bad_epoch, match in (
        (torch.zeros(8, dtype=torch.int32), epoch, "control"),
        (torch.zeros(16, dtype=torch.int64), epoch, "control"),
        (control, torch.zeros(0, dtype=torch.int32), "word 0"),
        (control, torch.zeros(2, dtype=torch.int64), "epoch"),
        (control, control[:2], "overlap"),
    ):
        with pytest.raises(ValueError, match=match):
            host.StepStart(bad_control, bad_epoch)
    start = host.StepStart(control, epoch)
    for positions, match in (
        (torch.zeros(4, dtype=torch.int32), "expected int64"),
        (torch.zeros(1, 4, dtype=torch.int64), "expected int64"),
        (torch.zeros(0, dtype=torch.int64), "row 0"),
    ):
        with pytest.raises(ValueError, match=match):
            start.launch(positions)

    with pytest.raises(ValueError, match="gamma"):
        host.InputNorm(torch.ones(6144, dtype=torch.bfloat16))
    norm = host.InputNorm(torch.ones(6144))
    size = 4 * 6144
    rows = torch.zeros(3, 4, 6144, dtype=torch.bfloat16)
    hidden, normed, residual = rows.unbind(0)
    # 16-byte aligned, straddling the end of `hidden` and most of `normed`.
    straddle = rows.view(-1)[size - 8 : 2 * size - 8].view(4, 6144)
    offset = torch.zeros(size + 8, dtype=torch.bfloat16)[1 : 1 + size].view(4, 6144)
    for args, match in (
        ((hidden, normed, hidden), "overlap"),
        ((hidden, normed, normed), "overlap"),
        ((hidden, straddle, residual), "overlap"),
        ((offset, normed, residual), "16-byte aligned"),
        ((hidden.t(), normed, residual), "hidden"),
        ((hidden[:2], normed, residual), "hidden"),
        ((hidden.float(), normed, residual), "hidden"),
    ):
        with pytest.raises(ValueError, match=match):
            norm.launch(*args)
    assert not launches


# ----------------------------------------------------------------------------- SASS
def _sass(cubin: bytes, symbol: str, tmp_path: Path) -> list[str]:
    """`symbol`'s instructions, in program order (`nvdisasm`)."""
    nvdisasm = shutil.which("nvdisasm")
    if nvdisasm is None:
        candidate = _w16("nvrtc").cuda_include_dir().parent / "bin" / "nvdisasm"
        nvdisasm = str(candidate) if candidate.is_file() else None
    if nvdisasm is None:
        pytest.skip("no nvdisasm")
    path = tmp_path / f"{symbol}.cubin"
    path.write_bytes(cubin)
    text = subprocess.run(
        [nvdisasm, "-c", str(path)], check=True, capture_output=True, text=True
    ).stdout
    lines = text.splitlines()
    start = lines.index(f".text.{symbol}:")
    body = []
    for line in lines[start + 1 :]:
        if line.startswith("//-"):
            break
        line = line.strip()
        if line.startswith("/*") and "*/" in line:  # /*0040*/ OPCODE operands ;
            body.append(line.split("*/", 1)[1].strip().rstrip(";").strip())
    assert body, symbol
    return body


def _opcode(op: str) -> str:
    """`FMUL`, `LDG.E.128.CONSTANT`, ... without a guard predicate (`@!P0`)."""
    words = op.split()
    return words[1] if words[0].startswith("@") else words[0]


def _first(ops: list[str], opcode: str) -> int:
    return next(i for i, op in enumerate(ops) if _opcode(op) == opcode)


def _memory(ops: list[str], kind: str) -> list[tuple[int, str]]:
    """The `kind` (`LDG`, `STG`) instructions with their positions."""
    return [(i, op) for i, op in enumerate(ops) if _opcode(op).split(".")[0] == kind]


def test_step_kernels_order_memory_around_the_grid_wait(host, nvrtc, tmp_path):
    """`griddepcontrol.wait` (ACQBULK) comes before every access to an
    activation or state word, and `launch_dependents` (PREEXIT) after it:
    the input norm triggers the layer-0 front only after the step start
    completed."""
    start = _sass(host.cubin(host.STEP_START), "w16_step_start", tmp_path)
    wait = _first(start, "ACQBULK")
    loads, stores = _memory(start, "LDG"), _memory(start, "STG")
    assert len(stores) == 2 and all(i > wait for i, _ in loads + stores)
    assert _first(start, "PREEXIT") > max(i for i, _ in stores)

    norm = _sass(host.cubin(host.INPUT_NORM), "w16_input_norm", tmp_path)
    wait = _first(norm, "ACQBULK")
    assert _first(norm, "PREEXIT") > wait
    early = [op for i, op in _memory(norm, "LDG") if i < wait]
    assert len(early) == 2 and all(".CONSTANT" in op for op in early)  # gamma
    late = [op for i, op in _memory(norm, "LDG") if i > wait]
    assert late and all(".STRONG.GPU" in op for op in late)  # hidden, coherent
    stores = _memory(norm, "STG")
    assert len(stores) == 2 and all(i > wait for i, _ in stores)


def test_input_norm_does_the_prologues_arithmetic(host, nvrtc, tmp_path):
    """Compiled by the same NVRTC, `w16_input_norm` issues the same
    floating-point instructions as μLLM's `mm3_prologue` (the exported
    `control/step_control`): the norm path is the prologue's."""
    prologue_cubin = nvrtc.compile_build(nvrtc.KernelBuild("control/step_control"))
    prologue = _sass(prologue_cubin, "mm3_prologue", tmp_path)
    norm = _sass(host.cubin(host.INPUT_NORM), "w16_input_norm", tmp_path)

    def fp(ops: list[str]) -> collections.Counter:
        opcodes = (_opcode(op) for op in ops)
        return collections.Counter(
            o for o in opcodes if o[0] == "F" or o.startswith(_FP_OPCODES)
        )

    assert fp(norm) == fp(prologue)
    assert fp(norm)["MUFU.RSQ"] >= 1 and fp(norm)["F2F.BF16.F32"] == 8
