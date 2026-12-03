# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the W16 in-graph verify's kernels and launchers
(`specialized_decode/kernels/w16/{step/verify,sampler/host,control/host}.py`):

- the two vLLM glue kernels (`step/verify.cu`) and the vendored LM head,
  token sampler and cycle commit compile with NVRTC through `nvrtc.py`'s
  option sets;
- each launcher passes exactly the parameters its kernel's cubin declares
  (count, order and byte sizes from the cubin's `EIATTR_KPARAM_INFO`, read
  with `cuobjdump`), so `cuLaunchKernelEx` copies what the kernel reads;
- the sampling words follow `control/cycle_control`'s word layout and are
  sanitized so that neither the sampler nor the commit can reject or trap;
- the packed output's host views (`unpack`) read what `w16_verify_outputs`
  writes (a Python statement of the kernel).

The W16 modules are loaded from this tree by path under a private package
name (of vLLM, `nvrtc.py` imports `vllm.envs`, and with it the `vllm`
package); the compile and cubin cases need `cuda.bindings`, the CUDA headers
and `cuobjdump`, no GPU.
"""

import ctypes
import importlib
import importlib.util
import math
import shutil
import struct
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

KERNELS = (
    Path(__file__).resolve().parents[3]
    / "vllm/models/minimax_m3/nvidia/specialized_decode/kernels"
)
ALIAS = "_w16_verify_kernels_under_test"


def _package(name: str, path: Path) -> None:
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module


def _w16(module: str) -> types.ModuleType:
    """`kernels/w16/<module>` of this tree under the private package name."""
    _package(ALIAS, KERNELS)
    _package(f"{ALIAS}.w16", KERNELS / "w16")
    for sub in ("control", "gemv", "lm_head", "sampler", "step"):
        _package(f"{ALIAS}.w16.{sub}", KERNELS / "w16" / sub)
    return importlib.import_module(f"{ALIAS}.w16.{module}")


@pytest.fixture(scope="module")
def nvrtc():
    module = _w16("nvrtc")
    pytest.importorskip("cuda.bindings.nvrtc")
    if not (module.cuda_include_dir() / "cuda.h").is_file():
        pytest.skip(f"no CUDA headers at {module.cuda_include_dir()}")
    return module


# ----------------------------------------------------------------------------- compile
def _cubins(nvrtc) -> dict[str, tuple[bytes, str]]:
    """Every verify build's cubin and the kernel symbol the launcher launches."""
    verify, step = _w16("step.verify"), _w16("step.host")
    out = {b.name: (step.cubin(b), b.symbol) for b in verify.BUILDS}
    for build, symbol in (
        ("lm_head/lm_head", "mm3_lm_head_logits"),
        ("sampler/token_sampler", "kernel_mm3_token_sample"),
        ("control/cycle_control", "mm3_cycle_commit"),
    ):
        out[build] = (nvrtc.compile_build(nvrtc.KernelBuild(build)), symbol)
    return out


@pytest.fixture(scope="module")
def cubins(nvrtc):
    return _cubins(nvrtc)


def test_verify_builds_compile_with_nvrtc(cubins):
    for name, (cubin, symbol) in cubins.items():
        assert cubin[:4] == b"\x7fELF", name
        assert b"\0" + symbol.encode() + b"\0" in cubin, name


def _kparams(cubin: bytes, symbol: str, tmp_path: Path) -> list[int]:
    """The byte sizes of `symbol`'s parameters in ordinal order, from the
    cubin's `EIATTR_KPARAM_INFO` records."""
    tool = shutil.which("cuobjdump")
    if tool is None:
        candidate = _w16("nvrtc").cuda_include_dir().parent / "bin" / "cuobjdump"
        tool = str(candidate) if candidate.is_file() else None
    if tool is None:
        pytest.skip("no cuobjdump")
    path = tmp_path / f"{symbol}.cubin"
    path.write_bytes(cubin)
    text = subprocess.run(
        [tool, "-elf", str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    ).stdout
    sizes: dict[int, int] = {}
    section = None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(".nv.info."):
            section = line.strip()[len(".nv.info.") :]
        if section == symbol and "EIATTR_KPARAM_INFO" in line:
            # "... Index : 0x0  Ordinal : 0x1  Offset : 0x8  Size : 0x8"
            record = " ".join(lines[i : i + 3])
            words = record.replace(":", " ").split()
            assert "Ordinal" in words and "Size" in words, record
            ordinal = words[words.index("Ordinal") + 1]
            sizes[int(ordinal, 16)] = int(words[words.index("Size") + 1], 16)
    assert sizes, f"no parameter records for {symbol}"
    return [sizes[i] for i in range(len(sizes))]


@pytest.fixture
def recorded(monkeypatch):
    """Record `_launch.launch` and hand out kernels without loading them."""
    launch = _w16("_launch")
    calls = []

    def record(handle, grid, block, args, **kwargs):
        calls.append(
            SimpleNamespace(handle=handle, grid=grid, block=block, args=args, **kwargs)
        )

    monkeypatch.setattr(launch, "launch", record)
    monkeypatch.setattr(
        launch,
        "kernel",
        lambda build, symbol, shared_memory_bytes=0: SimpleNamespace(
            build=build, symbol=symbol, smem=shared_memory_bytes
        ),
    )
    return calls


def _launches(recorded):
    """One call of each verify launcher, on CPU tensors of their shapes."""
    i32 = torch.int32
    verify = _w16("step.verify")
    sampler = _w16("sampler.host")
    control = _w16("control.host")
    lm_head = _w16("lm_head.host")
    token_log = torch.zeros(1000, dtype=i32)
    peers = [0x7F00_0000_0000 + (r << 32) for r in range(16)]
    state = torch.zeros(2, dtype=i32)
    sampling = torch.tensor(control.sampling_words(1.0, 0.95, 7, True), dtype=i32)
    control_words = torch.zeros(16, dtype=i32)
    commit = control.CycleCommit(
        control_words,
        token_log,
        torch.zeros(1000, dtype=i32),
        sampling,
        torch.tensor([1.0, 0.88, 0.0]),
        torch.zeros(16, dtype=i32),
    )
    rowstats = torch.zeros(4, 8, dtype=i32)
    out = {}
    verify.VerifyDrafts(token_log).launch(
        torch.arange(4, dtype=torch.int64), torch.arange(4, dtype=i32)
    )
    out["step/verify_drafts"] = recorded[-1]
    verify.VerifyOutputs().launch(
        torch.zeros(4, dtype=i32), torch.zeros(1, dtype=i32), torch.zeros(16, dtype=i32)
    )
    out["step/verify_outputs"] = recorded[-1]
    lm_head.LmHeadLogits(torch.empty(12512, 6144, dtype=torch.bfloat16))(
        torch.zeros(4, 6144, dtype=torch.bfloat16), torch.zeros(4, 12512)
    )
    out["lm_head/lm_head"] = recorded[-1]
    sampler.TokenSample(peers, 5, state)(
        torch.zeros(4, 12512), control_words, token_log, sampling, rowstats
    )
    out["sampler/token_sampler"] = recorded[-1]
    commit(
        rowstats,
        torch.zeros(4, dtype=i32),
        torch.zeros(1, dtype=i32),
        *(torch.zeros(16, dtype=i32) for _ in range(3)),
    )
    out["control/cycle_control"] = recorded[-1]
    return out, SimpleNamespace(peers=peers, token_log=token_log, state=state)


def test_launchers_pass_what_the_cubins_declare(cubins, recorded, tmp_path):
    """Count, order and byte size of every launcher's arguments against the
    kernel's cubin parameter table."""
    launches, _ = _launches(recorded)
    for name, (cubin, symbol) in cubins.items():
        sizes = _kparams(cubin, symbol, tmp_path)
        args = launches[name].args
        assert [ctypes.sizeof(a.storage) for a in args] == sizes, name


def test_launch_configurations(recorded):
    launches, ctx = _launches(recorded)
    nvrtc = _w16("nvrtc")
    spec = nvrtc.KernelBuild("sampler/token_sampler").spec["launch"]
    sample = launches["sampler/token_sampler"]
    assert sample.grid == 4 and sample.block == spec["block"][0] == 1024
    assert sample.shared_memory_bytes == spec["shared_memory_bytes"] == 167040
    assert sample.handle.smem == 167040 and sample.pdl
    assert list(sample.args[-1].storage) == ctx.peers
    assert sample.args[-2].storage.value == 5
    assert sample.args[4].storage.value == ctx.state.data_ptr()
    commit = launches["control/cycle_control"]
    assert (commit.grid, commit.block, commit.pdl) == (1, 32, True)
    assert commit.args[-1].storage.value == 1000
    drafts = launches["step/verify_drafts"]
    assert (drafts.grid, drafts.block, drafts.pdl) == (1, 32, True)
    assert drafts.args[2].storage.value == ctx.token_log.data_ptr()
    assert drafts.args[3].storage.value == 1000


def test_token_sample_refuses_a_bad_peer_table_or_state(recorded):
    sampler = _w16("sampler.host")
    state = torch.zeros(2, dtype=torch.int32)
    good = [0x7F00_0000_0000 + (r << 32) for r in range(16)]
    with pytest.raises(ValueError):
        sampler.TokenSample(good[:15], 0, state)
    with pytest.raises(ValueError):
        sampler.TokenSample([*good[:15], 0], 0, state)
    with pytest.raises(ValueError):
        sampler.TokenSample(good, 16, state)
    with pytest.raises(ValueError):
        sampler.TokenSample(good, 0, torch.zeros(3, dtype=torch.int32))


# ----------------------------------------------------------------------------- words
def _bits(word: int) -> float:
    return struct.unpack("<f", struct.pack("<i", word))[0]


@pytest.mark.parametrize(
    "temperature,top_p,seed,synthetic",
    [(1.0, 0.95, 12345, True), (0.0, 1.0, -1, False), (0.6, 0.8, 2**63 - 1, True)],
)
def test_sampling_words_follow_the_commits_layout(temperature, top_p, seed, synthetic):
    control = _w16("control.host")
    w = control.CommitWords.of()
    words = control.sampling_words(temperature, top_p, seed, synthetic)
    assert len(words) == w.sampling_words == 8
    assert _bits(words[w.temperature]) == pytest.approx(temperature)
    assert _bits(words[w.top_p]) == pytest.approx(top_p)
    seed64 = seed & (2**64 - 1)
    lo, hi = words[w.seed_lo] & 0xFFFFFFFF, words[w.seed_hi] & 0xFFFFFFFF
    assert lo | (hi << 32) == seed64
    assert words[w.mode] == (w.mode_synthetic if synthetic else w.mode_real)
    assert words[w.top_k] == 0
    # The token sampler reads the same word indices before its grid wait.
    source = (KERNELS / "w16/sampler/token_sampler.cu").read_text()
    for index in (w.temperature, w.top_p, w.top_k):
        assert f'"l"(Sampling + {index})' in source


@pytest.mark.parametrize(
    "temperature,top_p,want",
    [
        (float("nan"), 0.95, (0.0, 0.95)),
        (-1.0, 0.95, (0.0, 0.95)),
        (math.inf, 0.95, (0.0, 0.95)),
        (1.0, 0.0, (1.0, 1.0)),
        (1.0, 1.5, (1.0, 1.0)),
        (1.0, float("nan"), (1.0, 1.0)),
    ],
)
def test_sampling_words_are_sanitized(temperature, top_p, want):
    """Words the sampler would flag UNSUPPORTED (so the commit traps) never
    reach the device: an invalid temperature is greedy, an invalid top-p 1."""
    control = _w16("control.host")
    w = control.CommitWords.of()
    words = control.sampling_words(temperature, top_p, 0, True)
    assert (_bits(words[w.temperature]), _bits(words[w.top_p])) == pytest.approx(want)


# ----------------------------------------------------------------------------- outputs
def _outputs_reference(
    draft_in: list[int], sel: int, words: int, num_sampled: int, num_rejected: int
) -> torch.Tensor:
    """`w16_verify_outputs`, statement for statement (step/verify.cu)."""
    rows = len(draft_in)
    accepted = min(max(sel, 0), rows - 1)
    out = torch.full((words,), -7, dtype=torch.int32)  # what the last step left
    sampled = out[: 2 * rows].view(torch.int64)
    for j in range(rows):
        sampled[j] = draft_in[j] if j <= accepted else -1
    for w in range(2 * rows, words):
        out[w] = (
            accepted + 1
            if w == num_sampled
            else (rows - 1 - accepted if w == num_rejected else 0)
        )
    return out


@pytest.mark.parametrize("sel", [0, 1, 2, 3, 7, -2])
def test_unpack_reads_what_the_outputs_kernel_writes(sel):
    """The SamplerOutput vLLM gets from the packed words: the accepted drafts and the
    committed token (int64 [1, 4]), num_sampled = A + 1, num_rejected = 3 - A
    (int32 [1] each), as vLLM's rejection sampler returns them."""
    verify = _w16("step.verify")
    draft_in = [101, 102, 103, 104]
    packed = _outputs_reference(
        draft_in,
        sel,
        verify.PACKED_WORDS,
        verify.NUM_SAMPLED_WORD,
        verify.NUM_REJECTED_WORD,
    )
    sampled, num_sampled, num_rejected = verify.unpack(packed.clone())
    a = min(max(sel, 0), 3)
    assert sampled.shape == (1, 4) and sampled.dtype == torch.int64
    assert sampled.tolist() == [[d if j <= a else -1 for j, d in enumerate(draft_in)]]
    assert num_sampled.dtype == num_rejected.dtype == torch.int32
    assert num_sampled.tolist() == [a + 1] and num_rejected.tolist() == [3 - a]
    assert num_sampled.shape == num_rejected.shape == (1,)
    # Every word but the ids and the two counts is 0 (none is left from a step).
    counts = {verify.NUM_SAMPLED_WORD, verify.NUM_REJECTED_WORD}
    rest = [w for w in range(8, verify.PACKED_WORDS) if w not in counts]
    assert packed[rest].eq(0).all()


def test_unpacked_views_are_16_byte_aligned():
    """The three views of an aligned packed copy keep a fresh tensor's 16-byte
    alignment, which vLLM's Triton kernels that take `num_sampled` and
    `num_rejected` specialize on (an unaligned view would compile a second
    variant of each on every rank at the first served step)."""
    verify = _w16("step.verify")
    packed = torch.zeros(verify.PACKED_WORDS + 4, dtype=torch.int32)
    offset = (-packed.data_ptr() // 4) % 4  # the first 16-byte aligned word
    aligned = packed[offset : offset + verify.PACKED_WORDS]
    assert aligned.data_ptr() % 16 == 0
    for view in verify.unpack(aligned):
        assert view.data_ptr() % 16 == 0


def test_glue_source_matches_its_launchers():
    """The `.cu` signatures name the launchers' parameters, in order, and the
    packed layout's constants agree."""
    verify = _w16("step.verify")
    text = (KERNELS / "w16" / "step" / "verify.cu").read_text()
    for build in verify.BUILDS:
        start = text.index(f" {build.symbol}(", text.index('extern "C"'))
        start += len(build.symbol) + 2
        signature = text[start : text.index(")", start)]
        names = tuple(p.split()[-1].lstrip("*") for p in signature.split(","))
        assert names == build.parameters, build.name
    assert verify.NUM_SAMPLED_WORD == 8 and verify.NUM_REJECTED_WORD == 12
    assert verify.NUM_SAMPLED_WORD % 4 == verify.NUM_REJECTED_WORD % 4 == 0
    assert verify.NUM_REJECTED_WORD < verify.PACKED_WORDS
    defines = "\n".join(verify.VERIFY_OUTPUTS.defines)
    assert f"#define MM3_NUM_SAMPLED_WORD {verify.NUM_SAMPLED_WORD}" in defines
    assert f"#define MM3_NUM_REJECTED_WORD {verify.NUM_REJECTED_WORD}" in defines


def test_conditional_rates_are_vllms():
    """`w16_decode.conditional_rates` is vLLM's
    `unconditional_to_conditional_rates` (c_i = p_i / p_{i-1}, 0 after 0)."""
    spec = importlib.util.spec_from_file_location(
        "_w16_decode_rates_only",
        KERNELS.parent / "runtime" / "w16_decode.py",
    )
    text = spec.loader.get_data(spec.origin).decode()
    body = text[text.index("def conditional_rates") :]
    body = body[: body.index("\n\n\n")]
    scope: dict = {"Sequence": list}
    exec(compile("from __future__ import annotations\n" + body, "rates", "exec"), scope)
    rates = scope["conditional_rates"]
    assert rates([1.0, 0.88, 0.0]) == pytest.approx([1.0, 0.88, 0.0])
    assert rates([0.9, 0.45, 0.09]) == pytest.approx([0.9, 0.5, 0.2])
    assert rates([0.5, 0.0, 0.0]) == [0.5, 0.0, 0.0]
