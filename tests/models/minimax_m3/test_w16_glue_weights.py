# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the W16 glue operands (`specialized_decode/kernels/w16/glue/
weights.py`): the norms' Gemma gains and the RoPE table, bit for bit against
μLLM's materializers, and their layout against the W16 launchers that take
them.

The W16 modules are loaded from this tree by path under a private package
name (`_w16_kernels_under_test`), without running the kernel packages'
`__init__.py`; of vLLM, `nvrtc.py` imports `vllm.envs`, and with it the
`vllm` package. The bitwise checks run against two references: `pinned`, a
verbatim copy of μLLM's arithmetic (always), and `mullm`, μLLM's own
functions, imported from its MiniMax-M3.1 example
(`examples/minimax-m31-flash-fp4/gb300` and the repository's `python/`) on
`sys.path` and skipped when it is not importable:

    PYTHONPATH=<mullm>/python:<mullm>/examples/minimax-m31-flash-fp4/gb300 \\
        pytest tests/models/minimax_m3/test_w16_glue_weights.py

Where both run, they agree, so the pinned copy is μLLM's. `MINIMAX_M31_CONFIG`
(the checkpoint's `config.json`) and `MINIMAX_M31_CHECKPOINT` (its directory)
add the real config's and real weights' cases.
"""

import functools
import importlib
import json
import os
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
ALIAS = "_w16_kernels_under_test"
#: μLLM's W16 decode step as launched (test data recorded from μLLM): each
#: launch's build, entry, attributes and argument provenance.
LAUNCH_ORDER = Path(__file__).with_name("w16_launch_order.json")
#: RoPE fields of MiniMax-M3.1-Flash's `config.json` (`text_config`, revision
#: 54e4e69dfc452b1e94a426c24a4fdeeaa8e3ad5e).
REAL_ROPE = {
    "head_dim": 128,
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.5,
    "rotary_dim": 64,
    "max_position_embeddings": 1048576,
}
LAYERS = 60
#: μLLM's checkpoint-name prefix and served RoPE constants (`model.py`:
#: `TEXT_PREFIX`, `ROTARY_DIM`, `ROPE_THETA`, `MAX_PAGES`, `MAX_CAPACITY`).
TEXT_PREFIX = "language_model.model."
SERVED_ROPE = {
    "rotary_dim": 64,
    "theta": 10_000_000,
    "max_pages": 8224,
    "max_capacity": 1_052_672,
}


def _pinned_gamma(weight: torch.Tensor) -> torch.Tensor:
    """μLLM's `materializers/transforms.py` `_gamma` (7893c5d4ea) on the
    checkpoint tensor."""
    return weight.float() + 1.0


def _pinned_rope(
    capacity: int, device: str, rotary_dim: int, theta: float
) -> torch.Tensor:
    """μLLM's `graph/state.py` `_rope` (7893c5d4ea)."""
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float, device=device)
            / rotary_dim
        )
    )
    positions = torch.arange(capacity, dtype=torch.float, device=device)
    freqs = torch.einsum("i,j -> ij", positions, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.bfloat16)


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
def glue():
    return _w16("glue.weights")


@pytest.fixture(scope="module")
def mullm():
    """μLLM's example modules (skips when they are not importable)."""
    model = pytest.importorskip("model")
    if getattr(getattr(model, "TARGET", None), "repository", None) != (
        "MiniMaxAI/MiniMax-M3.1-Flash"
    ):
        pytest.skip("`model` is not μLLM's MiniMax-M3.1 example")
    return SimpleNamespace(
        model=model,
        layout=importlib.import_module("layout"),
        state=importlib.import_module("graph.state"),
        checkpoint=importlib.import_module("materializers.checkpoint"),
        components=importlib.import_module("materializers.components"),
        transforms=importlib.import_module("materializers.transforms"),
    )


@pytest.fixture(params=["pinned", "mullm"])
def reference(request):
    """μLLM's materializer arithmetic: `gammas(tensors)(name)` (the gain of
    checkpoint tensor `name`), `rope(capacity, device, rotary_dim, theta)`,
    `served_rope()` (the served table) and the served constants."""
    if request.param == "pinned":
        return SimpleNamespace(
            prefix=TEXT_PREFIX,
            gammas=lambda tensors: lambda name: _pinned_gamma(tensors[name]),
            rope=_pinned_rope,
            served_rope=lambda: _pinned_rope(
                SERVED_ROPE["max_capacity"],
                "cpu",
                SERVED_ROPE["rotary_dim"],
                SERVED_ROPE["theta"],
            ),
            **SERVED_ROPE,
        )
    mullm = request.getfixturevalue("mullm")
    m = mullm.model
    return SimpleNamespace(
        prefix=m.TEXT_PREFIX,
        gammas=lambda tensors: functools.partial(
            mullm.transforms._gamma, _synthetic_source(mullm, tensors)
        ),
        rope=mullm.state._rope,
        served_rope=lambda: mullm.state.rope_table(m.MAX_CAPACITY, "cpu"),
        rotary_dim=m.ROTARY_DIM,
        theta=m.ROPE_THETA,
        max_pages=m.MAX_PAGES,
        max_capacity=m.MAX_CAPACITY,
    )


def _bits(t: torch.Tensor) -> torch.Tensor:
    view = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[t.dtype]
    return t.contiguous().view(view)


def assert_same_bits(got: torch.Tensor, want: torch.Tensor, what: str) -> None:
    assert got.dtype == want.dtype, f"{what}: {got.dtype} != {want.dtype}"
    assert got.shape == want.shape, f"{what}: {tuple(got.shape)} != {tuple(want.shape)}"
    differ = (_bits(got) != _bits(want)).nonzero()
    assert differ.numel() == 0, (
        f"{what}: {differ.shape[0]} elements differ, first at "
        f"{differ[0].tolist()}: {got[tuple(differ[0])]} != {want[tuple(differ[0])]}"
    )


# ----------------------------------------------------------------------------- gains
class _Norm(torch.nn.Module):
    """vLLM's `MiniMAXGemmaRMSNorm` as loaded (its module imports the whole
    model stack, which these CPU tests do without): the same attributes, a
    BF16 `weight` parameter holding the checkpoint's bits (the default weight
    loader's copy) and `variance_epsilon`."""

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.zeros(weight.shape, dtype=torch.bfloat16), requires_grad=False
        )
        self.weight.data.copy_(weight)
        self.variance_epsilon = eps


def _layer_names(prefix: str, layer: int) -> tuple[str, str]:
    p = f"{prefix}layers.{layer}."
    return f"{p}input_layernorm.weight", f"{p}post_attention_layernorm.weight"


def _backbone(read, prefix: str, layers: int = LAYERS) -> torch.nn.Module:
    """A stand-in of vLLM's `MiniMaxM3Model` with the norms `read(name)`
    gives (checkpoint names)."""
    model = torch.nn.Module()
    blocks = []
    for layer in range(layers):
        block = torch.nn.Module()
        inp, post = _layer_names(prefix, layer)
        block.input_layernorm = _Norm(read(inp))
        block.post_attention_layernorm = _Norm(read(post))
        blocks.append(block)
    model.layers = torch.nn.ModuleList(blocks)
    model.norm = _Norm(read(f"{prefix}norm.weight"))
    model.start_layer, model.end_layer = 0, layers
    return model


def _every_bf16(count: int, seed: int) -> torch.Tensor:
    """`count` BF16 values cycling through every non-NaN bit pattern, in a
    seeded order (so every value meets the `+ 1.0`)."""
    values = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    values = values.view(torch.bfloat16)
    values = values[~values.isnan()]
    order = torch.randperm(
        values.numel(), generator=torch.Generator().manual_seed(seed)
    )
    return values[order][torch.arange(count) % values.numel()]


def _synthetic_source(mullm, tensors: dict[str, torch.Tensor]):
    """μLLM's `CheckpointSource` (name, shape and dtype checks) over
    `tensors`."""

    class Source(mullm.checkpoint.CheckpointSource):
        def __init__(self) -> None:
            super().__init__(mullm.model.MINIMAX_M3, "synthetic")

        def _read(self, name, dim, start, length):
            return tensors[name].narrow(dim, start, length)

        def _scalar(self, name):
            return tensors[name]

    return Source()


def test_gains_every_bf16_value(glue, reference):
    """Synthetic: all 121 norms over every non-NaN BF16 weight value (zeros,
    -1, subnormals, ties of the fp32 add, infinities) against μLLM's
    `_gamma`, stacked (`norm_gains`) and one at a time (`layer_gains`,
    `final_gain`)."""
    prefix = reference.prefix
    names = [n for layer in range(LAYERS) for n in _layer_names(prefix, layer)]
    names.append(f"{prefix}norm.weight")
    pool = _every_bf16(len(names) * glue.HIDDEN, seed=0).view(len(names), -1)
    tensors = {name: pool[i].clone() for i, name in enumerate(names)}
    gamma = reference.gammas(tensors)
    model = _backbone(tensors.__getitem__, prefix)
    gains = glue.norm_gains(model)
    for layer in range(LAYERS):
        inp, post = _layer_names(prefix, layer)
        one_input, one_post = glue.layer_gains(model.layers[layer])
        for got in (gains.input[layer], one_input):
            assert_same_bits(got, gamma(inp), inp)
        for got in (gains.post[layer], one_post):
            assert_same_bits(got, gamma(post), post)
    final = f"{prefix}norm.weight"
    for got in (gains.final, glue.final_gain(model)):
        assert_same_bits(got, gamma(final), final)


def _checkpoint_sources(mullm):
    from scripts.validation.reference.weights import RandomSource

    yield "random", RandomSource(mullm.model.MINIMAX_M3, 0)
    directory = os.environ.get("MINIMAX_M31_CHECKPOINT")
    if directory:
        yield "checkpoint", mullm.checkpoint.SafetensorsCheckpoint(Path(directory))


def test_gains_match_mullm_replicated_transform(glue, mullm):
    """Config-real: the real model's 60 layers and dimensions, μLLM's
    `ReplicatedTransform` (the served `norm.<L>.{input,post}` units) and its
    `final_norm` gain, over μLLM's synthetic checkpoint (`RandomSource`) and,
    with `MINIMAX_M31_CHECKPOINT`, the real one."""
    pytest.importorskip("scripts.validation.reference.weights")
    transform = mullm.components.all_transforms(mullm.layout.W16)["replicated"]
    prefix = mullm.model.TEXT_PREFIX
    for kind, source in _checkpoint_sources(mullm):
        gains = glue.norm_gains(_backbone(source.tensor, prefix))
        assert gains.layers == LAYERS
        for layer in range(LAYERS):
            unit = mullm.transforms.unit_name(layer)
            packed = transform.packed(source, unit, ("replicated",))["replicated"]
            assert_same_bits(gains.input[layer], packed["norm.input"], f"{kind} {unit}")
            assert_same_bits(gains.post[layer], packed["norm.post"], f"{kind} {unit}")
        # The `global` unit's final_norm, without materializing its embedding.
        want = mullm.transforms._gamma(source, f"{prefix}norm.weight")
        assert_same_bits(gains.final, want, f"{kind} final_norm")


def test_gains_rows_fit_the_launchers_and_the_served_order(glue):
    """Each gain row is what `comm/host.py` and `allreduce/host.py` take, and
    the accessors follow the served step's gamma externs
    (`w16_launch_order.json`: prologue `norm.0.input`, receive L
    `norm.L.post`, the all-reduce closing L `norm.(L+1).input`, then
    `final_norm`)."""
    comm = _w16("comm.host")
    allreduce = _w16("allreduce.host")
    weights = {}

    def read(name: str) -> torch.Tensor:
        g = torch.Generator().manual_seed(len(weights))
        weights[name] = (0.1 * torch.randn(glue.HIDDEN, generator=g)).bfloat16()
        return weights[name]

    gains = glue.norm_gains(_backbone(read, "", layers=LAYERS))
    rows = allreduce.LamportPlan.of().rows
    width = allreduce.LamportPlan.of().width
    bf16 = torch.zeros(rows, width, dtype=torch.bfloat16)
    for layer in range(LAYERS):
        for gamma in (gains.input[layer], gains.post[layer], gains.next_input(layer)):
            comm._rows(bf16, gamma, bf16, bf16, torch.zeros(rows, width))
            allreduce._check(gamma, "gamma", (width,), torch.float32)

    order = json.loads(LAUNCH_ORDER.read_text())["decode"]
    target = {
        "mm3.prologue",
        "mm3c.kcomm_receive",
        "mm3c.kcomm_receive_route_q_row",
        "mm3.allreduce_gemma",
        "mm3.allreduce_moe_gemma",
    }
    layer, seen = -1, []
    for launch in order:
        entry = launch["entry"]
        if entry.startswith("mm3c.att_front"):
            layer = int(launch["inputs"]["gamma"]["extern"].split(".")[1])
        if entry not in target or layer >= LAYERS:
            continue
        name = launch["inputs"]["gamma"]["extern"]
        if entry == "mm3.prologue":
            expected = gains.input[0]
        elif "receive" in entry:
            expected = gains.post[layer]
        else:
            expected = gains.next_input(layer)
            if layer == LAYERS - 1:
                layer = LAYERS  # the draft's all-reduces follow
        assert gains.extern(name).data_ptr() == expected.data_ptr(), (entry, name)
        seen.append(name)
    assert len(seen) == 1 + 2 * LAYERS and seen[-1] == "final_norm"


def test_gains_refuse_what_the_kernels_cannot_take(glue):
    def make(**changes) -> torch.nn.Module:
        model = _backbone(
            lambda _: torch.zeros(glue.HIDDEN, dtype=torch.bfloat16), "", 3
        )
        for key, value in changes.items():
            setattr(model, key, value)
        return model

    model = make()
    model.layers[1].input_layernorm.weight = torch.nn.Parameter(
        torch.zeros(glue.HIDDEN), requires_grad=False
    )
    with pytest.raises(glue.W16GlueError, match="bfloat16"):
        glue.norm_gains(model)
    model = make()
    model.layers[2].post_attention_layernorm.variance_epsilon = 1e-5
    with pytest.raises(glue.W16GlueError, match="epsilon"):
        glue.norm_gains(model)
    with pytest.raises(glue.W16GlueError, match="every layer"):
        glue.norm_gains(make(start_layer=1))
    with pytest.raises(glue.W16GlueError, match="no weight"):
        glue.norm_gains(make(norm=torch.nn.Identity()))
    gains = glue.norm_gains(make())
    with pytest.raises(glue.W16GlueError):
        gains.next_input(3)
    for name in ("norm.3.input", "norm.0.pre", "final", "norm.x.post"):
        with pytest.raises(glue.W16GlueError):
            gains.extern(name)


# ----------------------------------------------------------------------------- RoPE
def _vllm_config(**rope) -> SimpleNamespace:
    """The text config as vLLM holds it: `patch_rope_parameters` has moved
    the legacy fields into `rope_parameters`."""
    fields = {**REAL_ROPE, **rope}
    return SimpleNamespace(
        head_dim=fields["head_dim"],
        rotary_dim=fields["rotary_dim"],
        max_position_embeddings=fields["max_position_embeddings"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": fields["rope_theta"],
            "partial_rotary_factor": fields["partial_rotary_factor"],
        },
    )


@pytest.mark.parametrize(
    "capacity, rotary_dim, theta",
    [
        (1, 64, 10000000),
        (4099, 64, 10000000),
        (300, 64, 1e7),
        (1000, 128, 5000000),
        (777, 32, 10000),
        (130, 2, 3.5),
    ],
)
def test_cos_sin_table(glue, reference, capacity, rotary_dim, theta):
    """Synthetic: μLLM's `_rope` for other sizes, widths and bases."""
    got = glue.cos_sin_table(capacity, rotary_dim, theta, "cpu")
    want = reference.rope(capacity, "cpu", rotary_dim, theta)
    assert_same_bits(got, want, f"rope {capacity} x {rotary_dim}, theta {theta}")


def _real_configs():
    yield "vllm", _vllm_config()
    path = os.environ.get("MINIMAX_M31_CONFIG")
    if path:
        text = json.loads(Path(path).read_text())["text_config"]
        assert {k: text[k] for k in REAL_ROPE} == REAL_ROPE
        # What `patch_rope_parameters` makes of the legacy fields.
        rope = {k: text[k] for k in ("rope_theta", "partial_rotary_factor")}
        yield "file", {**text, "rope_parameters": {"rope_type": "default", **rope}}


def test_rope_table_at_full_capacity(glue, reference):
    """Config-real: the checkpoint's RoPE fields give μLLM's constants and
    its served table (1,052,672 rows), bit for bit."""
    r = reference
    assert glue.MAX_CAPACITY == r.max_capacity == glue.rope_capacity(r.max_pages)
    want = r.served_rope()
    for kind, config in _real_configs():
        p = glue.rope_parameters(config)
        assert (p.rotary_dim, p.theta) == (r.rotary_dim, r.theta), kind
        got = glue.rope_table(config, glue.MAX_CAPACITY, "cpu")
        assert_same_bits(got, want, f"{kind} rope_table")


def test_rope_table_fits_the_front(glue):
    """The table passes `attention/host.py`'s operand check, and its capacity
    covers the front's insert limit for every page count."""
    attention = _w16("attention.host")
    buffers = _w16("_buffers")
    assert glue.MAX_PAGES == buffers.MAX_PAGES == attention.MAX_PAGES
    assert glue.PAGE_TOKENS == attention.PAGE_TOKENS
    table = glue.rope_table(_vllm_config(), glue.rope_capacity(5), "cpu")
    attention._check(table, "rope_table", (-1, 64), torch.bfloat16)
    glue.check_rope_table(table, 5)
    with pytest.raises(glue.W16GlueError, match="skip the inserts"):
        glue.check_rope_table(table, 6)
    with pytest.raises(glue.W16GlueError):
        glue.check_rope_table(table.float(), 5)
    for pages in (1, 4096, glue.MAX_PAGES):
        assert min(glue.MAX_CAPACITY, pages * attention.PAGE_TOKENS) == (
            glue.rope_capacity(pages)
        )
    for pages in (0, glue.MAX_PAGES + 1):
        with pytest.raises(glue.W16GlueError):
            glue.rope_capacity(pages)


@pytest.mark.parametrize(
    "config, match",
    [
        (_vllm_config(rotary_dim=32), "declares rotary_dim"),
        (
            SimpleNamespace(
                head_dim=128, rope_parameters={"rope_type": "yarn", "factor": 4.0}
            ),
            "unknown",
        ),
        (
            SimpleNamespace(head_dim=128, rope_parameters={"rope_type": "linear"}),
            "RoPE type",
        ),
        (
            SimpleNamespace(
                head_dim=128,
                rope_parameters={"full_attention": {"rope_theta": 1e6}},
            ),
            "per-layer-type",
        ),
        (SimpleNamespace(head_dim=128, rope_theta=1e7), "not a mapping"),
        (_vllm_config(partial_rotary_factor=0.0), "partial_rotary_factor"),
    ],
)
def test_rope_parameters_refuse_other_ropes(glue, config, match):
    with pytest.raises(glue.W16GlueError, match=match):
        glue.rope_parameters(config)


def test_rope_parameters_follow_get_rope(glue):
    """`rope_dim` wins over the factor, the factor defaults to 1, theta to
    10000 (vLLM's `get_rope`); the W16 table needs 64 rotated dims."""
    p = glue.rope_parameters(
        SimpleNamespace(head_dim=128, rope_parameters={"rope_dim": 64})
    )
    assert (p.rotary_dim, p.theta) == (64, 10000)
    p = glue.rope_parameters({"head_dim": 64, "rope_parameters": {"rope_theta": 5e6}})
    assert (p.rotary_dim, p.theta) == (64, 5e6)
    full = {"head_dim": 128, "rope_parameters": {"rope_theta": 1e7}}
    with pytest.raises(glue.W16GlueError, match="rotates 64"):
        glue.rope_table(full, 8, "cpu")
