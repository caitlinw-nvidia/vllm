# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replicated W16 operands that no kernel folder's packer produces: the Gemma
gains of the decoder's RMSNorms and the RoPE table.

Both are identical on every TP rank and are built once, at the W16 build,
from the loaded vLLM model (vLLM keeps its own weights), with the arithmetic
of μLLM's materializers (`7893c5d4ea`, `examples/minimax-m31-flash-fp4/
gb300`), so the kernels see the bits μLLM's served step saw:

=====================  ===================  ==================================
operand                shape, dtype         contents (μLLM extern)
=====================  ===================  ==================================
`NormGains.input[L]`   [6144] f32           `1 + w` of layer L's
                                            `input_layernorm` (`norm.L.input`)
`NormGains.post[L]`    [6144] f32           `1 + w` of layer L's
                                            `post_attention_layernorm`
                                            (`norm.L.post`)
`NormGains.final`      [6144] f32           `1 + w` of the final `norm`
                                            (`final_norm`)
`rope_table`           [capacity, 64] bf16  row `p`: `cos(p f)` (32 values)
                                            then `sin(p f)`, `f_i = theta ^
                                            (-2 i / 64)` (`rope_table`)
=====================  ===================  ==================================

Gains. μLLM's replicated transform (`materializers/transforms.py` `_gamma`)
stores `w.float() + 1.0` of the checkpoint's BF16 norm weight `w`. vLLM's
`MiniMAXGemmaRMSNorm` keeps the raw `w` as loaded (BF16, the checkpoint's
bits), and the same expression on it gives the same fp32 bits: the
conversion is exact and the add is one IEEE fp32 rounding, on CPU and GPU
alike. `layer_gains` and `final_gain` give one layer's and the final norm's
gains, `norm_gains` all of them stacked (`NormGains`). Consumers, each an
fp32 [6144] tensor (contiguous, 16-byte aligned: the layout `comm/host.py`
and `allreduce/host.py` check):

- the step's input norm (`step/host.py` `InputNorm`): `input[0]`, μLLM's
  prologue gain `norm.0.input`;
- the receive of layer L (`comm/host.py`): `post[L]`;
- the all-reduce that closes layer L (`allreduce/host.py`):
  `next_input(L)`, i.e. `input[L + 1]`, and `final` after the last layer
  (its normed output is the model's output: no separate final-norm launch).

The kernels' RMS epsilon is compiled in (`_gemma_norm.h` `kNormEpsilon`,
1e-6), so `gemma_gain` refuses norms with another `variance_epsilon`.

RoPE table. μLLM builds its table (`graph/state.py` `rope_table`, `_rope`)
exactly as vLLM builds MiniMax-M3's `cos_sin_cache` (`RotaryEmbeddingBase.
_compute_cos_sin_cache`): fp32 `inv_freq = 1 / theta ** (arange(0, 64, 2) /
64)`, `freqs = einsum("i,j -> ij", arange(capacity), inv_freq)`,
`cat((cos, sin), -1)`, then cast to BF16. vLLM's own cache is not reused: it
stays fp32 when FlashInfer's rotary kernel is selected, and it holds
`max_position_embeddings` rows only. `rope_table` derives `(rotary_dim,
theta)` from the model config as vLLM's `get_rope` does and computes the
table on `device`; on the GPU it equals vLLM's BF16 cache bit for bit on
every shared row (rows are computed independently). CPU and CUDA fp32
`cos`/`sin` may differ by one ulp, so CPU tables serve tests only.

Capacity. The front (`attention/host.py`) inserts a row's K/V and index key
only below `limit = min(table rows, 128 * pages)`, `pages` being the length
of the block-table row it is launched with; a table shorter than that skips
the inserts past its end without an error. `rope_capacity(pages)` is the
least capacity for a `pages`-long table row (μLLM serves `MAX_CAPACITY` =
1,052,672 rows, 8,224 pages, the kernels' page bound) and
`check_rope_table` checks a table against it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

#: Residual width and the norms' compiled-in epsilon (`_gemma_norm.h`).
HIDDEN = 6144
NORM_EPSILON = 1e-6
#: Rotated dimensions per head (partial NeoX RoPE): the front's table width.
ROPE_COLUMNS = 64
#: Tokens of a cache page (one vLLM block) and the kernels' page bound
#: (`_buffers.MAX_PAGES`, att_front's `MAX_PAGES`).
PAGE_TOKENS = 128
MAX_PAGES = 8224
#: μLLM's decode capacity: the RoPE table rows it serves (1,052,672).
MAX_CAPACITY = MAX_PAGES * PAGE_TOKENS
#: Positions an fp32 `arange` holds exactly.
_EXACT_POSITIONS = 1 << 24
#: `rope_parameters` keys of plain, unscaled RoPE (vLLM's `get_rope` reads
#: `rope_theta`, `rope_dim`, `partial_rotary_factor`).
_ROPE_KEYS = frozenset(
    {"rope_type", "type", "rope_theta", "rope_dim", "partial_rotary_factor"}
)


class W16GlueError(ValueError):
    pass


# ----------------------------------------------------------------------------- gains
def gemma_gain(norm: torch.nn.Module | None) -> torch.Tensor:
    """The fp32 Gemma gain `1 + w` of a vLLM `MiniMAXGemmaRMSNorm` (which
    keeps the raw BF16 `w`): μLLM's `_gamma`, on the norm's device."""
    weight = getattr(norm, "weight", None)
    if not isinstance(weight, torch.Tensor):
        raise W16GlueError(f"{type(norm).__name__} has no weight (a missing norm?)")
    if weight.dtype != torch.bfloat16 or tuple(weight.shape) != (HIDDEN,):
        raise W16GlueError(
            f"norm weight: {weight.dtype} {tuple(weight.shape)}, expected the "
            f"checkpoint's torch.bfloat16 ({HIDDEN},)"
        )
    eps = getattr(norm, "variance_epsilon", None)
    if eps != NORM_EPSILON:
        raise W16GlueError(
            f"norm epsilon {eps}; the W16 kernels compile in {NORM_EPSILON}"
        )
    return weight.detach().float() + 1.0


def layer_gains(layer: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """`(input, post)`: the gains of a `MiniMaxM3DecoderLayer`'s
    `input_layernorm` and `post_attention_layernorm` (`norm.L.input`,
    `norm.L.post`), fp32 [6144] each."""
    return (
        gemma_gain(getattr(layer, "input_layernorm", None)),
        gemma_gain(getattr(layer, "post_attention_layernorm", None)),
    )


def final_gain(model: torch.nn.Module) -> torch.Tensor:
    """The gain of a `MiniMaxM3Model`'s final `norm` (`final_norm`), fp32
    [6144]."""
    return gemma_gain(getattr(model, "norm", None))


@dataclass(frozen=True)
class NormGains:
    """The Gemma gains of every decoder layer's two norms and the final norm
    (module docstring): `input` and `post` fp32 [layers, 6144], `final` fp32
    [6144]. Row views are the kernels' operands."""

    input: torch.Tensor
    post: torch.Tensor
    final: torch.Tensor

    @property
    def layers(self) -> int:
        return int(self.input.shape[0])

    def next_input(self, layer: int) -> torch.Tensor:
        """The gain of the all-reduce that closes `layer`: the next layer's
        input norm, or the final norm after the last layer."""
        if not 0 <= layer < self.layers:
            raise W16GlueError(f"no layer {layer} of {self.layers}")
        return self.final if layer == self.layers - 1 else self.input[layer + 1]

    def extern(self, name: str) -> torch.Tensor:
        """The gain μLLM's step binds as extern `name` (`launch_order.json`):
        `norm.<L>.input`, `norm.<L>.post` or `final_norm`."""
        if name == "final_norm":
            return self.final
        kind, _, rest = name.partition(".")
        layer, _, which = rest.partition(".")
        if kind == "norm" and layer.isdigit() and int(layer) < self.layers:
            if which == "input":
                return self.input[int(layer)]
            if which == "post":
                return self.post[int(layer)]
        raise W16GlueError(f"no gain {name!r} (of {self.layers} layers)")

    def validate(self) -> None:
        for name, t, shape in (
            ("input", self.input, (self.layers, HIDDEN)),
            ("post", self.post, (self.layers, HIDDEN)),
            ("final", self.final, (HIDDEN,)),
        ):
            if tuple(t.shape) != shape or t.dtype != torch.float32:
                raise W16GlueError(
                    f"{name}: {t.dtype} {tuple(t.shape)}, expected torch.float32 "
                    f"{shape}"
                )
            if not t.is_contiguous() or t.data_ptr() % 16:
                raise W16GlueError(f"{name} must be contiguous and 16-byte aligned")
        if self.layers < 1:
            raise W16GlueError("no layers")


def norm_gains(
    model: torch.nn.Module, device: torch.device | str | None = None
) -> NormGains:
    """The gains of a loaded vLLM `MiniMaxM3Model` (`layers[L]
    .input_layernorm`, `.post_attention_layernorm`, `norm`), every layer
    local (no pipeline parallelism), on `device` (default: the weights')."""
    layers: Sequence[torch.nn.Module] = model.layers
    count = len(layers)
    start = getattr(model, "start_layer", 0)
    end = getattr(model, "end_layer", count)
    if count < 1 or (start, end) != (0, count):
        raise W16GlueError(
            f"layers [{start}, {end}) of {count}: the W16 step needs every layer"
        )

    inputs, posts = zip(*(layer_gains(layer) for layer in layers))
    out = NormGains(
        input=torch.stack(inputs), post=torch.stack(posts), final=final_gain(model)
    )
    if device is not None:
        out = NormGains(out.input.to(device), out.post.to(device), out.final.to(device))
    out.validate()
    return out


# ----------------------------------------------------------------------------- RoPE
@dataclass(frozen=True)
class RopeParameters:
    """What the table depends on: rotated dimensions and base."""

    rotary_dim: int
    theta: float


def _field(config: object, name: str) -> object:
    if isinstance(config, Mapping):
        return config.get(name)
    return getattr(config, name, None)


def rope_parameters(config: object) -> RopeParameters:
    """`(rotary_dim, theta)` of the model's RoPE, derived as vLLM's
    `get_rope` derives them for MiniMax-M3 (`get_rope(config.head_dim,
    rope_parameters=config.rope_parameters)`): `rope_theta` (default
    10000), then `rope_dim`, else `int(head_dim * partial_rotary_factor)`.

    `config` is the text config as vLLM holds it (`MiniMaxM3Model.config`,
    an object or a mapping), whose `rope_parameters` `patch_rope_parameters`
    has normalized. Refuses anything but plain unscaled RoPE, and a declared
    `rotary_dim` that disagrees."""
    head_dim = _field(config, "head_dim")
    if not isinstance(head_dim, int) or head_dim < 2:
        raise W16GlueError(f"head_dim {head_dim!r}")
    params = _field(config, "rope_parameters")
    if not isinstance(params, Mapping):
        raise W16GlueError(f"rope_parameters {params!r} is not a mapping")
    unknown = sorted(set(params) - _ROPE_KEYS)
    if unknown or any(isinstance(v, Mapping) for v in params.values()):
        raise W16GlueError(
            f"rope_parameters {dict(params)} (unknown or per-layer-type keys "
            f"{unknown}): the table is plain unscaled RoPE"
        )
    rope_type = params.get("rope_type", params.get("type", "default"))
    if rope_type != "default":
        raise W16GlueError(f"RoPE type {rope_type!r}: the table is plain RoPE")
    theta = params.get("rope_theta", 10000)
    if not isinstance(theta, (int, float)) or not theta > 0:
        raise W16GlueError(f"rope_theta {theta!r}")
    rotary_dim = params.get("rope_dim")
    if rotary_dim and not isinstance(rotary_dim, int):
        raise W16GlueError(f"rope_dim {rotary_dim!r}")
    if not rotary_dim:
        factor = params.get("partial_rotary_factor", 1.0)
        if not isinstance(factor, (int, float)) or not 0.0 < factor <= 1.0:
            raise W16GlueError(f"partial_rotary_factor {factor!r}")
        rotary_dim = int(head_dim * factor)
    declared = _field(config, "rotary_dim")
    if declared is not None and declared != rotary_dim:
        raise W16GlueError(
            f"the config declares rotary_dim {declared}; its RoPE parameters give "
            f"{rotary_dim}"
        )
    return RopeParameters(int(rotary_dim), theta)


def rope_capacity(pages: int = MAX_PAGES) -> int:
    """The least RoPE table rows for a block-table row of `pages` pages: 128
    per page (the front's `limit = min(rows, 128 * pages)`)."""
    if not 1 <= pages <= MAX_PAGES:
        raise W16GlueError(f"pages {pages} outside [1, {MAX_PAGES}]")
    return pages * PAGE_TOKENS


def cos_sin_table(
    capacity: int, rotary_dim: int, theta: float, device: torch.device | str
) -> torch.Tensor:
    """BF16 [capacity, rotary_dim]: row `p` is `cos(p * inv_freq)` then
    `sin(p * inv_freq)`; μLLM's `graph/state.py` `_rope`, operation for
    operation (vLLM's `_compute_cos_sin_cache` in fp32, cast to BF16)."""
    if not 1 <= capacity <= _EXACT_POSITIONS:
        raise W16GlueError(f"RoPE capacity {capacity} outside [1, {_EXACT_POSITIONS}]")
    if rotary_dim < 2 or rotary_dim % 2:
        raise W16GlueError(f"rotary_dim {rotary_dim} must be even and positive")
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


def rope_table(
    config: object, capacity: int, device: torch.device | str
) -> torch.Tensor:
    """The front's RoPE table, BF16 [capacity, 64], from the model config
    (`rope_parameters`), computed on `device` (the GPU for vLLM's bits).
    `capacity` is at least `rope_capacity(pages)`; μLLM serves
    `MAX_CAPACITY`."""
    p = rope_parameters(config)
    if p.rotary_dim != ROPE_COLUMNS:
        raise W16GlueError(
            f"rotary_dim {p.rotary_dim}: the W16 front rotates {ROPE_COLUMNS} "
            "dimensions"
        )
    return cos_sin_table(capacity, p.rotary_dim, p.theta, device)


def check_rope_table(table: torch.Tensor, pages: int) -> None:
    """`table` is a front RoPE table for block-table rows of `pages` pages:
    BF16 [>= 128 pages, 64], contiguous, 16-byte aligned."""
    if table.dim() != 2 or table.shape[1] != ROPE_COLUMNS:
        raise W16GlueError(f"rope table {tuple(table.shape)}, expected [rows, 64]")
    if table.dtype != torch.bfloat16:
        raise W16GlueError(f"rope table {table.dtype}, expected torch.bfloat16")
    if not table.is_contiguous() or table.data_ptr() % 16:
        raise W16GlueError("the rope table must be contiguous and 16-byte aligned")
    need = rope_capacity(pages)
    if table.shape[0] < need:
        raise W16GlueError(
            f"rope table of {table.shape[0]} rows < 128 x {pages} pages = {need}: "
            "the front would skip the inserts past it"
        )


__all__ = [
    "HIDDEN",
    "MAX_CAPACITY",
    "MAX_PAGES",
    "NORM_EPSILON",
    "NormGains",
    "PAGE_TOKENS",
    "ROPE_COLUMNS",
    "RopeParameters",
    "W16GlueError",
    "check_rope_table",
    "cos_sin_table",
    "final_gain",
    "gemma_gain",
    "layer_gains",
    "norm_gains",
    "rope_capacity",
    "rope_parameters",
    "rope_table",
]
