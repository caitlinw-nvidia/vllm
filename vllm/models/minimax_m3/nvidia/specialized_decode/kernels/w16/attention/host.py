# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation of the W16 MSA attention on vLLM's paged NVFP4 caches.

Seven builds of μLLM `7e621a1493` (`examples/minimax-m31-flash-fp4/gb300`)
that keep the K/V cache, and in two fronts also the index keys, in vLLM's
paged NVFP4 planes instead of μLLM's contiguous E4M3 caches. Each is the
served build of the same name without the suffix (`front_msa`, `back`, ...)
with the paged cache read by pointer and its block-table row after it. A
port of μLLM's host preparation (`kernels/cake/katt_f/`, `katt_b/`):

- `FrontMsaPaged`: K-ATT-F, the layer's QKV GEMV, head epilogues, cache
  inserts and index scan (`front_msa_vllm_kv`, `front_msa_vllm_ik`; entries
  `mm3c.att_front_s3a_msa_vllm_kv` / `_vllm_ik`;
  `att_front_vllm_kv.cpp` `PrepareVllmFull`).
- `FrontMsaSp4Paged`: AF-SP4's producer, that front also publishing its
  lists to the tray's `sp4_lists` and its tagged scores to its own
  `sp4_scores` slice (`front_msa_sp4_vllm_kv`, `front_msa_sp4_vllm_ik`;
  `mm3c.att_front_s3a_sp4_msa_vllm_kv` / `_vllm_ik`;
  `att_front_sp4_vllm_kv.cpp` `PrepareVllmSp4`).
- `BackPaged`: K-ATT-B, the select, attend, o_proj and the attention
  all-reduce publish (`back_vllm_kv`; `mm3c.katt_b_publish`, layers 0-2),
  with its routed forms `BackRoutePaged` (`back_route_vllm_kv`;
  `mm3c.katt_b_publish_route_otag`, the lo graph's layers 3-59) and
  `BackRouteGatherPaged` (`back_route_gather_vllm_kv`;
  `mm3c.katt_b_publish_route_gather`, the hi graph's): `katt_b.cpp`
  `Launch` with `katt_b/kernel.py` `VLLM_KV_HOST_EDITS`.

Paged planes. A vLLM block is one 128-token page; a slot (the K, V or index
keys of one block) holds 128 rows of 64 NVFP4 code bytes, then 128 rows of
8 E4M3 scales (the `72` below is 64 + 8):

- `kv` u8 `[blocks, 2, 128, 72]` (K, V), with `kv_table` int32 `[pages]`;
- `vllm_ik` fronts: `index_k` u8 `[blocks, 128, 72]`, with `ik_table`
  int32 `[pages]`. The `vllm_kv` fronts keep the contiguous E4M3 index keys
  `[pages, 128, 128]`, read through a TMA map.

A table maps logical page `p` to its block. `pages` is the table's length
(the `vllm_kv` front's `index_k` pages, which `kv_table` must match; the
`vllm_ik` front's `ik_table`). The kernels read table entries below `pages`
and insert only below `limit = min(rope rows, 128 pages)`, so the caller
fills each table through `pages` before the launch: an entry left zero
sends its page to block 0. A plane holds 1 to 8,224 blocks.

Kernel signatures (Cake's physical parameter order: `kernels.json`
`launch.parameters`, against which each launch checks its argument list):

    kernel_mm3c_att_front(
        CUtensorMap IndexK,             // vllm_ik: u8* IndexK, int* IkTable
        CUtensorMap W, CUtensorMap S, u32* Iq, u32* Qkv, u32* Normed,
        int* Control, u32* Rope, float* Gamma, u8* Kv, int* KvTable,
        u32* IndexKW,                   // vllm_ik: u8* IndexKW
        u32* Flags, float* Scores, u32* Lists, u32* Q, u64* Trace,
        int pages, int head, int modulus, int residue, int rows, int limit
        // sp4: int list_buffer, int ordinal, u32* Epoch, u64* ScoresTag,
        //      u64 TrayLists[4]
    )
    kernel_mm3c_katt_b(
        u8* KV, int* KvTable, CUtensorMap W, u32* Lists, float* Scores,
        bf16* Q, int* Control, u8* S, int* Arrivals, int* Sel, bf16* O,
        u32* O32, bf16* Y, u64* Trace, int pages, float scale_log2,
        int rank, int publish_buffer, u64 peers[16]
        // route: u32* Residual, float* RouteFold, float* RouteGate,
        //        u64 route_peers[16], int* Epoch, then
        //   back_route:        int ordinal, u64* OWords
        //   back_route_gather: int list_buffer, int ordinal,
        //                      u64 sp4_bases[5], u64* OWords
    )

Fixed arguments: `Iq`, `Qkv`, `Trace` and `Y` null; `rows` 4; `IndexKW`
the `index_k` tensor; `O` and `O32` the `katt_b_o` workspace (unused by the
O-TAG hand-off, but required); `scale_log2` fp32(1 / sqrt(128)) *
fp32(log2 e). TMA maps (uint8, 128-byte swizzle unless noted): the front's
`W` over `qkv_w` [1408, 6144] as {128 B, 1408, 48 segments}, box {128, 16,
24}; its `S` over `qkv_s` [1408, 192], box {96, 16}, no swizzle; the
`vllm_kv` front's `IndexK` over `index_k` as {128, 128 pages}, box {128,
128}; the back's `W` over `o_w` [6144, 512], box {128, 64}.

Launch: the front 112 CTAs (7 clusters of 16 by the cubin's
`__cluster_dims__`, no launch-time cluster, as μLLM), 384 threads
(`vllm_kv`) or 512 (`vllm_ik`), 231,168 B of dynamic shared memory; the
back 96 CTAs (6 clusters of 16, also set at launch, as μLLM), 288 threads,
136,576 / 144,896 / 158,208 B. All allow the non-portable cluster size
(16 > 8) and launch with PDL.

Cross-GPU operands (`_buffers`, from the arena of the launch's graph, `lo`
or `hi`): `peers` every rank's `ar` slice, `route_peers` every rank's
`route` slice, `OWords` this rank's `otag` slice, `sp4_bases` this rank's
`sp4_lists` then the tray ranks' `sp4_scores` (`W16Buffers.sp4_bases`),
`TrayLists` the tray ranks' `sp4_lists` (`W16Buffers.tray_lists`) and
`ScoresTag` this rank's `sp4_scores`. The static `publish_buffer`,
`list_buffer` and `ordinal` come from `_buffers.ExchangeSchedule`.

Status: on one GB300, μLLM's paged parity tests (evidence E6229) found five
of these builds (`front_msa_vllm_kv`, `front_msa_vllm_ik` and the three
backs) bit-identical to their served twins under shuffled block tables; the
two sp4 fronts were not tested as builds. This module's launch code has not
run on a GPU yet. The `vllm_ik` builds need NVRTC 13.4 or newer (their scan's
PTX QMUL4).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple

import torch

from .. import _launch, nvrtc
from .._buffers import (
    AR,
    CONTROL_WORDS,
    FRONT_FLAG_WORDS,
    MAX_BLOCKS,
    MAX_PAGES,
    OTAG,
    ROUTE,
    SP4_LISTS,
    SP4_SCORES,
)

if TYPE_CHECKING:
    from .._buffers import BufferSpec, Graph, W16Buffers
    from .weights import AttentionWeights, RouteWeights

#: `vllm_kv`: the K/V cache paged; `vllm_ik`: the index keys paged too.
Form = Literal["vllm_kv", "vllm_ik"]
FRONT_BUILDS: dict[str, str] = {
    "vllm_kv": "attention/front_msa_vllm_kv",
    "vllm_ik": "attention/front_msa_vllm_ik",
}
FRONT_SP4_BUILDS: dict[str, str] = {
    "vllm_kv": "attention/front_msa_sp4_vllm_kv",
    "vllm_ik": "attention/front_msa_sp4_vllm_ik",
}
BACK = "attention/back_vllm_kv"
BACK_ROUTE = "attention/back_route_vllm_kv"
BACK_ROUTE_GATHER = "attention/back_route_gather_vllm_kv"
SYMBOL_FRONT = "kernel_mm3c_att_front"
SYMBOL_BACK = "kernel_mm3c_katt_b"

#: TP ranks, ranks of a tray (AF-SP4's sources) and verify rows.
WORLD = 16
TRAY = 4
ROWS = 4
#: Head dimension, tokens of a page (one vLLM block), query and index heads.
DIM = 128
PAGE_TOKENS = 128
Q_HEADS = 4
INDEX_HEADS = 4
#: Bytes of an NVFP4 slot row: 64 code bytes, then its 8 scales.
FP4_ROW_BYTES = 72
HIDDEN = 6144
#: Rows of the W16 fused QKV weight (q 4 heads, k, v, index_q 4, index_k).
QKV_ROWS = 1408
#: `lists` slots per row and entries per list.
SLOTS = 152
LIST = 4
#: K-ATT-F: 7 CGA-16 clusters.
FRONT_GRID = 112
#: K-ATT-B's spread role map: 6 clusters of 16 CTAs, each CTA o_proj's 64
#: output features; o_proj's K, the select's top-k, the arrival words.
CLUSTER = 16
BACK_GRID = 6 * CLUSTER
OPROJ_COLUMNS = 64
O_K = Q_HEADS * DIM
TOP_K = 16
ARRIVAL_WORDS = 4
ROUTE_EXPERTS = 128
#: `ar`/`route` buffers, AF-SP4 list buffers, epoch-tag ordinals (6 bits).
BUFFERS = 3
LIST_BUFFERS = 3
ORDINALS = 64
#: K-ATT-B's `o` workspace (`_buffers.KATT_B_WORKSPACE`): bf16 [4, 512].
WORKSPACE_BYTES = ROWS * O_K * 2
_INT32_MAX = 2**31 - 1
#: Byte tensors (μLLM checks `bits == 8` only).
_BYTES = (torch.uint8, torch.int8, torch.float8_e4m3fn, torch.float8_e5m2)


def _fp32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


#: `host_common.h` `ScoreFactor`: fp32(1 / sqrt(128)) * fp32(log2 e) in fp32
#: (the exact double product of two fp32 values, rounded once).
SCALE_LOG2 = _fp32(_fp32(1.0 / math.sqrt(DIM)) * _fp32(1.4426950408889634))

#: `kernels.json` function attributes -> CUDA driver attributes.
_FUNCTION_ATTRIBUTES = {
    "non_portable_cluster_size_allowed": (
        "CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED"
    ),
}

Named = list[tuple[str, _launch.Arg]]


# ----------------------------------------------------------------------------- plan
@dataclass(frozen=True)
class AttentionPlan:
    """A build's recorded launch (`kernels.json` `launch`)."""

    build: str
    symbol: str
    block: tuple[int, int, int]
    cluster: tuple[int, int, int]
    shared_bytes: int
    parameters: tuple[str, ...]
    function_attributes: tuple[tuple[str, int], ...]

    @classmethod
    def of(cls, build: str, symbol: str) -> AttentionPlan:
        spec = nvrtc.KernelBuild(build).spec["launch"]
        if spec["kernel_symbol"] != symbol or not spec["use_pdl"]:
            raise ValueError(f"{build}: unexpected launch record")
        if spec["cooperative"] or spec["cluster_dimensions"] != [CLUSTER, 1, 1]:
            raise ValueError(f"{build}: unexpected cluster record")
        attributes = tuple((str(k), int(v)) for k, v in spec["function_attributes"])
        unknown = [k for k, _ in attributes if k not in _FUNCTION_ATTRIBUTES]
        if unknown:
            raise ValueError(f"{build}: unknown function attributes {unknown}")
        return cls(
            build,
            symbol,
            tuple(spec["block"]),
            tuple(spec["cluster_dimensions"]),
            int(spec["shared_memory_bytes"]),
            tuple(p["name"] for p in spec["parameters"]),
            attributes,
        )

    def arguments(self, named: Named) -> list[_launch.Arg]:
        """`named`'s arguments, which must name exactly the build's
        parameters in Cake's physical order."""
        names = tuple(name for name, _ in named)
        if names != self.parameters:
            raise RuntimeError(
                f"{self.build}: arguments {names} do not match the kernel's "
                f"parameters {self.parameters}"
            )
        return [arg for _, arg in named]


def _load(plan: AttentionPlan) -> _launch.KernelHandle:
    """The build's kernel in the current context, with its recorded function
    attributes set (μLLM's `initialization_attributes`)."""
    from cuda.bindings import driver as cu

    handle = _launch.kernel(plan.build, plan.symbol, plan.shared_bytes)
    for name, value in plan.function_attributes:
        attr = getattr(cu.CUfunction_attribute, _FUNCTION_ATTRIBUTES[name])
        (err,) = cu.cuFuncSetAttribute(handle.function, attr, value)
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuFuncSetAttribute({name}) failed: {err}")
    return handle


# ----------------------------------------------------------------------------- checks
def _check(
    t: torch.Tensor,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype | tuple[torch.dtype, ...],
) -> None:
    """μLLM's `CheckTensor`: rank, extents (-1: any), dtype, contiguous,
    16-byte aligned."""
    dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
    extents_ok = t.dim() == len(shape) and all(
        e < 0 or t.shape[i] == e for i, e in enumerate(shape)
    )
    if not extents_ok or t.dtype not in dtypes:
        expected = " or ".join(str(d) for d in dtypes)
        raise ValueError(
            f"{name}: {t.dtype} {tuple(t.shape)}, expected {expected} {shape} "
            "(-1: any extent)"
        )
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if t.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned")


def _align4(count: int) -> int:
    return (count + 3) // 4 * 4


def _index(value: int, count: int, name: str) -> int:
    if not 0 <= value < count:
        raise ValueError(f"{name} {value} outside [0, {count})")
    return value


def _pages(pages: int, what: str) -> int:
    if not 1 <= pages <= MAX_PAGES:
        raise ValueError(f"{what} holds {pages}; this build accepts 1 to {MAX_PAGES}")
    return pages


def _blocks(blocks: int, what: str) -> int:
    """A paged plane's blocks: vLLM's whole per-rank pool, up to `MAX_BLOCKS`
    (the int32 insert offsets), not one request's `MAX_PAGES` pages."""
    if not 1 <= blocks <= MAX_BLOCKS:
        raise ValueError(
            f"{what} holds {blocks}; the paged builds address 1 to {MAX_BLOCKS}"
        )
    return blocks


def _bases(values: Sequence[int], count: int, name: str) -> tuple[int, ...]:
    """Slice bases (`peer_bases.h` `ArenaBases`: 128-byte aligned slices)."""
    bases = tuple(int(v) for v in values)
    if len(bases) != count:
        raise ValueError(f"{name}: {len(bases)} bases, expected {count}")
    if any(b == 0 or b % 128 for b in bases):
        raise ValueError(f"{name}: bases must be non-null and 128-byte aligned")
    return bases


def _slice(buffers: W16Buffers, graph: Graph, spec: BufferSpec) -> None:
    """`ArenaBases`' size check of slice `spec` in `graph`'s arena."""
    nbytes = buffers.arenas[graph][spec.name].nbytes
    if nbytes < spec.nbytes:
        raise ValueError(
            f"{graph} arena slice {spec.name}: {nbytes} B, this build needs "
            f"{spec.nbytes}"
        )


def _paged(
    plane: torch.Tensor,
    shape: tuple[int, ...],
    table: torch.Tensor,
    pages: int,
    name: str,
    table_name: str,
) -> None:
    """`att_front_vllm_kv.cpp` `CheckPaged`: a u8 plane and its int32 table of
    `pages` entries. μLLM bounds the plane at 8,224 blocks, one request's pages;
    in vLLM the plane is the whole per-rank pool, which the paged builds address
    up to `MAX_BLOCKS` (64-bit page reads, int32 insert offsets)."""
    _check(plane, name, shape, torch.uint8)
    _check(table, table_name, (pages,), torch.int32)
    _blocks(int(plane.shape[0]), f"{name} (blocks)")


# ----------------------------------------------------------------------------- front
class FrontOperands(NamedTuple):
    """One K-ATT-F launch's tensors: μLLM's operator inputs and results, then
    `ik_table` (the `vllm_ik` builds' only)."""

    normed: torch.Tensor
    index_k: torch.Tensor
    control: torch.Tensor
    rope: torch.Tensor
    kv: torch.Tensor
    front_flags: torch.Tensor
    kv_table: torch.Tensor
    q: torch.Tensor
    lists: torch.Tensor
    scores: torch.Tensor
    ik_table: torch.Tensor | None = None


class _PagedFront:
    """What the two paged fronts share (`att_front.cpp`,
    `att_front_vllm_kv.cpp`)."""

    qkv_w: torch.Tensor
    qkv_s: torch.Tensor
    gamma: torch.Tensor
    form: str
    plan: AttentionPlan

    def _bind(self, builds: dict[str, str]) -> None:
        if self.form not in builds:
            raise ValueError(f"form {self.form!r}: one of {sorted(builds)}")
        self.plan = AttentionPlan.of(builds[self.form], SYMBOL_FRONT)
        # CheckPagedFront: qkv_w and qkv_s are bytes, gamma fp32.
        _check(self.qkv_w, "qkv_w", (QKV_ROWS, HIDDEN), _BYTES)
        _check(self.qkv_s, "qkv_s", (QKV_ROWS, HIDDEN // 32), _BYTES)
        _check(self.gamma, "gamma", (4, DIM), torch.float32)
        # UnitWeightMap: {128 B, 1408 rows, 48 segments}, row stride 6144,
        # segment stride 128, box = a CTA's 3 units {128, 16, 24}, swizzled.
        self._w_map = _launch.encode_tiled_u8(
            self.qkv_w.data_ptr(),
            [128, QKV_ROWS, HIDDEN // 128],
            [HIDDEN, 128],
            [128, 16, 24],
            swizzle_128b=True,
        )
        # UnitScaleMap: {192, 1408}, box {96, 16}, no swizzle.
        self._s_map = _launch.encode_tiled_u8(
            self.qkv_s.data_ptr(), [HIDDEN // 32, QKV_ROWS], [HIDDEN // 32], [96, 16]
        )
        self._index_maps: dict[tuple[int, int], _launch.Arg] = {}
        self._kernel = _load(self.plan)

    def _index_map(self, index_k: torch.Tensor, pages: int) -> _launch.Arg:
        """`att_front.cpp` `IndexKeyMap`: E4M3 index keys as [pages * 128,
        128] bytes, one page a box, 128-byte swizzle (kept per base)."""
        key = (index_k.data_ptr(), pages)
        if key not in self._index_maps:
            self._index_maps[key] = _launch.encode_tiled_u8(
                index_k.data_ptr(),
                [DIM, pages * PAGE_TOKENS],
                [DIM],
                [DIM, PAGE_TOKENS],
                swizzle_128b=True,
            )
        return self._index_maps[key]

    def _validate(
        self, ops: FrontOperands, head: int, modulus: int, residue: int
    ) -> tuple[int, int]:
        """`CheckPagedFront<kIk>`: every operand; returns `(pages, limit)`."""
        if self.form == "vllm_ik":
            # CheckPagedScan: pages is ik_table's length.
            if ops.ik_table is None or ops.ik_table.dim() != 1:
                raise ValueError("the vllm_ik builds take ik_table [pages]")
            pages = _pages(int(ops.ik_table.shape[0]), "ik_table (pages)")
            index_shape = (-1, PAGE_TOKENS, FP4_ROW_BYTES)
            _paged(ops.index_k, index_shape, ops.ik_table, pages, "index_k", "ik_table")
        else:
            # CheckScan: the E4M3 index keys [pages, 128, 128].
            if ops.ik_table is not None:
                raise ValueError("ik_table is the vllm_ik builds' operand")
            _check(ops.index_k, "index_k", (-1, PAGE_TOKENS, DIM), _BYTES)
            pages = _pages(int(ops.index_k.shape[0]), "index_k (pages)")
        _index(head, INDEX_HEADS, "head")
        if not 1 <= modulus <= pages:
            raise ValueError(f"modulus {modulus} must be in [1, pages = {pages}]")
        _index(residue, modulus, "residue")
        _check(ops.normed, "normed", (ROWS, HIDDEN), torch.bfloat16)
        _check(ops.control, "control", (CONTROL_WORDS,), torch.int32)
        _check(ops.rope, "rope_table", (-1, 64), torch.bfloat16)
        kv_shape = (-1, 2, PAGE_TOKENS, FP4_ROW_BYTES)
        _paged(ops.kv, kv_shape, ops.kv_table, pages, "kv", "kv_table")
        _check(ops.front_flags, "front_flags", (FRONT_FLAG_WORDS,), torch.int32)
        _check(ops.q, "q", (ROWS, Q_HEADS, DIM), torch.bfloat16)
        _check(ops.lists, "lists", (ROWS, SLOTS, LIST, 2), torch.int32)
        _check(ops.scores, "scores", (ROWS, _align4(pages)), torch.float32)
        # The device indexes the caches' u32 words as position * 64 in int32.
        capacity = int(ops.rope.shape[0])
        limit = min(capacity, pages * PAGE_TOKENS)
        if capacity < 1 or limit * 64 > _INT32_MAX:
            raise ValueError(
                "the RoPE table is empty or the cache exceeds int32 word offsets"
            )
        return pages, limit

    def _arguments(
        self,
        ops: FrontOperands,
        pages: int,
        limit: int,
        head: int,
        modulus: int,
        residue: int,
    ) -> Named:
        """`PrepareVllmFull`'s argument list (the sp4 form appends to it)."""
        ptr, i32 = _launch.ptr, _launch.i32
        index: Named
        if self.form == "vllm_ik":
            index = [("IndexK", ptr(ops.index_k)), ("IkTable", ptr(ops.ik_table))]
        else:
            index = [("IndexK", self._index_map(ops.index_k, pages))]
        return [
            *index,
            ("W", self._w_map),
            ("S", self._s_map),
            ("Iq", ptr(None)),
            ("Qkv", ptr(None)),
            ("Normed", ptr(ops.normed)),
            ("Control", ptr(ops.control)),
            ("Rope", ptr(ops.rope)),
            ("Gamma", ptr(self.gamma)),
            ("Kv", ptr(ops.kv)),
            ("KvTable", ptr(ops.kv_table)),
            ("IndexKW", ptr(ops.index_k)),
            ("Flags", ptr(ops.front_flags)),
            ("Scores", ptr(ops.scores)),
            ("Lists", ptr(ops.lists)),
            ("Q", ptr(ops.q)),
            ("Trace", ptr(None)),
            ("pages", i32(pages)),
            ("head", i32(head)),
            ("modulus", i32(modulus)),
            ("residue", i32(residue)),
            ("rows", i32(ROWS)),
            ("limit", i32(limit)),
        ]

    def _run(self, named: Named) -> None:
        # No launch-time cluster: the cubin's __cluster_dims__(16, 1, 1).
        _launch.launch(
            self._kernel,
            grid=FRONT_GRID,
            block=self.plan.block,
            args=self.plan.arguments(named),
            shared_memory_bytes=self.plan.shared_bytes,
        )


@dataclass
class FrontMsaPaged(_PagedFront):
    """`mm3c.att_front_s3a_msa_vllm_kv` / `_vllm_ik` bound to one layer's
    QKV weight (`qkv_w` [1408, 6144] e4m3, `qkv_s` [1408, 192] E8M0, both
    read through TMA maps encoded here) and head gains (`gamma` [4, 128])."""

    qkv_w: torch.Tensor
    qkv_s: torch.Tensor
    gamma: torch.Tensor
    form: Form = "vllm_kv"
    plan: AttentionPlan = field(init=False)

    def __post_init__(self) -> None:
        self._bind(FRONT_BUILDS)

    @classmethod
    def from_weights(
        cls, weights: AttentionWeights, form: Form = "vllm_kv"
    ) -> FrontMsaPaged:
        return cls(weights.qkv_w, weights.qkv_s, weights.head_gamma, form)

    def __call__(
        self,
        normed: torch.Tensor,
        index_k: torch.Tensor,
        control: torch.Tensor,
        rope: torch.Tensor,
        kv: torch.Tensor,
        front_flags: torch.Tensor,
        kv_table: torch.Tensor,
        q: torch.Tensor,
        lists: torch.Tensor,
        scores: torch.Tensor,
        *,
        head: int,
        modulus: int = 1,
        residue: int = 0,
        ik_table: torch.Tensor | None = None,
    ) -> None:
        """One layer's front: inserts the rows' K/V (and index keys) at
        position `control[0] + r`, fills `q` [4, 4, 128] bf16, `lists` [4,
        152, 4, 2] i32 and `scores` [4, align4(pages)] f32. `normed` [4,
        6144] bf16 is the chained input, `rope` [capacity, 64] bf16,
        `control` [16] and `front_flags` [4096] i32 (zero between
        launches). `head` is the rank's index head (`weights.kv_head`); the
        scan reads the pages `p % modulus == residue`. Every tensor is
        preallocated (fixed addresses under CUDA graph capture)."""
        ops = FrontOperands(
            normed,
            index_k,
            control,
            rope,
            kv,
            front_flags,
            kv_table,
            q,
            lists,
            scores,
            ik_table,
        )
        pages, limit = self._validate(ops, head, modulus, residue)
        self._run(self._arguments(ops, pages, limit, head, modulus, residue))


@dataclass
class FrontMsaSp4Paged(_PagedFront):
    """`mm3c.att_front_s3a_sp4_msa_vllm_kv` / `_vllm_ik` (AF-SP4's producer,
    the hi graph's routed layers) bound to one layer's weights (as
    `FrontMsaPaged`) and this rank's AF-SP4 slices: `tray_lists`, the
    `sp4_lists` bases of the tray's ranks `4 (rank // 4) + p` by tray
    position `p`, and `scores_tag`, this rank's `sp4_scores` base."""

    qkv_w: torch.Tensor
    qkv_s: torch.Tensor
    gamma: torch.Tensor
    rank: int
    tray_lists: Sequence[int]
    scores_tag: int
    form: Form = "vllm_kv"
    plan: AttentionPlan = field(init=False)

    def __post_init__(self) -> None:
        _index(self.rank, WORLD, "rank")
        self.tray_lists = _bases(self.tray_lists, TRAY, "tray_lists")
        (self.scores_tag,) = _bases([self.scores_tag], 1, "scores_tag")
        self._tray = _launch.u64_array(self.tray_lists)
        self._bind(FRONT_SP4_BUILDS)

    @classmethod
    def from_buffers(
        cls,
        buffers: W16Buffers,
        weights: AttentionWeights,
        form: Form = "vllm_kv",
        *,
        graph: Graph = "hi",
    ) -> FrontMsaSp4Paged:
        """Bind to `buffers`' `graph` arena (`W16Buffers.tray_lists`)."""
        _slice(buffers, graph, SP4_LISTS)
        _slice(buffers, graph, SP4_SCORES)
        return cls(
            weights.qkv_w,
            weights.qkv_s,
            weights.head_gamma,
            rank=buffers.rank,
            tray_lists=buffers.tray_lists(graph),
            scores_tag=buffers.local(graph, SP4_SCORES.name),
            form=form,
        )

    def __call__(
        self,
        normed: torch.Tensor,
        index_k: torch.Tensor,
        control: torch.Tensor,
        rope: torch.Tensor,
        kv: torch.Tensor,
        front_flags: torch.Tensor,
        epoch: torch.Tensor,
        kv_table: torch.Tensor,
        q: torch.Tensor,
        lists: torch.Tensor,
        scores: torch.Tensor,
        *,
        head: int,
        list_buffer: int,
        ordinal: int,
        ik_table: torch.Tensor | None = None,
    ) -> None:
        """`FrontMsaPaged.__call__` plus the AF-SP4 publish. The scan runs at
        modulus 4 and residue `rank % 4` (the tray position), which this
        launch passes. `epoch` is `words.token_sample.state` (i32, word 0 the
        epoch of the `sp4_scores` tags), `list_buffer` the layer's
        `ExchangeSchedule.list_buffer` and `ordinal` its layer."""
        ops = FrontOperands(
            normed,
            index_k,
            control,
            rope,
            kv,
            front_flags,
            kv_table,
            q,
            lists,
            scores,
            ik_table,
        )
        modulus, residue = TRAY, self.rank % TRAY
        pages, limit = self._validate(ops, head, modulus, residue)
        if epoch.dim() != 1 or epoch.shape[0] < 1 or epoch.dtype != torch.int32:
            raise ValueError("epoch is the sampler's i32 state words")
        buffer = _index(list_buffer, LIST_BUFFERS, "list_buffer")
        named = self._arguments(ops, pages, limit, head, modulus, residue)
        named += [
            ("list_buffer", _launch.i32(buffer)),
            ("ordinal", _launch.i32(_index(ordinal, ORDINALS, "ordinal"))),
            ("Epoch", _launch.ptr(epoch)),
            ("ScoresTag", _launch.ptr(self.scores_tag)),
            ("TrayLists", self._tray),
        ]
        self._run(named)


# ----------------------------------------------------------------------------- back
class BackOperands(NamedTuple):
    """One K-ATT-B launch's tensors: μLLM's operator inputs (its o_proj and
    router weights are bound), the result `sel` and the `katt_b_o`
    `workspace`, then the route builds' `residual` and `epoch`."""

    lists: torch.Tensor
    scores: torch.Tensor
    q: torch.Tensor
    kv: torch.Tensor
    control: torch.Tensor
    arrivals: torch.Tensor
    kv_table: torch.Tensor
    sel: torch.Tensor
    workspace: torch.Tensor
    residual: torch.Tensor | None = None
    epoch: torch.Tensor | None = None


class _PagedBack:
    """What the three paged backs share (`katt_b.cpp` `Launch` with
    `VLLM_KV_HOST_EDITS`)."""

    o_w: torch.Tensor
    o_s: torch.Tensor
    rank: int
    peers: Sequence[int]
    plan: AttentionPlan

    def _bind(self, build: str) -> None:
        self.plan = AttentionPlan.of(build, SYMBOL_BACK)
        _index(self.rank, WORLD, "rank")
        _check(self.o_w, "w", (HIDDEN, O_K), torch.float8_e4m3fn)
        _check(self.o_s, "s", (HIDDEN, O_K // 32), torch.uint8)
        self.peers = _bases(self.peers, WORLD, "peers")
        self._peers = _launch.u64_array(self.peers)
        # host_common.h WeightMap(w, kOprojColumns): {K, N}, box {128, 64}.
        self._w_map = _launch.encode_tiled_u8(
            self.o_w.data_ptr(),
            [O_K, HIDDEN],
            [O_K],
            [128, OPROJ_COLUMNS],
            swizzle_128b=True,
        )
        self._kernel = _load(self.plan)

    def _validate(self, ops: BackOperands) -> int:
        """`Launch`'s checks of the shared operands; returns `pages`."""
        _check(ops.kv, "kv", (-1, 2, PAGE_TOKENS, FP4_ROW_BYTES), torch.uint8)
        _blocks(int(ops.kv.shape[0]), "kv (blocks)")
        if ops.kv_table.dim() != 1:
            raise ValueError("kv_table is [pages]")
        pages = int(ops.kv_table.shape[0])
        _check(ops.kv_table, "kv_table", (pages,), torch.int32)
        # Not in μLLM's vllm_kv edit, which bounds only the blocks: the E4M3
        # build's page bound (every front launch already enforces it).
        _pages(pages, "kv_table (pages)")
        _check(ops.lists, "lists", (ROWS, SLOTS, LIST, 2), torch.int32)
        _check(ops.scores, "scores", (ROWS, _align4(pages)), torch.float32)
        _check(ops.q, "q", (ROWS, Q_HEADS, DIM), torch.bfloat16)
        _check(ops.control, "control", (CONTROL_WORDS,), torch.int32)
        _check(ops.arrivals, "arrivals", (ARRIVAL_WORDS,), torch.int32)
        _check(ops.sel, "sel", (ROWS, 1, TOP_K), torch.int32)
        ws = ops.workspace
        if not ws.is_contiguous() or ws.data_ptr() % 16:
            raise ValueError("workspace must be contiguous and 16-byte aligned")
        if ws.numel() * ws.element_size() < WORKSPACE_BYTES:
            raise ValueError("K-ATT-B workspace is too small")
        return pages

    def _arguments(self, ops: BackOperands, pages: int, publish_buffer: int) -> Named:
        """The arguments through `peers` (every form's prefix)."""
        ptr, i32 = _launch.ptr, _launch.i32
        return [
            ("KV", ptr(ops.kv)),
            ("KvTable", ptr(ops.kv_table)),
            ("W", self._w_map),
            ("Lists", ptr(ops.lists)),
            ("Scores", ptr(ops.scores)),
            ("Q", ptr(ops.q)),
            ("Control", ptr(ops.control)),
            ("S", ptr(self.o_s)),
            ("Arrivals", ptr(ops.arrivals)),
            ("Sel", ptr(ops.sel)),
            ("O", ptr(ops.workspace)),
            ("O32", ptr(ops.workspace)),
            ("Y", ptr(None)),
            ("Trace", ptr(None)),
            ("pages", i32(pages)),
            ("scale_log2", _launch.f32(SCALE_LOG2)),
            ("rank", i32(self.rank)),
            ("publish_buffer", i32(_index(publish_buffer, BUFFERS, "buffer"))),
            ("peers", self._peers),
        ]

    def _run(self, named: Named) -> None:
        _launch.launch(
            self._kernel,
            grid=BACK_GRID,
            block=self.plan.block,
            args=self.plan.arguments(named),
            shared_memory_bytes=self.plan.shared_bytes,
            cluster=self.plan.cluster,
        )


class _RoutedBack(_PagedBack):
    """The route builds' bound operands (`katt_b.cpp` `kRoute`)."""

    route_fold: torch.Tensor
    route_gate: torch.Tensor
    route_peers: Sequence[int]
    otag: int

    def _bind_route(self) -> None:
        _check(self.route_fold, "route_fold", (ROUTE_EXPERTS, O_K), torch.float32)
        gate_shape = (ROUTE_EXPERTS, HIDDEN // WORLD)
        _check(self.route_gate, "route_gate", gate_shape, torch.float32)
        self.route_peers = _bases(self.route_peers, WORLD, "route_peers")
        self._route_peers = _launch.u64_array(self.route_peers)
        # OWords: this rank's `otag` slice (μLLM: non-null, 16-byte aligned).
        (self.otag,) = _bases([self.otag], 1, "otag")

    def _route_arguments(self, ops: BackOperands) -> Named:
        """`Residual` .. `Epoch`, after `peers`."""
        if ops.residual is None or ops.epoch is None:
            raise ValueError("the route builds take residual and epoch")
        _check(ops.residual, "residual", (ROWS, HIDDEN), torch.bfloat16)
        _check(ops.epoch, "epoch", (-1,), torch.int32)
        if ops.epoch.shape[0] < 1:
            raise ValueError("epoch needs word 0 (the sampler's launch counter)")
        return [
            ("Residual", _launch.ptr(ops.residual)),
            ("RouteFold", _launch.ptr(self.route_fold)),
            ("RouteGate", _launch.ptr(self.route_gate)),
            ("route_peers", self._route_peers),
            ("Epoch", _launch.ptr(ops.epoch)),
        ]


@dataclass
class BackPaged(_PagedBack):
    """`mm3c.katt_b_publish` on the paged KV (`back_vllm_kv`; layers 0-2 of
    both decode graphs) bound to one layer's o_proj (`o_w` [6144, 512] e4m3,
    `o_s` [6144, 16] E8M0) and the graph's `ar` slices (`peers`, every
    rank's base in TP rank order)."""

    o_w: torch.Tensor
    o_s: torch.Tensor
    rank: int
    peers: Sequence[int]
    plan: AttentionPlan = field(init=False)

    def __post_init__(self) -> None:
        self._bind(BACK)

    @classmethod
    def from_buffers(
        cls, buffers: W16Buffers, weights: AttentionWeights, *, graph: Graph
    ) -> BackPaged:
        _slice(buffers, graph, AR)
        peers = buffers.peers(graph, AR.name)
        return cls(weights.o_w, weights.o_s, buffers.rank, peers)

    def __call__(
        self,
        lists: torch.Tensor,
        scores: torch.Tensor,
        q: torch.Tensor,
        kv: torch.Tensor,
        control: torch.Tensor,
        arrivals: torch.Tensor,
        kv_table: torch.Tensor,
        sel: torch.Tensor,
        workspace: torch.Tensor,
        *,
        publish_buffer: int,
    ) -> None:
        """Select each row's top-16 pages from the front's `lists` and
        `scores` (into `sel` [4, 1, 16] i32), attend over them in `kv`
        (through `kv_table`), project with o_proj and publish the partial
        into slot `[publish_buffer][rank]` of every rank's `ar` slice.
        `arrivals` is the layer's `attn_arrivals` row (zero between
        launches), `workspace` the `katt_b_o` scratch (>= 4,096 B)."""
        ops = BackOperands(
            lists, scores, q, kv, control, arrivals, kv_table, sel, workspace
        )
        pages = self._validate(ops)
        self._run(self._arguments(ops, pages, publish_buffer))


@dataclass
class BackRoutePaged(_RoutedBack):
    """`mm3c.katt_b_publish_route_otag` on the paged KV (`back_route_vllm_kv`;
    the lo graph's routed layers 3-59): `BackPaged` that also publishes this
    rank's router records into every rank's `route` slice (`route_peers`)
    and hands o to its o_proj CTAs as tagged words in this rank's `otag`
    slice. Bound to the layer's o_proj and router operands (`route_fold`
    [128, 512], `route_gate` [128, 384] fp32: `weights.RouteWeights`)."""

    o_w: torch.Tensor
    o_s: torch.Tensor
    rank: int
    peers: Sequence[int]
    route_fold: torch.Tensor
    route_gate: torch.Tensor
    route_peers: Sequence[int]
    otag: int
    plan: AttentionPlan = field(init=False)

    def __post_init__(self) -> None:
        self._bind_route()
        self._bind(BACK_ROUTE)

    @classmethod
    def from_buffers(
        cls,
        buffers: W16Buffers,
        weights: AttentionWeights,
        route: RouteWeights,
        *,
        graph: Graph = "lo",
    ) -> BackRoutePaged:
        for spec in (AR, ROUTE, OTAG):
            _slice(buffers, graph, spec)
        return cls(
            weights.o_w,
            weights.o_s,
            buffers.rank,
            buffers.peers(graph, AR.name),
            route.route_fold,
            route.route_gate,
            buffers.peers(graph, ROUTE.name),
            buffers.local(graph, OTAG.name),
        )

    def __call__(
        self,
        lists: torch.Tensor,
        scores: torch.Tensor,
        q: torch.Tensor,
        kv: torch.Tensor,
        control: torch.Tensor,
        arrivals: torch.Tensor,
        residual: torch.Tensor,
        epoch: torch.Tensor,
        kv_table: torch.Tensor,
        sel: torch.Tensor,
        workspace: torch.Tensor,
        *,
        publish_buffer: int,
        ordinal: int,
    ) -> None:
        """`BackPaged.__call__` plus the router records of `residual` [4,
        6144] bf16 (the layer's residual input). `epoch` is
        `words.token_sample.state` (word 0 tags the O-TAG words and must
        advance once per replay), `ordinal` the layer."""
        ops = BackOperands(
            lists,
            scores,
            q,
            kv,
            control,
            arrivals,
            kv_table,
            sel,
            workspace,
            residual,
            epoch,
        )
        pages = self._validate(ops)
        named = self._arguments(ops, pages, publish_buffer)
        named += self._route_arguments(ops)
        named += [
            ("ordinal", _launch.i32(_index(ordinal, ORDINALS, "ordinal"))),
            ("OWords", _launch.ptr(self.otag)),
        ]
        self._run(named)


@dataclass
class BackRouteGatherPaged(_RoutedBack):
    """`mm3c.katt_b_publish_route_gather` on the paged KV
    (`back_route_gather_vllm_kv`; the hi graph's routed layers): the O-TAG
    route back whose row clusters select over the tray's gathered AF-SP4
    lists. `sp4_bases` is this rank's `sp4_lists` base, then the tray
    ranks' `sp4_scores` bases by tray position (`W16Buffers.sp4_bases`)."""

    o_w: torch.Tensor
    o_s: torch.Tensor
    rank: int
    peers: Sequence[int]
    route_fold: torch.Tensor
    route_gate: torch.Tensor
    route_peers: Sequence[int]
    otag: int
    sp4_bases: Sequence[int]
    plan: AttentionPlan = field(init=False)

    def __post_init__(self) -> None:
        self.sp4_bases = _bases(self.sp4_bases, 1 + TRAY, "sp4_bases")
        self._sp4_bases = _launch.u64_array(self.sp4_bases)
        self._bind_route()
        self._bind(BACK_ROUTE_GATHER)

    @classmethod
    def from_buffers(
        cls,
        buffers: W16Buffers,
        weights: AttentionWeights,
        route: RouteWeights,
        *,
        graph: Graph = "hi",
    ) -> BackRouteGatherPaged:
        for spec in (AR, ROUTE, OTAG, SP4_LISTS, SP4_SCORES):
            _slice(buffers, graph, spec)
        return cls(
            weights.o_w,
            weights.o_s,
            buffers.rank,
            buffers.peers(graph, AR.name),
            route.route_fold,
            route.route_gate,
            buffers.peers(graph, ROUTE.name),
            buffers.local(graph, OTAG.name),
            buffers.sp4_bases(graph),
        )

    def __call__(
        self,
        lists: torch.Tensor,
        scores: torch.Tensor,
        q: torch.Tensor,
        kv: torch.Tensor,
        control: torch.Tensor,
        arrivals: torch.Tensor,
        residual: torch.Tensor,
        epoch: torch.Tensor,
        kv_table: torch.Tensor,
        sel: torch.Tensor,
        workspace: torch.Tensor,
        *,
        publish_buffer: int,
        list_buffer: int,
        ordinal: int,
    ) -> None:
        """`BackRoutePaged.__call__` over the gathered lists: `list_buffer`
        is the buffer the layer's `FrontMsaSp4Paged` published into; `epoch`
        and `ordinal` also tag the `sp4_scores` words its exact fallback
        reads."""
        ops = BackOperands(
            lists,
            scores,
            q,
            kv,
            control,
            arrivals,
            kv_table,
            sel,
            workspace,
            residual,
            epoch,
        )
        pages = self._validate(ops)
        buffer = _index(list_buffer, LIST_BUFFERS, "list_buffer")
        named = self._arguments(ops, pages, publish_buffer)
        named += self._route_arguments(ops)
        named += [
            ("list_buffer", _launch.i32(buffer)),
            ("ordinal", _launch.i32(_index(ordinal, ORDINALS, "ordinal"))),
            ("sp4_bases", self._sp4_bases),
            ("OWords", _launch.ptr(self.otag)),
        ]
        self._run(named)


__all__ = [
    "BACK",
    "BACK_ROUTE",
    "BACK_ROUTE_GATHER",
    "FRONT_BUILDS",
    "FRONT_SP4_BUILDS",
    "SCALE_LOG2",
    "AttentionPlan",
    "BackOperands",
    "BackPaged",
    "BackRouteGatherPaged",
    "BackRoutePaged",
    "Form",
    "FrontMsaPaged",
    "FrontMsaSp4Paged",
    "FrontOperands",
]
