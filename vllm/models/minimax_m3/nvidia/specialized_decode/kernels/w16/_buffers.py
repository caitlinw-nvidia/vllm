# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Every cross-GPU and persistent buffer of the W16 decode step.

The W16 kernels exchange through *mailboxes*: a producer stores its records
straight into a buffer in every peer's memory (relaxed system-scope stores,
`_lamport.h`) and the consumer polls its own copy. No flag, counter or
barrier crosses the fabric; a record is its own ready flag, either because
its encoding is never zero (the all-zero slot is "empty") or because it
carries an epoch tag. Kernel-private words (arrival counters, launch
counters, in-launch flags) persist across launches and restore or advance
themselves. This module is the spec of all of them, ported from μLLM's
MiniMax-M3.1 decode; nothing is allocated at import.

Where they live
---------------
- The *peer-memory arena*: one region per rank, mapped by every rank,
  zero-filled at creation and carved into named *slices* at the same offset
  on every rank. μLLM gives each captured graph its own arena; the W16
  executor captures one, the low-context decode graph (`lo`), so it has one
  arena. An arena slice is one `_comm.PeerBuffer` of a `PeerTransport`
  (`SymmMemPeerTransport` across the four trays), named
  `w16.<graph>.<slice>`; `PeerBuffer.peer_ptrs` is the kernels' peer table
  in TP rank order (`peer_ptrs[rank]` is the local copy). The kernels store
  to peers one by one (unicast); none uses the NVLS multicast address.
- Rank-local state, zeroed once at allocation: `control`, `attn_arrivals`,
  and the family words `words.<node>.<word>`.

Static indices
--------------
`ExchangeSchedule` holds the launch-time scalars that select a mailbox
buffer: the `ar` buffer of every exchange (K-ATT-B's `publish_buffer`, the
receive's and the all-reduce's `buffer`) and the 6-bit `ordinal` of the
epoch tags. They are compile-time constants of the captured graph, not
device state.

Hangs
-----
A mailbox protocol fails by hanging all 16 GPUs in a poll loop, or by
silently accepting a stale record. The rules each buffer states under
`reset` are the whole contract: every rank must run the same graphs, the
same number of times, in the same order (no rank-local eager warm-up or
dummy step that launches an exchange kernel), with every buffer at its
initial value before any rank's first launch (`allocate` ends with a
device synchronize and a transport barrier).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch

    from .._comm import PeerBuffer, PeerTransport

# ----------------------------------------------------------------------------- shape
#: TP ranks (four GB300 trays of four GPUs).
WORLD = 16
#: Verify rows per step (DSpark K = 3 drafts + 1).
ROWS = 4
HIDDEN = 6144
#: Decoder layers; all are indexed (sparse attention). Layers 0-2 have a dense
#: MLP, 3-59 routed experts.
LAYERS = 60
DENSE_LAYERS = (0, 1, 2)
MOE_LAYERS = tuple(range(3, LAYERS))
#: Query heads per rank and head dimension (K-ATT-B's `o` is 4 x 128 wide).
Q_HEADS = 4
HEAD_DIM = 128
EXPERTS = 128
TOP_K = 4
#: Mailbox buffers of the `ar` and `route` slices.
BUFFERS = 3
#: Cache pages of the 1,052,672-token capacity (att_front's `MAX_PAGES`).
MAX_PAGES = 8224
#: Bytes of one block of a paged NVFP4 KV plane: K and V, 128 tokens of 72-byte
#: rows (64 bytes of FP4 codes, 8 of scales); an index-K plane's block is half.
KV_BLOCK_BYTES = 2 * 128 * 72
#: Blocks a paged cache plane may hold. In vLLM a layer's plane is the whole
#: per-rank pool, not one request's pages: the paged builds read pages at 64-bit
#: offsets but insert the step's keys at int32 byte offsets (`block * 18432`
#: into a KV plane, `block * 9216` into an index-K plane), so the pool may reach
#: (2**31 - 1) // 18,432 = 116,508 blocks. A request still spans at most
#: `MAX_PAGES` pages (the page tables, scores and RoPE rows above).
MAX_BLOCKS = (2**31 - 1) // KV_BLOCK_BYTES
#: The token sampler's candidates per rank and row.
SAMPLER_CANDIDATES = 256
#: The DSpark Markov step's CTAs (`ceil(12504 / 128)`).
MARKOV_CTAS = 98
#: Words of one layer's `front_flags`: 8 KiB alignment slack + two 4 KiB copies.
FRONT_FLAG_WORDS = 4096
CONTROL_WORDS = 16
#: Arena slice alignment (μLLM's `SLICE_ALIGNMENT`; kernels need 128).
SLICE_ALIGNMENT = 256

#: The captured graphs with an arena: the low-context decode graph.
Graph = Literal["lo"]
#: `peer`: written by other ranks (needs symmetric/fabric memory); `local`:
#: this rank only.
Scope = Literal["peer", "local"]
GRAPHS: tuple[Graph, ...] = ("lo",)


@dataclass(frozen=True)
class BufferSpec:
    """One buffer, per rank."""

    name: str
    nbytes: int
    formula: str
    dtype: str
    layout: str
    writers: tuple[str, ...]
    readers: tuple[str, ...]
    scope: Scope
    #: Byte every copy holds before the first launch of any rank.
    fill: int
    reset: str
    #: Arena slices: the graphs whose arena holds a copy (each its own).
    #: Empty for rank-local state (one copy shared by every graph).
    graphs: tuple[Graph, ...] = ()
    #: Shape of the torch tensor of rank-local state.
    shape: tuple[int, ...] = ()
    source: str = ""

    @property
    def peer_visible(self) -> bool:
        return self.scope != "local"

    @property
    def in_arena(self) -> bool:
        return bool(self.graphs)


def _sampler_slice_bytes() -> int:
    """`kernels/token_sampler/shape.py` `slice_bytes`: 64-bit words, regions
    `[parity 2][row][...][source]` of `main`, `radix` and `winners`."""
    per_row = WORLD * 2
    main = ROWS * per_row * (8 + 2 * SAMPLER_CANDIDATES)
    radix = ROWS * per_row * 4 * 256 * 3
    winners = ROWS * per_row * 8
    return (main + radix + winners) * 8


# ----------------------------------------------------------------------------- arena
AR = BufferSpec(
    name="ar",
    nbytes=BUFFERS * WORLD * ROWS * HIDDEN * 2,
    formula="3 buffers x 16 sources x 4 rows x 6144 x 2 B = 2,359,296",
    dtype="u32x4 records (8 bf16 each, Lamport-encoded)",
    layout="[buffer 3][source 16][row 4][record 768] x 16 B; slot offset "
    "((b * 16 + s) * 4 + r) * 768 + j",
    writers=(
        (
            "attention/back*: K-ATT-B publishes its o_proj partial into slot "
            "[publish_buffer][rank] of every rank (layers 0-59)"
        ),
        (
            "allreduce/lamport: publishes its own partial into [buffer][rank] of "
            "every peer"
        ),
        "comm/receive*, allreduce/lamport: zero each local slot they read",
    ),
    readers=(
        "comm/receive (layers 0-2), comm/receive_route (3-59): own slice, [buffer][*]",
        "allreduce/lamport: own slice, [buffer][s != rank]",
    ),
    scope="peer",
    fill=0,
    reset=(
        "Self-clearing: the single reader of an exchange zeroes every slot "
        "it read (encode() never stores a zero half). Static rotation: two "
        "consecutive exchanges on one slice never share a buffer, including "
        "the last exchange of a replay and the first of the next "
        "(boundary_buffers(120) ends on 1, starts on 0). One reader per "
        "exchange per rank."
    ),
    graphs=GRAPHS,
    source="kernels/lamport/arena.py:31-53,183-214; lamport/kernel.cu:104-265",
)

ROUTE = BufferSpec(
    name="route",
    nbytes=BUFFERS * WORLD * ROWS * EXPERTS * 4,
    formula="3 x 16 x 4 rows x 128 experts x 4 B = 98,304",
    dtype="u32x4 records (4 fp32 router partials, sign-flipped: never zero)",
    layout="[buffer 3][source 16][row 4][record 32] x 16 B",
    writers=(
        (
            "attention/back_route*: the rank's fp32 router record (U1 split "
            "route), slot [publish_buffer][rank] of every rank (layers 3-59)"
        ),
        "comm/receive_route: zeroes what it read",
    ),
    readers=("comm/receive_route: own slice, same buffer as `ar`",),
    scope="peer",
    fill=0,
    reset="As `ar`, with the same buffer index as the layer's `ar` exchange.",
    graphs=GRAPHS,
    source="kernels/cake/kcomm/route.py:104-116; authoring/route.py:22,77-133",
)

OTAG = BufferSpec(
    name="otag",
    nbytes=ROWS * Q_HEADS * HEAD_DIM // 2 * 8,
    formula="4 rows x 4 heads x 128 / 2 values a word x 8 B = 8,192",
    dtype="u64 words: tag << 32 | bf16x2, tag = (epoch mod 2^26) << 6 | ordinal",
    layout="[row 4][head 4 x 128 / 2]",
    writers=("attention/back_route*: merging warps store o (OWords)",),
    readers=("attention/back_route*: the same launch's o_proj CTAs poll it",),
    scope="local",
    fill=0xFF,
    reset=(
        "Never cleared; every routed layer overwrites every word. Filled with "
        "0xFF once before the graph's first replay (a zero word would be tag "
        "0 = ordinal 0 at epoch 0). A word is valid only with this layer's "
        "ordinal and this replay's epoch, so the epoch MUST advance once per "
        "replay: a constant epoch makes layer n accept replay k-1's o "
        "(silent wrong output, no hang)."
    ),
    graphs=GRAPHS,
    source="kernels/cake/otag.py:1-57; graph/cycle.py:2160-2176",
)

SAMPLER = BufferSpec(
    name="sampler",
    nbytes=_sampler_slice_bytes(),
    formula="8 B x 4 rows x 2 parities x 16 sources x (8 + 2 x 256 main + "
    "4 x 256 x 3 radix + 8 winners) = 3,686,400",
    dtype="u64 words: (launch + 1) << 32 | payload",
    layout="regions main, radix, winners, each [parity 2][row][...][source]",
    writers=("sampler/token_sampler: every rank's slice (peers param array)",),
    readers=("sampler/token_sampler: own slice",),
    scope="peer",
    fill=0,
    reset=(
        "Never cleared. Tag = launch + 1 from words.token_sample.state[0]; "
        "parity = launch % 2. Correct while every rank's launch counter is "
        "equal (same replays on every rank)."
    ),
    graphs=GRAPHS,
    source="kernels/token_sampler/shape.py:17-40,205-216",
)

# The W16 DSpark drafter's Markov exchange: no kernel of this executor uses
# it, but the arena keeps it, so that its layout stays the one the executor
# was validated with.
MARKOV = BufferSpec(
    name="markov",
    nbytes=(2 * WORLD + 1) * 8,
    formula="(2 parities x 16 sources + 1 counter) x 8 B = 264",
    dtype="u64 records: key << tag bits | epoch tag; last word u64 counter",
    layout="[parity 2][source 16] records, then this rank's exchange counter",
    writers=(
        (
            "μLLM's DSpark Markov step (mm3d.dspark_markov_step_tp): its record "
            "into every rank; its own counter"
        ),
    ),
    readers=("μLLM's DSpark Markov step: own slice",),
    scope="peer",
    fill=0,
    reset=(
        "Never cleared. Records are tagged from the slice's own counter, "
        "which counts this arena's exchanges (3 per replay): every rank must "
        "replay each graph the same number of times."
    ),
    graphs=GRAPHS,
    source="kernels/dspark_markov/shape.py:38-57,128-160; tp.py:39-60",
)

ARENA_SLICES: tuple[BufferSpec, ...] = (
    AR,
    ROUTE,
    SAMPLER,
    OTAG,
    MARKOV,
)

# ----------------------------------------------------------------------------- state
CONTROL = BufferSpec(
    name="control",
    nbytes=CONTROL_WORDS * 4,
    formula="16 x 4 B = 64",
    dtype="i32",
    layout="ControlWord: 0 COMMITTED_LEN, 1 NEXT_TOKEN, 2 ACCEPTED_DRAFTS, "
    "3 CYCLE, 4 FORCED_END, 5 DONE, 6 VERIFY_BASE",
    writers=(
        "step/step_start: word 0 = positions[0], at the head of every step",
        "control/cycle_control (the in-graph verify's mm3.cycle_commit)",
    ),
    readers=(
        "attention/front_msa*, attention/back*: word 0 (COMMITTED_LEN) only",
        "sampler/token_sampler, control/cycle_control",
    ),
    scope="local",
    fill=0,
    reset=(
        "Zeroed once; the step start rewrites word 0 every step. Must be "
        "equal on every rank: the attention ranks agree on the page count."
    ),
    shape=(CONTROL_WORDS,),
    source="model.py:1420-1447,1713",
)

ATTN_ARRIVALS = BufferSpec(
    name="attn_arrivals",
    nbytes=LAYERS * 4 * 4,
    formula="60 layers x 4 words x 4 B = 960",
    dtype="i32",
    layout="[layer 60][word 4]: 0 PAGES_ISSUED, 1 O_READY, 2 READERS, "
    "3 unused (layers.<L>.attn_arrivals = row L)",
    writers=("attention/back*: atomics within one launch",),
    readers=("attention/back*",),
    scope="local",
    fill=0,
    reset=(
        "Zero between launches: the last o_proj reader resets words 0-2 "
        "(O-TAG builds: 0 and 2). Never written by the host after "
        "allocation; a launch that aborts mid-way leaves it non-zero and the "
        "next launch of that layer hangs or mis-synchronizes."
    ),
    shape=(LAYERS, 4),
    source="model.py:1518,1722; katt_b/authoring/weave.py:335-337,1735-1756",
)

FRONT_FLAGS = BufferSpec(
    name="front_flags",
    nbytes=LAYERS * FRONT_FLAG_WORDS * 4,
    formula="60 layers x 4096 x 4 B = 983,040",
    dtype="u32 (i32 tensor)",
    layout="per layer (words.layers.<L>.att_front.front_flags): two "
    "die-replicated 4 KiB copies at the first 8 KiB-aligned word",
    writers=("attention/front_msa*: in-launch flags and iq hand-off",),
    readers=("attention/front_msa*",),
    scope="local",
    fill=0,
    reset="Zero between launches: the last reader resets. Zeroed once.",
    shape=(LAYERS, FRONT_FLAG_WORDS),
    source="katt_f/authoring/att_front.py:104-111,243; att_front/shape.py:96",
)

TOKEN_SAMPLE_STATE = BufferSpec(
    name="token_sample_state",
    nbytes=2 * 4,
    formula="2 x 4 B = 8",
    dtype="i32",
    layout="words.token_sample.state: 0 launch counter (the epoch), "
    "1 CTA arrival counter",
    writers=("step/step_start: word 0 + 1 per replay (the epoch)",),
    readers=("attention/back_route* `Epoch` (O-TAG tags): word 0",),
    scope="local",
    fill=0,
    reset=(
        "Zeroed once at allocation, never reset; the step start advances "
        "word 0 once per replay, on every rank alike. (The in-graph verify's "
        "token sampler counts its launches in a state of its own.)"
    ),
    shape=(2,),
    source="token_sampler/shape.py:11-15,170-173",
)

MARKOV_STATE = BufferSpec(
    name="markov_state",
    nbytes=(4 + 2 * MARKOV_CTAS) * 4,
    formula="(4 + 2 x 98 CTAs) x 4 B = 800",
    dtype="i32",
    layout="words.dspark_markov.state: launches, arrivals, 0, 0, then one "
    "64-bit tagged slot per CTA",
    writers=("μLLM's DSpark Markov step (not launched by this executor)",),
    readers=("μLLM's DSpark Markov step",),
    scope="local",
    fill=0,
    reset="Zeroed once; the last CTA's atomicInc wraps the arrivals to 0.",
    shape=(4 + 2 * MARKOV_CTAS,),
    source="kernels/dspark_markov/shape.py:128-137",
)

KATT_B_WORKSPACE = BufferSpec(
    name="katt_b_o",
    nbytes=ROWS * Q_HEADS * HEAD_DIM * 2,
    formula="4 rows x 512 x 2 B = 4,096",
    dtype="bf16 (also passed as u32 O32)",
    layout="[row 4][Hq x 128]",
    writers=("attention/back* (non-O-TAG builds only)",),
    readers=("attention/back* o_proj CTAs (non-O-TAG builds only)",),
    scope="local",
    fill=0,
    reset="Scratch within one launch; no initial value needed.",
    shape=(ROWS * Q_HEADS * HEAD_DIM * 2,),
    source="katt_b/katt_b.cpp:31,125-127",
)

LOCAL_STATE: tuple[BufferSpec, ...] = (
    CONTROL,
    ATTN_ARRIVALS,
    FRONT_FLAGS,
    TOKEN_SAMPLE_STATE,
    MARKOV_STATE,
    KATT_B_WORKSPACE,
)
ALL_BUFFERS: tuple[BufferSpec, ...] = ARENA_SLICES + LOCAL_STATE


def arena_slices(graph: Graph) -> tuple[BufferSpec, ...]:
    """The slices of `graph`'s arena, in allocation order."""
    return tuple(s for s in ARENA_SLICES if graph in s.graphs)


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def arena_bytes(graphs: Iterable[Graph] = GRAPHS) -> int:
    """`PeerTransport` capacity for the arenas of `graphs` (with alignment)."""
    total = 0
    for g in graphs:
        for s in arena_slices(g):
            total = _align(total, SLICE_ALIGNMENT) + s.nbytes
    return total


# ----------------------------------------------------------------------------- indices
def boundary_buffers(count: int, buffers: int = BUFFERS) -> tuple[int, ...]:
    """μLLM's static mailbox rotation (`kernels/lamport/arena.py`): 0/1
    alternating, the last one 2 when it would be 0, so neighbours differ,
    including the last exchange of a replay and the next replay's first."""
    if count < 2:
        raise ValueError("static rotation needs at least two exchanges a replay")
    out = [i % 2 for i in range(count)]
    if out[-1] == 0:
        if buffers < 3:
            raise ValueError(f"{count} exchanges need a third buffer")
        out[-1] = 2
    return tuple(out)


@dataclass(frozen=True)
class ExchangeSchedule:
    """The static mailbox indices of one W16 decode replay (rank-independent).

    `ar` exchange order: layer `l`'s attention exchange (K-ATT-B publish ->
    receive) is `2 l`, its MLP/MoE all-reduce `2 l + 1`. The executor's
    replay has these 120 exchanges only: they end on buffer 1 and the next
    replay starts on 0.
    """

    decode_ar: tuple[int, ...] = field(
        default_factory=lambda: boundary_buffers(2 * LAYERS)
    )

    def attention(self, layer: int) -> int:
        """K-ATT-B's `publish_buffer` = the receive's `buffer` of `layer`."""
        return self.decode_ar[2 * layer]

    def mlp(self, layer: int) -> int:
        """The all-reduce `buffer` after `layer`'s MLP or MoE."""
        return self.decode_ar[2 * layer + 1]

    @staticmethod
    def ordinal(layer: int) -> int:
        """The epoch tags' 6-bit `ordinal`: the indexed ordinal = `layer`."""
        if not 0 <= layer < LAYERS:
            raise ValueError(f"no layer {layer}")
        return layer


# ----------------------------------------------------------------------- allocation
@dataclass
class W16Buffers:
    """One rank's allocated buffers: arena slices by graph, then state."""

    rank: int
    arenas: dict[str, dict[str, PeerBuffer]]
    state: dict[str, torch.Tensor]

    def peers(self, graph: Graph, name: str) -> list[int]:
        """Every rank's base of slice `name` (a by-value peer table)."""
        return list(self.arenas[graph][name].peer_ptrs)

    def local(self, graph: Graph, name: str) -> int:
        """This rank's base of slice `name`."""
        return self.arenas[graph][name].peer_ptrs[self.rank]


def allocate(
    transport: PeerTransport,
    device: torch.device | int,
    graphs: Iterable[Graph] = GRAPHS,
    preallocated: Mapping[str, torch.Tensor] | None = None,
) -> W16Buffers:
    """Allocate every W16 buffer of this rank (collective over the group).

    Every rank must call it with the same `graphs`, in the same order, on a
    transport of capacity at least `arena_bytes(graphs)`. Arena slices come
    zeroed from `transport.alloc`; `fill = 0xFF` slices are then filled.
    Rank-local state is `torch.zeros` unless `preallocated` gives a tensor
    (which must already hold its initial value). Ends with a device
    synchronize and a transport barrier, so no rank launches an exchange
    before every copy holds its initial value.
    """
    import torch

    if transport.world != WORLD:
        raise ValueError(f"W16 exchanges over {WORLD} ranks, not {transport.world}")
    arenas: dict[str, dict[str, PeerBuffer]] = {}
    for g in graphs:
        slices: dict[str, PeerBuffer] = {}
        for s in arena_slices(g):
            buf = transport.alloc(f"w16.{g}.{s.name}", s.nbytes, SLICE_ALIGNMENT)
            if s.fill:
                buf.local.fill_(s.fill)
            slices[s.name] = buf
        arenas[g] = slices
    given = dict(preallocated or {})
    state: dict[str, torch.Tensor] = {}
    dtypes = {"katt_b_o": torch.uint8}
    for s in LOCAL_STATE:
        if s.name in given:
            t = given[s.name]
            if tuple(t.shape) != s.shape:
                raise ValueError(f"{s.name}: shape {tuple(t.shape)} != {s.shape}")
            state[s.name] = t
            continue
        dtype = dtypes.get(s.name, torch.int32)
        state[s.name] = torch.zeros(s.shape, dtype=dtype, device=device)
    torch.accelerator.synchronize(device)
    transport.barrier()
    return W16Buffers(transport.rank, arenas, state)


__all__ = [
    "ALL_BUFFERS",
    "AR",
    "ARENA_SLICES",
    "ATTN_ARRIVALS",
    "BufferSpec",
    "CONTROL",
    "ExchangeSchedule",
    "FRONT_FLAGS",
    "GRAPHS",
    "KATT_B_WORKSPACE",
    "LOCAL_STATE",
    "MARKOV",
    "MARKOV_STATE",
    "OTAG",
    "ROUTE",
    "SAMPLER",
    "TOKEN_SAMPLE_STATE",
    "W16Buffers",
    "allocate",
    "arena_bytes",
    "arena_slices",
    "boundary_buffers",
]
