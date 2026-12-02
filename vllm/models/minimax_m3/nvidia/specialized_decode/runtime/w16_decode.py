# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The W16 decode executor: MiniMax-M3.1's TP16 decode step on the W16 kernels.

At TP16 (`DecodeConfig.w16`) the specialized decode runs this whole-step
executor instead of the TP4 stage chain of `decode.py`: every decoder layer,
the final norm and the DSpark aux hidden states of a FULL-graph decode step, as
the kernels of μLLM's W16 decode (`kernels/w16`, see its `README.md`) on vLLM's
own paged NVFP4 KV and index-K caches. The embedding before it, and the LM
head, the logits gather, the rejection sampler and the DSpark drafter after it,
stay vLLM's own.

Step
----
`W16Decode.plan` returns a `W16Step` only while a FULL CUDA graph of a pure
decode step of one request with `ROWS` = 4 rows (3 DSpark draft tokens + 1) is
captured, without pipeline-parallel tensors, and only once the W16 build agreed
on every rank. Every other forward gets None and runs the stock layers. MRV2
replays FULL graphs without calling the model, so `plan` and `run` only execute
at capture time. `W16Step.run` launches, on the embedding `x` [4, 6144] bf16:

1. the step start: `control[0] = int32(positions[0])` (the committed length,
   the only control word the kept attention kernels read) and the epoch word
   (`words.token_sample.state[0]`, the tag of the O-TAG words) advanced once;
2. the input norm: `residual = x` and `normed` = layer 0's Gemma input norm of
   it (μLLM's `mm3.prologue` without the token gather);
3. per layer, `launch_order.json`'s "decode" launches without the control,
   sampler, DSpark and LM-head kernels (`program`):

       dense layers 0-2:  front, back, receive, gate_up GEMV, SwiGLU,
                          down GEMV, all-reduce + Gemma norm
       MoE layers 3-59:   front, back_route, receive_route, experts,
                          MoE all-reduce + Gemma norm

   on the paged builds `front_msa_vllm_ik`, `back_vllm_kv` and
   `back_route_vllm_kv` (the low-context graph only: no AF-SP4). Each layer's
   all-reduce normalizes with the next layer's input-norm gain; layer 59's
   with the final norm's, and its normed rows are the step's output;
4. the aux hidden states vLLM asks for (`backbone.aux_hidden_state_layers`):
   clones of the replicated pre-norm residual stream entering each such layer
   (the end layer's: the residual after layer 59), as the stock forward
   defines them. Each aux layer's input residual has a buffer of its own, so
   the clones are taken after the last launch and do not break the PDL chain.

Every launch uses programmatic dependent launch (PDL). A kernel reads its
chained inputs after `griddepcontrol.wait`, which returns once its predecessor,
and so every earlier launch, has completed. Some inputs are read before the
wait (`control[0]` in the fronts and backs, the block table, index pages and
RoPE rows in the fronts, the residual in the receives and the all-reduces):
they must be complete when the kernel launches, i.e. written two or more
launches earlier, every kernel in between triggering its dependents only after
its own wait. The step start is two launches ahead of layer 0's front with the
input norm, which triggers after its wait, between them; the layers keep μLLM's
served order, so their pre-wait inputs are as far back as there.

Activations
-----------
Two sets of activation buffers alternate with the layer parity (ping-pong):
layer `L` reads its input from set `L % 2`, writes its intermediates there, and
its all-reduce writes the next layer's input into the other set (layer 59's
into dedicated output buffers; an aux layer's input residual into its own
buffer). No launch writes a buffer that it reads, or
that one of the `PDL_WINDOW` launches before it reads or writes (those may
still run beside it), and no buffer is overwritten before its last reader
(`plan_conflicts`, checked at build).

Caches
------
The front inserts the rows' K/V and index keys at positions `control[0] + r`
through the block table and the backs attend through it: both read the
request's row of the persistent block table, row 0 (the step has one request;
the main and index-K caches are one KV cache group, so one row serves both),
whose first `pages = cdiv(max_model_len, 128)` entries the kernels may index.
Each layer's planes are vLLM's own, `attn.kv_cache` u8 [blocks, 2, 128, 72]
and `attn.indexer.index_cache.kv_cache` u8 [blocks, 128, 72], contiguous per
layer (the LBHNC layout), of at most 8,224 blocks (the kernels' bound: their
insert offsets are int32), with unit K/V global scales. They are bound at each
capture, since the KV cache is allocated after the build (twice: for the
memory profile, then for real); `plan` returns None, with a warning, on caches
outside that.

Build
-----
`warm_up` runs at model state init, before memory profiling and CUDA graph
capture, collectively over the TP group and failing closed like
`KernelContext.build`:

0. the deployment (TP16, SM103, the 60-layer M3.1 geometry, 4-row steps, the
   page count) and an NVRTC 13.4 or newer (the `vllm_ik` front's PTX;
   `nvrtc.select_nvrtc`): the library the `W16_NVRTC_LIB` environment variable
   names, else the one `cuda.bindings` loads or, when that one is older, the
   CUDA toolkit's;
1. peer memory, in one fixed order: the symmetric-memory transport of the 16
   ranks and `_buffers.allocate` of the lo graph's arena slices and the
   rank-local state (control, arrival counters, front flags, epoch), all
   zeroed or filled once;
2. the NVRTC compiles;
3. the weights from the W16 packers (bound once; vLLM keeps its own copies),
   the launchers and the activation buffers;
4. the residency of the grids whose CTAs wait on each other or on peers.

After each phase the ranks agree (MIN over the TP group); on a failure
anywhere W16 stays off on every rank and the stock layers run. The mailboxes
are self-clearing and statically rotated (`_buffers.ExchangeSchedule`) and the
epoch advances once per replay, so every rank must replay the same graphs the
same number of times; nothing here launches a W16 kernel eagerly.

In-graph verify (`W16_VERIFY=1`, off by default)
--------------------------------------------------
With the environment variable `W16_VERIFY` set to 1 on every rank, the step
also verifies its drafts on the device, as μLLM's W16 step does after its
layers (`launch_order.json` "decode" 312, 313, 318): μLLM's LM head
(`lm_head/lm_head`, this rank's 12,504-row vocabulary shard), token sampler
(`sampler/token_sampler`: vLLM's exact top-p over the full vocabulary, one
exchange per row through the arena's `sampler` slice) and cycle commit
(`control/cycle_control`: vLLM's synthetic or greedy acceptance). The program
becomes

    verify_drafts, step start, input norm, the 60 layers, LM head,
    token sample, cycle commit, verify outputs

(`kernels/w16/step/verify.py`: the drafts of the step's input rows 1..3 into
the token log; the commit's result in vLLM's SamplerOutput words, one packed
int32 buffer). The model state (`runtime/w16_verify.py`) then skips vLLM's
LM head, top-p sampler and rejection sampler for the steps it serves and hands
vLLM the packed result; vLLM's DSpark drafter still runs after it. The verify
is its own collective, fail-closed build phase after the others: if it fails
anywhere it is off on every rank ("MiniMax-M3.1 W16 verify off"), and W16
runs the layers as without it. The request itself is agreed first (one
all-reduce on every rank, `_verify_agreed`): when `W16_VERIFY` differs across
ranks, no rank builds the verify. It needs one decode slot (`--max-num-seqs 1`,
the request's sampling state is slot 0) and the step's input ids, which the
model's forward binds before `plan` (`bind_input_ids`).
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

import torch

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

from ..kernels.w16 import _buffers
from .decode import DecodeOutput, captures_pure_decode

if TYPE_CHECKING:
    from torch import nn

    from vllm.config import VllmConfig
    from vllm.sequence import IntermediateTensors

    from ...model import MiniMaxM3Model
    from .. import DecodeConfig
    from ..kernels._comm import PeerTransport
    from ..kernels.w16._buffers import W16Buffers
    from ..kernels.w16.allreduce.host import LamportAllReduce
    from ..kernels.w16.attention.host import (
        BackPaged,
        BackRoutePaged,
        FrontMsaPaged,
    )
    from ..kernels.w16.attention.weights import AttentionWeights, RouteWeights
    from ..kernels.w16.comm.host import KcommReceive, KcommReceiveRouteQRow
    from ..kernels.w16.gemv.host import Mxfp8Gemv
    from ..kernels.w16.gemv.weights import GemvWeights
    from ..kernels.w16.mlp.host import SwigluOai
    from ..kernels.w16.moe.host import MoeFfnQRow
    from ..kernels.w16.moe.weights import ExpertPages, SharedPages
    from ..kernels.w16.step.host import InputNorm, StepStart

logger = init_logger(__name__)

# ----------------------------------------------------------------------------- shape
#: Rows of a W16 step: one request, 3 DSpark draft tokens + 1.
ROWS = _buffers.ROWS
#: TP ranks the W16 kernels exchange over.
WORLD = _buffers.WORLD
LAYERS = _buffers.LAYERS
DENSE_LAYERS = _buffers.DENSE_LAYERS
MOE_LAYERS = _buffers.MOE_LAYERS
HIDDEN = _buffers.HIDDEN
#: Query heads per rank, head dimension, and the KV (= index) heads of the model:
#: rank `r` holds KV head `r // (WORLD // KV_HEADS)` (the front's `head`).
Q_HEADS = _buffers.Q_HEADS
HEAD_DIM = _buffers.HEAD_DIM
KV_HEADS = 4
#: Tokens of a KV page (one vLLM block) and the most pages a request spans.
PAGE = 128
MAX_PAGES = _buffers.MAX_PAGES
#: The most blocks a layer's cache plane (vLLM's whole per-rank pool) may hold:
#: the kernels' int32 insert offsets (`_buffers.MAX_BLOCKS`).
MAX_BLOCKS = _buffers.MAX_BLOCKS
#: The front's `lists` [rows, SLOTS, LIST, 2] and the back's `sel` [rows, 1, SELECT].
SLOTS = 152
LIST = 4
SELECT = 16
#: Experts a row routes to, and one row of the receive's quantized FC1 input `xq`.
TOP_K = _buffers.TOP_K
XQ_ROW_BYTES = 9792
#: The rank's channels of the dense MLP (12,288 over 16 ranks).
DENSE_INTER = 768
#: The Gemma RMSNorm epsilon the W16 kernels compile in.
EPS = 1e-6
#: The decode graph whose arena slices the step uses: lo (AF-SP4's hi is not served).
GRAPH: _buffers.Graph = "lo"
#: Launches before a launch that may still run while it writes (its predecessor;
#: and the one before when that one triggers its dependents before its own wait,
#: as the routed receive does), plus one of margin.
PDL_WINDOW = 3
#: The epoch word's extern name (`words.token_sample.state`, word 0).
EPOCH = "words.token_sample.state"
#: The per-capture externs (besides each layer's `layers.<L>.kv` / `.index_k`).
STEP_EXTERNS = ("positions", "hidden_states", "block_table", "input_ids")
#: The environment variable that turns the in-graph verify on ("1"; module
#: docstring). Read once, when the executor is created.
VERIFY_ENV = "W16_VERIFY"
#: The in-graph verify's own sampler state (launch counter, CTA arrivals): not
#: the shared epoch, which the step start advances.
VERIFY_STATE = "words.token_sample.verify_state"
#: Slack of the token and argmax logs past the longest position: the commit
#: traps at `p >= capacity - ROWS`.
LOG_SLACK = 16


def verify_requested() -> bool:
    """Whether `W16_VERIFY` asks for the in-graph verify (1, true, on)."""
    return os.environ.get(VERIFY_ENV, "0").strip().lower() in ("1", "true", "on")


def conditional_rates(rates: Sequence[float]) -> list[float]:
    """The per-position conditional synthetic acceptance rates of vLLM
    (`rejection_sampler.unconditional_to_conditional_rates`: `c_i = p_i /
    p_{i-1}`, 0 after a zero), which the cycle commit's synthetic mode reads."""
    previous = [1.0, *rates[:-1]]
    return [p / q if q > 0.0 else 0.0 for p, q in zip(rates, previous)]


class KernelId(NamedTuple):
    """A kernel entry of a `kernels.json` build."""

    build: str
    entry: str


STEP_START = KernelId("step/step_start", "w16.step_start")
INPUT_NORM = KernelId("step/input_norm", "w16.input_norm")
FRONT = KernelId("attention/front_msa_vllm_ik", "mm3c.att_front_s3a_msa_vllm_ik")
BACK = KernelId("attention/back_vllm_kv", "mm3c.katt_b_publish")
BACK_ROUTE = KernelId("attention/back_route_vllm_kv", "mm3c.katt_b_publish_route_otag")
RECEIVE = KernelId("comm/receive", "mm3c.kcomm_receive")
RECEIVE_ROUTE = KernelId("comm/receive_route", "mm3c.kcomm_receive_route_q_row")
GATE_UP = KernelId("gemv/mxfp8_gemv_n1536_k6144", "mm3.mxfp8_gemv.staged")
SWIGLU = KernelId("mlp/swiglu_oai", "mm3.swiglu_oai")
DOWN = KernelId("gemv/mxfp8_gemv_n6144_k768", "mm3.mxfp8_gemv.staged")
EXPERTS = KernelId("moe/experts", "mm3c.moe_ffn_q_row")
ALLREDUCE = KernelId("allreduce/lamport", "mm3.allreduce_gemma")
ALLREDUCE_MOE = KernelId("allreduce/lamport", "mm3.allreduce_moe_gemma")
#: The in-graph verify's launches (`W16_VERIFY=1`).
VERIFY_DRAFTS = KernelId("step/verify_drafts", "w16.verify_drafts")
LM_HEAD = KernelId("lm_head/lm_head", "mm3.lm_head_logits")
TOKEN_SAMPLE = KernelId("sampler/token_sampler", "mm3.token_sample")
CYCLE_COMMIT = KernelId("control/cycle_control", "mm3.cycle_commit")
VERIFY_OUTPUTS = KernelId("step/verify_outputs", "w16.verify_outputs")
#: The verify's `kernels.json` builds (the glue builds are `step/verify.py`'s).
VERIFY_BUILDS = (LM_HEAD.build, TOKEN_SAMPLE.build, CYCLE_COMMIT.build)
#: The `kernels.json` builds of the layer launches (the step kernels' builds are
#: `kernels/w16/step/host.py`'s).
BUILDS = tuple(
    dict.fromkeys(
        k.build
        for k in (
            FRONT,
            BACK,
            BACK_ROUTE,
            RECEIVE,
            RECEIVE_ROUTE,
            GATE_UP,
            SWIGLU,
            DOWN,
            EXPERTS,
            ALLREDUCE,
        )
    )
)


# ----------------------------------------------------------------------------- program
class FromLaunch(NamedTuple):
    """An argument that is result `result` of the step's launch `launch`."""

    launch: int
    result: str


class Extern(NamedTuple):
    """An argument from outside the step's activations, by its
    `launch_order.json` extern name: a weight, a cache plane, the block table,
    a state word or the step's input."""

    name: str


Source: TypeAlias = FromLaunch | Extern
#: A launch's argument by its input name (resolved at run time).
Resolve: TypeAlias = Callable[[str], torch.Tensor]


@dataclass(frozen=True, eq=False)
class W16Launch:
    """One kernel launch of the step: its inputs by `launch_order.json` name
    and provenance (weights bound in the launcher included), the activation
    buffers it writes by result name, and the call that issues it."""

    index: int
    kernel: KernelId
    layer: int | None
    attrs: Mapping[str, int]
    inputs: Mapping[str, Source]
    results: Mapping[str, torch.Tensor]
    issue: Callable[[Resolve, Mapping[str, torch.Tensor]], None] = field(repr=False)

    @property
    def label(self) -> str:
        where = "" if self.layer is None else f" (layer {self.layer})"
        return f"#{self.index} {self.kernel.entry}{where}"


class AuxTap(NamedTuple):
    """Aux hidden state `layer`: a clone of `source` right after launch
    `after` (the launch that produced it)."""

    layer: int
    after: int
    source: FromLaunch


class W16Caches(NamedTuple):
    """The vLLM caches a captured step reads and writes, bound at capture."""

    #: Per layer: u8 [blocks, 2, 128, 72] (K, V) and u8 [blocks, 128, 72].
    kv: tuple[torch.Tensor, ...]
    index_k: tuple[torch.Tensor, ...]
    #: int32 [pages]: the request's block-table row (kv_table = ik_table).
    table: torch.Tensor


class W16Step(NamedTuple):
    """One captured W16 decode step."""

    rows: int
    caches: W16Caches
    executor: W16Decode
    #: int32 [>= rows]: the step's token ids (vLLM's persistent input buffer),
    #: bound only when the step verifies in the graph.
    input_ids: torch.Tensor | None = None

    def run(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> DecodeOutput:
        """The backbone's output after its embedding."""
        return self.executor.run(self, hidden_states, positions)


@dataclass(eq=False)
class W16Verify:
    """The in-graph verify of one rank (module docstring): its launchers, the
    decode state they advance and their results, all allocated once at build
    (fixed addresses under capture)."""

    drafts: Any  # step.verify.VerifyDrafts
    lm_head: Any  # lm_head.host.LmHeadLogits
    sampler: Any  # sampler.host.TokenSample
    commit: Any  # control.host.CycleCommit
    outputs: Any  # step.verify.VerifyOutputs
    #: State: int32 [capacity] logs, the sampling words [8] (host-written per
    #: request, `write_sampling`), the sampler's own state [2], fp32
    #: conditional acceptance rates [ROWS - 1], int32 counters [16].
    token_log: torch.Tensor
    argmax_log: torch.Tensor
    sampling: torch.Tensor
    state: torch.Tensor
    accept_rates: torch.Tensor
    counters: torch.Tensor
    #: Results: fp32 logits [ROWS, 12512], int32 rowstats [ROWS, 8], draft_in
    #: [ROWS], sel [1], pos1..pos3 [16], and the packed SamplerOutput words.
    logits: torch.Tensor
    rowstats: torch.Tensor
    draft_in: torch.Tensor
    sel: torch.Tensor
    pos1: torch.Tensor
    pos2: torch.Tensor
    pos3: torch.Tensor
    packed: torch.Tensor
    #: Synthetic acceptance (vLLM's `rejection_sample_method` "synthetic"),
    #: else real (greedy argmax match; sampled `u < p(draft)`).
    synthetic: bool

    def externs(self) -> dict[str, torch.Tensor]:
        """The verify's state and weights by extern name."""
        return {
            "token_log": self.token_log,
            "argmax_log": self.argmax_log,
            "sampling": self.sampling,
            VERIFY_STATE: self.state,
            "accept_rates": self.accept_rates,
            "counters": self.counters,
            "lm_head": self.lm_head.w,
        }


# ----------------------------------------------------------------------------- weights
@dataclass(frozen=True, eq=False)
class W16LayerWeights:
    """One layer's W16 operands (`kernels/w16` packers) and Gemma gains."""

    layer_id: int
    attention: AttentionWeights
    #: fp32 [6144]: `1 + w` of the input and post-attention norms.
    input_gain: torch.Tensor
    post_gain: torch.Tensor
    #: MoE layers: router, routed experts and shared expert.
    route: RouteWeights | None = None
    experts: ExpertPages | None = None
    shared: SharedPages | None = None
    #: Dense layers: the MLP's GEMV operands.
    gate_up: GemvWeights | None = None
    down: GemvWeights | None = None

    @property
    def moe(self) -> bool:
        return self.route is not None

    def externs(self) -> dict[str, torch.Tensor]:
        """The operands by their `launch_order.json` extern names."""
        p = f"layers.{self.layer_id}"
        a = self.attention
        out = {
            f"{p}.attention.qkv_w": a.qkv_w,
            f"{p}.attention.qkv_s": a.qkv_s,
            f"{p}.attention.head_gamma": a.head_gamma,
            f"{p}.attention.o_w": a.o_w,
            f"{p}.attention.o_s": a.o_s,
        }
        if self.route is not None:
            assert self.experts is not None and self.shared is not None
            out.update(
                {
                    f"{p}.ffn.route_fold": self.route.route_fold,
                    f"{p}.ffn.route_gate": self.route.route_gate,
                    f"{p}.ffn.router_bias": self.route.router_bias,
                    f"{p}.experts.up_pages": self.experts.up_pages,
                    f"{p}.experts.down_pages": self.experts.down_pages,
                    f"{p}.experts.gs13": self.experts.gs13,
                    f"{p}.experts.gs2": self.experts.gs2,
                    f"{p}.ffn.shared_up_pages": self.shared.shared_up_pages,
                    f"{p}.ffn.shared_down_pages": self.shared.shared_down_pages,
                }
            )
        else:
            assert self.gate_up is not None and self.down is not None
            out.update(
                {
                    f"{p}.ffn.gate_up_w": self.gate_up.w,
                    f"{p}.ffn.gate_up_s": self.gate_up.s,
                    f"{p}.ffn.down_w": self.down.w,
                    f"{p}.ffn.down_s": self.down.s,
                }
            )
        return out


def pack_weights(
    backbone: MiniMaxM3Model, rank: int
) -> tuple[list[W16LayerWeights], torch.Tensor]:
    """Every layer's W16 operands of TP16 rank `rank`, and the final norm's
    fp32 gain, from the loaded backbone (new memory: about 283 MB a MoE layer)."""
    from ..kernels.w16.attention.weights import attention_weights, route_weights
    from ..kernels.w16.glue.weights import final_gain, layer_gains
    from ..kernels.w16.moe.weights import (
        dense_ffn_weights,
        expert_pages,
        shared_pages,
    )

    out: list[W16LayerWeights] = []
    for layer_id in range(LAYERS):
        layer = backbone.layers[layer_id]
        attention = attention_weights(layer, rank)
        input_gain, post_gain = layer_gains(layer)
        if layer_id in MOE_LAYERS:
            moe = layer.block_sparse_moe
            route = route_weights(layer, rank, o_proj=(attention.o_w, attention.o_s))
            out.append(
                W16LayerWeights(
                    layer_id,
                    attention,
                    input_gain,
                    post_gain,
                    route=route,
                    experts=expert_pages(moe),
                    shared=shared_pages(moe),
                )
            )
        else:
            gate_up, down = dense_ffn_weights(layer.mlp)
            out.append(
                W16LayerWeights(
                    layer_id,
                    attention,
                    input_gain,
                    post_gain,
                    gate_up=gate_up,
                    down=down,
                )
            )
    return out, final_gain(backbone)


# ----------------------------------------------------------------------------- kernels
@dataclass(eq=False)
class W16LayerKernels:
    """One layer's bound launchers."""

    weights: W16LayerWeights
    front: FrontMsaPaged
    #: Dense layers 0-2: the back and the MLP's GEMVs.
    back: BackPaged | None = None
    gate_up: Mxfp8Gemv | None = None
    down: Mxfp8Gemv | None = None
    #: MoE layers 3-59: the routed back and the experts.
    back_route: BackRoutePaged | None = None
    experts: MoeFfnQRow | None = None


@dataclass(eq=False)
class W16Kernels:
    """Every bound launcher of the step (weights and peer tables bound)."""

    step_start: StepStart
    input_norm: InputNorm
    receive: KcommReceive
    receive_route: KcommReceiveRouteQRow
    swiglu: SwigluOai
    allreduce: LamportAllReduce
    layers: list[W16LayerKernels]
    final_gain: torch.Tensor


def bind_kernels(
    weights: Sequence[W16LayerWeights],
    final_gain: torch.Tensor,
    buffers: W16Buffers,
) -> W16Kernels:
    """The step's launchers over `weights` and `buffers`' lo-graph arena and
    state (`kernels/w16/*/host.py`)."""
    from ..kernels.w16.allreduce.host import LamportAllReduce
    from ..kernels.w16.attention.host import (
        BackPaged,
        BackRoutePaged,
        FrontMsaPaged,
    )
    from ..kernels.w16.comm.host import KcommReceive, KcommReceiveRouteQRow
    from ..kernels.w16.gemv.host import Mxfp8Gemv
    from ..kernels.w16.mlp.host import SwigluOai
    from ..kernels.w16.moe.host import MoeFfnQRow
    from ..kernels.w16.step.host import InputNorm, StepStart

    arena = buffers.arenas[GRAPH]
    ar, route = arena[_buffers.AR.name], arena[_buffers.ROUTE.name]
    state = buffers.state
    layers: list[W16LayerKernels] = []
    for w in weights:
        front = FrontMsaPaged.from_weights(w.attention, form="vllm_ik")
        if w.moe:
            assert w.route is not None and w.experts is not None
            assert w.shared is not None
            back_route = BackRoutePaged.from_buffers(
                buffers, w.attention, w.route, graph=GRAPH
            )
            experts = MoeFfnQRow(w.experts, w.shared)
            layers.append(
                W16LayerKernels(w, front, back_route=back_route, experts=experts)
            )
        else:
            assert w.gate_up is not None and w.down is not None
            back = BackPaged.from_buffers(buffers, w.attention, graph=GRAPH)
            layers.append(
                W16LayerKernels(
                    w,
                    front,
                    back=back,
                    gate_up=Mxfp8Gemv(w.gate_up),
                    down=Mxfp8Gemv(w.down),
                )
            )
    return W16Kernels(
        step_start=StepStart(
            state[_buffers.CONTROL.name], state[_buffers.TOKEN_SAMPLE_STATE.name]
        ),
        input_norm=InputNorm(weights[0].input_gain),
        receive=KcommReceive.from_buffer(ar),
        receive_route=KcommReceiveRouteQRow.from_buffers(ar, route),
        swiglu=SwigluOai(),
        allreduce=LamportAllReduce.from_buffer(ar),
        layers=layers,
        final_gain=final_gain,
    )


def _load_kernels() -> None:
    """Load every layer kernel's module into the current context now (NVRTC
    compiles once per process), never inside a capture. The launchers created
    the handles, with their dynamic shared memory."""
    from ..kernels.w16 import _launch, nvrtc

    for build in BUILDS:
        for symbol in nvrtc.KernelBuild(build).symbols:
            _ = _launch.kernel(build, symbol).function


class GridSpec(NamedTuple):
    """A grid whose CTAs wait on each other or on peers while they run."""

    name: str
    build: str
    symbol: str
    ctas: int
    threads: int
    cluster: int
    shared_bytes: int


def spinning_grids() -> list[GridSpec]:
    """The step's grids that need every CTA resident at once: the front and
    the backs (in-launch flags and arrival counters across their clusters),
    the receives and the all-reduces (each row's cluster polls the peers)."""
    from ..kernels.w16 import nvrtc
    from ..kernels.w16.allreduce import host as allreduce
    from ..kernels.w16.attention import host as attention
    from ..kernels.w16.comm import host as comm

    grids: list[GridSpec] = []
    for kernel, symbol, ctas in (
        (FRONT, attention.SYMBOL_FRONT, attention.FRONT_GRID),
        (BACK, attention.SYMBOL_BACK, attention.BACK_GRID),
        (BACK_ROUTE, attention.SYMBOL_BACK, attention.BACK_GRID),
    ):
        launch = nvrtc.KernelBuild(kernel.build).spec["launch"]
        grids.append(
            GridSpec(
                kernel.entry,
                kernel.build,
                symbol,
                ctas,
                int(launch["block"][0]),
                int(launch["cluster_dimensions"][0]),
                int(launch["shared_memory_bytes"]),
            )
        )
    for kernel, symbol in (
        (RECEIVE, comm.SYMBOL_RECEIVE),
        (RECEIVE_ROUTE, comm.SYMBOL_RECEIVE_ROUTE),
    ):
        c = comm.CakeLaunch.of(kernel.build)
        grids.append(
            GridSpec(
                kernel.entry,
                kernel.build,
                symbol,
                c.grid[0] * c.grid[1],
                c.block[0],
                c.cluster[0],
                c.shared_bytes,
            )
        )
    plan = allreduce.LamportPlan.of()
    for kernel, symbol in (
        (ALLREDUCE, allreduce.SYMBOL_DENSE),
        (ALLREDUCE_MOE, allreduce.SYMBOL_MOE),
    ):
        grids.append(
            GridSpec(
                kernel.entry,
                kernel.build,
                symbol,
                allreduce.CLUSTER * plan.rows,
                plan.threads,
                allreduce.CLUSTER,
                0,
            )
        )
    return grids


def max_active_clusters(function: Any, grid: GridSpec) -> int:
    """`cuOccupancyMaxActiveClusters` of a loaded kernel at `grid`'s block,
    cluster and dynamic shared memory."""
    from cuda.bindings import driver as cu

    config = cu.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = grid.ctas, 1, 1
    config.blockDimX, config.blockDimY, config.blockDimZ = grid.threads, 1, 1
    config.sharedMemBytes = grid.shared_bytes
    attr = cu.CUlaunchAttribute()
    attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = (
        grid.cluster,
        1,
        1,
    )
    config.attrs = [attr]
    config.numAttrs = 1
    err, clusters = cu.cuOccupancyMaxActiveClusters(function, config)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuOccupancyMaxActiveClusters({grid.name}) failed: {err}")
    return int(clusters)


# ----------------------------------------------------------------------------- buffers
def _align4(count: int) -> int:
    return (count + 3) // 4 * 4


def activation_buffers(
    pages: int, device: torch.device | str
) -> dict[str, torch.Tensor]:
    """One set of a layer's activation buffers (one allocation each). `residual`
    and `normed` hold the layer's input (the previous all-reduce's or the
    input norm's results), the rest the layer's own results by name."""
    bf16, f32, i32 = torch.bfloat16, torch.float32, torch.int32

    def zeros(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    return {
        "residual": zeros(ROWS, HIDDEN, dtype=bf16),
        "normed": zeros(ROWS, HIDDEN, dtype=bf16),
        # front
        "q": zeros(ROWS, Q_HEADS, HEAD_DIM, dtype=bf16),
        "lists": zeros(ROWS, SLOTS, LIST, 2, dtype=i32),
        "scores": zeros(ROWS, _align4(pages), dtype=f32),
        # back
        "sel": zeros(ROWS, 1, SELECT, dtype=i32),
        # receive (`sum` is only written by the tap form)
        "mid_residual": zeros(ROWS, HIDDEN, dtype=bf16),
        "mid_normed": zeros(ROWS, HIDDEN, dtype=bf16),
        "sum": zeros(ROWS, HIDDEN, dtype=f32),
        # dense MLP
        "gate_up": zeros(ROWS, 2 * DENSE_INTER, dtype=bf16),
        "h": zeros(ROWS, DENSE_INTER, dtype=bf16),
        "down": zeros(ROWS, HIDDEN, dtype=bf16),
        # routed receive and experts
        "ids": zeros(ROWS, TOP_K, dtype=i32),
        "weights": zeros(ROWS, TOP_K, dtype=f32),
        "xq": zeros(ROWS, XQ_ROW_BYTES, dtype=torch.uint8),
        "xq_scale": zeros(ROWS, dtype=f32),
        "y": zeros(ROWS * TOP_K, HIDDEN, dtype=bf16),
        "shared": zeros(ROWS, HIDDEN, dtype=bf16),
    }


def _span(t: torch.Tensor) -> tuple[int, int]:
    start = t.data_ptr()
    return start, start + t.numel() * t.element_size()


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def plan_conflicts(program: Sequence[W16Launch], window: int = PDL_WINDOW) -> list[str]:
    """The activation hazards of a launch sequence (empty when there are none):

    - a launch writes a buffer it reads itself, or two of its results share
      memory;
    - a launch writes a buffer that one of the `window` launches before it
      reads or writes: under PDL those may still run while it writes;
    - a launch reads an earlier launch's result after a launch in between
      overwrote it.
    """
    problems: list[str] = []
    reads: list[list[tuple[str, tuple[int, int]]]] = []
    for launch in program:
        rs = []
        for name, src in launch.inputs.items():
            if not isinstance(src, FromLaunch):
                continue
            if not 0 <= src.launch < launch.index:
                problems.append(f"{launch.label}: {name} reads a later launch")
                continue
            rs.append((name, _span(program[src.launch].results[src.result])))
        reads.append(rs)
    writes = [
        [(name, _span(t)) for name, t in launch.results.items()] for launch in program
    ]
    for k, launch in enumerate(program):
        for i, (name, span) in enumerate(writes[k]):
            for read, other in reads[k]:
                if _overlap(span, other):
                    problems.append(
                        f"{launch.label} writes {name} over its own input {read}"
                    )
            for result, other in writes[k][i + 1 :]:
                if _overlap(span, other):
                    problems.append(f"{launch.label}: results {name}, {result} alias")
            for j in range(max(0, k - window), k):
                for used, other in reads[j] + writes[j]:
                    if _overlap(span, other):
                        problems.append(
                            f"{launch.label} writes {name} over {program[j].label}'s "
                            f"{used}, which may still run beside it (PDL)"
                        )
        for name, src in launch.inputs.items():
            if not isinstance(src, FromLaunch) or not 0 <= src.launch < k:
                continue
            value = _span(program[src.launch].results[src.result])
            for m in range(src.launch + 1, k):
                for result, span in writes[m]:
                    if _overlap(span, value):
                        problems.append(
                            f"{program[m].label} overwrites {result} = "
                            f"{program[src.launch].label}'s {src.result} before "
                            f"{launch.label} reads it ({name})"
                        )
    return problems


# ----------------------------------------------------------------------------- issue
# The launcher calls, by keyword (the launchers' positional orders differ between
# forms). `arg` resolves an input of the launch, `out` holds its results.
def _issue_step_start(kernel: StepStart, arg: Resolve, out) -> None:
    kernel.launch(arg("positions"), _stream())


def _issue_input_norm(kernel: InputNorm, arg: Resolve, out) -> None:
    kernel.launch(arg("hidden"), out["normed"], out["residual"], _stream())


def _issue_front(front: FrontMsaPaged, head: int, arg: Resolve, out) -> None:
    front(
        normed=arg("normed"),
        index_k=arg("index_k"),
        control=arg("control"),
        rope=arg("rope_table"),
        kv=arg("kv"),
        front_flags=arg("front_flags"),
        kv_table=arg("kv_table"),
        q=out["q"],
        lists=out["lists"],
        scores=out["scores"],
        head=head,
        modulus=1,
        residue=0,
        ik_table=arg("ik_table"),
    )


def _issue_back(
    back: BackPaged, workspace: torch.Tensor, buffer: int, arg: Resolve, out
) -> None:
    back(
        lists=arg("lists"),
        scores=arg("scores"),
        q=arg("q"),
        kv=arg("kv"),
        control=arg("control"),
        arrivals=arg("arrivals"),
        kv_table=arg("kv_table"),
        sel=out["sel"],
        workspace=workspace,
        publish_buffer=buffer,
    )


def _issue_back_route(
    back: BackRoutePaged,
    workspace: torch.Tensor,
    buffer: int,
    ordinal: int,
    arg: Resolve,
    out,
) -> None:
    back(
        lists=arg("lists"),
        scores=arg("scores"),
        q=arg("q"),
        kv=arg("kv"),
        control=arg("control"),
        arrivals=arg("arrivals"),
        residual=arg("residual"),
        epoch=arg("epoch"),
        kv_table=arg("kv_table"),
        sel=out["sel"],
        workspace=workspace,
        publish_buffer=buffer,
        ordinal=ordinal,
    )


def _issue_receive(receive: KcommReceive, buffer: int, arg: Resolve, out) -> None:
    receive(
        residual=arg("residual"),
        gamma=arg("gamma"),
        residual_out=out["residual_out"],
        normed=out["normed"],
        sum_out=out["sum"],
        buffer=buffer,
        tap=0,
    )


def _issue_receive_route(
    receive: KcommReceiveRouteQRow, buffer: int, arg: Resolve, out
) -> None:
    receive(
        residual=arg("residual"),
        gamma=arg("gamma"),
        bias=arg("bias"),
        residual_out=out["residual_out"],
        normed=out["normed"],
        sum_out=out["sum"],
        ids=out["ids"],
        weights=out["weights"],
        xq=out["xq"],
        xq_scale=out["xq_scale"],
        buffer=buffer,
        tap=0,
    )


def _issue_gemv(gemv: Mxfp8Gemv, arg: Resolve, out) -> None:
    gemv(x=arg("x"), y=out["y"])


def _issue_swiglu(swiglu: SwigluOai, arg: Resolve, out) -> None:
    swiglu(gu=arg("gu"), h=out["h"])


def _issue_experts(experts: MoeFfnQRow, arg: Resolve, out) -> None:
    experts(
        xq=arg("xq"),
        xq_scale=arg("xq_scale"),
        ids=arg("ids"),
        y=out["y"],
        shared=out["shared"],
    )


def _issue_allreduce(
    allreduce: LamportAllReduce, buffer: int, arg: Resolve, out
) -> None:
    allreduce.gemma(
        partial=arg("partial"),
        residual=arg("residual"),
        gamma=arg("gamma"),
        residual_out=out["residual_out"],
        normed=out["normed"],
        buffer=buffer,
    )


def _issue_allreduce_moe(
    allreduce: LamportAllReduce, buffer: int, arg: Resolve, out
) -> None:
    allreduce.moe_gemma(
        y=arg("y"),
        weights=arg("weights"),
        shared=arg("shared"),
        residual=arg("residual"),
        gamma=arg("gamma"),
        residual_out=out["residual_out"],
        normed=out["normed"],
        buffer=buffer,
    )


def _issue_verify_drafts(verify: W16Verify, arg: Resolve, out) -> None:
    verify.drafts.launch(arg("positions"), arg("input_ids"), _stream())


def _issue_lm_head(verify: W16Verify, arg: Resolve, out) -> None:
    verify.lm_head(normed=arg("normed"), logits=out["logits"])


def _issue_token_sample(verify: W16Verify, arg: Resolve, out) -> None:
    verify.sampler(
        logits=arg("logits"),
        control=arg("control"),
        token_log=arg("token_log"),
        sampling=arg("sampling"),
        rowstats=out["rowstats"],
    )


def _issue_cycle_commit(verify: W16Verify, arg: Resolve, out) -> None:
    verify.commit(
        rowstats=arg("rowstats"),
        draft_in=out["draft_in"],
        sel=out["sel"],
        pos1=out["pos1"],
        pos2=out["pos2"],
        pos3=out["pos3"],
    )


def _issue_verify_outputs(verify: W16Verify, arg: Resolve, out) -> None:
    verify.outputs.launch(arg("draft_in"), arg("sel"), out["packed"], _stream())


# ----------------------------------------------------------------------------- executor
def _tp_group():
    from vllm.distributed import get_tp_group

    return get_tp_group()


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def _stream() -> torch.cuda.Stream:
    """The stream being captured (the launchers' default too)."""
    return torch.cuda.current_stream()


class W16Decode:
    """The W16 decode executor over the target backbone (module docstring).

    Host-only until `warm_up`; `ready` once the build agreed on every rank."""

    def __init__(
        self, backbone: MiniMaxM3Model, config: DecodeConfig, lm_head: nn.Module
    ) -> None:
        self.backbone = backbone
        self.config = config
        # Stored like SpecializedDecode's: vLLM's own LM head runs after replay.
        self.lm_head = lm_head
        self.max_rows = ROWS
        self.ready = False
        self.rank = -1
        # KV pages of a request the kernels index: cdiv(max_model_len, 128).
        self.pages = 0
        # The step's launches (`launch_order.json` order) and their static externs.
        self.program: list[W16Launch] = []
        self.externs: dict[str, torch.Tensor] = {}
        self._built = False
        self._group: Any = None
        self._device: torch.device | None = None
        self._transport: PeerTransport | None = None
        self._buffers: W16Buffers | None = None
        self._kernels: W16Kernels | None = None
        # Program index (and residual result) of each layer's input, and of the
        # output (layer 59's all-reduce).
        self._inputs: list[tuple[int, str]] = []
        self._final = -1
        self._refusals: set[str] = set()
        # The in-graph verify (module docstring): asked for by W16_VERIFY (the model
        # state may withdraw the request before the build), built and agreed on every
        # rank (`verify`), and whether the last FULL capture of a W16 step included it.
        self.verify_requested = verify_requested()
        self.verify = False
        self.verify_captured = False
        self.verify_state: W16Verify | None = None
        self._input_ids: torch.Tensor | None = None
        self._verify_mode: tuple[bool, list[float]] = (False, [0.0] * (ROWS - 1))
        self._rope: torch.Tensor | None = None
        layers = [
            backbone.layers[i] for i in range(backbone.start_layer, backbone.end_layer)
        ]
        self._layers = layers
        attn = [getattr(layer, "self_attn", None) for layer in layers]
        self._attn_prefixes = [
            a.layer_name for a in attn if getattr(a, "layer_name", None) is not None
        ]
        index_prefixes = [
            a.indexer.index_cache.prefix
            for a in attn
            if getattr(
                getattr(getattr(a, "indexer", None), "index_cache", None),
                "prefix",
                None,
            )
            is not None
        ]
        self._prefixes = sorted({*self._attn_prefixes, *index_prefixes})

    @classmethod
    def for_target(
        cls, backbone: MiniMaxM3Model, config: DecodeConfig, lm_head: nn.Module
    ) -> W16Decode:
        """The executor of the target model's backbone."""
        return cls(backbone, config, lm_head)

    # -- build -----------------------------------------------------------------
    def warm_up(self, vllm_config: VllmConfig) -> None:
        """Build every W16 kernel, buffer and weight of this rank: collective
        over the TP group, before memory profiling and capture (module
        docstring). Idempotent."""
        if self._built:
            return
        self._built = True
        with torch.inference_mode():
            self.ready = self._build(vllm_config)

    def _build(self, vllm_config: VllmConfig) -> bool:
        self._group = _tp_group()
        self.rank = int(self._group.rank_in_group)
        phases: tuple[tuple[str, Callable[[], None]], ...] = (
            ("the deployment check", functools.partial(self._check, vllm_config)),
            ("peer memory", self._allocate_peer_memory),
            ("the NVRTC compiles", self._compile),
            ("the weights and launchers", self._bind),
            ("the residency check", self._check_residency),
        )
        for what, phase in phases:
            try:
                phase()
                ok = True
            except Exception:
                logger.exception("MiniMax-M3.1 W16 decode: %s failed", what)
                ok = False
            if not self._all_ranks(ok):
                logger.warning(
                    "MiniMax-M3.1 W16 decode off: %s failed on some rank; "
                    "FULL-graph decode steps run the stock layers.",
                    what,
                )
                self._release()
                return False
        if self._verify_agreed():
            self.verify = self._build_verify(vllm_config)
        logger.info(
            "MiniMax-M3.1 W16 decode on: TP16 FULL-graph decode steps of one "
            "request of %d rows, %d kernel launches a step, %d KV pages a request.",
            ROWS,
            len(self.program),
            self.pages,
        )
        return True

    def _verify_agreed(self) -> bool:
        """Whether every rank asked for the in-graph verify, agreed on every
        rank once the layers' build did. Each process reads `W16_VERIFY` from
        its own environment (and the model state may withdraw it), and only
        ranks that asked would enter the verify's collective phases: one
        all-reduce (MIN of the request and of its negation) settles it first,
        and ranks that differ all run W16 without the verify."""
        asked = bool(self.verify_requested)
        every, none = self._min_over_ranks(asked, not asked)
        if every:
            return True
        if not none:
            logger.warning(
                "MiniMax-M3.1 W16 verify off: W16_VERIFY differs across ranks (here "
                "%s); vLLM samples the W16 steps.",
                "on" if asked else "off",
            )
        self.verify_requested = False
        return False

    def _build_verify(self, vllm_config: VllmConfig) -> bool:
        """The in-graph verify's phases, after the layers' build agreed on every
        rank: collective and fail closed like `_build`, but a failure only turns
        the verify off (every rank keeps the program without it)."""
        kept = (self.program, self.externs, self._inputs, self._final)
        phases: tuple[tuple[str, Callable[[], None]], ...] = (
            ("the check", functools.partial(self._check_verify, vllm_config)),
            ("the NVRTC compiles", self._compile_verify),
            ("the buffers, weights and launchers", self._bind_verify),
        )
        for what, phase in phases:
            try:
                phase()
                ok = True
            except Exception:
                logger.exception("MiniMax-M3.1 W16 verify: %s failed", what)
                ok = False
            if not self._all_ranks(ok):
                logger.warning(
                    "MiniMax-M3.1 W16 verify off: %s failed on some rank; vLLM "
                    "samples the W16 steps.",
                    what,
                )
                self.program, self.externs, self._inputs, self._final = kept
                self.verify_state = None
                return False
        verify = self.verify_state
        assert verify is not None
        logger.info(
            "MiniMax-M3.1 W16 verify on: the W16 steps run the LM head, token "
            "sampler and cycle commit in the graph (%s acceptance), %d kernel "
            "launches a step; vLLM's LM head, top-p and rejection samplers skip "
            "the steps they serve.",
            "synthetic" if verify.synthetic else "real",
            len(self.program),
        )
        return True

    def _check_verify(self, vllm_config: VllmConfig) -> None:
        """Verify phase 0 (local): one decode slot, DSpark's acceptance mode
        and rates, the vocabulary the sampler is built for, the LM head."""
        from ..kernels.w16.sampler.host import VOCAB_VALID

        if int(vllm_config.scheduler_config.max_num_seqs) != 1:
            raise RuntimeError(
                "the in-graph verify reads slot 0's sampling state: it needs "
                "--max-num-seqs 1"
            )
        spec = vllm_config.speculative_config
        synthetic = getattr(spec, "rejection_sample_method", None) == "synthetic"
        rates = [0.0] * (ROWS - 1)
        if synthetic:
            given = list(getattr(spec, "synthetic_acceptance_rates", None) or [])
            if len(given) != ROWS - 1 or not all(0.0 <= r <= 1.0 for r in given):
                raise RuntimeError(f"synthetic acceptance rates {given}")
            rates = conditional_rates(given)
        vocab = int(vllm_config.model_config.get_vocab_size())
        if vocab != WORLD * VOCAB_VALID:
            raise RuntimeError(
                f"vocabulary {vocab}: the token sampler is built for "
                f"{WORLD} x {VOCAB_VALID}"
            )
        weight = getattr(self.lm_head, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.dtype != torch.bfloat16
            or tuple(weight.shape) not in ((VOCAB_VALID, HIDDEN), (vocab, HIDDEN))
            or getattr(self.lm_head, "bias", None) is not None
        ):
            raise RuntimeError("the LM head is not a bias-free BF16 vocabulary shard")
        self._verify_mode = (synthetic, rates)

    def _compile_verify(self) -> None:
        """Verify phase 1 (local): NVRTC compiles of the verify's kernels."""
        from ..kernels.w16 import _launch
        from ..kernels.w16.step import host as step
        from ..kernels.w16.step import verify as glue

        for build in VERIFY_BUILDS:
            _launch.cubin(build)
        for glue_build in glue.BUILDS:
            step.cubin(glue_build)

    def _bind_verify(self) -> None:
        """Verify phase 2 (local): the verify's state, results, LM-head shard
        (a copy, about 154 MB) and launchers (kernels loaded), then the step's
        program with the verify."""
        from ..kernels.w16.control.host import CycleCommit, sampling_words
        from ..kernels.w16.lm_head.host import LmHeadLogits
        from ..kernels.w16.lm_head.weights import lm_head_weight
        from ..kernels.w16.sampler.host import (
            ROWSTATS_WORDS,
            STATE_WORDS,
            VOCAB_PADDED,
            VOCAB_VALID,
            TokenSample,
        )
        from ..kernels.w16.step.verify import PACKED_WORDS, VerifyDrafts, VerifyOutputs

        assert self._buffers is not None and self._kernels is not None
        assert self._device is not None
        synthetic, rates = self._verify_mode
        device = self._device
        capacity = self.pages * PAGE + LOG_SLACK

        def zeros(*shape: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        token_log, argmax_log = zeros(capacity), zeros(capacity)
        # Greedy until the first request writes its own words (`write_sampling`).
        sampling = torch.tensor(
            sampling_words(0.0, 1.0, 0, synthetic), dtype=torch.int32, device=device
        )
        state = zeros(STATE_WORDS)
        accept_rates = torch.tensor(rates, dtype=torch.float32, device=device)
        counters = zeros(16)
        control = self._buffers.state[_buffers.CONTROL.name]
        lm_head = LmHeadLogits(
            lm_head_weight(self.lm_head, self.rank, VOCAB_VALID, VOCAB_PADDED)
        )
        verify = W16Verify(
            drafts=VerifyDrafts(token_log).load(),
            lm_head=lm_head,
            sampler=TokenSample(
                self._buffers.peers(GRAPH, _buffers.SAMPLER.name), self.rank, state
            ).load(),
            commit=CycleCommit(
                control, token_log, argmax_log, sampling, accept_rates, counters
            ).load(),
            outputs=VerifyOutputs().load(),
            token_log=token_log,
            argmax_log=argmax_log,
            sampling=sampling,
            state=state,
            accept_rates=accept_rates,
            counters=counters,
            logits=zeros(ROWS, VOCAB_PADDED, dtype=torch.float32),
            rowstats=zeros(ROWS, ROWSTATS_WORDS),
            draft_in=zeros(ROWS),
            sel=zeros(1),
            pos1=zeros(16),
            pos2=zeros(16),
            pos3=zeros(16),
            packed=zeros(PACKED_WORDS),
            synthetic=synthetic,
        )
        _ = lm_head._kernel.function
        self._assemble(
            self._kernels,
            self._buffers,
            self._rope,
            self.pages,
            self.rank,
            device,
            verify=verify,
        )

    # -- the in-graph verify's host side ----------------------------------------
    def bind_input_ids(self, input_ids: torch.Tensor | None) -> None:
        """The step's token ids, as the model's forward has them (vLLM's
        persistent input buffer under capture): the verify reads the drafts
        from rows 1..3. Called before every `plan`; read only by a capture."""
        self._input_ids = input_ids

    def write_sampling(self, words: Sequence[int]) -> None:
        """Replace the verify's sampling words (`control.host.sampling_words`)
        in stream order, so every later replay reads them (once per request)."""
        verify = self.verify_state
        if verify is None:
            raise RuntimeError("the W16 verify is off")
        source = torch.tensor(list(words), dtype=torch.int32)
        if tuple(source.shape) != tuple(verify.sampling.shape):
            raise ValueError(f"{source.shape[0]} sampling words, expected 8")
        if verify.sampling.is_cuda:
            source = source.pin_memory()
        verify.sampling.copy_(source, non_blocking=True)

    def verify_outputs(self) -> torch.Tensor:
        """The packed SamplerOutput words the last W16 replay wrote
        (`step.verify.unpack` reads a copy of them)."""
        verify = self.verify_state
        if verify is None:
            raise RuntimeError("the W16 verify is off")
        return verify.packed

    def _all_ranks(self, ok: bool) -> bool:
        """MIN over the TP group of one flag."""
        return self._min_over_ranks(ok)[0]

    def _min_over_ranks(self, *flags: bool) -> tuple[bool, ...]:
        """MIN over the TP group of each flag, in one CPU all-reduce."""
        import torch.distributed as dist

        words = torch.tensor([1 if f else 0 for f in flags], dtype=torch.int32)
        dist.all_reduce(words, op=dist.ReduceOp.MIN, group=self._group.cpu_group)
        return tuple(bool(w) for w in words.tolist())

    def _check(self, vllm_config: VllmConfig) -> None:
        """Phase 0 (local): what the W16 kernels are built for, and the NVRTC
        that compiles them (`nvrtc.select_nvrtc`)."""
        from ..kernels.w16 import nvrtc

        if int(self._group.world_size) != WORLD:
            raise RuntimeError(
                f"TP {self._group.world_size}: the W16 kernels exchange over "
                f"{WORLD} ranks"
            )
        capability = tuple(torch.cuda.get_device_capability())
        if capability != (10, 3):
            raise RuntimeError(
                f"compute capability {capability}: the W16 kernels are built for "
                "sm_103a (B300/GB300)"
            )
        major, minor = nvrtc.select_nvrtc(nvrtc.MIN_NVRTC_VERSION)
        logger.info(
            "MiniMax-M3.1 W16 decode: the kernels compile with NVRTC %d.%d (%s).",
            major,
            minor,
            nvrtc.nvrtc_library() or "the one cuda.bindings loads",
        )
        if self.config.query_len != ROWS:
            raise RuntimeError(
                f"{self.config.query_len} rows a request: the W16 kernels run "
                f"{ROWS} (3 DSpark draft tokens)"
            )
        self._check_backbone()
        block_size = vllm_config.cache_config.block_size
        if block_size != PAGE:
            raise RuntimeError(f"KV block size {block_size}, the kernels' is {PAGE}")
        pages = -(-int(vllm_config.model_config.max_model_len) // PAGE)
        if not 1 <= pages <= MAX_PAGES:
            raise RuntimeError(
                f"{pages} KV pages a request: the kernels index at most {MAX_PAGES}"
            )
        self.pages = pages
        self._device = torch.device("cuda", torch.accelerator.current_device_index())

    def _check_backbone(self) -> None:
        """The 60-layer M3.1 geometry at TP16 (every layer indexed, layers 0-2
        with a dense MLP)."""
        backbone = self.backbone
        if (backbone.start_layer, backbone.end_layer) != (0, LAYERS):
            raise RuntimeError(
                f"layers {backbone.start_layer}..{backbone.end_layer}: the W16 "
                f"step runs all {LAYERS}"
            )
        if backbone.use_mega_moe:
            raise RuntimeError("the W16 experts do not run with MegaMoE")
        for layer_id, layer in enumerate(self._layers):
            attn = layer.self_attn
            index_cache = getattr(getattr(attn, "indexer", None), "index_cache", None)
            geometry = (
                index_cache is not None
                and attn.hidden_size == HIDDEN
                and attn.num_heads == Q_HEADS
                and attn.num_kv_heads == 1
                and attn.head_dim == HEAD_DIM
            )
            if not geometry:
                raise RuntimeError(
                    f"layer {layer_id}: not an indexed attention layer of "
                    f"{Q_HEADS} query heads and one KV head per rank"
                )
            if bool(layer.is_moe_layer) != (layer_id in MOE_LAYERS):
                raise RuntimeError(
                    f"layer {layer_id}: the W16 step has dense MLPs in layers "
                    f"{DENSE_LAYERS} and routed experts in the others"
                )
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                if getattr(norm, "variance_epsilon", EPS) != EPS:
                    raise RuntimeError(f"layer {layer_id}: norm epsilon is not {EPS}")

    def _allocate_peer_memory(self) -> None:
        """Phase 1 (collective, fixed order): the lo graph's arena slices over
        the 16 ranks' symmetric memory, then the rank-local state."""
        from ..kernels._comm import make_transport

        group = self._group
        self._transport = make_transport(
            "symm_mem",
            group=group.device_group,
            cpu_group=group.cpu_group,
            rank=self.rank,
            world=WORLD,
            capacity=_buffers.arena_bytes((GRAPH,)),
        )
        assert self._device is not None
        self._buffers = _buffers.allocate(
            self._transport, self._device, graphs=(GRAPH,)
        )

    def _compile(self) -> None:
        """Phase 2 (local): NVRTC compiles of every kernel of the step."""
        from ..kernels.w16 import _launch
        from ..kernels.w16.step import host as step

        for build in BUILDS:
            _launch.cubin(build)
        for step_build in step.BUILDS:
            step.cubin(step_build)

    def _bind(self) -> None:
        """Phase 3 (local): weights, launchers (their kernels loaded), the
        RoPE table and the activation buffers; the step's program."""
        from ..kernels.w16.glue.weights import rope_table

        assert self._buffers is not None and self._device is not None
        weights, final_gain = pack_weights(self.backbone, self.rank)
        kernels = bind_kernels(weights, final_gain, self._buffers)
        kernels.step_start.load()
        kernels.input_norm.load()
        _load_kernels()
        rope = rope_table(self.backbone.config, self.pages * PAGE, self._device)
        self._rope = rope
        self._assemble(
            kernels, self._buffers, rope, self.pages, self.rank, self._device
        )

    def _check_residency(self) -> None:
        """Phase 4 (local): every spinning grid fits on the device at once."""
        from ..kernels import _arch
        from ..kernels.w16 import _launch

        for grid in spinning_grids():
            function = _launch.kernel(grid.build, grid.symbol).function
            clusters = max_active_clusters(function, grid)
            needed = grid.ctas // grid.cluster
            if clusters < needed:
                raise _arch.ResidencyError(
                    f"{grid.name}: {grid.ctas} CTAs in clusters of {grid.cluster} wait "
                    f"on each other or on peers, but only {clusters} clusters can be "
                    f"resident ({needed} needed)"
                )

    def _release(self) -> None:
        """Drop everything the build made (after a failure on some rank)."""
        self.ready = False
        self.verify, self.verify_state, self.verify_captured = False, None, False
        self.program, self.externs = [], {}
        self._kernels, self._inputs = None, []
        self._final = -1
        self._buffers = None
        if self._transport is not None:
            self._transport.close()
            self._transport = None

    # -- program -----------------------------------------------------------------
    def _assemble(
        self,
        kernels: W16Kernels,
        buffers: W16Buffers,
        rope: torch.Tensor,
        pages: int,
        rank: int,
        device: torch.device | str,
        verify: W16Verify | None = None,
    ) -> None:
        """Bind the launchers, state and activation buffers into the step's
        launch sequence (`program`) and check its activation plan; with
        `verify`, the in-graph verify's launches too (module docstring)."""
        from ..kernels.w16.glue.weights import check_rope_table

        layer_ids = [lk.weights.layer_id for lk in kernels.layers]
        if layer_ids != list(range(LAYERS)):
            raise RuntimeError(f"kernels of layers {layer_ids}, not 0..{LAYERS - 1}")
        check_rope_table(rope, pages)
        self.rank, self.pages = rank, pages
        state = buffers.state
        sets = [activation_buffers(pages, device) for _ in range(2)]

        def rows() -> torch.Tensor:
            return torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16, device=device)

        out = {"residual": rows(), "normed": rows()}
        # The DSpark aux layers' inputs keep their own residual buffer, which no
        # later launch writes: their clones wait for the end of the step instead
        # of breaking the PDL chain.
        aux_inputs = {
            k: rows() for k in self.backbone.aux_hidden_state_layers if 0 <= k < LAYERS
        }
        externs: dict[str, torch.Tensor] = {
            "control": state[_buffers.CONTROL.name],
            EPOCH: state[_buffers.TOKEN_SAMPLE_STATE.name],
            "rope_table": rope,
            "final_norm": kernels.final_gain,
        }
        for lk in kernels.layers:
            w = lk.weights
            layer_id = w.layer_id
            externs.update(w.externs())
            externs[f"norm.{layer_id}.input"] = w.input_gain
            externs[f"norm.{layer_id}.post"] = w.post_gain
            externs[f"words.layers.{layer_id}.att_front.front_flags"] = state[
                _buffers.FRONT_FLAGS.name
            ][layer_id]
            externs[f"layers.{layer_id}.attn_arrivals"] = state[
                _buffers.ATTN_ARRIVALS.name
            ][layer_id]
        if verify is not None:
            externs.update(verify.externs())
        self._kernels, self._buffers = kernels, buffers
        self.externs = externs
        self.program = self._emit(
            kernels, state, sets, out, aux_inputs, rank, verify=verify
        )
        self.verify_state = verify
        step_names = {*STEP_EXTERNS}
        for layer_id in range(LAYERS):
            step_names.update((f"layers.{layer_id}.kv", f"layers.{layer_id}.index_k"))
        unbound = sorted(
            {
                src.name
                for launch in self.program
                for src in launch.inputs.values()
                if isinstance(src, Extern)
                and src.name not in externs
                and src.name not in step_names
            }
        )
        if unbound:
            raise RuntimeError(f"W16 step inputs without a tensor: {unbound}")
        problems = plan_conflicts(self.program)
        if problems:
            raise RuntimeError("W16 activation plan: " + "; ".join(problems[:8]))

    def _emit(
        self,
        kernels: W16Kernels,
        state: Mapping[str, torch.Tensor],
        sets: Sequence[dict[str, torch.Tensor]],
        out: dict[str, torch.Tensor],
        aux_inputs: Mapping[int, torch.Tensor],
        rank: int,
        verify: W16Verify | None = None,
    ) -> list[W16Launch]:
        """The step's launches: the step start, the input norm, then every
        layer's kept `launch_order.json` launches. Layer `L`'s input is in set
        `L % 2`, its residual in `aux_inputs[L]` if `L` is an aux layer. With
        `verify`, the drafts' scatter comes first and the LM head, token
        sample, cycle commit and the output packing last."""
        program: list[W16Launch] = []
        head = rank // (WORLD // KV_HEADS)
        # Target-only rotation: 120 exchanges a replay end on buffer 1, the next
        # replay starts on 0.
        schedule = _buffers.ExchangeSchedule(
            decode_ar=_buffers.boundary_buffers(2 * LAYERS)
        )
        workspace = state[_buffers.KATT_B_WORKSPACE.name]

        def add(
            kernel: KernelId,
            layer: int | None,
            attrs: dict[str, int],
            inputs: dict[str, Source],
            results: dict[str, torch.Tensor],
            issue: Callable[[Resolve, Mapping[str, torch.Tensor]], None],
        ) -> int:
            program.append(
                W16Launch(len(program), kernel, layer, attrs, inputs, results, issue)
            )
            return len(program) - 1

        if verify is not None:
            # First: the token sampler reads the drafts before its grid wait.
            add(
                VERIFY_DRAFTS,
                None,
                {"capacity": int(verify.token_log.shape[0])},
                {
                    "positions": Extern("positions"),
                    "input_ids": Extern("input_ids"),
                    "token_log": Extern("token_log"),
                },
                {},
                functools.partial(_issue_verify_drafts, verify),
            )
        add(
            STEP_START,
            None,
            {},
            {
                "positions": Extern("positions"),
                "control": Extern("control"),
                "epoch": Extern(EPOCH),
            },
            {},
            functools.partial(_issue_step_start, kernels.step_start),
        )
        prologue = add(
            INPUT_NORM,
            None,
            {},
            {"hidden": Extern("hidden_states"), "gamma": Extern("norm.0.input")},
            {
                "residual": aux_inputs.get(0, sets[0]["residual"]),
                "normed": sets[0]["normed"],
            },
            functools.partial(_issue_input_norm, kernels.input_norm),
        )
        # The producer of the next layer's input, and its residual result.
        source, residual = prologue, "residual"
        self._inputs = []
        for lk in kernels.layers:
            layer_id = lk.weights.layer_id
            self._inputs.append((source, residual))
            s = sets[layer_id % 2]
            last = layer_id == LAYERS - 1
            following = out if last else sets[(layer_id + 1) % 2]
            following_residual = aux_inputs.get(layer_id + 1, following["residual"])
            p = f"layers.{layer_id}"
            attention_buffer = schedule.attention(layer_id)
            mlp_buffer = schedule.mlp(layer_id)
            front = add(
                FRONT,
                layer_id,
                {"head": head, "modulus": 1, "residue": 0, "q_heads": Q_HEADS},
                {
                    "normed": FromLaunch(source, "normed"),
                    "qkv_w": Extern(f"{p}.attention.qkv_w"),
                    "qkv_s": Extern(f"{p}.attention.qkv_s"),
                    "index_k": Extern(f"{p}.index_k"),
                    "control": Extern("control"),
                    "rope_table": Extern("rope_table"),
                    "gamma": Extern(f"{p}.attention.head_gamma"),
                    "kv": Extern(f"{p}.kv"),
                    "front_flags": Extern(f"words.{p}.att_front.front_flags"),
                    "kv_table": Extern("block_table"),
                    "ik_table": Extern("block_table"),
                },
                {"q": s["q"], "lists": s["lists"], "scores": s["scores"]},
                functools.partial(_issue_front, lk.front, head),
            )
            back_inputs: dict[str, Source] = {
                "lists": FromLaunch(front, "lists"),
                "scores": FromLaunch(front, "scores"),
                "q": FromLaunch(front, "q"),
                "kv": Extern(f"{p}.kv"),
                "control": Extern("control"),
                "arrivals": Extern(f"{p}.attn_arrivals"),
                "w": Extern(f"{p}.attention.o_w"),
                "s": Extern(f"{p}.attention.o_s"),
                "kv_table": Extern("block_table"),
            }
            gamma = Extern("final_norm" if last else f"norm.{layer_id + 1}.input")
            if lk.weights.moe:
                assert lk.back_route is not None and lk.experts is not None
                back = add(
                    BACK_ROUTE,
                    layer_id,
                    {
                        "rank": rank,
                        "buffer": attention_buffer,
                        "ordinal": _buffers.ExchangeSchedule.ordinal(layer_id),
                    },
                    {
                        **back_inputs,
                        "residual": FromLaunch(source, residual),
                        "route_fold": Extern(f"{p}.ffn.route_fold"),
                        "route_gate": Extern(f"{p}.ffn.route_gate"),
                        "epoch": Extern(EPOCH),
                    },
                    {"sel": s["sel"]},
                    functools.partial(
                        _issue_back_route,
                        lk.back_route,
                        workspace,
                        attention_buffer,
                        _buffers.ExchangeSchedule.ordinal(layer_id),
                    ),
                )
                receive = add(
                    RECEIVE_ROUTE,
                    layer_id,
                    {"rank": rank, "buffer": attention_buffer, "tap": 0},
                    {
                        "token": FromLaunch(back, "sel"),
                        "residual": FromLaunch(source, residual),
                        "gamma": Extern(f"norm.{layer_id}.post"),
                        "bias": Extern(f"{p}.ffn.router_bias"),
                    },
                    {
                        "residual_out": s["mid_residual"],
                        "normed": s["mid_normed"],
                        "sum": s["sum"],
                        "ids": s["ids"],
                        "weights": s["weights"],
                        "xq": s["xq"],
                        "xq_scale": s["xq_scale"],
                    },
                    functools.partial(
                        _issue_receive_route, kernels.receive_route, attention_buffer
                    ),
                )
                experts = add(
                    EXPERTS,
                    layer_id,
                    {},
                    {
                        "xq": FromLaunch(receive, "xq"),
                        "xq_scale": FromLaunch(receive, "xq_scale"),
                        "ids": FromLaunch(receive, "ids"),
                        "up_pages": Extern(f"{p}.experts.up_pages"),
                        "down_pages": Extern(f"{p}.experts.down_pages"),
                        "gs13": Extern(f"{p}.experts.gs13"),
                        "gs2": Extern(f"{p}.experts.gs2"),
                        "shared_up_pages": Extern(f"{p}.ffn.shared_up_pages"),
                        "shared_down_pages": Extern(f"{p}.ffn.shared_down_pages"),
                    },
                    {"y": s["y"], "shared": s["shared"]},
                    functools.partial(_issue_experts, lk.experts),
                )
                source = add(
                    ALLREDUCE_MOE,
                    layer_id,
                    {"rank": rank, "buffer": mlp_buffer},
                    {
                        "y": FromLaunch(experts, "y"),
                        "weights": FromLaunch(receive, "weights"),
                        "shared": FromLaunch(experts, "shared"),
                        "residual": FromLaunch(receive, "residual_out"),
                        "gamma": gamma,
                    },
                    {
                        "residual_out": following_residual,
                        "normed": following["normed"],
                    },
                    functools.partial(
                        _issue_allreduce_moe, kernels.allreduce, mlp_buffer
                    ),
                )
            else:
                assert lk.back is not None
                assert lk.gate_up is not None and lk.down is not None
                back = add(
                    BACK,
                    layer_id,
                    {"rank": rank, "buffer": attention_buffer},
                    back_inputs,
                    {"sel": s["sel"]},
                    functools.partial(
                        _issue_back, lk.back, workspace, attention_buffer
                    ),
                )
                receive = add(
                    RECEIVE,
                    layer_id,
                    {"rank": rank, "buffer": attention_buffer, "tap": 0},
                    {
                        "token": FromLaunch(back, "sel"),
                        "residual": FromLaunch(source, residual),
                        "gamma": Extern(f"norm.{layer_id}.post"),
                    },
                    {
                        "residual_out": s["mid_residual"],
                        "normed": s["mid_normed"],
                        "sum": s["sum"],
                    },
                    functools.partial(
                        _issue_receive, kernels.receive, attention_buffer
                    ),
                )
                gate_up = add(
                    GATE_UP,
                    layer_id,
                    {},
                    {
                        "x": FromLaunch(receive, "normed"),
                        "w": Extern(f"{p}.ffn.gate_up_w"),
                        "s": Extern(f"{p}.ffn.gate_up_s"),
                    },
                    {"y": s["gate_up"]},
                    functools.partial(_issue_gemv, lk.gate_up),
                )
                swiglu = add(
                    SWIGLU,
                    layer_id,
                    {},
                    {"gu": FromLaunch(gate_up, "y")},
                    {"h": s["h"]},
                    functools.partial(_issue_swiglu, kernels.swiglu),
                )
                down = add(
                    DOWN,
                    layer_id,
                    {},
                    {
                        "x": FromLaunch(swiglu, "h"),
                        "w": Extern(f"{p}.ffn.down_w"),
                        "s": Extern(f"{p}.ffn.down_s"),
                    },
                    {"y": s["down"]},
                    functools.partial(_issue_gemv, lk.down),
                )
                source = add(
                    ALLREDUCE,
                    layer_id,
                    {"rank": rank, "buffer": mlp_buffer},
                    {
                        "partial": FromLaunch(down, "y"),
                        "residual": FromLaunch(receive, "residual_out"),
                        "gamma": gamma,
                    },
                    {
                        "residual_out": following_residual,
                        "normed": following["normed"],
                    },
                    functools.partial(_issue_allreduce, kernels.allreduce, mlp_buffer),
                )
            residual = "residual_out"
        self._final = source
        if verify is not None:
            final = source
            lm_head = add(
                LM_HEAD,
                None,
                {"vocab_valid": int(verify.lm_head.plan.vocab_valid)},
                {"normed": FromLaunch(final, "normed"), "w": Extern("lm_head")},
                {"logits": verify.logits},
                functools.partial(_issue_lm_head, verify),
            )
            sample = add(
                TOKEN_SAMPLE,
                None,
                {
                    "rank": rank,
                    "vocab_valid": int(verify.lm_head.plan.vocab_valid),
                    "candidates": _buffers.SAMPLER_CANDIDATES,
                },
                {
                    "logits": FromLaunch(lm_head, "logits"),
                    "control": Extern("control"),
                    "token_log": Extern("token_log"),
                    "sampling": Extern("sampling"),
                    "state": Extern(VERIFY_STATE),
                },
                {"rowstats": verify.rowstats},
                functools.partial(_issue_token_sample, verify),
            )
            commit = add(
                CYCLE_COMMIT,
                None,
                {},
                {
                    "rowstats": FromLaunch(sample, "rowstats"),
                    "control": Extern("control"),
                    "token_log": Extern("token_log"),
                    "argmax_log": Extern("argmax_log"),
                    "sampling": Extern("sampling"),
                    "accept_rates": Extern("accept_rates"),
                    "counters": Extern("counters"),
                },
                {
                    "draft_in": verify.draft_in,
                    "sel": verify.sel,
                    "pos1": verify.pos1,
                    "pos2": verify.pos2,
                    "pos3": verify.pos3,
                },
                functools.partial(_issue_cycle_commit, verify),
            )
            add(
                VERIFY_OUTPUTS,
                None,
                {},
                {
                    "draft_in": FromLaunch(commit, "draft_in"),
                    "sel": FromLaunch(commit, "sel"),
                },
                {"packed": verify.packed},
                functools.partial(_issue_verify_outputs, verify),
            )
        return program

    def aux_taps(self, layers: Iterable[int]) -> list[AuxTap]:
        """Where the aux hidden states of `layers` (vLLM's aux layer ids) come
        from, in the stock forward's order: layer `k`'s is the residual stream
        entering it (`k` = 0: the embedding), the end layer's the residual after
        the last layer; other ids have none. A clone is taken after the step's
        last launch (the in-graph verify's included) if no launch after its
        producer writes the buffer (the aux layers the build saw), else right
        after the producer."""
        taps: list[AuxTap] = []
        last = len(self.program) - 1
        for k in sorted(set(int(i) for i in layers)):
            if 0 <= k < len(self._inputs):
                producer, result = self._inputs[k]
            elif k == LAYERS and self._final >= 0:
                producer, result = self._final, "residual_out"
            else:
                continue
            source = FromLaunch(producer, result)
            after = last if self._kept(source) else producer
            taps.append(AuxTap(k, after, source))
        return taps

    def _kept(self, source: FromLaunch) -> bool:
        """Whether no launch after `source`'s producer writes its buffer."""
        span = _span(self.program[source.launch].results[source.result])
        return not any(
            _overlap(span, _span(t))
            for launch in self.program[source.launch + 1 :]
            for t in launch.results.values()
        )

    # -- step --------------------------------------------------------------------
    def plan(
        self,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
    ) -> W16Step | None:
        """The step this forward runs, or None to run the stock layers: only
        FULL CUDA graph captures of a pure decode step of one request with
        `ROWS` rows, on caches the kernels address, once the build agreed."""
        if (
            not self.ready
            or intermediate_tensors is not None
            or positions.dim() != 1
            or positions.shape[0] != ROWS
            or not is_forward_context_available()
            or not _capturing()
            or not captures_pure_decode(self._prefixes)
        ):
            return None
        # The FULL graph of a pure ROWS-row decode step, which the runner replays:
        # whether it verifies in the graph is known once it is a W16 step.
        self.verify_captured = False
        metadata = get_forward_context().attn_metadata
        if not self._one_request(metadata):
            return None
        caches = self._bind_caches(metadata)
        input_ids = None
        if not isinstance(caches, str) and self.verify:
            input_ids = self._input_ids
            problem = _input_ids_problem(input_ids, positions)
            if problem:
                caches = f"the in-graph verify has no step token ids: {problem}"
        if isinstance(caches, str):
            if caches not in self._refusals:
                self._refusals.add(caches)
                logger.warning(
                    "MiniMax-M3.1 W16 decode: the stock layers run this FULL-graph "
                    "decode step: %s.",
                    caches,
                )
            return None
        self.verify_captured = self.verify
        return W16Step(rows=ROWS, caches=caches, executor=self, input_ids=input_ids)

    def _one_request(self, metadata: Mapping[str, Any]) -> bool:
        """Whether the step is one request of `ROWS` rows (host fields that
        every rank shares)."""
        for prefix in self._attn_prefixes:
            md = metadata.get(prefix)
            decode = getattr(md, "decode", None)
            if (
                decode is None
                or getattr(md, "num_decodes", 0) != 1
                or getattr(md, "num_decode_tokens", 0) != ROWS
                or getattr(decode, "decode_query_len", 0) != ROWS
            ):
                return False
        return True

    def _bind_caches(self, metadata: Mapping[str, Any]) -> W16Caches | str:
        """Every layer's cache planes and the request's block-table row, or why
        the kernels cannot run on them."""
        kv: list[torch.Tensor] = []
        index_k: list[torch.Tensor] = []
        table: torch.Tensor | None = None
        for layer_id, layer in enumerate(self._layers):
            attn = layer.self_attn
            index_cache = attn.indexer.index_cache
            md = metadata[attn.layer_name]
            block_table = md.decode.block_table
            if table is None:
                if (
                    block_table.dtype != torch.int32
                    or block_table.dim() != 2
                    or block_table.shape[0] < 1
                    or block_table.shape[1] < self.pages
                ):
                    return (
                        f"block table {block_table.dtype} {tuple(block_table.shape)}: "
                        f"the kernels read int32 rows of {self.pages} pages"
                    )
                table = block_table[0, : self.pages]
                if not table.is_contiguous() or table.data_ptr() % 16:
                    return "the block-table row is not contiguous and 16-byte aligned"
            elif block_table.data_ptr() != table.data_ptr():
                return "the layers do not share one block table (KV cache groups)"
            index_md = metadata.get(index_cache.prefix)
            slots = getattr(md, "slot_mapping", None)
            index_slots = getattr(index_md, "slot_mapping", None)
            if (
                slots is None
                or index_slots is None
                or slots.data_ptr() != index_slots.data_ptr()
            ):
                return (
                    f"layer {layer_id}'s index-K cache is not in its KV cache group "
                    "(one block-table row serves both caches)"
                )
            scales = (
                getattr(attn, "_k_scale_float", 1.0),
                getattr(attn, "_v_scale_float", 1.0),
            )
            if scales != (1.0, 1.0):
                return f"layer {layer_id}: K/V global scales {scales}, not 1"
            plane, index_plane = attn.kv_cache, index_cache.kv_cache
            for t, tail, name in (
                (plane, (2, PAGE, 72), "KV cache"),
                (index_plane, (PAGE, 72), "index-K cache"),
            ):
                problem = _plane_problem(t, tail, f"layer {layer_id}'s {name}")
                if problem:
                    return problem
            if plane.shape[0] != index_plane.shape[0]:
                return (
                    f"layer {layer_id}: {plane.shape[0]} KV blocks but "
                    f"{index_plane.shape[0]} index-K blocks"
                )
            kv.append(plane)
            index_k.append(index_plane)
        if table is None:
            return "no layers"
        return W16Caches(tuple(kv), tuple(index_k), table)

    def run(
        self, step: W16Step, x: torch.Tensor, positions: torch.Tensor
    ) -> DecodeOutput:
        """The decoder layers and the final norm of the step on the embedding
        `x`; returns what `MiniMaxM3Model.forward` returns."""
        if (
            tuple(x.shape) != (ROWS, HIDDEN)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            raise ValueError(
                f"W16 step input {x.dtype} {tuple(x.shape)}: expected contiguous "
                f"bf16 [{ROWS}, {HIDDEN}]"
            )
        caches = step.caches
        step_externs: dict[str, torch.Tensor] = {
            "positions": positions,
            "hidden_states": x,
            "block_table": caches.table,
        }
        if step.input_ids is not None:
            step_externs["input_ids"] = step.input_ids
        for layer_id, (kv, index_k) in enumerate(zip(caches.kv, caches.index_k)):
            step_externs[f"layers.{layer_id}.kv"] = kv
            step_externs[f"layers.{layer_id}.index_k"] = index_k
        taps: dict[int, list[AuxTap]] = {}
        for tap in self.aux_taps(self.backbone.aux_hidden_state_layers):
            taps.setdefault(tap.after, []).append(tap)
        clones: dict[int, torch.Tensor] = {}
        program = self.program
        for launch in program:
            launch.issue(
                functools.partial(self._argument, launch, step_externs), launch.results
            )
            for tap in taps.get(launch.index, ()):
                src = tap.source
                # Cloned, as the stock forward does.
                clones[tap.layer] = program[src.launch].results[src.result].clone()
        hidden_states = program[self._final].results["normed"]
        if clones:
            return hidden_states, [clones[k] for k in sorted(clones)]
        return hidden_states

    def _argument(
        self, launch: W16Launch, step_externs: Mapping[str, torch.Tensor], name: str
    ) -> torch.Tensor:
        src = launch.inputs[name]
        if isinstance(src, FromLaunch):
            return self.program[src.launch].results[src.result]
        if src.name in step_externs:
            return step_externs[src.name]
        return self.externs[src.name]


def _input_ids_problem(input_ids: Any, positions: torch.Tensor) -> str | None:
    """Why `input_ids` cannot be the in-graph verify's step token ids, or None:
    vLLM's int32 [rows] input buffer, on the positions' device."""
    if not isinstance(input_ids, torch.Tensor):
        return "the model's forward bound none (bind_input_ids)"
    if (
        input_ids.dtype != torch.int32
        or input_ids.dim() != 1
        or input_ids.shape[0] < ROWS
        or not input_ids.is_contiguous()
    ):
        return f"{input_ids.dtype} {tuple(input_ids.shape)}, not int32 [{ROWS}]"
    if input_ids.device != positions.device:
        return f"on {input_ids.device}, the positions on {positions.device}"
    return None


def _plane_problem(t: Any, tail: tuple[int, ...], name: str) -> str | None:
    """Why a cache plane is not one the W16 kernels address, or None."""
    if (
        not isinstance(t, torch.Tensor)
        or t.dtype != torch.uint8
        or t.dim() != 1 + len(tail)
        or tuple(t.shape[1:]) != tail
    ):
        shape = tuple(t.shape) if isinstance(t, torch.Tensor) else None
        dtype = t.dtype if isinstance(t, torch.Tensor) else type(t).__name__
        return f"{name} is {dtype} {shape}, the kernels read uint8 [blocks, *{tail}]"
    if not 1 <= t.shape[0] <= MAX_BLOCKS:
        return (
            f"{name} holds {t.shape[0]} blocks; the kernels address at most "
            f"{MAX_BLOCKS} (int32 insert offsets): cap the KV cache blocks"
        )
    if not t.is_contiguous():
        return f"{name} is not contiguous per layer (the kernels need the LBHNC layout)"
    if t.data_ptr() % 16:
        return f"{name} is not 16-byte aligned"
    return None


__all__ = [
    "AuxTap",
    "Extern",
    "FromLaunch",
    "GridSpec",
    "KernelId",
    "ROWS",
    "VERIFY_ENV",
    "W16Caches",
    "W16Decode",
    "W16Kernels",
    "W16Launch",
    "W16LayerKernels",
    "W16LayerWeights",
    "W16Step",
    "W16Verify",
    "activation_buffers",
    "bind_kernels",
    "conditional_rates",
    "max_active_clusters",
    "pack_weights",
    "plan_conflicts",
    "spinning_grids",
    "verify_requested",
]
