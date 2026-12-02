# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-batch decode executor (`low_batch_decode/runtime/decode.py`) on
stub layers: which forwards it plans, the attention metadata a step takes,
the layer loop with its aux hidden states, the path each layer takes, and
when the fused attention front (`runtime/front.py`) is built and taken.

The kernels, the fused all-reduce + norm and the forward context are
recording stubs, so these tests need no particular GPU; they run where the
package imports (CUDA, for CuTe DSL). The kernels are tested in
`test_attention.py` and `test_kernels.py`.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="the MiniMax-M3 NVIDIA model"
)

ROWS = 8
HIDDEN = 4


class _Metadata:
    """Stands in for `MiniMaxM3SparseMetadata` (what the executor reads)."""

    def __init__(self, table, seq_lens, slot_mapping, *, num_reqs=1, query_len=8):
        self.decode = SimpleNamespace(
            block_table=table, seq_lens=seq_lens, decode_query_len=query_len
        )
        self.num_prefills = 0
        self.num_decode_tokens = num_reqs * query_len
        self.num_decodes = num_reqs
        self.slot_mapping = slot_mapping


class _LowBatchAttention:
    heads = 16

    def __init__(self, log, idx, accepts=True):
        self.log, self.idx, self.ok = log, idx, accepts

    def accepts(self, num_reqs, query_len):
        return self.ok

    def run(self, step, q, index_q, kv_cache, index_cache):
        self.log.append((self.idx, "low_batch_attention", step))
        self.inputs = (q, index_q, kv_cache, index_cache)
        return q + 100


class _Attention:
    """A sparse attention layer (`use_low_batch_attention` marks one), or
    another attention layer with `sparse=False`."""

    def __init__(self, log, idx, sparse=True):
        self.log, self.idx = log, idx
        self.layer_name = f"layers.{idx}.self_attn"
        self.indexer = SimpleNamespace(
            index_cache=SimpleNamespace(prefix=f"{self.layer_name}.index")
        )
        if sparse:
            self.use_low_batch_attention = False
            self.low_batch_attention = None

    def __call__(self, positions, hidden_states, low_batch=None):
        if low_batch is not None:
            # The model calls it after the KV insert with q, index_q and the
            # KV and index caches.
            return low_batch(hidden_states, None, None, None)
        self.log.append((self.idx, "stock_attention"))
        return hidden_states + 10


class _Moe:
    def __init__(self, log, idx, defers, ffn_accepts=None):
        self.log, self.idx, self.defers = log, idx, defers
        self.use_low_batch_ffn = defers
        self.low_batch_ffn = None
        if ffn_accepts is not None:
            self.low_batch_ffn = SimpleNamespace(
                intermediate=768,
                accepts=lambda x: ffn_accepts,
                run=lambda x: self._path("low_batch_ffn", x),
            )

    def _path(self, name, x):
        self.log.append((self.idx, name))
        return x + 1000

    def defers_finalize(self, num_tokens):
        return self.defers

    def __call__(self, x):
        return self._path("stock_moe", x)

    def forward_unfinalized(self, x):
        return self._path("unfinalized_moe", x)


class _Layer:
    def __init__(self, log, idx, *, sparse=True, moe=None):
        self.log, self.idx = log, idx
        self.self_attn = _Attention(log, idx, sparse)
        self.is_moe_layer = moe is not None
        self.block_sparse_moe = moe
        self.post_attention_layernorm = f"norm{idx}"
        self.residual_in: torch.Tensor | None = None

    def forward_input_norm(self, hidden_states, residual):
        residual = hidden_states if residual is None else residual + hidden_states
        self.residual_in = residual
        return hidden_states * 2, residual

    def mlp(self, x):
        self.log.append((self.idx, "mlp"))
        return x + 1


@pytest.fixture
def forward_context():
    """The forward context the executor reads (its attention metadata)."""
    return SimpleNamespace(attn_metadata=None)


@pytest.fixture
def decode(monkeypatch, forward_context):
    """The executor module with the forward context, the fused norm and the
    capture gate stubbed."""
    from vllm.models.minimax_m3.nvidia.low_batch_decode.runtime import decode

    monkeypatch.setattr(decode, "MiniMaxM3SparseMetadata", _Metadata)
    monkeypatch.setattr(decode, "captures_pure_decode", lambda: True)
    monkeypatch.setattr(decode, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(
        decode,
        "fused_allreduce_gemma_rms_norm",
        lambda h, residual, norm: (h, residual + h),
    )
    monkeypatch.setattr(
        decode,
        "prepare_step",
        lambda table, seq_lens, query_len: SimpleNamespace(
            table=table,
            seq_lens=seq_lens,
            query_len=query_len,
            num_reqs=table.shape[0],
        ),
    )
    return decode


def _executor(decode, layers, aux_layers=()):
    backbone = SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=len(layers),
        aux_hidden_state_layers=tuple(aux_layers),
    )
    return decode.LowBatchDecode(backbone)


def _layers(log):
    """Layer 0: sparse attention, dense MLP; 1: sparse attention, a MoE that
    defers with a low-batch FFN; 2: other attention, a MoE that defers
    without one; 3: sparse attention, a MoE that finalizes itself."""
    return [
        _Layer(log, 0),
        _Layer(log, 1, moe=_Moe(log, 1, defers=True, ffn_accepts=True)),
        _Layer(log, 2, sparse=False, moe=_Moe(log, 2, defers=True)),
        _Layer(log, 3, moe=_Moe(log, 3, defers=False)),
    ]


def _metadata(layers, num_reqs=1, query_len=ROWS):
    table = torch.zeros(num_reqs, 4, dtype=torch.int32)
    seq_lens = torch.full((num_reqs,), 300, dtype=torch.int32)
    slots = torch.arange(num_reqs * query_len)
    out = {}
    for layer in layers:
        attn = layer.self_attn
        out[attn.layer_name] = _Metadata(
            table, seq_lens, slots, num_reqs=num_reqs, query_len=query_len
        )
        out[attn.indexer.index_cache.prefix] = SimpleNamespace(slot_mapping=slots)
    return out


def test_marks_the_sparse_layers(decode):
    log: list = []
    layers = _layers(log)
    executor = _executor(decode, layers)
    assert executor.sparse == [layers[i].self_attn for i in (0, 1, 3)]
    assert all(attn.use_low_batch_attention for attn in executor.sparse)
    assert not hasattr(layers[2].self_attn, "use_low_batch_attention")


def test_plans_only_captured_decode_steps(decode, monkeypatch):
    executor = _executor(decode, _layers([]))
    positions = torch.zeros(ROWS, dtype=torch.int64)
    step = executor.plan(positions, None)
    assert step is not None and step.executor is executor
    # No layer built the low-batch attention: the step runs the stock one.
    assert step.attention is None
    assert executor.plan(positions, SimpleNamespace()) is None
    assert executor.plan(torch.zeros(0, dtype=torch.int64), None) is None
    too_many = torch.zeros(decode.MAX_ROWS + 1, dtype=torch.int64)
    assert executor.plan(too_many, None) is None
    monkeypatch.setattr(decode, "captures_pure_decode", lambda: False)
    assert executor.plan(positions, None) is None


def test_attention_step(decode, forward_context):
    """A step gets the low-batch attention only when it is all decode, its
    shape fits, and every layer with the low-batch attention reads one block
    table and slot mapping."""
    log: list = []
    layers = _layers(log)
    executor = _executor(decode, layers)
    for i in (0, 3):
        layers[i].self_attn.low_batch_attention = _LowBatchAttention(log, i)
    positions = torch.zeros(ROWS, dtype=torch.int64)

    def attention():
        step = executor.plan(positions, None)
        assert step is not None
        return step.attention

    # No attention metadata (a dummy run) or not this layer's.
    assert attention() is None
    forward_context.attn_metadata = {}
    assert attention() is None

    md = _metadata(layers, num_reqs=2, query_len=ROWS // 2)
    forward_context.attn_metadata = md
    first = md[layers[0].self_attn.layer_name]
    step = attention()
    assert step.num_reqs == 2 and step.query_len == ROWS // 2
    assert step.table is first.decode.block_table
    assert step.seq_lens is first.decode.seq_lens
    table = step.table

    first.num_prefills = 1
    assert attention() is None
    first.num_prefills = 0

    first.num_decode_tokens = ROWS - 1
    assert attention() is None
    first.num_decode_tokens = ROWS

    layers[0].self_attn.low_batch_attention.ok = False
    assert attention() is None
    layers[0].self_attn.low_batch_attention.ok = True

    # Layer 3 reads another block table, or another slot mapping for its
    # index cache.
    last = layers[3].self_attn
    md[last.layer_name].decode.block_table = table.clone()
    assert attention() is None
    md[last.layer_name].decode.block_table = table
    index = md[last.indexer.index_cache.prefix]
    index.slot_mapping = index.slot_mapping.clone()
    assert attention() is None
    index.slot_mapping = first.slot_mapping
    assert attention() is not None

    # A block table wider than the kernels take.
    wide = torch.zeros(1, 1, dtype=torch.int32).expand(2, decode.MAX_PAGES + 1)
    for name in (layers[0].self_attn.layer_name, last.layer_name):
        md[name].decode.block_table = wide
    assert attention() is None


@pytest.mark.parametrize("with_attention", [True, False])
def test_layer_loop(decode, with_attention):
    """Each layer's path, and the aux hidden states: the residual entering
    each aux layer, cloned."""
    log: list = []
    layers = _layers(log)
    executor = _executor(decode, layers, aux_layers=(1, 3))
    layers[0].self_attn.low_batch_attention = _LowBatchAttention(log, 0)
    step = decode.DecodeStep(executor, "step" if with_attention else None)
    aux: list[torch.Tensor] = []
    hidden_states = torch.arange(ROWS * HIDDEN, dtype=torch.float32).view(ROWS, -1)
    positions = torch.zeros(ROWS, dtype=torch.int64)

    out, residual = step.run(hidden_states, positions, aux)

    attention_0 = (
        (0, "low_batch_attention", "step") if with_attention else (0, "stock_attention")
    )
    assert log == [
        attention_0,
        (0, "mlp"),
        (1, "stock_attention"),
        (1, "low_batch_ffn"),
        (2, "stock_attention"),
        (2, "unfinalized_moe"),
        (3, "stock_attention"),
        (3, "stock_moe"),
    ]
    assert len(aux) == 2
    for got, layer in zip(aux, (layers[1], layers[3])):
        assert layer.residual_in is not None
        torch.testing.assert_close(got, layer.residual_in, rtol=0, atol=0)
        assert got.data_ptr() != layer.residual_in.data_ptr()
    # What the last layer leaves for the final norm.
    assert out.shape == residual.shape == (ROWS, HIDDEN)


def test_ffn_falls_back_when_the_low_batch_ffn_declines(decode):
    log: list = []
    moe = _Moe(log, 0, defers=True, ffn_accepts=False)
    layer = _Layer(log, 0, moe=moe)
    decode.LowBatchDecode._ffn(layer, torch.zeros(ROWS, HIDDEN))
    assert log == [(0, "unfinalized_moe")]


class _Front:
    """Stands in for `runtime.front.FusedFront`: runs on `layers`."""

    def __init__(self, log, layers):
        self.log, self.layers = log, layers
        self.out: tuple | None = None

    def takes(self, layer, pending, residual, positions):
        return any(layer is taken for taken in self.layers) and residual is not None

    def run(self, layer, pending, residual, positions):
        self.log.append((layer.idx, "fused_front"))
        q = torch.full_like(pending, 7.0)
        self.out = (q, q[:, :1], residual + 1)
        return self.out


def test_fused_front_needs_its_switch(decode, monkeypatch):
    """`build_fused_front` builds the fronts once, and only with
    VLLM_MINIMAX_M3_LOW_BATCH_FUSED_FRONT=1."""
    from vllm.models.minimax_m3.nvidia.low_batch_decode.runtime import front

    built: list = []

    def build_fused_front(executor):
        built.append(executor)
        return "fronts"

    monkeypatch.setattr(front, "build_fused_front", build_fused_front)
    executor = _executor(decode, _layers([]))
    monkeypatch.delenv(front.ENV, raising=False)
    executor.build_fused_front()
    assert executor.front is None and built == []
    monkeypatch.setenv(front.ENV, "1")
    executor.build_fused_front()
    executor.build_fused_front()
    assert executor.front == "fronts" and built == [executor]


def test_layer_loop_with_the_fused_front(decode):
    """A layer the front takes skips its input norm, qkv projection and KV
    insert: the low-batch attention reads the front's queries and the layer's
    caches, and its aux hidden state is the front's residual."""
    log: list = []
    layers = _layers(log)
    executor = _executor(decode, layers, aux_layers=(1, 3))
    for i in (1, 3):
        attn = layers[i].self_attn
        attn.low_batch_attention = _LowBatchAttention(log, i)
        attn.kv_cache = torch.zeros(1)
        attn.indexer.index_cache.kv_cache = torch.zeros(2)
    front = _Front(log, [layers[1]])
    executor.front = front
    aux: list[torch.Tensor] = []
    hidden_states = torch.ones(ROWS, HIDDEN)
    positions = torch.zeros(ROWS, dtype=torch.int64)

    decode.DecodeStep(executor, "step").run(hidden_states, positions, aux)

    assert log == [
        (0, "stock_attention"),
        (0, "mlp"),
        (1, "fused_front"),
        (1, "low_batch_attention", "step"),
        (1, "low_batch_ffn"),
        (2, "stock_attention"),
        (2, "unfinalized_moe"),
        (3, "low_batch_attention", "step"),
        (3, "stock_moe"),
    ]
    assert layers[1].residual_in is None
    assert front.out is not None
    q, index_q, residual = front.out
    attn = layers[1].self_attn
    got = attn.low_batch_attention.inputs
    assert got[0] is q and got[1] is index_q
    assert got[2] is attn.kv_cache and got[3] is attn.indexer.index_cache.kv_cache
    torch.testing.assert_close(aux[0], residual, rtol=0, atol=0)
    assert aux[0].data_ptr() != residual.data_ptr()

    # Without the low-batch attention's metadata the front is not taken.
    log.clear()
    decode.DecodeStep(executor, None).run(hidden_states, positions, [])
    assert (1, "fused_front") not in log


def test_fused_front_takes_only_an_open_finalize():
    """The front takes a layer's input only when the previous MoE layer left
    its top-k finalize open, in the shapes the kernel reads."""
    from vllm.model_executor.layers.fused_moe.moe_output import (
        MoEOutput,
        UnfinalizedMoEOutput,
    )
    from vllm.models.minimax_m3.nvidia.low_batch_decode.runtime.front import (
        HIDDEN as FRONT_HIDDEN,
    )
    from vllm.models.minimax_m3.nvidia.low_batch_decode.runtime.front import (
        FusedFront,
    )

    rows, top_k = 4, 4
    layer = SimpleNamespace()
    layers: dict = {id(layer): None}
    front = FusedFront(layers, max_rows=16, transport=None)

    def bf16(*shape):
        return torch.zeros(*shape, dtype=torch.bfloat16)

    def pending(shared=True, **kwargs):
        routed = UnfinalizedMoEOutput(
            gemm2_permuted=bf16(rows * top_k + 3, FRONT_HIDDEN),
            expert_weights=torch.zeros(rows, top_k),
            expanded_idx_to_permuted_idx=torch.zeros(rows, top_k, dtype=torch.int32),
        )
        return MoEOutput(
            routed=routed,
            shared_output=bf16(rows, FRONT_HIDDEN) if shared else None,
            **kwargs,
        )

    residual = bf16(rows, FRONT_HIDDEN)
    positions = torch.zeros(rows, dtype=torch.int64)
    assert front.takes(layer, pending(), residual, positions)
    assert front.takes(layer, pending(shared=False), residual, positions)
    # Another layer, the first layer (no residual yet), a finalized output, a
    # routed scale left to the consumer, more rows than the front's buckets,
    # int32 positions.
    assert not front.takes(SimpleNamespace(), pending(), residual, positions)
    assert not front.takes(layer, pending(), None, positions)
    assert not front.takes(layer, residual, residual, positions)
    assert not front.takes(layer, MoEOutput(routed=residual), residual, positions)
    assert not front.takes(
        layer, pending(routed_scaling_factor=2.0), residual, positions
    )
    many = 17
    assert not front.takes(
        layer, pending(), bf16(many, FRONT_HIDDEN), torch.zeros(many, dtype=torch.int64)
    )
    assert not front.takes(layer, pending(), residual, positions.int())
