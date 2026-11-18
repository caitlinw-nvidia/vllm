# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MINIMAX_M3_DSPARK_SHARDED_MARKOV=1: the MiniMax-M3.1 DSpark draft model
samples its Markov chain with DeepSeek-V4.1's vocabulary-sharded kernel.

- When the switch engages (configuration checks, the Markov head and the draft
  logits shard), on stand-ins of the draft model.
- On one SM100-family GPU, the installed `sample_sequential` draws the
  speculator loop's tokens and caches its logits at MiniMax-M3.1's 200,064
  vocabulary entries.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
from vllm.models.minimax_m3.common import dspark
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

VOCAB = 200064
RANK_DIM = 256  # sharded_markov.RANK_DIM
STEPS = 4
QUERY = STEPS + 1


def _vllm_config(**overrides) -> SimpleNamespace:
    spec = dict(
        draft_sample_method="probabilistic",
        enable_adaptive_verification=False,
        num_speculative_tokens=STEPS,
    )
    spec.update({k: v for k, v in overrides.items() if k in spec})
    return SimpleNamespace(
        speculative_config=SimpleNamespace(**spec),
        model_config=SimpleNamespace(
            use_fp64_gumbel=overrides.get("use_fp64_gumbel", False),
            head_dtype=torch.bfloat16,
        ),
        parallel_config=SimpleNamespace(
            enable_batch_sharded_sampling=overrides.get("batch_sharded", False)
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        watermark_config=overrides.get("watermark_config"),
        additional_config=overrides.get("additional_config", {}),
    )


def _draft_model(
    monkeypatch, vllm_config, *, topk=None, reduced=False, drafter_sampling=None
):
    """MiniMaxM3DSparkForCausalLM.__init__ on a stand-in base model.
    `drafter_sampling`: the stand-in also carries what the specialized
    decode's attach_drafter leaves (decode_backend=latency_specialized)."""

    def base_init(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(dspark_draft_topk=topk, draft_vocab_size=VOCAB)
        self.draft_id_to_target_id = torch.zeros(1) if reduced else None
        if drafter_sampling is not None:
            self._specialized_decode_drafter = True
            self.sample_sequential = drafter_sampling

    monkeypatch.setattr(Qwen3DSparkForCausalLM, "__init__", base_init)
    model = dspark.MiniMaxM3DSparkForCausalLM.__new__(dspark.MiniMaxM3DSparkForCausalLM)
    dspark.MiniMaxM3DSparkForCausalLM.__init__(model, vllm_config=vllm_config)
    return model


def test_off_without_the_switch(monkeypatch):
    monkeypatch.delenv("VLLM_MINIMAX_M3_DSPARK_SHARDED_MARKOV", raising=False)
    model = _draft_model(monkeypatch, _vllm_config())
    assert not model._sharded_markov_requested
    model.build_default_markov_sampling()  # no-op
    assert "sample_sequential" not in vars(model)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
@pytest.mark.parametrize(
    ("overrides", "kwargs", "reason"),
    [
        ({}, {}, None),
        ({"draft_sample_method": "greedy"}, {}, "draft_sample_method=greedy"),
        ({"enable_adaptive_verification": True}, {}, "adaptive verification"),
        ({"use_fp64_gumbel": True}, {}, "FP64 Gumbel sampling"),
        ({"watermark_config": object()}, {}, "watermarking"),
        ({"batch_sharded": True}, {}, "batch-sharded sampling"),
        ({}, {"topk": 64}, "top-k Markov sampling"),
        ({}, {"reduced": True}, "a reduced draft vocabulary"),
    ],
)
def test_configuration_checks(monkeypatch, overrides, kwargs, reason):
    monkeypatch.setenv("VLLM_MINIMAX_M3_DSPARK_SHARDED_MARKOV", "1")
    model = _draft_model(monkeypatch, _vllm_config(**overrides), **kwargs)
    assert model._sharded_markov_requested
    assert model._sharded_markov_off_reason == reason


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")
def test_no_effect_next_to_the_specialized_decode_drafter(monkeypatch):
    """With the specialized decode's drafter attached, its own sampling stays."""
    monkeypatch.setenv("VLLM_MINIMAX_M3_DSPARK_SHARDED_MARKOV", "1")

    def drafter_sampling(speculator, num_reqs, head_hidden):
        return True

    model = _draft_model(monkeypatch, _vllm_config(), drafter_sampling=drafter_sampling)
    assert model._sharded_markov_requested
    assert model._sharded_markov_off_reason == "the specialized decode's drafter"
    model.build_default_markov_sampling()
    assert model.sample_sequential is drafter_sampling


def _head(method, dtype=torch.bfloat16):
    return SimpleNamespace(
        quant_method=method, weight=torch.zeros(4, RANK_DIM, dtype=dtype)
    )


def _processor(**overrides):
    proc = dict(scale=1.0, soft_cap=None, logits_as_input=False, head_dtype=None)
    proc.update(overrides)
    return SimpleNamespace(**proc)


@pytest.mark.parametrize(
    ("head", "processor", "supported"),
    [
        (_head(UnquantizedEmbeddingMethod()), _processor(), True),
        (_head(UnquantizedLinearMethod()), _processor(), True),
        (_head(object()), _processor(), False),
        (_head(UnquantizedEmbeddingMethod(), torch.float32), _processor(), False),
        (_head(UnquantizedEmbeddingMethod()), _processor(scale=0.5), False),
        (_head(UnquantizedEmbeddingMethod()), _processor(soft_cap=30.0), False),
        (
            _head(UnquantizedEmbeddingMethod()),
            _processor(head_dtype=torch.float32),
            False,
        ),
    ],
)
def test_markov_bias_weight(head, processor, supported):
    model = SimpleNamespace(
        model=SimpleNamespace(markov_head=SimpleNamespace(markov_w2=head)),
        logits_processor=processor,
    )
    model._markov_bias_unsupported = lambda: (
        dspark.MiniMaxM3DSparkForCausalLM._markov_bias_unsupported(model)
    )
    weight = dspark.MiniMaxM3DSparkForCausalLM.markov_bias_weight(model)
    assert (weight is head.weight) == supported


@pytest.mark.parametrize(
    ("tp_rank", "padded", "shard"),
    [(1, 50016, (50016, 50016)), (1, 50048, None), (0, 50016, (0, 50016))],
)
def test_draft_logits_shard(tp_rank, padded, shard):
    width = 50016  # 200,064 over 4 ranks
    model = SimpleNamespace(
        lm_head=SimpleNamespace(
            shard_indices=SimpleNamespace(
                num_org_elements=width,
                num_elements_padded=padded,
                org_vocab_start_index=tp_rank * width,
            ),
            num_embeddings_per_partition=padded,
            tp_rank=tp_rank,
        ),
        logits_processor=SimpleNamespace(logits_as_input=False, org_vocab_size=VOCAB),
        config=SimpleNamespace(draft_vocab_size=VOCAB),
    )
    assert dspark.MiniMaxM3DSparkForCausalLM.draft_logits_shard(model) == shard


@pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ),
    reason="needs an SM100-family GPU",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sharded_chain_matches_the_speculator_loop(monkeypatch, dtype):
    """One rank (the whole head): the installed `sample_sequential` draws the
    loop's tokens and caches its logits bitwise; batches beyond the chain's
    rows fall back to the loop."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    rows, max_reqs = 4, 6

    def ternary(*shape):
        values = torch.randint(-1, 2, shape, generator=gen, device=device)
        return values.to(torch.bfloat16)

    # Integer multiples of 1/16: every bias element is exact in any order.
    embed = ternary(VOCAB, RANK_DIM)
    head = ternary(VOCAB, RANK_DIM) / 16
    model = SimpleNamespace(
        _sharded_markov_requested=True,
        _sharded_markov_off_reason=None,
        model=SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=embed))
        ),
        config=SimpleNamespace(draft_vocab_size=VOCAB),
        num_speculative_steps=STEPS,
        markov_cache_dtype=dtype,
        max_num_reqs=max_reqs,
        _markov_bias_unsupported=lambda: None,
        markov_bias_weight=lambda: head,
        draft_logits_shard=lambda: None,
    )
    monkeypatch.setattr(
        dspark, "get_tp_group", lambda: SimpleNamespace(world_size=1, cpu_group=None)
    )
    dspark.MiniMaxM3DSparkForCausalLM.build_default_markov_sampling(model)
    assert isinstance(model.sample_sequential, dspark._ShardedMarkovHook)

    states = torch.tensor([3, 0, 5, -1], device=device)
    temperature = torch.zeros(max_reqs, device=device)
    temperature[states[:3]] = torch.tensor([0.0, 1.0, 0.6], device=device)
    base = (torch.randn(rows * STEPS, VOCAB, generator=gen, device=device) * 4).to(
        dtype
    )
    input_ids = torch.randint(
        0, VOCAB, (rows * QUERY,), generator=gen, device=device, dtype=torch.int32
    )
    idx_mapping = states.repeat_interleave(STEPS)
    sample_pos = torch.arange(rows * STEPS, device=device) + 100
    seeds = torch.randint(0, 2**62, (max_reqs,), generator=gen, device=device)

    def outputs():
        cache = torch.zeros(max_reqs, STEPS, VOCAB, dtype=dtype, device=device)
        tokens = torch.zeros(max_reqs, STEPS, dtype=torch.int64, device=device)
        return cache, tokens

    # The speculator's loop.
    want_cache, want_tokens = outputs()
    prev = input_ids[::QUERY].long()
    for i in range(STEPS):
        logits = base.view(rows, STEPS, VOCAB)[:, i] + embed[prev] @ head.t()
        prev = gumbel_sample(
            logits,
            idx_mapping.view(rows, STEPS)[:, i],
            temperature,
            seeds,
            sample_pos.view(rows, STEPS)[:, i] - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=want_cache,
            logits_cache_col=torch.tensor(i, dtype=torch.int32, device=device),
        )
        want_tokens[:rows, i] = prev

    cache, tokens = outputs()
    speculator = SimpleNamespace(
        model=SimpleNamespace(compute_draft_logits=lambda hidden: base[hidden]),
        num_speculative_steps=STEPS,
        num_query_per_req=QUERY,
        sample_idx_mapping=idx_mapping,
        sample_pos=sample_pos,
        sample_indices=torch.arange(rows * STEPS, device=device),
        seeds=seeds,
        temperature=temperature,
        input_buffers=SimpleNamespace(input_ids=input_ids),
        draft_logits=SimpleNamespace(values=cache, row_mapping=None),
        draft_tokens=tokens,
    )
    # head_hidden indexes `base` here: the stand-in draft head is a lookup.
    head_hidden = torch.arange(rows * STEPS, device=device)
    assert model.sample_sequential(speculator, rows, head_hidden)
    real = rows - 1  # the last row is padding
    assert torch.equal(tokens[:real], want_tokens[:real])
    assert torch.equal(cache, want_cache)
    # More rows than the chain takes: the speculator's loop runs instead.
    assert not model.sample_sequential(speculator, 64, head_hidden)
