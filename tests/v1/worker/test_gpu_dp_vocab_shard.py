# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_DP_SHARDED_LM_HEAD=1: vocab-sharded verification and drafting over the
DP ranks (`dp_vocab_shard.py`), the DP padding sync that lays out the ranks'
rows, and the sampler's full-vocabulary bookkeeping.

The GPU tests run the W ranks as W threads on one GPU, with the NVLink
multicast all-gather replaced by an in-process exchange, and compare every
rank's tokens with the replicated sampler's."""

import threading
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

import vllm.v1.sample.ops.topk_topp_triton as tt
from vllm.config.compilation import CUDAGraphMode
from vllm.platforms import current_platform
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.sample import dp_vocab_shard as dvs
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature, gumbel_sample
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

needs_cuda = pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")

VOCAB = 200064
HIDDEN = 512
RANK_DIM = 64
MAX_REQS = 8
NUM_SPEC = 3


# ---------------------------------------------------------------------- CPU


def test_layout_host_index():
    """Rank r's rows sit at [r * row_cap, + rows[r]) of the gathered step and
    its requests at [r * req_cap, + reqs[r]); an idle rank has neither."""
    lay = dvs.DPVocabShard.layout(
        SimpleNamespace(num_logits_across_dp=(4, 0, 2), num_reqs_across_dp=(1, 3, 2))
    )
    assert lay.rows == (4, 0, 2) and lay.reqs == (1, 0, 2)
    assert (lay.row_cap, lay.req_cap, lay.num_rows, lay.num_reqs) == (4, 2, 6, 3)
    index = lay.host_index()
    np.testing.assert_array_equal(index[:6], [0, 1, 2, 3, 8, 9])  # gathered row
    np.testing.assert_array_equal(index[6:12], [0, 0, 0, 0, 1, 1])  # first request
    np.testing.assert_array_equal(index[12:15], [0, 4, 5])  # gathered request
    np.testing.assert_array_equal(index[15:18], [0, 4, 4])  # first row


def _sync(monkeypatch, enabled: bool, allow: tuple[bool, bool]):
    """sync_cudagraph_and_dp_padding as DP rank 0 of 2, rank 1 simulated."""
    monkeypatch.setattr(dp_utils, "_SYNC_SAMPLED_ROWS", enabled)

    def fake_all_reduce(tensor):
        assert tensor.shape[0] == (9 if enabled else 7)
        tensor[0][1] = 8
        tensor[1][1] = CUDAGraphMode.NONE.value
        tensor[3][1] = -1
        tensor[5][1] = 2
        if enabled:
            tensor[7][1] = 8
            tensor[8][1] = int(allow[1])

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=12, num_reqs=3
    )
    with mock.patch.object(dp_utils, "get_dp_group") as group:
        group.return_value.cpu_all_reduce_ = fake_all_reduce
        _, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            desired_batch_desc=desc,
            num_tokens=12,
            num_reqs=3,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            num_logits=12,
            allow_vocab_shard=allow[0],
        )
    assert sync is not None
    return sync


def test_dp_sync_carries_sampled_rows(monkeypatch):
    sync = _sync(monkeypatch, True, (True, True))
    assert sync.num_reqs_across_dp == (3, 2)
    assert sync.num_logits_across_dp == (12, 8)
    assert sync.vocab_shard_ok
    assert not _sync(monkeypatch, True, (True, False)).vocab_shard_ok
    assert not _sync(monkeypatch, True, (False, True)).vocab_shard_ok
    # Without the switch the sync tensor and its result are as before.
    sync = _sync(monkeypatch, False, (True, True))
    assert sync.num_logits_across_dp is None and not sync.vocab_shard_ok


def test_unsupported_reason():
    def config(**overrides):
        parallel = dict(
            data_parallel_size=4,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_elastic_ep=False,
            enable_batch_sharded_sampling=False,
        )
        spec = dict(
            method="dspark",
            draft_sample_method="probabilistic",
            enable_adaptive_verification=False,
            num_speculative_tokens_per_batch_size=None,
            rejection_sample_method="standard",
            fly_window_size=None,
        )
        for key, value in overrides.items():
            (parallel if key in parallel else spec)[key] = value
        return SimpleNamespace(
            parallel_config=SimpleNamespace(**parallel),
            speculative_config=SimpleNamespace(**spec),
        )

    assert dvs.DPVocabShard.unsupported_reason(config()) is None
    for overrides in (
        dict(data_parallel_size=1),
        dict(data_parallel_size=6),
        dict(tensor_parallel_size=2),
        dict(enable_batch_sharded_sampling=True),
        dict(method="eagle3"),
        dict(draft_sample_method="greedy"),
        dict(enable_adaptive_verification=True),
        dict(num_speculative_tokens_per_batch_size=[(1, 8, 3)]),
        dict(fly_window_size=4),
    ):
        assert dvs.DPVocabShard.unsupported_reason(config(**overrides)), overrides


# ---------------------------------------------------------------------- GPU


class _Hub:
    def __init__(self, world: int):
        self.world = world
        self.barrier = threading.Barrier(world, timeout=300)
        self.slots: list[torch.Tensor | None] = [None] * world


class _FakeAllGather:
    """The NVLink multicast all-gather between threads on one GPU (one CUDA
    stream, so every rank's deposit is ordered before the gathers). Words
    equal to the Lamport sentinel (0x80000000) arrive as 0, as they do from
    the real exchange."""

    def __init__(self, group, capacity_bytes: int, device: torch.device):
        self.hub, self.rank = group.hub, group.rank
        self.capacity_bytes = capacity_bytes
        self.multicast = 1

    def allocate(self) -> None:
        pass

    def rendezvous(self) -> None:
        pass

    def __call__(self, inp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        assert inp.nbytes <= self.capacity_bytes
        hub = self.hub
        hub.slots[self.rank] = torch.where(inp == -(2**31), 0, inp)
        hub.barrier.wait()
        out.view(hub.world, -1).copy_(torch.stack([s.view(-1) for s in hub.slots]))
        hub.barrier.wait()
        return out


def _run_ranks(world: int, fn) -> list:
    """fn(rank) on `world` threads; re-raises the first failure."""
    results: list = [None] * world
    errors: list[BaseException] = []

    def body(rank: int) -> None:
        try:
            results[rank] = fn(rank)
            torch.accelerator.synchronize()
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            hub_barrier.abort()

    hub_barrier = _HUB.barrier
    threads = [threading.Thread(target=body, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


_HUB: _Hub


def _make_shards(world: int, heads: SimpleNamespace, block: bool, monkeypatch):
    global _HUB
    _HUB = _Hub(world)
    monkeypatch.setattr(dvs, "_MulticastAllGather", _FakeAllGather)
    shards = []
    for rank in range(world):
        group = SimpleNamespace(
            world_size=world,
            rank_in_group=rank,
            device_group=SimpleNamespace(hub=_HUB, rank=rank),
        )
        shards.append(
            dvs.DPVocabShard(
                dp_group=group,
                device=torch.device("cuda", 0),
                vocab_size=VOCAB,
                hidden_size=HIDDEN,
                draft_hidden_size=HIDDEN,
                max_num_reqs=MAX_REQS,
                num_spec=NUM_SPEC,
                target_head=heads.target,
                draft_head=heads.draft,
                markov_w1=heads.w1,
                markov_w2=heads.w2,
                logits_dtype=torch.bfloat16,
                draft_logits_dtype=torch.float32,
                synthetic_rates=None,
                use_block_verification=block,
            )
        )
    return shards


def _heads(gen) -> SimpleNamespace:
    def w(rows, cols, scale):
        x = torch.randn(rows, cols, generator=gen, device="cuda") * scale
        return x.to(torch.bfloat16)

    return SimpleNamespace(
        target=w(VOCAB, HIDDEN, 0.25),
        draft=w(VOCAB, HIDDEN, 0.25),
        w1=w(VOCAB, RANK_DIM, 1.0),
        w2=w(VOCAB, RANK_DIM, 0.05),
    )


@needs_cuda
@pytest.mark.parametrize("block", [False, True], ids=["standard", "block"])
@pytest.mark.parametrize("reqs", [(2, 0, 3, 1), (1, 2)], ids=["dp4", "dp2"])
def test_verify_matches_replicated_sampler(reqs, block, monkeypatch):
    """Every rank's verified tokens equal the replicated pipeline's
    (temperature, top-p, rejection sampling) on all rows, including a rank
    with no requests that only joins the exchanges."""
    world = len(reqs)
    gen = torch.Generator(device="cuda").manual_seed(world + 10 * block)
    heads = _heads(gen)
    shards = _make_shards(world, heads, block, monkeypatch)
    # The replicated split top-p pipeline with one slice per rank, so that the
    # partials are summed in the same order.
    monkeypatch.setattr(tt, "_topp_split_count", lambda *args: world)

    rows_per_req = NUM_SPEC + 1
    temps = [0.0, 1.0, 0.7, 1.2, 0.9, 0.0, 1.0, 0.8]
    top_ps = [1.0, 0.9, 0.95, 1.0, 0.8, 0.9, 0.6, 0.99]
    ranks = []
    g = 0
    for n in reqs:
        states = torch.randperm(MAX_REQS, generator=gen, device="cuda")[:n]
        hidden = torch.randn(n * rows_per_req, HIDDEN, generator=gen, device="cuda")
        hidden = hidden.to(torch.bfloat16)
        sampling = SimpleNamespace(
            temperature=SimpleNamespace(np=np.zeros(MAX_REQS, np.float32)),
            top_p=SimpleNamespace(np=np.ones(MAX_REQS, np.float32)),
            seeds=SimpleNamespace(np=np.zeros(MAX_REQS, np.int64)),
        )
        for s in states.tolist():
            sampling.temperature.np[s] = temps[g % len(temps)]
            sampling.top_p.np[s] = top_ps[g % len(top_ps)]
            sampling.seeds.np[s] = 1234567 * (g + 1) + (1 << 40)
            g += 1
        # The token of row j + 1 is the draft row j verifies: one near the top
        # of row j's target distribution, mostly its argmax, else the second
        # or third.
        logits = dvs.DPVocabShard.head_gemm(hidden, heads.target).float()
        top = logits.topk(4, dim=-1).indices
        pick = torch.randint(0, 8, (n * rows_per_req, 1), generator=gen, device="cuda")
        pick = torch.where(pick < 6, 0, pick - 5)
        input_ids = top.gather(1, pick).flatten().roll(1).to(torch.int32)
        positions = torch.arange(n * rows_per_req, device="cuda") + 100
        ranks.append(
            SimpleNamespace(
                n=n,
                hidden=hidden,
                states=states.to(torch.int32),
                sampling=sampling,
                batch=SimpleNamespace(
                    num_reqs=n,
                    idx_mapping_np=states.cpu().numpy().astype(np.int32),
                    idx_mapping=states.to(torch.int32),
                    cu_num_logits_np=np.arange(n + 1, dtype=np.int32) * rows_per_req,
                    logits_indices=torch.arange(n * rows_per_req, device="cuda"),
                    input_ids=input_ids,
                    positions=positions,
                    expanded_idx_mapping=states.to(torch.int32).repeat_interleave(
                        rows_per_req
                    ),
                    expanded_local_pos=torch.arange(
                        rows_per_req, dtype=torch.int32, device="cuda"
                    ).repeat(n),
                ),
            )
        )

    # Every rank's requests' draft logits (pre-temperature), and each rank's
    # cache of all of them on its slice: request state s of rank q at row
    # q * MAX_REQS + s.
    draft_full = torch.zeros(world * MAX_REQS, NUM_SPEC, VOCAB, device="cuda")
    for q, rank in enumerate(ranks):
        if rank.n:
            base = dvs.DPVocabShard.head_gemm(rank.hidden, heads.target).float()
            noise = torch.randn(base.shape, generator=gen, device="cuda")
            d = (base + noise).view(rank.n, rows_per_req, VOCAB)[:, :NUM_SPEC]
            draft_full[q * MAX_REQS + rank.states.long()] = d
    shard = VOCAB // world
    for r, sh in enumerate(shards):
        sh.draft_logits_values.copy_(draft_full[:, :, r * shard : (r + 1) * shard])

    sync = SimpleNamespace(
        num_logits_across_dp=tuple(r.n * rows_per_req for r in ranks),
        num_reqs_across_dp=tuple(max(r.n, 1) for r in ranks),
    )
    prefill_len = torch.zeros(MAX_REQS, dtype=torch.int32, device="cuda")

    def verify(r: int):
        rank = ranks[r]
        if rank.n == 0:
            return shards[r].verify(None, None, sync)
        return shards[r].verify(
            rank.hidden, rank.batch, sync, rank.sampling, prefill_len
        )

    outs = _run_ranks(world, verify)

    # The replicated pipeline on every rank's rows, request states made global.
    hidden = torch.cat([r.hidden for r in ranks])
    states = torch.cat([q * MAX_REQS + r.states for q, r in enumerate(ranks)])
    temperature = torch.zeros(world * MAX_REQS, device="cuda")
    seeds = torch.zeros(world * MAX_REQS, dtype=torch.int64, device="cuda")
    top_p_state = torch.ones(world * MAX_REQS, device="cuda")
    for q, rank in enumerate(ranks):
        sl = slice(q * MAX_REQS, (q + 1) * MAX_REQS)
        temperature[sl] = torch.from_numpy(rank.sampling.temperature.np)
        seeds[sl] = torch.from_numpy(rank.sampling.seeds.np)
        top_p_state[sl] = torch.from_numpy(rank.sampling.top_p.np)
    expanded = states.repeat_interleave(rows_per_req)
    num_reqs = states.shape[0]
    logits = dvs.DPVocabShard.head_gemm(hidden, heads.target).float()
    apply_temperature(logits, expanded, temperature)
    top_p = torch.where(temperature[expanded] == 0, 1.0, top_p_state[expanded])
    logits = tt.apply_top_k_top_p_triton(logits, None, top_p)
    draft_sampled = torch.cat([r.batch.input_ids for r in ranks])
    pos = torch.cat([r.batch.positions for r in ranks])
    sampled, num_sampled = rejection_sample(
        logits,
        SimpleNamespace(values=draft_full, row_mapping=None),
        draft_sampled,
        torch.arange(num_reqs + 1, dtype=torch.int32, device="cuda") * rows_per_req,
        pos,
        states,
        expanded,
        torch.cat([r.batch.expanded_local_pos for r in ranks]),
        temperature,
        seeds,
        NUM_SPEC,
        use_block_verification=block,
    )

    lo = 0
    accepted = 0
    for r, rank in enumerate(ranks):
        if rank.n == 0:
            assert outs[r] is None
            continue
        got, got_num = outs[r]
        want, want_num = sampled[lo : lo + rank.n], num_sampled[lo : lo + rank.n]
        assert torch.equal(got_num, want_num), r
        for i, n in enumerate(want_num.tolist()):
            assert torch.equal(got[i, :n], want[i, :n]), (r, i)
        accepted += int(want_num.sum()) - rank.n
        lo += rank.n
    # Drafts near the top of the distribution are accepted often.
    assert accepted > 0


@needs_cuda
@pytest.mark.parametrize("world", [2, 4])
def test_draft_matches_replicated_markov_chain(world, monkeypatch):
    """The Markov chain on the slices draws the replicated chain's tokens for
    every rank's requests and caches the draft logits on each slice."""
    gen = torch.Generator(device="cuda").manual_seed(world)
    heads = _heads(gen)
    shards = _make_shards(world, heads, False, monkeypatch)
    nr = 3  # requests per rank (the last rank's last one is padding)
    query = NUM_SPEC + 1
    specs = []
    for q in range(world):
        states = torch.randperm(MAX_REQS, generator=gen, device="cuda")[:nr]
        if q == world - 1:
            states[-1] = -1
        temperature = torch.rand(MAX_REQS, generator=gen, device="cuda") + 0.5
        temperature[0] = 0.0
        specs.append(
            SimpleNamespace(
                sample_indices=torch.arange(nr * NUM_SPEC, device="cuda"),
                sample_idx_mapping=states.repeat_interleave(NUM_SPEC),
                sample_pos=torch.randint(
                    10, 900, (nr * NUM_SPEC,), generator=gen, device="cuda"
                ),
                input_buffers=SimpleNamespace(
                    input_ids=torch.randint(
                        0, VOCAB, (nr * query,), generator=gen, device="cuda"
                    )
                ),
                _anchor_idx=torch.arange(nr, device="cuda") * query,
                temperature=temperature,
                seeds=torch.randint(
                    0, 2**62, (MAX_REQS,), generator=gen, device="cuda"
                ),
                draft_tokens=torch.zeros(
                    MAX_REQS, NUM_SPEC, dtype=torch.int64, device="cuda"
                ),
                head_hidden=torch.randn(
                    nr * NUM_SPEC, HIDDEN, generator=gen, device="cuda"
                ).to(torch.bfloat16),
            )
        )

    def draft(r: int):
        spec = specs[r]
        shards[r].draft(spec, nr, spec.head_hidden)

    _run_ranks(world, draft)

    # The replicated chain per rank, with the cache rows of the sharded one.
    shard = VOCAB // world
    for q, spec in enumerate(specs):
        cache = torch.zeros(
            world * MAX_REQS, NUM_SPEC, VOCAB, dtype=torch.bfloat16, device="cuda"
        )
        states = spec.sample_idx_mapping.view(nr, NUM_SPEC)[:, 0]
        rows = torch.where(states >= 0, q * MAX_REQS + states, -1)
        # gumbel_sample keys the temperature and seed by the cache row.
        temperature = torch.zeros(world * MAX_REQS, device="cuda")
        seeds = torch.zeros(world * MAX_REQS, dtype=torch.int64, device="cuda")
        temperature[q * MAX_REQS : (q + 1) * MAX_REQS] = spec.temperature
        seeds[q * MAX_REQS : (q + 1) * MAX_REQS] = spec.seeds
        base = dvs.DPVocabShard.head_gemm(spec.head_hidden, heads.draft)
        base = base.view(nr, NUM_SPEC, VOCAB)
        prev = spec.input_buffers.input_ids[spec._anchor_idx].long()
        pos = spec.sample_pos.view(nr, NUM_SPEC)
        for i in range(NUM_SPEC):
            embed = torch.nn.functional.embedding(prev, heads.w1)
            bias = dvs.DPVocabShard.head_gemm(embed, heads.w2)
            prev = gumbel_sample(
                base[:, i] + bias,
                rows,
                temperature,
                seeds,
                pos[:, i] - 1,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=cache,
                logits_cache_col=torch.tensor(i, dtype=torch.int32, device="cuda"),
            )
            real = states >= 0
            assert torch.equal(spec.draft_tokens[:nr, i][real], prev[real]), (q, i)
        for r, sh in enumerate(shards):
            mine = rows[rows >= 0]
            got = sh.draft_logits_values[mine]
            want = cache[mine][:, :, r * shard : (r + 1) * shard]
            assert torch.equal(got, want.to(got.dtype)), (q, r)
