# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocabulary-sharded LM heads and sampling over the data-parallel ranks.

With data parallelism and no tensor parallelism (a DEP decode instance), every
DP rank holds the whole LM head and streams all of it every step for its own
few rows, and a DSpark drafter does the same with its own head and Markov
head. The ranks run in lockstep (the MoE dispatch), so the rank with the most
rows sets the step, and its LM heads and full-vocabulary sampling are on it.

With VLLM_DP_SHARDED_LM_HEAD=1, DP rank r of W owns the vocabulary slice
[r V / W, (r + 1) V / W) and the ranks share the work of every rank's rows:

* Verification (`DPVocabShard.verify`): the ranks all-gather their logits rows'
  hidden states and sampling metadata, multiply all rows with their slice of the
  head, and run temperature, top-p and the rejection sampler on their slices.
  Top-p runs the split pipeline of `topk_topp_triton.py` with the slice as the
  pipeline's slice (at W = 16 they are the pipeline's own 16 slices of V =
  200064): each rank sweeps its slice with that pipeline's code, the per-slice
  partials are all-gathered and combined by the same `_topp_sb_combine`, so the
  kept set is the replicated one, bit for bit. Rejection sampling runs the
  rejection sampler's per-block kernels on the slice, exchanges their partials
  and the drafted tokens' logits (the idea of vLLM PR #65007's vocab-sharded
  verification over TP), and runs its per-request kernels on every rank. The
  Gumbel noise is keyed by the global token id, so it is the replicated
  sampler's noise. Every rank ends with every request's tokens and keeps its
  own.
* Drafting (`DPVocabShard.draft`, DSpark): the ranks all-gather the draft rows,
  multiply them with their slice of the draft head, and run the Markov chain on
  their slices, exchanging one 8-byte (value, token) word per request and
  position, as the replicated loop's Gumbel-max would pick. The draft logits
  cache holds every rank's requests on the local slice.

The exchanges are one-shot all-gathers over NVLink multicast (the Lamport
mailbox kernel of `vllm/distributed/device_communicators/lamport_all_gather.py`,
on the DP group). Every rank must run the same exchanges in the same order: a
rank with no requests joins every step with no rows (`join_idle`). A step in
which some rank has a request that needs the full vocabulary (logprobs, top-k,
min-p, penalties and other logits processors, structured output) is verified
in full on every rank after an all-to-all completes its draft logits
(`complete_draft_logits`); the ranks agree on that in the DP padding sync.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.triton_utils import triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.sample.ops.topk_topp_triton import _SPLIT_FANOUT, _SPLIT_ROUNDS
from vllm.v1.worker.gpu.sample.dp_vocab_shard_kernels import (
    _dp_argmax_combine_kernel,
    _dp_argmax_pack_kernel,
    _dp_cumulative_log_p_kernel,
    _dp_markov_block_kernel,
    _dp_pack_meta_kernel,
    _dp_rejection_kernel,
    _dp_resample_kernel,
    _dp_token_logits_kernel,
    _dp_unpack_resample_kernel,
    _dp_unpack_stats_kernel,
    _dp_unpack_step_kernel,
    _MulticastAllGather,
    _topp_shard_mask_kernel,
    _topp_shard_stats_kernel,
    _topp_shard_step_kernel,
)
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_local_logits_stats_kernel,
    _compute_local_residual_mass_kernel,
    _insert_resampled_kernel,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)

ENV_VAR = "VLLM_DP_SHARDED_LM_HEAD"

# The rejection sampler's statistics blocks and resampling blocks.
_STATS_BLOCK = 8192
_RESAMPLE_BLOCK = 1024
# Words of the per-row and per-request metadata in the verification payload.
_ROW_WORDS = 4
_REQ_WORDS = 8
# The slice GEMMs run on at least this many rows. Below 33 rows cuBLAS picks a
# different K split for the 12,504-row slice than for the full head (measured
# on GB300: 1-BF16-ulp differences on a few percent of logits); from 33 rows up
# the slice's logits equal the full head's bit for bit.
_MIN_GEMM_ROWS = 64
# Engagement counters are logged every this many verification steps.
_LOG_EVERY = 1000
# Words per request in the draft payload: anchor token, cache row, temperature,
# seed (2 words), then one position per draft step (at most 11 steps).
_DRAFT_REQ_WORDS = 16


def dp_sharded_lm_head_requested() -> bool:
    """VLLM_DP_SHARDED_LM_HEAD=1."""
    return envs.VLLM_DP_SHARDED_LM_HEAD


# ----------------------------------------------------------------------------


@dataclass
class _Layout:
    """Where every rank's rows and requests sit in the gathered step."""

    rows: tuple[int, ...]
    reqs: tuple[int, ...]

    def __post_init__(self) -> None:
        self.row_off = np.concatenate([[0], np.cumsum(self.rows)]).astype(np.int64)
        self.req_off = np.concatenate([[0], np.cumsum(self.reqs)]).astype(np.int64)
        self.num_rows = int(self.row_off[-1])
        self.num_reqs = int(self.req_off[-1])
        self.row_cap = max(1, max(self.rows))
        self.req_cap = max(1, max(self.reqs))

    def host_index(self) -> np.ndarray:
        """Gathered rank r holds its rows at [r * row_cap, + rows[r]) and its
        requests at [r * req_cap, + reqs[r]). Returns, concatenated (int64):
        each global row's gathered row, each global row's first global request
        of its rank, each global request's gathered request, and each global
        request's first global row of its rank."""
        world = len(self.rows)
        row_src = np.concatenate(
            [
                np.arange(r * self.row_cap, r * self.row_cap + self.rows[r])
                for r in range(world)
            ]
        )
        row_req_off = np.repeat(self.req_off[:-1], self.rows)
        req_src = np.concatenate(
            [
                np.arange(r * self.req_cap, r * self.req_cap + self.reqs[r])
                for r in range(world)
            ]
        )
        req_row_off = np.repeat(self.row_off[:-1], self.reqs)
        return np.concatenate([row_src, row_req_off, req_src, req_row_off]).astype(
            np.int64
        )


class DPVocabShard:
    """See the module docstring."""

    @staticmethod
    def unsupported_reason(vllm_config: Any) -> str | None:
        """Configuration checks; identical on every rank."""
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        if parallel.data_parallel_size <= 1:
            return "data parallelism is 1"
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            return "it needs tensor and pipeline parallelism 1"
        if parallel.prefill_context_parallel_size != 1:
            return "prefill context parallelism is enabled"
        if getattr(parallel, "enable_elastic_ep", False):
            return "elastic EP is enabled"
        dp = parallel.data_parallel_size
        if dp & (dp - 1):
            return f"data parallelism {dp} is not a power of 2"
        if getattr(parallel, "enable_batch_sharded_sampling", False):
            return "batch-sharded sampling is enabled"
        if spec is None or spec.method != "dspark":
            return "it needs DSpark speculative decoding"
        if spec.draft_sample_method != "probabilistic":
            return "it needs probabilistic drafting"
        if spec.enable_adaptive_verification:
            return "adaptive verification is enabled"
        if getattr(spec, "num_speculative_tokens_per_batch_size", None):
            # A rank may draft K = 0 while its peers draft: their exchanges
            # would no longer pair up.
            return "dynamic speculative decoding is enabled"
        if spec.rejection_sample_method not in ("synthetic", "block", "standard"):
            return f"rejection_sample_method {spec.rejection_sample_method!r}"
        if spec.rejection_sample_method != "synthetic" and getattr(
            spec, "fly_window_size", None
        ):
            return "FLy verification is enabled"
        return None

    def __init__(
        self,
        *,
        dp_group: Any,
        device: torch.device,
        vocab_size: int,
        hidden_size: int,
        draft_hidden_size: int,
        max_num_reqs: int,
        num_spec: int,
        target_head: torch.Tensor,
        draft_head: torch.Tensor,
        markov_w1: torch.Tensor,
        markov_w2: torch.Tensor,
        logits_dtype: torch.dtype,
        draft_logits_dtype: torch.dtype,
        synthetic_rates: torch.Tensor | None,
        use_block_verification: bool,
        target_processor: Any = None,
        draft_processor: Any = None,
    ) -> None:
        self.group = dp_group
        self.world = dp_group.world_size
        self.rank = dp_group.rank_in_group
        self.device = device
        assert vocab_size % self.world == 0
        self.vocab_size = vocab_size
        self.shard = vocab_size // self.world
        self.offset = self.rank * self.shard
        # Row pitch of the FP32 logits: divisible by 16 like the replicated
        # pipeline's, so Triton picks the same vector loads and reductions.
        self.pitch = round_up(self.shard, 16)
        self.hidden_size = hidden_size
        self.draft_hidden_size = draft_hidden_size
        self.max_num_reqs = max_num_reqs
        self.num_spec = num_spec
        assert num_spec + 5 <= _DRAFT_REQ_WORDS
        self.max_rows = max_num_reqs * (num_spec + 1)
        self.synthetic_rates = synthetic_rates
        self.use_block_verification = use_block_verification

        sl = slice(self.offset, self.offset + self.shard)
        self.target_head = target_head[sl]
        self.draft_head = draft_head[sl]
        self.markov_w1 = markov_w1
        self.markov_w2 = markov_w2[sl]
        self.logits_dtype = logits_dtype
        # The logits processors whose soft cap and scale follow each head's GEMM
        # (the Markov bias goes through the drafter's).
        self.target_processor = target_processor
        self.draft_processor = draft_processor

        # Draft logits of every rank's requests on this slice: request state s
        # of rank q at row q * max_num_reqs + s.
        self.draft_logits_values = torch.zeros(
            self.world * max_num_reqs,
            num_spec,
            self.shard,
            dtype=draft_logits_dtype,
            device=device,
        )
        # The full-vocabulary draft logits of this rank's requests, completed
        # for a step that is verified in full.
        self.full_draft_logits: Any = None

        # Exchange payloads (int32 words).
        h_words = hidden_size // 2
        self.verify_words_per_rank = (
            self.max_rows * (h_words + _ROW_WORDS) + max_num_reqs * _REQ_WORDS
        )
        hd_words = draft_hidden_size // 2
        self.draft_words_per_rank = (
            max_num_reqs * num_spec * hd_words + max_num_reqs * _DRAFT_REQ_WORDS
        )
        self._verify_xchg = _MulticastAllGather(
            dp_group.device_group, self.verify_words_per_rank * 4, device
        )
        self._draft_xchg = _MulticastAllGather(
            dp_group.device_group, self.draft_words_per_rank * 4, device
        )

        self.num_rounds = _SPLIT_ROUNDS
        self.fanout = _SPLIT_FANOUT
        self._num_local_rs_blocks = triton.cdiv(self.shard, _RESAMPLE_BLOCK)
        self._num_local_stats_blocks = triton.cdiv(self.shard, _STATS_BLOCK)
        self._logged_verify = False
        self._logged_draft = False
        self._logged_full = False
        # Steps verified vocab-sharded and in full, logged every _LOG_EVERY.
        self.num_sharded_steps = 0
        self.num_full_steps = 0

    @staticmethod
    def postprocess(proc: Any, logits: torch.Tensor) -> torch.Tensor:
        """`LogitsProcessor.forward`'s soft cap and scale, elementwise, so the
        slice gets each logit the full processor gives it."""
        if proc is None:
            return logits
        if proc.soft_cap is not None:
            logits = logits / proc.soft_cap
            logits = torch.tanh(logits)
            logits = logits * proc.soft_cap
        if proc.scale != 1.0:
            logits *= proc.scale
        return logits

    @staticmethod
    def head_gemm(hidden: torch.Tensor, head_slice: torch.Tensor) -> torch.Tensor:
        """`F.linear(hidden, head_slice)`, run on at least _MIN_GEMM_ROWS rows so
        that each logit equals the full head's."""
        rows = hidden.shape[0]
        if rows >= _MIN_GEMM_ROWS:
            return F.linear(hidden, head_slice)
        padded = hidden.new_zeros(_MIN_GEMM_ROWS, hidden.shape[1])
        padded[:rows].copy_(hidden)
        return F.linear(padded, head_slice)[:rows]

    def allocate(self) -> None:
        """Allocate the exchanges' mailboxes (local). The caller agrees on
        success across the DP group before `rendezvous`."""
        self._verify_xchg.allocate()
        self._draft_xchg.allocate()

    def rendezvous(self) -> bool:
        """Map the mailboxes (collective over the DP group). Returns whether
        this rank got an NVLink multicast mapping."""
        self._verify_xchg.rendezvous()
        self._draft_xchg.rendezvous()
        return bool(self._verify_xchg.multicast and self._draft_xchg.multicast)

    # ------------------------------------------------------------------
    # Exchange helpers

    def _gather(self, xchg: _MulticastAllGather, words: torch.Tensor) -> torch.Tensor:
        """All-gather an int32 [n] tensor (padded to 16 bytes) into [world, n]."""
        n = words.numel()
        n_pad = round_up(n, 4)
        if n_pad != n:
            padded = torch.zeros(n_pad, dtype=torch.int32, device=self.device)
            padded[:n].copy_(words.reshape(-1))
            words = padded
        out = torch.empty(self.world, n_pad, dtype=torch.int32, device=self.device)
        xchg(words.reshape(-1).contiguous(), out)
        return out if n_pad == n else out[:, :n].contiguous()

    # ------------------------------------------------------------------
    # Top-p

    def _top_p(self, logits: torch.Tensor, top_p: torch.Tensor) -> None:
        """Mask `logits` [rows, shard] (row pitch `self.pitch`) in place to the
        top-p nucleus of every row, over the whole vocabulary."""
        rows = logits.shape[0]
        S, F_, R = self.world, self.fanout, self.num_rounds
        dev = self.device
        stats_local = torch.empty(rows, 4, dtype=torch.float32, device=dev)
        _topp_shard_stats_kernel[(rows,)](
            logits,
            logits.stride(0),
            stats_local,
            top_p,
            self.rank,
            VOCAB_SIZE=self.vocab_size,
            S=S,
            BLOCK=8192,
            num_warps=8,
        )
        stats = torch.empty(rows, S, 4, dtype=torch.float32, device=dev)
        g = self._gather(self._verify_xchg, stats_local.view(torch.int32).view(-1))
        stats.copy_(g.view(S, rows, 4).view(torch.float32).transpose(0, 1))
        parts = torch.empty(rows, R, S, F_ * 3, dtype=torch.float32, device=dev)
        parts_local = torch.empty(rows, F_ * 3, dtype=torch.float32, device=dev)
        for r in range(R):
            _topp_shard_step_kernel[(rows,)](
                logits,
                logits.stride(0),
                stats,
                parts,
                parts_local,
                top_p,
                r,
                self.rank,
                S=S,
                F=F_,
                NUM_ROUNDS=R,
                VOCAB_SIZE=self.vocab_size,
                BLOCK=2048,
                num_warps=8,
            )
            g = self._gather(self._verify_xchg, parts_local.view(torch.int32).view(-1))
            parts[:, r].copy_(
                g.view(S, rows, F_ * 3).view(torch.float32).transpose(0, 1)
            )
        _topp_shard_mask_kernel[(rows,)](
            logits,
            logits.stride(0),
            stats,
            parts,
            top_p,
            self.rank,
            MASK_VALUE=float("-inf"),
            S=S,
            F=F_,
            NUM_ROUNDS=R,
            VOCAB_SIZE=self.vocab_size,
            BLOCK=8192,
            num_warps=8,
        )

    # ------------------------------------------------------------------
    # Verification

    @staticmethod
    def layout(dp_sync_state: DPSyncState) -> _Layout:
        """Every rank's rows and requests in the step. A rank with no rows is
        an idle rank running a dummy batch (it syncs its dummy requests): it
        has no requests here. A real request always has at least one row."""
        assert dp_sync_state.num_logits_across_dp is not None
        assert dp_sync_state.num_reqs_across_dp is not None
        rows = tuple(dp_sync_state.num_logits_across_dp)
        reqs = tuple(
            q if n else 0 for q, n in zip(dp_sync_state.num_reqs_across_dp, rows)
        )
        return _Layout(rows, reqs)

    def verify(
        self,
        hidden_states: torch.Tensor | None,
        input_batch: InputBatch | None,
        dp_sync_state: DPSyncState,
        sampling_states: Any = None,
        prefill_len: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Verify every rank's rows on this slice. Returns this rank's
        (sampled [num_reqs, num_spec + 1], num_sampled [num_reqs]), or None for
        a rank with no requests (which passes no batch)."""
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
            gather_draft_sampled,
        )

        lay = self.layout(dp_sync_state)
        if lay.num_rows == 0:
            return None
        dev = self.device
        H = self.hidden_size
        h_words = H // 2
        C, Cq = lay.row_cap, lay.req_cap
        G, R = lay.num_rows, lay.num_reqs
        n_me = lay.rows[self.rank]
        q_me = lay.reqs[self.rank]
        assert n_me > 0 or q_me == 0
        assert (n_me > 0) == (input_batch is not None)
        self.count_step(sharded=True)

        # Host data of the step, one copy: this rank's per-row request index
        # and per-request words, then the compaction index of the gathered step.
        host = [np.zeros(0, np.int32)]
        if n_me > 0:
            assert input_batch is not None and hidden_states is not None
            assert sampling_states is not None and prefill_len is not None
            cu = input_batch.cu_num_logits_np
            assert cu[-1] == n_me and input_batch.num_reqs == q_me
            idx = input_batch.idx_mapping_np
            temp_np = sampling_states.temperature.np[idx].astype(np.float32)
            top_p_np = sampling_states.top_p.np[idx].astype(np.float32)
            seed_np = sampling_states.seeds.np[idx].astype(np.int64)
            rq = np.zeros((q_me, _REQ_WORDS), dtype=np.int32)
            rq[:, 0] = self.rank * self.max_num_reqs + idx
            rq[:, 1] = temp_np.view(np.int32)
            # Top-p cannot change a greedy row's argmax: only sampled rows use it.
            rq[:, 2] = np.where(temp_np == 0.0, np.float32(1.0), top_p_np).view(
                np.int32
            )
            rq[:, 3] = (seed_np & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
            rq[:, 4] = (seed_np >> 32).astype(np.int32)
            rq[:, 5] = np.diff(cu)
            rq[:, 6] = cu[:-1]
            req_local = np.repeat(np.arange(q_me, dtype=np.int32), np.diff(cu))
            host = [req_local, rq.reshape(-1)]
        host.append(lay.host_index().astype(np.int32))
        host_np = np.concatenate(host)
        host_dev = async_tensor_h2d(host_np, device=dev)
        own_words = n_me + q_me * _REQ_WORDS
        index_dev = host_dev[own_words:]

        n_words = C * (h_words + _ROW_WORDS) + Cq * _REQ_WORDS
        payload = torch.empty(n_words, dtype=torch.int32, device=dev)
        if n_me > 0:
            assert input_batch is not None and hidden_states is not None
            hid = payload[: C * h_words].view(torch.bfloat16).view(C, H)
            torch.index_select(
                hidden_states, 0, input_batch.logits_indices, out=hid[:n_me]
            )
            draft_sampled, pos = gather_draft_sampled(
                input_batch.input_ids,
                input_batch.positions,
                input_batch.logits_indices,
                input_batch.expanded_idx_mapping,
                input_batch.expanded_local_pos,
                prefill_len,
            )
            _dp_pack_meta_kernel[(n_me + q_me,)](
                payload[C * h_words :],
                payload[C * (h_words + _ROW_WORDS) :],
                host_dev,
                input_batch.expanded_local_pos,
                draft_sampled,
                pos,
                n_me,
                q_me,
                ROW_WORDS=_ROW_WORDS,
                REQ_WORDS=_REQ_WORDS,
            )
        gathered = self._gather(self._verify_xchg, payload)

        hidden_all = torch.empty(G, H, dtype=torch.bfloat16, device=dev)
        expanded_req = torch.empty(G, dtype=torch.int32, device=dev)
        local_pos = torch.empty(G, dtype=torch.int32, device=dev)
        draft_sampled_g = torch.empty(G, dtype=torch.int32, device=dev)
        pos_g = torch.empty(G, dtype=torch.int64, device=dev)
        top_p = torch.empty(G, dtype=torch.float32, device=dev)
        cache_row = torch.empty(R, dtype=torch.int32, device=dev)
        temp_g = torch.empty(R, dtype=torch.float32, device=dev)
        seed_g = torch.empty(R, dtype=torch.int64, device=dev)
        cu_g = torch.empty(R + 1, dtype=torch.int32, device=dev)
        _dp_unpack_step_kernel[(G + R,)](
            gathered,
            n_words,
            C,
            Cq,
            index_dev,
            G,
            R,
            hidden_all.view(torch.int32),
            expanded_req,
            local_pos,
            draft_sampled_g,
            pos_g,
            top_p,
            cache_row,
            temp_g,
            seed_g,
            cu_g,
            H_WORDS=h_words,
            ROW_WORDS=_ROW_WORDS,
            REQ_WORDS=_REQ_WORDS,
            BLOCK=1024,
        )
        idx_mapping_g = torch.arange(R, dtype=torch.int32, device=dev)

        # Logits of every row on this slice, FP32 with a 16-divisible pitch.
        logits_bf = self.postprocess(
            self.target_processor, self.head_gemm(hidden_all, self.target_head)
        )
        buf = torch.empty(G, self.pitch, dtype=torch.float32, device=dev)
        logits = buf[:, : self.shard]
        logits.copy_(logits_bf)
        apply_temperature(logits, expanded_req, temp_g)
        self._top_p(logits, top_p)

        sampled, num_sampled = self._rejection_sample(
            logits,
            draft_sampled_g,
            cu_g,
            pos_g,
            idx_mapping_g,
            expanded_req,
            local_pos,
            temp_g,
            seed_g,
            cache_row,
        )
        if not self._logged_verify:
            self._logged_verify = True
            logger.info(
                "DP vocab-sharded verification (%s=1): DP rank %d of %d verifies "
                "vocabulary [%d, %d) of every rank's rows; first step %d rows of "
                "%d requests.",
                ENV_VAR,
                self.rank,
                self.world,
                self.offset,
                self.offset + self.shard,
                G,
                R,
            )
        if q_me == 0:
            return None
        lo = int(lay.req_off[self.rank])
        return sampled[lo : lo + q_me], num_sampled[lo : lo + q_me]

    def _rejection_sample(
        self,
        logits: torch.Tensor,
        draft_sampled: torch.Tensor,
        cu_num_logits: torch.Tensor,
        pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        expanded_local_pos: torch.Tensor,
        temperature: torch.Tensor,
        seed: torch.Tensor,
        cache_row: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.device
        G = logits.shape[0]
        R = cu_num_logits.shape[0] - 1
        W = self.world
        cache = self.draft_logits_values
        nb = self._num_local_stats_blocks
        gnb = W * nb
        padded_gnb = triton.next_power_of_2(gnb)

        # This slice's per-block statistics and the drafted tokens' logits,
        # packed for one exchange: argmax (int32, this slice's ids), target max,
        # target sumexp, draft max, draft sumexp, token logits (target, draft).
        words = round_up(5 * nb + 2, 4)
        pack = torch.empty(G, words, dtype=torch.int32, device=dev)
        pf = pack.view(torch.float32)
        argmax_v = pack[:, 0:nb]
        tmax_v = pf[:, nb : 2 * nb]
        tsum_v = pf[:, 2 * nb : 3 * nb]
        dmax_v = pf[:, 3 * nb : 4 * nb]
        dsum_v = pf[:, 4 * nb : 5 * nb]
        tok_v = pf[:, 5 * nb : 5 * nb + 2]
        _compute_local_logits_stats_kernel[(G, nb)](
            argmax_v,
            argmax_v.stride(0),
            tmax_v,
            tmax_v.stride(0),
            tsum_v,
            tsum_v.stride(0),
            dmax_v,
            dmax_v.stride(0),
            dsum_v,
            dsum_v.stride(0),
            logits,
            logits.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            cache_row,
            expanded_idx_mapping,
            expanded_local_pos,
            temperature,
            self.shard,
            G,
            BLOCK_SIZE=_STATS_BLOCK,
            HAS_DRAFT_LOGITS=True,
        )
        tl_block = 1024
        _dp_token_logits_kernel[(triton.cdiv(G, tl_block),)](
            tok_v,
            tok_v.stride(0),
            logits,
            logits.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            cache_row,
            expanded_idx_mapping,
            expanded_local_pos,
            draft_sampled,
            G,
            self.offset,
            self.shard,
            BLOCK=tl_block,
        )
        g = self._gather(self._verify_xchg, pack.view(-1))
        t_argmax = torch.empty(G, gnb, dtype=torch.int64, device=dev)
        t_max = torch.empty(G, gnb, dtype=torch.float32, device=dev)
        t_sum = torch.empty(G, gnb, dtype=torch.float32, device=dev)
        d_max = torch.empty(G, gnb, dtype=torch.float32, device=dev)
        d_sum = torch.empty(G, gnb, dtype=torch.float32, device=dev)
        token_logits = torch.empty(G, 2, dtype=torch.float32, device=dev)
        _dp_unpack_stats_kernel[(G,)](
            g,
            G,
            self.shard,
            t_argmax,
            t_max,
            t_sum,
            d_max,
            d_sum,
            token_logits,
            WORLD=W,
            NB=nb,
            NB_P2=triton.next_power_of_2(nb),
            WORDS=words,
        )

        rates = self.synthetic_rates
        synthetic = rates is not None
        block = self.use_block_verification
        if block:
            cumulative_log_p = torch.empty(G, dtype=torch.float32, device=dev)
            _dp_cumulative_log_p_kernel[(R,)](
                cumulative_log_p,
                token_logits,
                t_max,
                t_max.stride(0),
                t_sum,
                t_sum.stride(0),
                draft_sampled,
                d_max,
                d_max.stride(0),
                d_sum,
                d_sum.stride(0),
                cu_num_logits,
                idx_mapping,
                temperature,
                gnb,
                PADDED_VOCAB_NUM_BLOCKS=padded_gnb,
                num_warps=1,
            )
            nb_pad = round_up(nb, 4)
            res_local = torch.zeros(G, nb_pad, dtype=torch.float32, device=dev)
            _compute_local_residual_mass_kernel[(G, nb)](
                res_local,
                res_local.stride(0),
                cumulative_log_p,
                logits,
                logits.stride(0),
                t_max,
                t_max.stride(0),
                t_sum,
                t_sum.stride(0),
                cache,
                cache.stride(0),
                cache.stride(1),
                cache_row,
                d_max,
                d_max.stride(0),
                d_sum,
                d_sum.stride(0),
                draft_sampled,
                expanded_idx_mapping,
                expanded_local_pos,
                temperature,
                self.shard,
                G,
                gnb,
                BLOCK_SIZE=_STATS_BLOCK,
                PADDED_VOCAB_NUM_BLOCKS=padded_gnb,
            )
            gr = self._gather(self._verify_xchg, res_local.view(torch.int32).view(-1))
            residual = torch.empty(G, gnb, dtype=torch.float32, device=dev)
            residual.view(G, W, nb).copy_(
                gr.view(W, G, nb_pad)[:, :, :nb].view(torch.float32).transpose(0, 1)
            )
        else:
            cumulative_log_p = torch.zeros(1, dtype=torch.float32, device=dev)
            residual = torch.zeros(1, 1, dtype=torch.float32, device=dev)

        K = self.num_spec
        sampled = torch.empty(R, K + 1, dtype=torch.int64, device=dev)
        num_sampled = torch.empty(R, dtype=torch.int32, device=dev)
        t_rej_lse = torch.empty(R, dtype=torch.float32, device=dev)
        d_rej_lse = torch.empty(R, dtype=torch.float32, device=dev)
        _dp_rejection_kernel[(R,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            t_rej_lse,
            d_rej_lse,
            token_logits,
            t_argmax,
            t_argmax.stride(0),
            t_max,
            t_max.stride(0),
            t_sum,
            t_sum.stride(0),
            draft_sampled,
            d_max,
            d_max.stride(0),
            d_sum,
            d_sum.stride(0),
            cu_num_logits,
            idx_mapping,
            temperature,
            seed,
            pos,
            rates if synthetic else temperature,
            cumulative_log_p,
            residual,
            residual.stride(0),
            gnb,
            PADDED_VOCAB_NUM_BLOCKS=padded_gnb,
            SYNTHETIC_MODE=synthetic,
            USE_BLOCK_VERIFICATION=block,
            num_warps=1,
        )

        rnb = self._num_local_rs_blocks
        rs_words = round_up(2 * rnb, 4)
        rs_pack = torch.empty(R, rs_words, dtype=torch.int32, device=dev)
        _dp_resample_kernel[(R, rnb)](
            rs_pack,
            rs_words,
            rnb,
            logits,
            logits.stride(0),
            t_rej_lse,
            cache,
            cache.stride(0),
            cache.stride(1),
            cache_row,
            d_rej_lse,
            num_sampled,
            cu_num_logits,
            expanded_idx_mapping,
            draft_sampled,
            temperature,
            seed,
            pos,
            cumulative_log_p,
            self.vocab_size,
            self.offset,
            self.shard,
            BLOCK_SIZE=_RESAMPLE_BLOCK,
            USE_BLOCK_VERIFICATION=block,
        )
        grs = self._gather(self._verify_xchg, rs_pack.view(-1))
        gnr = W * rnb
        g_rs_argmax = torch.empty(R, gnr, dtype=torch.int64, device=dev)
        g_rs_max = torch.empty(R, gnr, dtype=torch.float32, device=dev)
        _dp_unpack_resample_kernel[(R,)](
            grs,
            R,
            g_rs_argmax,
            g_rs_max,
            WORLD=W,
            NB=rnb,
            NB_P2=triton.next_power_of_2(rnb),
            WORDS=rs_words,
        )
        _insert_resampled_kernel[(R,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            g_rs_argmax,
            g_rs_argmax.stride(0),
            g_rs_max,
            g_rs_max.stride(0),
            gnr,
            cu_num_logits,
            expanded_idx_mapping,
            temperature,
            PADDED_RESAMPLE_NUM_BLOCKS=triton.next_power_of_2(gnr),
            num_warps=1,
        )
        return sampled, num_sampled

    # ------------------------------------------------------------------
    # A step verified in full: complete this rank's draft logits.

    def count_step(self, sharded: bool) -> None:
        """Count a verification step (every rank, every step) and log the
        totals every _LOG_EVERY steps."""
        if sharded:
            self.num_sharded_steps += 1
        else:
            self.num_full_steps += 1
        total = self.num_sharded_steps + self.num_full_steps
        if total % _LOG_EVERY == 0:
            logger.info(
                "DP vocab-sharded verification (%s=1): DP rank %d: %d steps "
                "verified vocab-sharded, %d verified in full, since start.",
                ENV_VAR,
                self.rank,
                self.num_sharded_steps,
                self.num_full_steps,
            )

    def complete_draft_logits(self) -> Any:
        """All-to-all of the cached draft-logit slices, so that every rank holds
        the full-vocabulary draft logits of its own requests. Collective."""
        from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

        self.count_step(sharded=False)
        if self.full_draft_logits is None:
            self.full_draft_logits = DraftLogitsCache(
                self.max_num_reqs,
                self.num_spec,
                self.vocab_size,
                dtype=self.draft_logits_values.dtype,
                fill=0.0,
                device=self.device,
            )
        W, Q, K, Vs = self.world, self.max_num_reqs, self.num_spec, self.shard
        send = self.draft_logits_values.view(W, Q * K * Vs)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group.device_group)
        # recv[q] = rank q's slice of this rank's requests.
        self.full_draft_logits.values.view(Q, K, W, Vs).copy_(
            recv.view(W, Q, K, Vs).permute(1, 2, 0, 3)
        )
        if not self._logged_full:
            self._logged_full = True
            logger.info(
                "DP vocab-sharded verification: a step with a request that needs "
                "the full vocabulary is verified in full on every DP rank."
            )
        return self.full_draft_logits

    # ------------------------------------------------------------------
    # Drafting

    def draft(self, spec: Any, num_reqs: int, head_hidden: torch.Tensor) -> None:
        """The DSpark Markov chain for every rank's `num_reqs` (equal on every
        rank) requests on this slice. Writes this rank's drafts into
        `spec.draft_tokens[:num_reqs]` and every rank's draft logits into
        `self.draft_logits_values`."""
        dev = self.device
        W, K, Hd = self.world, self.num_spec, self.draft_hidden_size
        NR = num_reqs
        num_sample = NR * K
        hd_words = Hd // 2
        payload = torch.empty(
            NR * K * hd_words + NR * _DRAFT_REQ_WORDS, dtype=torch.int32, device=dev
        )
        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
        payload[: NR * K * hd_words].view(NR * K, hd_words).copy_(
            sample_hidden.contiguous().view(torch.int32).view(NR * K, hd_words)
        )
        meta = payload[NR * K * hd_words :].view(NR, _DRAFT_REQ_WORDS)
        idx_map = spec.sample_idx_mapping[:num_sample].view(NR, K)[:, 0].to(torch.int64)
        valid = idx_map >= 0
        safe = idx_map.clamp(min=0)
        anchor = spec.input_buffers.input_ids[spec._anchor_idx[:NR]]
        meta[:, 0] = anchor.to(torch.int32)
        meta[:, 1] = torch.where(valid, self.rank * self.max_num_reqs + idx_map, -1).to(
            torch.int32
        )
        temp = torch.where(valid, spec.temperature[safe], 0.0).to(torch.float32)
        meta[:, 2] = temp.view(torch.int32)
        seed = torch.where(valid, spec.seeds[safe], 0)
        meta[:, 3] = (seed & 0xFFFFFFFF).to(torch.int32)
        meta[:, 4] = (seed >> 32).to(torch.int32)
        meta[:, 5 : 5 + K] = spec.sample_pos[:num_sample].view(NR, K).to(torch.int32)
        if 5 + K < _DRAFT_REQ_WORDS:
            meta[:, 5 + K :] = 0

        g = self._gather(self._draft_xchg, payload)
        hd_all = (
            g[:, : NR * K * hd_words]
            .reshape(W * NR * K, hd_words)
            .contiguous()
            .view(torch.bfloat16)
            .view(W * NR * K, Hd)
        )
        meta_all = g[:, NR * K * hd_words :].reshape(W * NR, _DRAFT_REQ_WORDS)
        meta_all = meta_all.contiguous()
        base = self.postprocess(
            self.draft_processor, self.head_gemm(hd_all, self.draft_head)
        ).view(W * NR, K, self.shard)

        rows = W * NR
        nb = self._num_local_rs_blocks
        la = torch.empty(rows, nb, dtype=torch.int64, device=dev)
        lm = torch.empty(rows, nb, dtype=torch.float32, device=dev)
        packed = torch.empty(rows, 2, dtype=torch.int32, device=dev)
        tokens = torch.empty(rows, K, dtype=torch.int64, device=dev)
        prev = meta_all[:, 0].to(torch.int64)
        cache = self.draft_logits_values
        for i in range(K):
            bias = self.postprocess(
                self.draft_processor,
                self.head_gemm(F.embedding(prev, self.markov_w1), self.markov_w2),
            )
            logits_i = base[:, i]
            _dp_markov_block_kernel[(rows, nb)](
                la,
                lm,
                nb,
                cache,
                cache.stride(0),
                cache.stride(1),
                i,
                logits_i,
                logits_i.stride(0),
                bias,
                bias.stride(0),
                meta_all,
                self.offset,
                self.shard,
                META_WORDS=_DRAFT_REQ_WORDS,
                BLOCK_SIZE=_RESAMPLE_BLOCK,
            )
            _dp_argmax_pack_kernel[(rows,)](
                la, lm, nb, packed, PADDED_NUM_BLOCKS=triton.next_power_of_2(nb)
            )
            gathered = self._gather(self._draft_xchg, packed.reshape(-1))
            _dp_argmax_combine_kernel[(rows,)](
                gathered, rows, tokens[:, i], tokens.stride(0), WORLD=W
            )
            prev = tokens[:, i]
        spec.draft_tokens[:NR] = tokens[self.rank * NR : (self.rank + 1) * NR]
        if not self._logged_draft:
            self._logged_draft = True
            logger.info(
                "DP vocab-sharded drafting (%s=1): DP rank %d of %d runs the DSpark "
                "Markov chain on vocabulary [%d, %d) for every rank's requests.",
                ENV_VAR,
                self.rank,
                self.world,
                self.offset,
                self.offset + self.shard,
            )
