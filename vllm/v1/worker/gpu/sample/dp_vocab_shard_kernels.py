# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels of the vocabulary-sharded LM heads and sampling over the DP ranks
(`dp_vocab_shard.py`, VLLM_DP_SHARDED_LM_HEAD=1).

Each DP rank of W holds one 1/W slice of the vocabulary. The kernels here run
the replicated sampler's steps on such a slice, and pack and unpack the words
the ranks exchange:

* Top-p: the split pipeline of `topk_topp_triton.py` (stats, pivot rounds,
  mask) with the slice id a parameter and the logits pointer on this rank's
  slice. The code per slice is the pipeline's, so with a row stride divisible
  by 16 (the same vector loads, hence the same reduction trees) every partial
  is bitwise the pipeline's, and the gathered partials combine with the same
  `_topp_sb_combine`.
* Rejection sampling: the rejection sampler's per-request kernels with the
  drafted tokens' logits read from an exchanged buffer, and its resampling on
  the slice's blocks. The Gumbel noise is keyed by the global token id.
* DSpark Markov sampling: the Gumbel block argmax with the fused Markov bias
  and the cache write on the slice, and the per-slice winners packed as one
  (value, token) word pair and combined in token-id order.
* The exchange: a one-shot all-gather over NVLink multicast on any group
  (`_MulticastAllGather`), the Lamport-mailbox kernel of
  `vllm/distributed/device_communicators/lamport_all_gather.py`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.math_utils import round_up
from vllm.v1.sample.ops.topk_topp_triton import (
    _topp_sb_combine,
    _topp_sb_ladder,
    _topp_sb_row_stats,
)
from vllm.v1.worker.gpu.sample.gumbel import (
    gumbel_noised_argmax,
    spec_step_seed,
    tl_rand32,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_global_logsumexp,
    _compute_global_residual_mass,
    _compute_global_target_argmax,
    _seeded_resample_argmax,
)

# ----------------------------------------------------------------------------
# Exchange: a one-shot all-gather over NVLink multicast on any group.


class _MulticastAllGather:
    """All-gather along dim 0 over NVLink multicast, for int32 inputs of up to
    `capacity_bytes` a rank (rounded up to 16 bytes): the Lamport-mailbox
    kernel of `lamport_all_gather.py` (`_AllGatherKernel`) with a mailbox on
    `group`.

    Construction compiles the kernel (local); `allocate` allocates the mailbox
    (local) and `rendezvous` maps every rank's (collective), so that the
    caller can agree on each step across the group. Calls must be issued in
    the same order on every rank and on one stream. Words equal to 0x80000000
    arrive as 0 (FP32 -0.0 becomes +0.0; no index or count here takes that
    value)."""

    def __init__(
        self, group: dist.ProcessGroup, capacity_bytes: int, device: torch.device
    ) -> None:
        import cutlass.cute as cute
        from cutlass import Int32, Int64
        from cutlass.cute.runtime import make_fake_stream

        from vllm.distributed.device_communicators import lamport_all_gather as ag

        self._Int32, self._Int64, self._stream = Int32, Int64, ag.current_cu_stream
        self.group = group
        self.device = device
        self.world = dist.get_world_size(group)
        rank = dist.get_rank(group)
        self.capacity_bytes = round_up(capacity_bytes, ag.PACK_BYTES)
        self._packs = self.capacity_bytes // ag.PACK_BYTES
        self._mailbox_words = (
            ag.GENERATIONS * self.world * self._packs * ag.PACK_BYTES // 4
        )
        self.multicast = 0
        with torch.accelerator.device_index(device.index):
            self._kernel: Any = cute.compile(
                ag._AllGatherKernel(rank, self.world, self._packs),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(1),
                make_fake_stream(),
            )

    def allocate(self) -> None:
        """Allocate the mailbox in symmetric memory (local)."""
        import torch.distributed._symmetric_memory as symm_mem

        with torch.accelerator.device_index(self.device.index):
            self._mailbox = symm_mem.empty(
                (self._mailbox_words,), dtype=torch.int32, device=self.device
            )
            self._state = torch.zeros(2, dtype=torch.int32, device=self.device)

    def rendezvous(self) -> None:
        """Map every rank's mailbox (collective)."""
        import torch.distributed._symmetric_memory as symm_mem

        with torch.accelerator.device_index(self.device.index):
            handle = symm_mem.rendezvous(self._mailbox, self.group.group_name)
            self.multicast = int(handle.multicast_ptr or 0)
            self._mailbox.fill_(-(2**31))
            torch.accelerator.synchronize()

    def __call__(self, inp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Every rank's `inp` (int32, contiguous) into `out` [world, *inp.shape]."""
        assert inp.dtype == torch.int32 and inp.is_contiguous()
        assert 0 < inp.nbytes <= self.capacity_bytes and inp.nbytes % 16 == 0
        assert out.is_contiguous() and out.numel() == inp.numel() * self.world
        i64, i32 = self._Int64, self._Int32
        self._kernel(
            i64(inp.data_ptr()),
            i64(out.data_ptr()),
            i64(self._mailbox.data_ptr()),
            i64(self.multicast),
            i64(self._state.data_ptr()),
            i32(inp.nbytes // 16),
            self._stream(),
        )
        return out


# ----------------------------------------------------------------------------
# Top-p on one slice: the split pipeline's stats, round and mask kernels
# (topk_topp_triton.py) with the slice id a parameter and the logits pointer on
# this rank's slice. The code per slice is the pipeline's, line for line, so
# with a row stride divisible by 16 (the same vector loads, hence the same
# reduction trees) every partial is bitwise the pipeline's.


@triton.jit
def _topp_shard_stats_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    STATS_OUT,
    P,
    SLICE_ID,
    VOCAB_SIZE: tl.constexpr,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slice_id = SLICE_ID
    p = tl.load(P + row)
    if p >= 1.0:
        return
    slice_len = (VOCAB_SIZE + S - 1) // S
    start = slice_id * slice_len
    end = tl.minimum(start + slice_len, VOCAB_SIZE)
    ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0 - start
    offs = tl.arange(0, BLOCK)
    m = -float("inf")
    exp_sum = 0.0
    mn = float("inf")
    cnt = tl.zeros((), dtype=tl.float32)
    for i in range(start, end, BLOCK):
        x = tl.load(ROW + i + offs, mask=i + offs < end, other=-float("inf"))
        finite = x > -float("inf")
        nm = tl.maximum(m, tl.max(x))
        rescale = tl.where(m == -float("inf"), 0.0, tl.exp(m - nm))
        e = tl.where(finite, tl.exp(x - nm), 0.0)
        exp_sum = exp_sum * rescale + tl.sum(e)
        m = nm
        mn = tl.minimum(mn, tl.min(tl.where(finite, x, float("inf"))))
        cnt += tl.sum(finite.to(tl.float32))
    base = row * 4
    tl.store(STATS_OUT + base + 0, m)
    tl.store(STATS_OUT + base + 1, exp_sum)
    tl.store(STATS_OUT + base + 2, mn)
    tl.store(STATS_OUT + base + 3, cnt)


@triton.jit(do_not_specialize_on_alignment=["ROUND"])
def _topp_shard_step_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    STATS,
    PARTS,
    PARTS_OUT,
    P,
    ROUND,
    SLICE_ID,
    S: tl.constexpr,
    F: tl.constexpr,
    NUM_ROUNDS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slice_id = SLICE_ID
    p = tl.load(P + row)
    if p >= 1.0:
        return
    M, Z, mn, num_finite = _topp_sb_row_stats(STATS, row, S)
    if (Z <= 0.0) or (num_finite < 1.0):
        return
    max_prob = 1.0 / Z
    min_prob = tl.maximum(tl.exp(mn - M) / Z, 1e-30)
    if max_prob <= min_prob * (1.0 + 1e-6):
        return
    lo = min_prob
    hi = max_prob
    best = -1.0
    best_mass = 0.0
    best_minl = 1.0
    best_nmin = 0.0
    done = 0.0
    for j in range(ROUND):
        if done == 0.0:
            (
                done,
                nomask,
                pivot,
                dup,
                numdup,
                numkeep,
                lo,
                hi,
                best,
                best_mass,
                best_minl,
                best_nmin,
                sel_fidx,
                best_sel,
            ) = _topp_sb_combine(
                PARTS + (row * NUM_ROUNDS + j) * S * F * 3,
                Z,
                p,
                lo,
                hi,
                best,
                best_mass,
                best_minl,
                best_nmin,
                S=S,
                F=F,
                IS_LAST=False,
            )
    if done != 0.0:
        return
    pivs = _topp_sb_ladder(lo, hi, F)
    slice_len = (VOCAB_SIZE + S - 1) // S
    start = slice_id * slice_len
    end = tl.minimum(start + slice_len, VOCAB_SIZE)
    ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0 - start
    offs = tl.arange(0, BLOCK)
    fidx = tl.arange(0, F)
    mass = tl.zeros([F], dtype=tl.float32)
    minl = tl.full([F], 1.0, dtype=tl.float32)
    nmin = tl.zeros([F], dtype=tl.float32)
    for i in range(start, end, BLOCK):
        x = tl.load(ROW + i + offs, mask=i + offs < end, other=-float("inf"))
        pr = tl.exp(x - M) / Z
        pr2 = tl.broadcast_to(pr[None, :], (F, BLOCK))
        above = pr2 > pivs[:, None]
        mass += tl.sum(tl.where(above, pr2, 0.0), axis=1)
        cand = tl.where(above, pr2, float("inf"))
        tmin = tl.min(cand, axis=1)
        teq = above & (tl.abs(pr2 - tmin[:, None]) < 1e-9)
        tcnt = tl.sum(teq.to(tl.float32), axis=1)
        is_new = tmin < minl
        is_same = tl.abs(tmin - minl) < 1e-9
        nmin = tl.where(is_new, tcnt, nmin + tl.where(is_same, tcnt, 0.0))
        minl = tl.minimum(minl, tmin)
    pbase = PARTS_OUT + row * F * 3
    tl.store(pbase + fidx * 3 + 0, mass)
    tl.store(pbase + fidx * 3 + 1, minl)
    tl.store(pbase + fidx * 3 + 2, nmin)


@triton.jit
def _topp_shard_mask_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    STATS,
    PARTS,
    P,
    SLICE_ID,
    MASK_VALUE: tl.constexpr,
    S: tl.constexpr,
    F: tl.constexpr,
    NUM_ROUNDS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slice_id = SLICE_ID
    p = tl.load(P + row)
    if p >= 1.0:
        return
    M, Z, mn, num_finite = _topp_sb_row_stats(STATS, row, S)
    if (Z <= 0.0) or (num_finite < 1.0):
        return
    max_prob = 1.0 / Z
    min_prob = tl.maximum(tl.exp(mn - M) / Z, 1e-30)
    if max_prob <= min_prob * (1.0 + 1e-6):
        return
    lo = min_prob
    hi = max_prob
    best = -1.0
    best_mass = 0.0
    best_minl = 1.0
    best_nmin = 0.0
    done = 0.0
    nomask = 0.0
    pivot = 0.0
    dup = 1.0
    numdup = 1.0
    numkeep = 1.0
    fin = -1.0
    best_fin = -1.0
    for j in range(NUM_ROUNDS):
        if done == 0.0:
            (
                done,
                nomask,
                pivot,
                dup,
                numdup,
                numkeep,
                lo,
                hi,
                best,
                best_mass,
                best_minl,
                best_nmin,
                sel_fidx,
                best_sel,
            ) = _topp_sb_combine(
                PARTS + (row * NUM_ROUNDS + j) * S * F * 3,
                Z,
                p,
                lo,
                hi,
                best,
                best_mass,
                best_minl,
                best_nmin,
                S=S,
                F=F,
                IS_LAST=j == NUM_ROUNDS - 1,
            )
            if sel_fidx >= 0.0:
                fin = j * F + sel_fidx
            if best_sel >= 0.0:
                best_fin = j * F + best_sel
    if nomask != 0.0:
        return
    if fin < 0.0:
        fin = best_fin
    ties = numkeep < numdup
    num_preceding = 0.0
    if ties:
        fin_round = tl.cast(fin / F, tl.int32)
        fin_slot = tl.cast(fin - tl.cast(fin_round, tl.float32) * F, tl.int32)
        pbase = PARTS + ((row * NUM_ROUNDS + fin_round) * S * F + fin_slot) * 3
        sidx = tl.arange(0, S)
        minl_s = tl.load(pbase + sidx * (F * 3) + 1)
        nmin_s = tl.load(pbase + sidx * (F * 3) + 2)
        dupc_s = tl.where(tl.abs(minl_s - dup) < 1e-9, nmin_s, 0.0)
        num_preceding = tl.sum(tl.where(sidx < slice_id, dupc_s, 0.0))
    slice_len = (VOCAB_SIZE + S - 1) // S
    start = slice_id * slice_len
    end = tl.minimum(start + slice_len, VOCAB_SIZE)
    ROW = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0 - start
    offs = tl.arange(0, BLOCK)
    for i in range(start, end, BLOCK):
        mask_n = i + offs < end
        x = tl.load(ROW + i + offs, mask=mask_n, other=-float("inf"))
        prob = tl.exp(x - M) / Z
        keep = (prob > pivot) | (x == M)
        if ties:
            dmask = prob == dup
            cum = tl.cumsum(dmask.to(tl.int32)).to(tl.float32) + num_preceding
            keep_dup = dmask & (cum <= numkeep)
            keep = keep & (~dmask | keep_dup)
            num_preceding += tl.sum(dmask.to(tl.float32))
        tl.store(ROW + i + offs, tl.where(keep, x, MASK_VALUE), mask=mask_n)


# ----------------------------------------------------------------------------
# Rejection sampling on one slice. The per-block kernels of
# rejection_sampler_utils.py run on the slice's blocks; these replace the ones
# that index the full vocabulary by token id.


@triton.jit(do_not_specialize=["num_logits"])
def _dp_token_logits_kernel(
    # [num_logits, 2] (row stride out_stride): the processed target logit and
    # the (pre-temperature) draft logit of the token drafted at each row, -inf
    # off this slice.
    out_ptr,
    out_stride,
    target_logits_ptr,
    target_logits_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    # [num_reqs] the draft logits cache row of each request
    draft_logits_row_mapping_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    draft_sampled_ptr,
    num_logits,
    vocab_offset,
    shard_len,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = rows < num_logits
    has_next = rows + 1 < num_logits
    next_pos = tl.load(expanded_local_pos_ptr + rows + 1, mask=has_next, other=0)
    token = tl.load(draft_sampled_ptr + rows + 1, mask=has_next, other=-1).to(tl.int64)
    col = token - vocab_offset
    # The next row belongs to the same request (it is not a bonus row), and its
    # token lies on this slice.
    owned = in_range & has_next & (next_pos != 0) & (col >= 0) & (col < shard_len)
    target = tl.load(
        target_logits_ptr + rows.to(tl.int64) * target_logits_stride + col,
        mask=owned,
        other=float("-inf"),
    ).to(tl.float32)
    req = tl.load(expanded_idx_mapping_ptr + rows, mask=in_range, other=0).to(tl.int64)
    cache_row = tl.load(draft_logits_row_mapping_ptr + req, mask=in_range, other=-1)
    step = tl.load(expanded_local_pos_ptr + rows, mask=in_range, other=0)
    draft = tl.load(
        draft_logits_ptr
        + tl.maximum(cache_row, 0).to(tl.int64) * draft_logits_stride_0
        + step * draft_logits_stride_1
        + col,
        mask=owned & (cache_row >= 0),
        other=float("-inf"),
    ).to(tl.float32)
    tl.store(out_ptr + rows * out_stride, target, mask=in_range)
    tl.store(out_ptr + rows * out_stride + 1, draft, mask=in_range)


@triton.jit
def _dp_cumulative_log_p_kernel(
    cumulative_log_p_ptr,
    # [num_logits, 2] (see _dp_token_logits_kernel), gathered over the slices
    token_logits_ptr,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_sampled_ptr,
    draft_local_max_ptr,
    draft_local_max_stride,
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    """_compute_cumulative_log_p_kernel with the drafted tokens' logits read
    from `token_logits_ptr`."""
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    if temp == 0.0:
        return

    log_p = tl.zeros((), tl.float32)
    for step in range(num_draft_tokens):
        logit_idx = start_idx + step
        draft_token = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        if draft_token >= 0:
            target_logit = tl.load(token_logits_ptr + logit_idx * 2)
            target_lse = _compute_global_logsumexp(
                target_local_max_ptr,
                target_local_max_stride,
                target_local_sumexp_ptr,
                target_local_sumexp_stride,
                logit_idx,
                vocab_num_blocks,
                PADDED_VOCAB_NUM_BLOCKS,
            )
            draft_logit = tl.load(token_logits_ptr + logit_idx * 2 + 1) / temp
            draft_lse = _compute_global_logsumexp(
                draft_local_max_ptr,
                draft_local_max_stride,
                draft_local_sumexp_ptr,
                draft_local_sumexp_stride,
                logit_idx,
                vocab_num_blocks,
                PADDED_VOCAB_NUM_BLOCKS,
            )
            target_logprob = target_logit - target_lse
            draft_logprob = draft_logit - draft_lse
            log_p = tl.minimum(log_p + (target_logprob - draft_logprob), 0.0)
        tl.store(cumulative_log_p_ptr + logit_idx, log_p)


@triton.jit
def _dp_rejection_kernel(
    sampled_ptr,
    sampled_stride,
    rejected_steps_ptr,
    target_rejected_logsumexp_ptr,
    draft_rejected_logsumexp_ptr,
    token_logits_ptr,
    target_local_argmax_ptr,
    target_local_argmax_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_sampled_ptr,
    draft_local_max_ptr,
    draft_local_max_stride,
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    synthetic_conditional_rates_ptr,
    cumulative_log_p_ptr,
    local_residual_mass_ptr,
    local_residual_mass_stride,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
):
    """_rejection_kernel (probabilistic drafts, no FLy) with the drafted
    tokens' logits read from `token_logits_ptr`."""
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_greedy = temp == 0.0

    accepted_length = tl.zeros((), tl.int64)
    target_lse = 0.0
    draft_lse = 0.0
    verifying = True
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft_sampled = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        # -1 is used for placeholder draft token ids that should be rejected.
        is_valid_draft = draft_sampled >= 0
        draft_sampled = tl.maximum(0, draft_sampled)
        if not is_greedy:
            verifying &= is_valid_draft
        if verifying:
            target_argmax = tl.full((), 0, tl.int64)
            accepted = False
            pos = tl.load(pos_ptr + logit_idx)
            step_seed = spec_step_seed(seed, i) if USE_BLOCK_VERIFICATION else seed
            u = tl_rand32(step_seed, pos, includes_zero=False)
            if is_greedy:
                target_argmax = _compute_global_target_argmax(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_argmax_ptr,
                    target_local_argmax_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    accepted = target_argmax == draft_sampled
                accepted &= is_valid_draft
            elif USE_BLOCK_VERIFICATION:
                prefix_joint_ratio = tl.exp(
                    tl.load(cumulative_log_p_ptr + logit_idx).to(tl.float32)
                )
                next_draft_token = tl.load(
                    draft_sampled_ptr + logit_idx + 2,
                    mask=i < num_draft_tokens - 1,
                    other=-1,
                ).to(tl.int64)
                if next_draft_token >= 0:
                    residual_mass = _compute_global_residual_mass(
                        local_residual_mass_ptr,
                        local_residual_mass_stride,
                        prefix_joint_ratio,
                        token_logits_ptr,  # unused with draft logits
                        0,
                        target_local_max_ptr,
                        target_local_max_stride,
                        target_local_sumexp_ptr,
                        target_local_sumexp_stride,
                        next_draft_token,
                        logit_idx + 1,
                        vocab_num_blocks,
                        PADDED_VOCAB_NUM_BLOCKS,
                        True,  # HAS_DRAFT_LOGITS
                    )
                    denom = residual_mass + 1.0 - prefix_joint_ratio
                    h = tl.where(denom > 0.0, residual_mass / denom, 1.0)
                else:
                    h = prefix_joint_ratio
                accepted_length = tl.where(u <= h, i + 1, accepted_length)
                tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_sampled)
            else:
                target_logit = tl.load(
                    token_logits_ptr + logit_idx * 2,
                    mask=is_valid_draft,
                    other=float("-inf"),
                )
                step_target_lse = _compute_global_logsumexp(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_sumexp_ptr,
                    target_local_sumexp_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                draft_logit = (
                    tl.load(
                        token_logits_ptr + logit_idx * 2 + 1,
                        mask=is_valid_draft,
                        other=float("-inf"),
                    )
                    / temp
                )
                step_draft_lse = _compute_global_logsumexp(
                    draft_local_max_ptr,
                    draft_local_max_stride,
                    draft_local_sumexp_ptr,
                    draft_local_sumexp_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                target_logprob = target_logit - step_target_lse
                draft_logprob = draft_logit - step_draft_lse
                target_lse = step_target_lse
                draft_lse = step_draft_lse
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    accepted = target_logprob > tl.log(u) + draft_logprob

            if not USE_BLOCK_VERIFICATION or is_greedy:
                verifying = accepted
                accepted_length += accepted
                tl.store(
                    sampled_ptr + req_idx * sampled_stride + i,
                    target_argmax if is_greedy and not accepted else draft_sampled,
                )

    tl.store(rejected_steps_ptr + req_idx, accepted_length)
    if USE_BLOCK_VERIFICATION and not is_greedy and accepted_length < num_draft_tokens:
        rejected_idx = start_idx + accepted_length
        target_lse = _compute_global_logsumexp(
            target_local_max_ptr,
            target_local_max_stride,
            target_local_sumexp_ptr,
            target_local_sumexp_stride,
            rejected_idx,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        draft_lse = _compute_global_logsumexp(
            draft_local_max_ptr,
            draft_local_max_stride,
            draft_local_sumexp_ptr,
            draft_local_sumexp_stride,
            rejected_idx,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
    tl.store(target_rejected_logsumexp_ptr + req_idx, target_lse)
    tl.store(draft_rejected_logsumexp_ptr + req_idx, draft_lse)


@triton.jit
def _dp_resample_kernel(
    # [num_reqs, pack_stride] int32: this slice's per-block argmax (global
    # token id) in [0, NB), the per-block maximum's bits in [NB, 2 * NB)
    pack_ptr,
    pack_stride,
    NB,
    target_logits_ptr,
    target_logits_stride,
    target_rejected_logsumexp_ptr,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    draft_rejected_logsumexp_ptr,
    rejected_step_ptr,
    cu_num_logits_ptr,
    expanded_idx_mapping_ptr,
    draft_sampled_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    cumulative_log_p_ptr,
    vocab_size,
    vocab_offset,
    shard_len,
    BLOCK_SIZE: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
):
    """_resample_kernel (probabilistic drafts, no watermark) on this slice's
    blocks. The Gumbel noise is keyed by the global token id, so it is the
    replicated sampler's noise."""
    req_idx = tl.program_id(0)
    resample_idx = tl.load(rejected_step_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    resample_token_idx = start_idx + resample_idx
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)

    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_bonus = resample_token_idx == end_idx - 1
    if temp == 0.0 and not is_bonus:
        return

    rejected_draft_token = tl.load(
        draft_sampled_ptr + resample_token_idx + 1,
        mask=not is_bonus,
        other=0,
    )
    is_valid_rejected_draft = rejected_draft_token >= 0

    block_idx = tl.program_id(1)
    local = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = local < shard_len
    block = local + vocab_offset
    target_logits = tl.load(
        target_logits_ptr + resample_token_idx * target_logits_stride + local,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)

    out = pack_ptr + req_idx * pack_stride + block_idx
    if tl.max(target_logits, axis=0) == float("-inf"):
        # No target token survives in this block, so neither does the residual.
        tl.store(out, (vocab_offset + block_idx * BLOCK_SIZE).to(tl.int32))
        tl.store(
            out + NB, tl.full((), float("-inf"), tl.float32).to(tl.int32, bitcast=True)
        )
        return

    if is_bonus or not is_valid_rejected_draft:
        residual_logits = target_logits
    else:
        cache_row = tl.load(draft_logits_row_mapping_ptr + req_state_idx)
        draft_logits = (
            tl.load(
                draft_logits_ptr
                + tl.maximum(cache_row, 0).to(tl.int64) * draft_logits_stride_0
                + resample_idx * draft_logits_stride_1
                + local,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            / temp
        )
        target_lse = tl.load(target_rejected_logsumexp_ptr + req_idx)
        draft_lse = tl.load(draft_rejected_logsumexp_ptr + req_idx)
        target_log_probs = target_logits - target_lse
        if USE_BLOCK_VERIFICATION:
            log_p_tau = 0.0
            if resample_idx > 0:
                log_p_tau = tl.load(cumulative_log_p_ptr + resample_token_idx - 1).to(
                    tl.float32
                )
            target_log_probs += log_p_tau
        draft_log_probs = draft_logits - draft_lse
        ratio = tl.exp(draft_log_probs - target_log_probs)
        residual_logits = tl.where(
            ratio < 1.0,
            target_log_probs + tldevice.log1p(-ratio),
            float("-inf"),
        ).to(tl.float32)

    value, idx = _seeded_resample_argmax(
        residual_logits,
        block,
        mask,
        resample_token_idx,
        expanded_idx_mapping_ptr,
        temp_ptr,
        seed_ptr,
        pos_ptr,
        vocab_size,
        USE_FP64=False,
    )
    tl.store(out, (vocab_offset + block_idx * BLOCK_SIZE + idx).to(tl.int32))
    tl.store(out + NB, value.to(tl.float32).to(tl.int32, bitcast=True))


# ----------------------------------------------------------------------------
# Packing and unpacking the verification exchanges (one launch each).


@triton.jit(do_not_specialize=["num_rows", "num_reqs"])
def _dp_pack_meta_kernel(
    row_meta_ptr,  # [rows, ROW_WORDS] int32 (payload)
    req_meta_ptr,  # [reqs, REQ_WORDS] int32 (payload)
    host_ptr,  # int32: req_local [rows], then the request words [reqs, REQ_WORDS]
    local_pos_ptr,
    draft_sampled_ptr,
    pos_ptr,
    num_rows,
    num_reqs,
    ROW_WORDS: tl.constexpr,
    REQ_WORDS: tl.constexpr,
):
    i = tl.program_id(0)
    if i < num_rows:
        out = row_meta_ptr + i * ROW_WORDS
        tl.store(out + 0, tl.load(host_ptr + i))
        tl.store(out + 1, tl.load(local_pos_ptr + i))
        tl.store(out + 2, tl.load(draft_sampled_ptr + i))
        tl.store(out + 3, tl.load(pos_ptr + i).to(tl.int32))
    else:
        q = i - num_rows
        w = tl.arange(0, REQ_WORDS)
        vals = tl.load(host_ptr + num_rows + q * REQ_WORDS + w)
        tl.store(req_meta_ptr + q * REQ_WORDS + w, vals)


@triton.jit(
    do_not_specialize=["num_rows", "num_reqs", "words_per_rank", "row_cap", "req_cap"]
)
def _dp_unpack_step_kernel(
    gathered_ptr,  # [world, words_per_rank] int32
    words_per_rank,
    row_cap,
    req_cap,
    # [2 * rows + 2 * reqs] int32 (see _Layout.host_index)
    index_ptr,
    num_rows,
    num_reqs,
    hidden_ptr,  # [rows, H_WORDS] int32
    expanded_req_ptr,  # [rows] int32
    local_pos_ptr,  # [rows] int32
    draft_sampled_ptr,  # [rows] int32
    pos_ptr,  # [rows] int64
    top_p_ptr,  # [rows] fp32
    cache_row_ptr,  # [reqs] int32
    temp_ptr,  # [reqs] fp32
    seed_ptr,  # [reqs] int64
    cu_ptr,  # [reqs + 1] int32
    H_WORDS: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    REQ_WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0)
    meta_base = row_cap * H_WORDS
    req_base = row_cap * (H_WORDS + ROW_WORDS)
    if i < num_rows:
        src = tl.load(index_ptr + i).to(tl.int64)
        rank = src // row_cap
        j = src - rank * row_cap
        base = gathered_ptr + rank * words_per_rank
        meta = base + meta_base + j * ROW_WORDS
        req = tl.load(meta + 0) + tl.load(index_ptr + num_rows + i)
        tl.store(expanded_req_ptr + i, req)
        tl.store(local_pos_ptr + i, tl.load(meta + 1))
        tl.store(draft_sampled_ptr + i, tl.load(meta + 2))
        tl.store(pos_ptr + i, tl.load(meta + 3).to(tl.int64))
        qsrc = tl.load(index_ptr + 2 * num_rows + req).to(tl.int64)
        qrank = qsrc // req_cap
        qj = qsrc - qrank * req_cap
        qmeta = gathered_ptr + qrank * words_per_rank + req_base + qj * REQ_WORDS
        tl.store(top_p_ptr + i, tl.load(qmeta + 2).to(tl.float32, bitcast=True))
        src_h = base + j * H_WORDS
        dst_h = hidden_ptr + i.to(tl.int64) * H_WORDS
        for k in range(0, H_WORDS, BLOCK):
            offs = k + tl.arange(0, BLOCK)
            m = offs < H_WORDS
            tl.store(dst_h + offs, tl.load(src_h + offs, mask=m), mask=m)
    else:
        q = i - num_rows
        qsrc = tl.load(index_ptr + 2 * num_rows + q).to(tl.int64)
        qrank = qsrc // req_cap
        qj = qsrc - qrank * req_cap
        qmeta = gathered_ptr + qrank * words_per_rank + req_base + qj * REQ_WORDS
        tl.store(cache_row_ptr + q, tl.load(qmeta + 0))
        tl.store(temp_ptr + q, tl.load(qmeta + 1).to(tl.float32, bitcast=True))
        seed_lo = tl.load(qmeta + 3).to(tl.uint32, bitcast=True).to(tl.int64)
        seed_hi = tl.load(qmeta + 4).to(tl.int64)
        tl.store(seed_ptr + q, (seed_hi << 32) | seed_lo)
        row_off = tl.load(index_ptr + 2 * num_rows + num_reqs + q)
        tl.store(cu_ptr + q, tl.load(qmeta + 6) + row_off)
        if q == num_reqs - 1:
            tl.store(cu_ptr + num_reqs, num_rows)


@triton.jit(do_not_specialize=["num_rows"])
def _dp_unpack_stats_kernel(
    gathered_ptr,  # [world, rows, WORDS] int32
    num_rows,
    shard_len,
    t_argmax_ptr,  # [rows, world * NB] int64
    t_max_ptr,  # [rows, world * NB] fp32
    t_sum_ptr,
    d_max_ptr,
    d_sum_ptr,
    token_logits_ptr,  # [rows, 2] fp32
    WORLD: tl.constexpr,
    NB: tl.constexpr,
    NB_P2: tl.constexpr,
    WORDS: tl.constexpr,
):
    """Rank r's per-block statistics of row g go to columns [r * NB, + NB),
    in token-id order; its block argmax is made a global token id. The drafted
    token's logits are the owning rank's (the others hold -inf)."""
    g = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, WORLD)[:, None]
    b = tl.arange(0, NB_P2)[None, :]
    mb = b < NB
    src = gathered_ptr + (r * num_rows + g) * WORDS
    dst = g * (WORLD * NB) + r * NB + b
    am = tl.load(src + b, mask=mb, other=0).to(tl.int64) + r * shard_len
    tl.store(t_argmax_ptr + dst, am, mask=mb)
    for k in tl.static_range(4):
        vals = tl.load(src + (1 + k) * NB + b, mask=mb, other=0).to(
            tl.float32, bitcast=True
        )
        if k == 0:
            tl.store(t_max_ptr + dst, vals, mask=mb)
        elif k == 1:
            tl.store(t_sum_ptr + dst, vals, mask=mb)
        elif k == 2:
            tl.store(d_max_ptr + dst, vals, mask=mb)
        else:
            tl.store(d_sum_ptr + dst, vals, mask=mb)
    rr = tl.arange(0, WORLD)
    tsrc = gathered_ptr + (rr * num_rows + g) * WORDS + 5 * NB
    tgt = tl.load(tsrc).to(tl.float32, bitcast=True)
    drf = tl.load(tsrc + 1).to(tl.float32, bitcast=True)
    tl.store(token_logits_ptr + g * 2, tl.max(tgt, axis=0))
    tl.store(token_logits_ptr + g * 2 + 1, tl.max(drf, axis=0))


@triton.jit(do_not_specialize=["num_reqs"])
def _dp_unpack_resample_kernel(
    gathered_ptr,  # [world, reqs, WORDS] int32: argmax (global id), max bits
    num_reqs,
    argmax_ptr,  # [reqs, world * NB] int64
    max_ptr,  # [reqs, world * NB] fp32
    WORLD: tl.constexpr,
    NB: tl.constexpr,
    NB_P2: tl.constexpr,
    WORDS: tl.constexpr,
):
    q = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, WORLD)[:, None]
    b = tl.arange(0, NB_P2)[None, :]
    mb = b < NB
    src = gathered_ptr + (r * num_reqs + q) * WORDS
    dst = q * (WORLD * NB) + r * NB + b
    tl.store(argmax_ptr + dst, tl.load(src + b, mask=mb, other=0).to(tl.int64), mask=mb)
    vals = tl.load(src + NB + b, mask=mb, other=0).to(tl.float32, bitcast=True)
    tl.store(max_ptr + dst, vals, mask=mb)


# ----------------------------------------------------------------------------
# DSpark Markov sampling on one slice (one position per launch).


@triton.jit(do_not_specialize=["col"])
def _dp_markov_block_kernel(
    local_argmax_ptr,
    local_max_ptr,
    num_blocks,
    cache_ptr,
    cache_stride_0,
    cache_stride_1,
    col,
    logits_ptr,
    logits_stride,
    bias_ptr,
    bias_stride,
    # [num_reqs, _DRAFT_REQ_WORDS] int32 request metadata (see DPVocabShard.draft)
    meta_ptr,
    vocab_offset,
    shard_len,
    META_WORDS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """gumbel_sample's per-block kernel with the fused bias and the cache
    write, on this slice; the noise is keyed by the global token id."""
    token_idx = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    local = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = local < shard_len
    logits = tl.load(
        logits_ptr + token_idx * logits_stride + local, mask=mask, other=float("-inf")
    )
    # Rounded to the logits dtype, as `logits + bias` would be.
    bias = tl.load(bias_ptr + token_idx * bias_stride + local, mask=mask, other=0.0)
    logits = (logits.to(tl.float32) + bias.to(tl.float32)).to(logits.dtype)
    logits = logits.to(tl.float32)

    meta = meta_ptr + token_idx * META_WORDS
    cache_row = tl.load(meta + 1)
    temp = tl.load(meta + 2).to(tl.float32, bitcast=True)
    seed_lo = tl.load(meta + 3).to(tl.uint32, bitcast=True).to(tl.int64)
    seed_hi = tl.load(meta + 4).to(tl.int64)
    seed = (seed_hi << 32) | seed_lo
    pos = tl.load(meta + 5 + col).to(tl.int64) - 1
    tl.store(
        cache_ptr
        + cache_row.to(tl.int64) * cache_stride_0
        + col * cache_stride_1
        + local,
        logits,
        mask=mask & (cache_row >= 0),
    )
    seed = spec_step_seed(seed, col)
    value, idx = gumbel_noised_argmax(
        logits,
        local + vocab_offset,
        mask,
        seed,
        pos,
        temp,
        IS_DRAFTING=True,
        USE_FP64=False,
        APPLY_TEMPERATURE=True,
    )
    tl.store(
        local_argmax_ptr + token_idx * num_blocks + block_idx,
        vocab_offset + block_idx * BLOCK_SIZE + idx,
    )
    tl.store(local_max_ptr + token_idx * num_blocks + block_idx, value)


@triton.jit
def _dp_argmax_pack_kernel(
    local_argmax_ptr,
    local_max_ptr,
    num_blocks,
    packed_ptr,
    PADDED_NUM_BLOCKS: tl.constexpr,
):
    """This slice's winner per row, as _gumbel_combine_kernel picks it (the
    first NaN block, else the first maximum), packed as (value bits, token)."""
    row = tl.program_id(0).to(tl.int64)
    block = tl.arange(0, PADDED_NUM_BLOCKS)
    mask = block < num_blocks
    values = tl.load(
        local_max_ptr + row * num_blocks + block, mask=mask, other=float("-inf")
    )
    nan_block = tl.min(tl.where(values != values, block, PADDED_NUM_BLOCKS), axis=0)
    if nan_block < PADDED_NUM_BLOCKS:
        winner = nan_block
    else:
        maximum = tl.max(values, axis=0)
        winner = tl.min(
            tl.where(mask & (values == maximum), block, PADDED_NUM_BLOCKS), axis=0
        )
    value = tl.load(local_max_ptr + row * num_blocks + winner)
    token = tl.load(local_argmax_ptr + row * num_blocks + winner)
    tl.store(packed_ptr + row * 2, value.to(tl.int32, bitcast=True))
    tl.store(packed_ptr + row * 2 + 1, token.to(tl.int32))


@triton.jit(do_not_specialize=["num_rows"])
def _dp_argmax_combine_kernel(
    gathered_ptr,
    num_rows,
    out_ptr,
    out_stride,
    WORLD: tl.constexpr,
):
    """Across the slices in token-id order: the first NaN, else the first
    maximum."""
    row = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, WORLD)
    vbits = tl.load(gathered_ptr + (r * num_rows + row) * 2)
    tokens = tl.load(gathered_ptr + (r * num_rows + row) * 2 + 1)
    values = vbits.to(tl.float32, bitcast=True)
    nan_r = tl.min(tl.where(values != values, r, WORLD), axis=0)
    if nan_r < WORLD:
        winner = nan_r
    else:
        maximum = tl.max(values, axis=0)
        winner = tl.min(tl.where(values == maximum, r, WORLD), axis=0)
    token = tl.sum(tl.where(r == winner, tokens, 0), axis=0)
    tl.store(out_ptr + row * out_stride, token.to(tl.int64))
