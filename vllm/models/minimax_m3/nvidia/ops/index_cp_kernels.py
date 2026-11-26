# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel providers of the MiniMax M3 sharded (index-K CP) indexer.

The sharded decode (score -> local Top16 select and publish -> owner merge)
and the local-score prefill (plan -> score -> local Top16 carrier rows ->
all-to-all -> merge) run on one contract, the MSA sharded-indexer contract:
the same index-K shard layout, score columns, carrier and receive rows and
generation counters. Two providers implement it:

* ``"msa"``: ``fmha_sm100`` (prefill plan, score and select) and vLLM's own
  CuteDSL / Triton decode kernels (``index_decode_score_sharded``).
* ``"cake"``: the Cake kernels vendored in ``vllm.third_party.cake_msa_icp``,
  compiled on first use with NVRTC (compute capability 10.0, 10.3 and 10.7).

Every entry point takes the ``"msa"`` provider's arguments, so the indexer
and the tests call either provider the same way. Imports are function-local:
selecting a provider imports nothing until its first call.
"""

from dataclasses import dataclass
from typing import Any, Literal

import torch

IndexerCPKernels = Literal["msa", "cake"]


@dataclass(frozen=True)
class ShardedIndexerKernels:
    name: str

    def decode_score(
        self,
        idx_q: torch.Tensor,
        index_kv_shard: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        rank: int,
        decode_query_len: int,
        max_decode_query_len: int,
        score_out: torch.Tensor,
        split_k: int | None = None,
        *,
        page_size: int = 128,
        world_size: int | None = None,
        use_pdl: bool = False,
        prefetch_history: bool = False,
    ) -> None:
        if self.name == "msa":
            from vllm.models.minimax_m3.nvidia.ops.index_decode_score_sharded import (
                DEFAULT_SPLIT_K,
                minimax_m3_index_decode_score_sharded_cutedsl,
            )

            minimax_m3_index_decode_score_sharded_cutedsl(
                idx_q,
                index_kv_shard,
                block_table,
                seq_lens,
                rank,
                decode_query_len,
                max_decode_query_len,
                score_out,
                DEFAULT_SPLIT_K if split_k is None else split_k,
                page_size=page_size,
                world_size=world_size,
                use_pdl=use_pdl,
                prefetch_history=prefetch_history,
            )
            return
        from vllm.third_party.cake_msa_icp.msa_ops import (
            msa_icp_decode_index_score_sharded,
        )

        if world_size is None:
            world_size = page_size // index_kv_shard.shape[1]
        # The Cake scorer picks its own split count, and under PDL it decides
        # per layout whether to load history pages before its wait. It cannot
        # launch under PDL without that prefetch, so a caller that asks for PDL
        # without prefetch gets an ordinary launch, which is always safe.
        msa_icp_decode_index_score_sharded(
            idx_q,
            index_kv_shard,
            block_table,
            seq_lens,
            score_out,
            rank=rank,
            world_size=world_size,
            page_size=page_size,
            decode_query_len=decode_query_len,
            max_decode_query_len=max_decode_query_len,
            enable_pdl=use_pdl and prefetch_history,
        )

    def select_publish(
        self,
        scores: torch.Tensor,
        num_valid_pages: torch.Tensor,
        recv_bases: torch.Tensor,
        slot: int,
        rank: int,
        t_max: int,
        errors: torch.Tensor,
        *,
        world_size: int,
        heads_per_rank: int,
        init_blocks: int,
        local_blocks: int,
        spin_limit: int = 1 << 26,
        use_pdl: bool = False,
        generations: torch.Tensor | None = None,
        index_scale: int = 1,
        index_offset: int = 0,
    ) -> None:
        if self.name == "msa":
            from vllm.models.minimax_m3.nvidia.ops.index_decode_score_sharded import (
                minimax_m3_index_select_publish_candidates,
            )

            minimax_m3_index_select_publish_candidates(
                scores,
                num_valid_pages,
                recv_bases,
                slot,
                rank,
                t_max,
                errors,
                world_size=world_size,
                heads_per_rank=heads_per_rank,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                spin_limit=spin_limit,
                use_pdl=use_pdl,
                generations=generations,
                index_scale=index_scale,
                index_offset=index_offset,
            )
            return
        from vllm.third_party.cake_msa_icp.msa_ops import msa_icp_topk_select_publish

        msa_icp_topk_select_publish(
            scores,
            num_valid_pages,
            recv_bases,
            errors,
            slot=slot,
            rank=rank,
            world_size=world_size,
            heads_per_rank=heads_per_rank,
            capacity=t_max,
            force_begin_blocks=init_blocks,
            force_end_blocks=local_blocks,
            spin_limit=spin_limit,
            enable_pdl=use_pdl,
            generations=generations,
            index_scale=index_scale,
            index_offset=index_offset,
        )

    def merge(
        self,
        recv_slot: torch.Tensor,
        num_valid_pages: torch.Tensor,
        output: torch.Tensor,
        errors: torch.Tensor,
        *,
        init_blocks: int,
        local_blocks: int,
        spin_limit: int = 1 << 26,
        use_pdl: bool = False,
        expected_generations: torch.Tensor | None = None,
        prefill: bool = False,
    ) -> None:
        if self.name == "msa":
            from vllm.models.minimax_m3.nvidia.ops.index_decode_score_sharded import (
                minimax_m3_index_merge_candidates,
            )

            merge = minimax_m3_index_merge_candidates
            pdl_arg = "use_pdl"
        else:
            from vllm.third_party.cake_msa_icp.msa_ops import msa_icp_merge_candidates

            merge = msa_icp_merge_candidates
            pdl_arg = "enable_pdl"
        merge(
            recv_slot,
            num_valid_pages,
            output,
            errors,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            spin_limit=spin_limit,
            expected_generations=expected_generations,
            prefill=prefill,
            **{pdl_arg: use_pdl},
        )

    def prefill_plan(
        self,
        qo_segment_lens: torch.Tensor,
        kv_segment_lens: torch.Tensor,
        num_qo_heads: int,
        *,
        qo_offset: torch.Tensor,
        device: torch.device | None = None,
    ) -> Any:
        """Eager plan from host segment lengths (not graph safe)."""
        if self.name == "msa":
            from vllm.third_party.fmha_sm100.api import fmha_index_score_sharded_plan

            plan = fmha_index_score_sharded_plan
        else:
            from vllm.third_party.cake_msa_icp.msa_ops import (
                msa_icp_index_score_sharded_plan,
            )

            plan = msa_icp_index_score_sharded_plan
        return plan(
            qo_segment_lens,
            kv_segment_lens,
            num_qo_heads,
            qo_offset=qo_offset,
            device=device,
        )

    def prefill_plan_device(self, *args: Any, **kwargs: Any) -> Any:
        """``fmha_index_score_sharded_plan_device``'s arguments; the plan is
        only valid for this provider's :meth:`prefill_score`."""
        if self.name == "msa":
            from vllm.third_party.fmha_sm100.api import (
                fmha_index_score_sharded_plan_device,
            )

            return fmha_index_score_sharded_plan_device(*args, **kwargs)
        from vllm.third_party.cake_msa_icp.msa_ops import (
            msa_icp_index_score_sharded_plan_device,
        )

        return msa_icp_index_score_sharded_plan_device(*args, **kwargs)

    def prefill_score(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        block_table: torch.Tensor,
        plan: Any,
        *,
        rank: int,
        tp: int,
        max_score: torch.Tensor,
        sm_scale: float = 1.0,
        initialize: bool = True,
        compact: bool = False,
    ) -> None:
        if self.name == "msa":
            from vllm.third_party.fmha_sm100.api import fmha_index_score_sharded

            score = fmha_index_score_sharded
        else:
            from vllm.third_party.cake_msa_icp.msa_ops import (
                msa_icp_index_score_sharded,
            )

            score = msa_icp_index_score_sharded
        score(
            q,
            k,
            block_table,
            plan,
            rank=rank,
            tp=tp,
            max_score=max_score,
            sm_scale=sm_scale,
            initialize=initialize,
            compact=compact,
        )

    def prefill_select(
        self,
        scores: torch.Tensor,
        num_valid_pages: torch.Tensor,
        carrier: torch.Tensor,
        *,
        force_begin_blocks: int = 0,
        force_end_blocks: int = 0,
        index_scale: int = 1,
        index_offset: int = 0,
    ) -> None:
        if self.name == "msa":
            from vllm.third_party.fmha_sm100.api import sparse_topk_select_prefill

            select = sparse_topk_select_prefill
        else:
            from vllm.third_party.cake_msa_icp.msa_ops import (
                msa_icp_topk_select_prefill,
            )

            select = msa_icp_topk_select_prefill
        select(
            scores,
            num_valid_pages,
            carrier,
            force_begin_blocks=force_begin_blocks,
            force_end_blocks=force_end_blocks,
            index_scale=index_scale,
            index_offset=index_offset,
        )

    def warmup(self, device: torch.device) -> None:
        """Load every kernel into ``device``'s context before the first
        exchange or CUDA graph capture (the Cake programs are built or loaded
        here; a kernel loaded lazily at its first launch can stall behind a
        peer's merge that already spins on its rows)."""
        if self.name == "cake":
            from vllm.third_party.cake_msa_icp.experimental.cake_msa_icp_indexer import (  # noqa: E501
                cake_backend,
            )

            cake_backend.warmup(device)


def get_sharded_indexer_kernels(name: str) -> ShardedIndexerKernels:
    if name not in ("msa", "cake"):
        raise ValueError(f"unknown sharded indexer kernels {name!r}")
    return ShardedIndexerKernels(name)
