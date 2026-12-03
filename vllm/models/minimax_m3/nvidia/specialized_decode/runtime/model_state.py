# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The model state of the specialized decode.

`MiniMaxM3SpecializedDecodeModelState` is the default model state (which
MiniMax-M3 runs on without the specialized decode) plus the decode executor,
built and warmed up once the weights are loaded: the model runner creates the
model state after loading the target and draft models, and before memory
profiling and CUDA graph capture. At TP16 the executor is the W16 one
(`w16_decode.py`), whose warm-up is its collective build.

With the W16 in-graph verify (`w16_verify.py`) the model state also serves
the W16 steps' sampling from the graph's result: its `custom_sampler`,
`prepare_attn`, `compute_sample_logits`, `add_request` and
`apply_staged_writes` hooks route those steps around vLLM's LM head, top-p
sampler and rejection sampler. Without it (a deployment it cannot serve, or a
failed verify build) each hook does what the default model state does.

The attention metadata builds still run eagerly before every step, as in the
stock decode. Recording them into CUDA graphs (as DeepSeek-V4.1's
`metadata_graphs` does) needs the MiniMax-M3 sparse and indexer builders
audited for host reads first, e.g. the CUTLASS sparse decode's plan cache.
"""

from typing import Any

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from .. import MAX_REQUESTS, MAX_SPECULATIVE_TOKENS
from ..peer_logits import peer_logits, peer_logits_unsupported
from .w16_decode import W16Decode
from .warmup import warm_up

logger = init_logger(__name__)


class MiniMaxM3SpecializedDecodeModelState(DefaultModelState):
    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        super().__init__(vllm_config, model, encoder_cache, device)
        language_model = (
            model.get_language_model()
            if hasattr(model, "get_language_model")
            else model
        )
        self.decode = language_model.build_specialized_decode()
        reason = peer_logits_unsupported(
            language_model.lm_head, language_model.logits_processor
        )
        # The W16 in-graph verify (w16_verify.py), unless the deployment cannot
        # use it.
        self._verify: Any = None
        if isinstance(self.decode, W16Decode):
            if self.decode.verify_requested:
                from .w16_verify import deployment_problem

                problem = deployment_problem(vllm_config, reason)
                if problem:
                    logger.info("MiniMax-M3.1 W16 verify off: %s.", problem)
                    self.decode.verify_requested = False
            # TP16: peer memory, NVRTC compiles and the weight repack, collectively.
            self.decode.warm_up(vllm_config)
            if self.decode.verify:
                from .w16_verify import W16VerifyHooks

                self._verify = W16VerifyHooks(
                    self.decode, vllm_config.model_config.get_vocab_size()
                )
        else:
            warm_up(self.decode, vllm_config)
        self._peer_logits = None
        if reason:
            logger.info("Target logits stay gathered: %s.", reason)
        else:
            self._peer_logits = peer_logits(
                language_model.lm_head,
                language_model.logits_processor,
                MAX_REQUESTS * (1 + MAX_SPECULATIVE_TOKENS),
                "target_logits",
            )
            logger.info("Target logits: through peer memory.")
        # Peer buffers, their handshake and kernel compiles now, on every rank in the
        # same order and before memory profiling: the target's, then the DSpark
        # drafter's.
        if self._peer_logits is not None:
            self._peer_logits.warm_up()
        spec = vllm_config.speculative_config
        if spec is not None and spec.num_speculative_tokens:
            from ..drafter import warm_up_drafters

            warm_up_drafters(int(spec.num_speculative_tokens))

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._verify is not None:
            # A step the W16 graph sampled: no LM head (nothing reads these).
            served = self._verify.logits(hidden_states)
            if served is not None:
                return served
        # The same on every TP rank: every rank samples every request.
        if self._peer_logits is not None:
            logits = self._peer_logits(hidden_states)
            if logits is not None:
                return logits
        return super().compute_sample_logits(hidden_states)

    # -- the W16 in-graph verify's hooks (w16_verify.py); stock without it ------
    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        if self._verify is None:
            return super().custom_sampler(sampler)
        return self._verify.custom_sampler(sampler, self.vllm_config, self.device)

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        if self._verify is not None:
            self._verify.add_request(req_index, new_req_data.sampling_params)

    def apply_staged_writes(self) -> None:
        super().apply_staged_writes()
        if self._verify is not None:
            self._verify.apply_staged_writes()

    def prepare_attn(
        self,
        input_batch: Any,
        cudagraph_mode: Any,
        block_tables: Any,
        slot_mappings: Any,
        attn_groups: Any,
        kv_cache_config: Any,
        for_capture: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self._verify is not None:
            self._verify.begin_step(
                input_batch, cudagraph_mode, attn_groups, for_capture
            )
        return super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            **kwargs,
        )
