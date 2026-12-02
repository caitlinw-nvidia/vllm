# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's side of the W16 in-graph verify (`W16_VERIFY=1`).

With the verify on, every captured W16 step ends with μLLM's LM head, token
sampler and cycle commit (`w16_decode.py`, module docstring), which leave the
step's result in vLLM's SamplerOutput words (`kernels/w16/step/verify.py`).
The model state (`model_state.py`) then serves a W16 step without vLLM's LM
head, top-p sampler and rejection sampler, through MRV2's model-state hooks
only (no model-runner change):

- `custom_sampler`: the rejection sampler is vLLM's own `RejectionSampler`
  with `__call__` returning the W16 result for the steps the verify serves
  (`W16VerifyHooks.take`) and running unchanged for every other step;
- `prepare_attn` (the target's call, before each forward): whether this step
  is one the verify serves (`begin_step`): a FULL replay (not a capture) of
  the W16 graph whose capture included the verify, one request of 4 tokens
  with 3 real drafts (not a prompt's last token padded with placeholder
  drafts, which vLLM always rejects), and a request whose sampling the verify
  reproduces;
- `compute_sample_logits`: no LM head for a served step (a preallocated
  dummy, which nothing reads: the rejection sampler returns the W16 result);
- `add_request` / `apply_staged_writes`: a new request's sampling (vLLM's
  sampling state of slot 0: temperature, top-p, seed) becomes the verify's
  device words (`control.host.sampling_words`), copied in stream order.

What the verify reproduces (else vLLM samples the step itself, and the
in-graph verify's work is wasted): temperature >= 0, top-p in (0, 1], no top-k
or min-p, no penalties, logit bias, allowed or bad words, min tokens,
thinking budget, logprobs, structured output or watermarking
(`sampling_problem`, from the request's fields), and nothing vLLM's own
sampler flagged for the request after its `add_request` (`sampler_problem`: a
thinking budget, or a logits processor that would edit the logits). A
deployment whose sampler has a logits processor besides vLLM's three built-in
ones, a sampling mask in its output or NaN counting keeps every step on vLLM's
samplers (`sampler_refusal`). In synthetic mode (`rejection_sample_method`
"synthetic") the commit accepts with vLLM's conditional rates and random
numbers; otherwise it serves greedy requests only (argmax match, vLLM's
verification at temperature 0): a sampled request keeps vLLM's block (or
standard) verification.

In synthetic mode the acceptance (and so the realized AL) is vLLM's, but the
token committed at a rejected row is not drawn as fd6fe777 draws it: vLLM
resamples it from the residual max(0, p - q) with the DSpark drafter's cached
draft logits (`draft_sample_method` "probabilistic"), the commit takes the
sampler's winner over p without the rejected draft token. Output lengths and
EOS timing can shift slightly against a stock run; per-step times compare.

Each rank counts the FULL W16 steps (the target's FULL replays, captures
excluded) it served and the ones it left to vLLM, by reason, and logs the
cumulative `STEPS_LINE` at the first such step at least `REPORT_S` after the
last one: the kit's `AX_W16_VERIFY_SHARE` step reads the served share from
it, so a run whose steps fall back is never read as the verify's.

Every decision reads host state all TP ranks share; none reads the GPU.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import CUDAGraphMode
from vllm.logger import init_logger

from ..kernels.w16.control.host import sampling_words
from ..kernels.w16.step.verify import unpack
from .w16_decode import ROWS

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from .w16_decode import W16Decode

logger = init_logger(__name__)

#: The one decode slot (`--max-num-seqs 1`) whose sampling state the verify reads.
SLOT = 0
#: Seconds between two cumulative lines of a rank's FULL W16 steps (`STEPS_LINE`),
#: each logged at the first FULL W16 step at least this long after the last.
REPORT_S = 60.0
#: The cumulative line: served steps, FULL W16 steps, the served share and the
#: fallback reasons ("none", else the most common with their counts). The kit's
#: AX_W16_VERIFY_SHARE step parses "verify steps: served S of T".
STEPS_LINE = (
    "MiniMax-M3.1 W16 verify steps: served %d of %d FULL W16 steps (%.2f%%); "
    "fallback: %s."
)
#: vLLM's own logits processors (`Sampler.logits_processors`' first three),
#: whose use `sampling_problem` reads from the request's fields.
BUILTIN_PROCESSORS = frozenset({"LogitBiasState", "PenaltiesState", "BadWordsState"})


def sampling_problem(params: Any, vocab_size: int) -> str:
    """Why the in-graph verify cannot reproduce vLLM's sampling of a request
    with these `SamplingParams` ("" when it can)."""
    if params is None:
        return "no sampling parameters"
    t = getattr(params, "temperature", None)
    if t is None or not math.isfinite(float(t)) or float(t) < 0.0:
        return f"temperature {t}"
    top_p = float(getattr(params, "top_p", 1.0))
    if float(t) > 0.0 and not 0.0 < top_p <= 1.0:
        return f"top-p {top_p}"
    top_k = int(getattr(params, "top_k", 0) or 0)
    if 0 < top_k < vocab_size:
        return "top-k"
    checks = (
        ("min-p", float(getattr(params, "min_p", 0.0) or 0.0) != 0.0),
        (
            "penalties",
            float(getattr(params, "presence_penalty", 0.0) or 0.0) != 0.0
            or float(getattr(params, "frequency_penalty", 0.0) or 0.0) != 0.0
            or float(getattr(params, "repetition_penalty", 1.0) or 1.0) != 1.0,
        ),
        ("logit bias", bool(getattr(params, "logit_bias", None))),
        ("allowed token ids", bool(getattr(params, "allowed_token_ids", None))),
        (
            "bad words",
            bool(getattr(params, "bad_words", None))
            or bool(getattr(params, "_bad_words_token_ids", None)),
        ),
        ("min tokens", int(getattr(params, "min_tokens", 0) or 0) > 0),
        (
            "logprobs",
            getattr(params, "logprobs", None) is not None
            or getattr(params, "prompt_logprobs", None) is not None
            or bool(getattr(params, "logprob_token_ids", None))
            or bool(getattr(params, "prompt_logprob_token_ids", None)),
        ),
        ("structured output", getattr(params, "structured_outputs", None) is not None),
        (
            "a thinking budget",
            getattr(params, "thinking_token_budget", None) is not None,
        ),
        ("watermarking", bool(getattr(params, "watermarking", None))),
        ("trace replay", bool(getattr(params, "trace_decode_token_ids", None))),
    )
    for name, present in checks:
        if present:
            return name
    return ""


def sampler_problem(sampler: Any, slot: int) -> str:
    """Why vLLM's own sampler, after its `add_request` of the request in
    `slot`, would do more than the in-graph verify reproduces ("" when it
    would not): a thinking budget, or a logits processor that flagged the
    request (vLLM's `may_mask_logits` set although the request's own top-k,
    top-p and min-p mask nothing). A second check after `sampling_problem`;
    with top-p < 1 the processors' flags hide behind the request's own mask,
    and there `sampling_problem` and `sampler_refusal` decide."""
    budget = getattr(sampler, "thinking_budget_state", None)
    if getattr(budget, "enabled", False) and bool(budget.use_thinking_budget[slot]):
        return "a thinking budget"
    may_mask = getattr(sampler, "may_mask_logits", None)
    if may_mask is None or not bool(may_mask[slot]):
        return ""
    states = getattr(sampler, "sampling_states", None)
    masks = getattr(states, "masks_logits", None)
    if masks is not None and bool(masks(slot)):
        return ""
    return "a logits processor"


def sampler_refusal(sampler: Any) -> str:
    """Why the deployment's vLLM sampler keeps every step on vLLM's samplers
    ("" when it does not): a logits processor besides vLLM's built-in three (a
    plugin's or a configured one, whose per-request use the verify cannot
    read), a sampling mask in the output, or NaN counting (the verify returns
    neither)."""
    processors = getattr(sampler, "logits_processors", None) or ()
    extra = sorted(
        {type(p).__name__ for p in processors} - BUILTIN_PROCESSORS,
    )
    if extra:
        return f"the logits processors {', '.join(extra)}"
    if getattr(sampler, "return_sampling_mask", False):
        return "a sampling mask in the output (return_sampling_mask)"
    if getattr(sampler, "compute_nans", False):
        return "NaN counting (VLLM_COMPUTE_NANS_IN_LOGITS)"
    return ""


def deployment_problem(vllm_config: VllmConfig, peer_logits_problem: str) -> str:
    """Why the deployment cannot use the in-graph verify ("" when it can): host
    configuration every rank shares, checked before the collective build."""
    spec = vllm_config.speculative_config
    method = getattr(spec, "rejection_sample_method", "standard")
    model = vllm_config.model_config
    problems = (
        (bool(peer_logits_problem), f"the LM head's logits: {peer_logits_problem}"),
        (method not in ("standard", "synthetic", "block"), f"{method} verification"),
        (
            getattr(spec, "enable_adaptive_verification", False),
            "adaptive verification",
        ),
        (getattr(vllm_config, "watermark_config", None) is not None, "watermarking"),
        (bool(getattr(model, "logits_processors", None)), "custom logits processors"),
        (bool(getattr(model, "masked_token_ids", None)), "masked token ids"),
        (
            bool(getattr(model, "return_sampling_mask", False)),
            "a sampling mask in the output (return_sampling_mask)",
        ),
        (
            bool(
                getattr(
                    vllm_config.parallel_config, "enable_batch_sharded_sampling", False
                )
            ),
            "batch-sharded sampling",
        ),
        (
            int(vllm_config.scheduler_config.max_num_seqs) != 1,
            "more than one decode slot (--max-num-seqs above 1)",
        ),
    )
    return next((why for bad, why in problems if bad), "")


class W16VerifyHooks:
    """The model state's hooks of one rank's in-graph verify (module
    docstring), over the built executor (`decode.verify`)."""

    def __init__(self, decode: W16Decode, vocab_size: int) -> None:
        verify = decode.verify_state
        if not decode.verify or verify is None:
            raise ValueError("the W16 verify is off")
        self.decode = decode
        self.vocab_size = int(vocab_size)
        self.synthetic = bool(verify.synthetic)
        self.sampler: Any = None
        #: Why the deployment's sampler keeps every step on vLLM's (`sampler_refusal`).
        self.refusal = ""
        #: Per slot: "" when the verify serves the request, else why not.
        self.problems: dict[int, str] = {}
        #: Slots added since the last `apply_staged_writes`.
        self._new: set[int] = set()
        #: Whether the step being run is one the verify serves (`begin_step`).
        self.pending = False
        #: FULL W16 steps (the target's FULL replays, not captures), the ones the
        #: verify served (`take`) and the others' reasons (`begin_step`).
        self.steps = 0
        self.served = 0
        self.fallbacks: Counter[str] = Counter()
        self._clock = time.monotonic
        self._report_at = 0.0
        self._reported = 0
        self._logged: set[str] = set()
        self._dummy: torch.Tensor | None = None
        prefixes = getattr(decode, "_attn_prefixes", None) or []
        self._target_layer: str | None = prefixes[0] if prefixes else None

    # -- requests ---------------------------------------------------------------
    def add_request(self, req_index: int, params: Any) -> None:
        problem = sampling_problem(params, self.vocab_size)
        self.problems[int(req_index)] = problem
        self._new.add(int(req_index))
        if problem:
            self._note(f"vLLM samples requests with {problem}")

    def apply_staged_writes(self) -> None:
        """After the sampler's own `add_request` (which drew the seed and set
        its flags): what the sampler flagged for each new request
        (`sampler_problem`), and a new request's sampling words to the device,
        in stream order."""
        new, self._new = self._new, set()
        sampler = self.sampler
        if sampler is None:
            return
        for slot in sorted(new):
            if self.problems.get(slot):
                continue
            problem = sampler_problem(sampler, slot)
            if problem:
                self.problems[slot] = problem
                self._note(f"vLLM samples requests with {problem}")
        if SLOT not in new:
            return
        states = sampler.sampling_states
        self.decode.write_sampling(
            sampling_words(
                float(states.temperature.np[SLOT]),
                float(states.top_p.np[SLOT]),
                int(states.seeds.np[SLOT]),
                self.synthetic,
            )
        )

    # -- sampler ---------------------------------------------------------------
    def custom_sampler(
        self, sampler: Any, vllm_config: VllmConfig, device: torch.device
    ) -> tuple[Any, Any]:
        """`(sampler, rejection_sampler)` for `ModelState.custom_sampler`."""
        self.sampler = sampler
        self.refusal = sampler_refusal(sampler)
        if self.refusal:
            logger.warning(
                "MiniMax-M3.1 W16 verify: vLLM samples every W16 step: the "
                "deployment's sampler has %s.",
                self.refusal,
            )
        return sampler, make_rejection_sampler(
            self, sampler, vllm_config.speculative_config, device
        )

    # -- steps -----------------------------------------------------------------
    def begin_step(
        self,
        input_batch: Any,
        cudagraph_mode: Any,
        attn_groups: Any,
        for_capture: bool,
    ) -> None:
        """Decide, before the target's forward, whether the verify serves this
        step (`pending`), and count it: every FULL replay of the target (a W16
        step; captures and other forwards are not counted) is served or left
        to vLLM for a reason. Calls for the drafter's attention leave it
        alone."""
        if not self._is_target(attn_groups):
            return
        self.pending = False
        if for_capture or cudagraph_mode != CUDAGraphMode.FULL:
            return
        # Every earlier step is complete here (served or not): its line first.
        self._maybe_report()
        self.steps += 1
        problem = self._step_problem(input_batch)
        if problem:
            self.fallbacks[problem] += 1
            self._note(f"vLLM samples steps with {problem}")
            return
        self.pending = True

    def _step_problem(self, input_batch: Any) -> str:
        """Why the verify cannot serve this FULL W16 step ("" when it can)."""
        if self.refusal:
            return self.refusal
        if not self.decode.verify_captured:
            return "a W16 graph captured without the verify"
        reqs, tokens = int(input_batch.num_reqs), int(input_batch.num_tokens)
        drafts = int(input_batch.num_draft_tokens)
        if (
            reqs != 1
            or tokens != ROWS
            or int(input_batch.num_tokens_after_padding) != ROWS
            or drafts != ROWS - 1
        ):
            return f"a {reqs}-request batch of {tokens} tokens and {drafts} drafts"
        if getattr(input_batch, "has_prefill", False):
            # A request's last prompt token padded with placeholder drafts (MRV2
            # runs it as a decode): vLLM rejects every placeholder
            # (`gather_draft_sampled` sets them to -1), the in-graph commit would
            # judge the zeroed draft rows as drafts.
            return "a step that starts in the prompt (placeholder drafts)"
        if getattr(input_batch, "has_structured_output_reqs", False):
            return "structured output"
        slot = int(input_batch.idx_mapping_np[0])
        if slot != SLOT:
            return f"slot {slot}"
        problem = self.problems.get(slot, "an unknown request")
        if problem:
            return problem
        sampler = self.sampler
        if (
            not self.synthetic
            and sampler is not None
            and float(sampler.sampling_states.temperature.np[slot]) != 0.0
        ):
            return "temperature > 0 under real verification"
        return ""

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """For a served step: a dummy in place of the LM head's logits (the
        rejection sampler returns the W16 result without reading them)."""
        if not self.pending:
            return None
        rows = int(hidden_states.shape[0])
        dummy = self._dummy
        if (
            dummy is None
            or dummy.shape[0] < rows
            or dummy.device != hidden_states.device
        ):
            dummy = self._dummy = torch.empty(
                max(rows, ROWS),
                self.vocab_size,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
        return dummy[:rows]

    def take(self, input_batch: Any) -> Any:
        """The served step's SamplerOutput (a copy of the graph's packed words,
        which the next replay overwrites while the output is still being
        copied to the host), or None for a step vLLM samples."""
        if not self.pending:
            return None
        self.pending = False
        from vllm.v1.worker.gpu.sample.output import SamplerOutput

        sampled, num_sampled, num_rejected = unpack(
            self.decode.verify_outputs().clone()
        )
        self.served += 1
        if self.served == 1:
            logger.info(
                "MiniMax-M3.1 W16 verify served its first step: the LM head, token "
                "sampler and cycle commit ran in the W16 graph (%s acceptance).",
                "synthetic" if self.synthetic else "real",
            )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    # -- the served share -------------------------------------------------------
    def report(self) -> None:
        """Log this rank's cumulative `STEPS_LINE` now."""
        self._reported = self.steps
        share = 100.0 * self.served / self.steps if self.steps else 0.0
        logger.info(STEPS_LINE, self.served, self.steps, share, self._fallback_text())

    def _maybe_report(self) -> None:
        if self.steps == self._reported:
            return
        now = self._clock()
        if now < self._report_at:
            return
        self._report_at = now + REPORT_S
        self.report()

    def _fallback_text(self, most: int = 4) -> str:
        if not self.fallbacks:
            return "none"
        common = self.fallbacks.most_common(most)
        text = ", ".join(f"{count} x {why}" for why, count in common)
        rest = len(self.fallbacks) - len(common)
        return f"{text} and {rest} more reasons" if rest > 0 else text

    # -- helpers -----------------------------------------------------------------
    def _is_target(self, attn_groups: Any) -> bool:
        layer = self._target_layer
        if layer is None:
            return True
        for groups in attn_groups or ():
            for group in groups:
                if layer in getattr(group, "layer_names", ()):
                    return True
        return False

    def _note(self, text: str) -> None:
        if text not in self._logged:
            self._logged.add(text)
            logger.info("MiniMax-M3.1 W16 verify: %s.", text)


def make_rejection_sampler(
    hooks: W16VerifyHooks, sampler: Any, spec_config: Any, device: torch.device
) -> Any:
    """A vLLM `RejectionSampler` whose call returns the W16 result for the
    steps the verify serves (`hooks.take`) and verifies every other step as
    vLLM does."""
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    class W16VerifyRejectionSampler(RejectionSampler):
        def __call__(self, logits, input_batch, draft_logits=None):
            output = hooks.take(input_batch)
            if output is not None:
                return output
            return super().__call__(logits, input_batch, draft_logits)

    return W16VerifyRejectionSampler(sampler, spec_config, device)


__all__ = [
    "BUILTIN_PROCESSORS",
    "REPORT_S",
    "SLOT",
    "STEPS_LINE",
    "W16VerifyHooks",
    "deployment_problem",
    "make_rejection_sampler",
    "sampler_problem",
    "sampler_refusal",
    "sampling_problem",
]
