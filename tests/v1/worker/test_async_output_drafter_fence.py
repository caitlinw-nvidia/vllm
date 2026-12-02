# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`AsyncOutput.wait_for_stream` keeps a step's output from becoming ready
before the work queued on the main stream after the output copies (the
drafter's KV writes) completes."""

import dataclasses

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA streams"
)

# About a second of GPU time: long enough to observe, short enough for CI.
_DRAFTER_CYCLES = 2_000_000_000


def _async_output(main_stream: torch.cuda.Stream) -> AsyncOutput:
    sampled = torch.tensor([[5], [7]], dtype=torch.int64, device="cuda")
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    fields = {f.name for f in dataclasses.fields(SamplerOutput)}
    kwargs: dict = {name: None for name in fields}
    kwargs.update(
        sampled_token_ids=sampled,
        num_sampled=num_sampled,
        num_rejected=torch.zeros_like(num_sampled),
    )
    return AsyncOutput(
        ModelRunnerOutput(req_ids=["a", "b"]),
        SamplerOutput(**kwargs),
        num_sampled,
        main_stream=main_stream,
        copy_stream=torch.cuda.Stream(),
        check_ep_fault=False,
        pending_aux_output=None,
    )


def test_output_without_fence_is_ready_before_the_drafter_finishes():
    """The race being fixed: the copy event does not cover drafter work."""
    main_stream = torch.cuda.current_stream()
    out = _async_output(main_stream)
    torch.cuda._sleep(_DRAFTER_CYCLES)  # the drafter's KV writes
    out.copy_event.synchronize()
    assert not main_stream.query()
    main_stream.synchronize()


def test_wait_for_stream_delays_output_until_the_drafter_finishes():
    main_stream = torch.cuda.current_stream()
    out = _async_output(main_stream)
    torch.cuda._sleep(_DRAFTER_CYCLES)  # the drafter's KV writes
    out.wait_for_stream(main_stream)
    assert not out.copy_event.query()
    out.copy_event.synchronize()
    # The output became ready only once the drafter's work had completed.
    assert main_stream.query()
    assert out.get_output().sampled_token_ids == [[5], [7]]
