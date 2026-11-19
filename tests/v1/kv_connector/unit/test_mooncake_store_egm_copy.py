# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The batched device copy of VLLM_MOONCAKE_STORE_EGM_COALESCE: scatter and
gather between a staging buffer and scattered parts, byte for byte."""

import numpy as np
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.egm_copy import (
    WORDS,
    egm_copy,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"
)


def _random_bytes(n: int, seed: int, device) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n,), dtype=torch.uint8, generator=gen).to(device)


@pytest.mark.parametrize("ctas", [1, 3, 64])
@pytest.mark.parametrize("num_parts", [1, 2, 7, 130])
def test_scatter_then_gather_round_trips(ctas, num_parts):
    device = torch.device("cuda", torch.accelerator.current_device_index())
    rng = np.random.default_rng(num_parts)
    # Part lengths: multiples of 8 bytes, some longer than one kernel iteration.
    lens = rng.integers(1, 3 * WORDS, num_parts) * 8
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    stage = _random_bytes(int(lens.sum()), seed=num_parts, device=device)
    # The parts lie in another buffer, out of order and with gaps between them.
    gaps = rng.integers(0, 64, num_parts) * 8
    order = rng.permutation(num_parts)
    part_off = np.zeros(num_parts, dtype=np.int64)
    cursor = 0
    for i in order:
        cursor += int(gaps[i])
        part_off[i] = cursor
        cursor += int(lens[i])
    kv = torch.zeros(cursor + 64, dtype=torch.uint8, device=device)
    stream = torch.cuda.Stream(device=device)

    scatter = np.stack(
        [stage.data_ptr() + offs, kv.data_ptr() + part_off, lens]
    ).astype(np.int64)
    ev, d = egm_copy(scatter, device, stream, ctas)
    ev.synchronize()
    assert d is not None and d.shape[1] % 2 == 0
    for i in range(num_parts):
        a, n = int(part_off[i]), int(lens[i])
        assert torch.equal(kv[a : a + n], stage[offs[i] : offs[i] + n])
    # Bytes outside the parts are untouched.
    mask = torch.ones_like(kv, dtype=torch.bool)
    for i in range(num_parts):
        mask[int(part_off[i]) : int(part_off[i] + lens[i])] = False
    assert not kv[mask].any()

    back = torch.zeros_like(stage)
    gather = np.stack([kv.data_ptr() + part_off, back.data_ptr() + offs, lens]).astype(
        np.int64
    )
    ev, _ = egm_copy(gather, device, stream, ctas)
    ev.synchronize()
    assert torch.equal(back, stage)


def test_no_copies_still_records_an_event():
    device = torch.device("cuda", torch.accelerator.current_device_index())
    stream = torch.cuda.Stream(device=device)
    ev, d = egm_copy(np.zeros((3, 0), dtype=np.int64), device, stream, 64)
    ev.synchronize()
    assert d is None
