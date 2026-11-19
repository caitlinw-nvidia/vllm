# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The batched device copy behind VLLM_MOONCAKE_STORE_EGM_COALESCE
(egm_coalesce.py): one launch scatters a staging slot's object to a key's
parts in the KV cache (a store get) or gathers the parts into the slot (a
store put)."""

from __future__ import annotations

import numpy as np
import torch

from vllm.triton_utils import tl, triton

# 8-byte words per kernel iteration (16 KiB).
WORDS = 2048


@triton.jit(do_not_specialize=["n_jobs"])
def _egm_copy_kernel(
    src_addrs,
    dst_addrs,
    sizes,
    n_jobs,
    WORDS: tl.constexpr,  # type: ignore[name-defined]
):
    """Job i copies sizes[i] bytes (a multiple of 8) from src_addrs[i] to
    dst_addrs[i]; persistent programs stride over the jobs. Same structure as
    vllm/v1/kv_offload/cpu/swap_blocks_triton.py::_swap_blocks_kernel."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offsets = tl.arange(0, WORDS)
    job = pid
    while job < n_jobs:
        src = tl.load(src_addrs + job).to(tl.pointer_type(tl.int64))
        dst = tl.load(dst_addrs + job).to(tl.pointer_type(tl.int64))
        words = tl.load(sizes + job) // 8
        for start in range(0, words, WORDS):
            idx = start + offsets
            mask = idx < words
            data = tl.load(src + idx, mask=mask, other=0)
            tl.store(dst + idx, data, mask=mask)
        job += num_progs


def egm_copy(
    desc: np.ndarray,
    device: torch.device,
    stream: torch.cuda.Stream,
    ctas: int,
) -> tuple[torch.cuda.Event, torch.Tensor | None]:
    """Run the copies `desc` (int64 [3, n]: src, dst, len; every address and
    length a multiple of 8 bytes) on `stream`; the event marks their end. The
    descriptor tensor is returned so the caller keeps it alive until the event.
    Rows are padded to an even length so every row starts 16-byte aligned and
    the kernel keeps one specialization."""
    d = None
    with torch.accelerator.device_index(device.index), torch.cuda.stream(stream):
        n = int(desc.shape[1])
        if n:
            host = np.zeros((3, n + (n & 1)), dtype=np.int64)
            host[:, :n] = desc
            d = torch.from_numpy(host).to(device)
            _egm_copy_kernel[(min(n, ctas),)](
                d[0], d[1], d[2], n, WORDS=WORDS, num_warps=8
            )
        ev = torch.cuda.Event()
        ev.record(stream)
    return ev, d
