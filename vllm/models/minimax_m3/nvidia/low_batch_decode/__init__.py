# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 low-batch decode on NVIDIA Blackwell GPUs (SM100 and SM103).

Kernels for decode steps of 1-32 rows (up to four requests with the
seven-token DSpark draft, whose verify steps are 8 rows a request): the
low-batch sparse attention core after the KV insert (`attention/`) and the
low-batch FFN half of the MoE layers (`moe/`).
"""

# One TP4 rank of MiniMax-M3.1-Flash: what the low-batch FFN's kernels are
# compiled for.
HIDDEN = 6144
EXPERTS = 128
TOP_K = 4
INTERMEDIATE_PER_RANK = 768
