# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP16 ("W16") decode kernels of MiniMax-M3.1-Flash on GB300, as NVRTC sources.

The 24 kernel builds that μLLM's W16 decode (TP16 over four GB300 trays) launched
for its MiniMax-M3.1-Flash c16 official, plus 7 attention builds on vLLM's paged
NVFP4 caches, as CUDA C++ compiled with NVRTC at warm-up (`nvrtc.py`): no nvcc,
no CMake, nothing added to `setup.py` beyond package data. The folders'
`host.py` modules prepare the launches (`_launch.py`; `_buffers.py` holds the
peer-memory and persistent state) and their `weights.py` modules pack the
operands from the loaded vLLM layers. `README.md` describes the sources, how
they were verified and their status.

Status: at TP16 (`DecodeConfig.w16`) the W16 executor (`runtime/w16_decode.py`)
launches them for one-request FULL-graph decode steps; it has not run on a GPU
yet. Five of the paged attention builds and the single-GPU non-attention
launchers are GPU-verified against μLLM (`README.md`).
"""
