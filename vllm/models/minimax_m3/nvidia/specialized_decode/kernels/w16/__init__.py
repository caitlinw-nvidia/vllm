# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP16 ("W16") decode kernels of MiniMax-M3.1-Flash on GB300, as NVRTC sources.

The kernels the W16 executor (`runtime/w16_decode.py`, `DecodeConfig.w16`)
launches: NVIDIA's low-latency MiniMax-M3 TP16 decode kernels (four GB300
trays), their attention on vLLM's paged NVFP4 caches, and vLLM's own step kernels
(`step/`), as CUDA C++ compiled with NVRTC at warm-up (`nvrtc.py`): no nvcc,
no CMake, nothing added to `setup.py` beyond package data. The folders'
`host.py` modules prepare the launches (`_launch.py`; `_buffers.py` holds the
peer-memory and persistent state) and their `weights.py` modules pack the
operands from the loaded vLLM layers. `README.md` describes the sources and
how they were verified.
"""
