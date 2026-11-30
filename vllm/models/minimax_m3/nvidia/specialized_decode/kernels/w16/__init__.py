# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP16 ("W16") decode kernels of MiniMax-M3.1-Flash on GB300, as NVRTC sources.

The 24 kernel builds that μLLM's W16 decode (TP16 over four GB300 trays) launched
for its MiniMax-M3.1-Flash c16 official, as CUDA C++ compiled with NVRTC at
warm-up (`nvrtc.py`): no nvcc, no CMake, nothing added to `setup.py` beyond
package data. `README.md` describes the sources and how they were verified.

Status: sources and loader only. No stage adapter uses them yet, and
`SUPPORTED_TP_SIZES` does not include 16; the executor never reaches them.
"""
