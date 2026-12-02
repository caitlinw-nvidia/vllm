# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused attention front of the low-batch decode: the front stage of vLLM
#66324's specialized decode (`front.py`, `front_kernel.py`, and the cache
formats it checks, `_dtypes.py`) with NVFP4 KV and index-K stores in its
epilogue. The peer transport, push exchange, target and MXFP8 weight modules it
uses are #66324's own (`nvidia/specialized_decode/kernels/`), imported as they
are; the rest of #66324's package is not used.
"""
