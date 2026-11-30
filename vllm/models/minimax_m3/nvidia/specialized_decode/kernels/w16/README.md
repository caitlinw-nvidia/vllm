# μLLM W16 (TP16) decode kernels of the MiniMax-M3.1 GB300 c16 official, as NVRTC sources

Every kernel that μLLM's W16 decode server launched for its MiniMax-M3.1-Flash FP4 AgentX **c16** official on GB300
(16 GPUs: TP16 decode on four trays, oci-jhb 1731903, P90 1,140.1 tok/s/user, 6,969.2 tok/s/GPU), as CUDA C++ that
NVRTC compiles on its own: no Cake, no nvcc, no μLLM build system.

- Source: μLLM `7893c5d4ea63031fe06342304d6ea68d3cd67ddd` (the official's build), Cake `d6054ce9a289`.
- Served form: decode with the DSpark K = 3 draft, synthetic acceptance, full sampling, MSA cache rule, attention
  `s3a`, MoE `ffn` with the per-row `split_q` router, AF-SP4 above 196,608 keys; ranks 0-15, one decode slot,
  4 verify rows per step. Concurrency does not change the kernel set (the c1-c16 W16 officials share it).
- 24 kernel builds from 21 `.cu` files, one folder per kind of kernel. `kernels.json` lists each build with its file,
  shape defines, compile options, entries, kernel symbols, ranks, launch configuration, served cubin SHA-256 and
  verification. The served step has no separate GQA-decode or index-select launch: MSA's attention-back kernels
  select and attend inside.

## Layout

| Folder | Kernels | Compiler in μLLM |
| --- | --- | --- |
| `attention/` | `front_msa`, `front_msa_sp4` (the AF-SP4 variant, above 196,608 keys), `back`, `back_route`, `back_route_gather` (MSA attention back: select and attend; the variants add routing and gather) | Cake |
| `comm/` | `receive`, `receive_route` (receive the cross-GPU exchange; the second for the per-row MoE routing) | Cake |
| `moe/` | `experts` (MoE FFN with the per-row router) | Cake |
| `gemv/` | `mxfp8_gemv` (one source, four shapes: n768/n1280/n1536 x k6144, n6144 x k768; its device primitives in `mx.h`), `bf16_gemv` (n384 x k30720) | nvcc |
| `allreduce/` | `lamport` (Lamport all-reduce with Gemma norm) | nvcc |
| `mlp/` | `swiglu_oai` | nvcc |
| `lm_head/` | `lm_head` | nvcc |
| `sampler/` | `token_sampler` | Cake |
| `dspark/` | `attention`, `kv`, `glue`, `markov` (nvcc), `proj_tc` (Cake): the DSpark K = 3 draft | both |
| `control/` | `cycle_control` (cycle commit, draft tail; vLLM's sampling random numbers in `vllm_random.h`), `step_control` (step prologue) | nvcc |
| `_lamport.h`, `_gemma_norm.h` | device headers shared across folders: Lamport mailbox primitives (`allreduce`, `lm_head`, `dspark`, `control`) and the cluster Gemma RMSNorm (`allreduce`, `dspark/glue`, `control/step_control`) | |
| `shim/` | NVRTC shims: `<cstdint>`, `<stdint.h>`, `<stdlib.h>` and `mullm_nvrtc_prelude.h` (`INFINITY`, `NAN`) | |

A hand-written kernel's `.cu` is μLLM's `kernel.cu` with its `#include` lines pointing at this folder's headers; the
build's shape `#define`s are in `kernels.json` and go in front of it. `kernels.json` records the hash of that text
(`source_sha256`, checked by `nvrtc.py`) and of the source μLLM compiled (`mullm_source_sha256`). A Cake kernel's `.cu` is the complete
generated source. `kernels.json` keeps μLLM's own family and build id for each build (`mullm_family`,
`mullm_build_id`) and its artifact record.

`nvrtc.py` is the loader: `builds()` lists them, `compile_build` compiles one with NVRTC, `matches_served` checks it
against the served cubin, `load_function` loads it through the CUDA driver.

Compile all of them, and check each against the served cubin, with
`for b in builds(): matches_served(b, compile_build(b))` (CUDA 13.4 NVRTC, `sm_103a`). The three `attention/back*` builds need a newer NVRTC than 13.1 (13.1's ptxas rejects their `cvt` forms); byte equality with the
served cubins needs 13.4, the official's toolkit.

- Cake kernels: `-std=c++17 -default-device --device-int128`, the CUDA include paths, and the kernel's own Cake options
  (`--fmad=false` for the two comm receive kernels; without it NVRTC fuses their multiply-adds, which changes rounding).
- Hand-written kernels: `-std=c++17 -default-device`, `-I shim --pre-include=shim/mullm_nvrtc_prelude.h`, this
  folder as the include root, the CUDA include paths. NVRTC has no host C library, so the shims supply what nvcc
  takes from it; `-default-device` lets `cuda.h`'s host declarations parse (Cake uses the same flag).

## Verification (CPU only, NVRTC 13.4)

The kernel set comes from replaying the official's own prebuild (μLLM's kit for that build) on CPU, cache-only against
the official's kernel pack, with every graph lowering traced: 32 decode graphs and 16 DSpark first-block graphs over
ranks 0-15, 24 distinct kernel builds. A fresh rebuild of the same form from source then captured each kernel's exact
source. Each NVRTC build is compared with the cubin the official loaded:

| Verification | Kernels | Meaning |
| --- | --- | --- |
| `cake_exact` | 9 | byte-identical cubin |
| `cake_regalloc` | 1 (`dspark/proj_tc`) | same source in three independent Cake runs; NVRTC 13.4's output for it varies from run to run in register assignment only, and the served cubin equals NVRTC's output with register numbers normalized |
| `hand_sass` | 12 | same SASS as the served nvcc cubin (ELF bytes differ only by nvcc's line tables) |
| `hand_codegen` | 2 (`dspark/markov`, `control/step_control`) | NVRTC's SASS differs from nvcc's, deterministically (nvcc reproduces the served cubin; the shims and `-default-device` do not cause it). `step_control`: one instruction form; `dspark_markov`: 48 more instructions. Needs a GPU parity check, or nvcc for these two |

## Status in the specialized decode

Sources and loader only: no stage adapter uses them, `SUPPORTED_TP_SIZES` does not include 16, and nothing in the
executor reaches them. Still to come, in the layout of the TP4 kernels beside this folder (`kernels/moe/`,
`kernels/o_proj/`): a `host.py` per kernel folder for the per-step arguments (in place of μLLM's host launch preparation, see below), a
`weights.py`
for the weight layouts, the KV cache format, peer and Lamport buffers in `KernelContext`, TP16 stage adapters
registered in `kernels/__init__.py`, and the W16 launch order in the executor's layer loop.

μLLM's host launch preparation for these kernels (one `main.cpp` per build, written against μLLM's runtime and
tvm-ffi) is in the official's kernel cache and, as source, in mullm-dev at `7893c5d4ea` under
`examples/minimax-m31-flash-fp4/gb300/kernels/<family>/` (`kernels.json` names each build's μLLM family and build id).
The scripts that traced and verified this set (CPU replay of the official's prebuild, fresh rebuild, NVRTC and nvcc
comparisons) are kept with that work, outside vLLM.
