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
`for b in builds(): matches_served(b, compile_build(b))` over the builds that carry a `served_device_sha256` (the 24
served ones; CUDA 13.4 NVRTC, `sm_103a`). The three `attention/back*` builds need a newer NVRTC than 13.1 (13.1's ptxas rejects their `cvt` forms); byte equality with the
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

## Paged NVFP4 attention builds

`kernels.json` also lists seven attention builds that the official did not launch, from μLLM `7e621a1493` (Cake
`d6054ce9a289`): the MSA attention with its K/V cache in vLLM's paged NVFP4 plane (`u8 [blocks, 2, 128, 72]`, read
through the request's int32 block-table row `kv_table`) instead of the contiguous E4M3 cache, and in the two `vllm_ik`
fronts the index keys too (`u8 [blocks, 128, 72]` through `ik_table`). Each is its served twin plus the paged operands;
`attention/host.py` launches them.

| Build | μLLM entry | Served twin |
| --- | --- | --- |
| `front_msa_vllm_kv`, `front_msa_vllm_ik` | `mm3c.att_front_s3a_msa_vllm_kv` / `_vllm_ik` | `front_msa` |
| `front_msa_sp4_vllm_kv`, `front_msa_sp4_vllm_ik` | `mm3c.att_front_s3a_sp4_msa_vllm_kv` / `_vllm_ik` | `front_msa_sp4` |
| `back_vllm_kv` | `mm3c.katt_b_publish` | `back` |
| `back_route_vllm_kv` | `mm3c.katt_b_publish_route_otag` | `back_route` |
| `back_route_gather_vllm_kv` | `mm3c.katt_b_publish_route_gather` | `back_route_gather` |

On one GB300, μLLM's paged parity tests (evidence E6229: back oci 2468851, front oci 2473193) found the five lo builds
(`front_msa_vllm_kv`, `front_msa_vllm_ik` and the three backs) bit-identical to their served twins on the same inputs
under shuffled block tables; these files' generated sources are the tested builds'. The two sp4 fronts were not tested
as builds: their sharded index scan ran in the lo builds' modulus-4 cases, and their tray exchange over paged index
pages awaits a multi-tray test. Each entry's `verification` says which. The `vllm_*` builds' launch code
(`attention/host.py`) is not yet GPU-tested. Their entries record μLLM's build (`mullm_build`: commit, factory
arguments, the cubin μLLM built) instead of a served cubin, so the served-cubin check above applies to the 24 served
builds only. The two `vllm_ik` builds need NVRTC or NVCC 13.4 or newer: their index scan converts NVFP4 with PTX
`mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4` (SASS QMUL4), and μLLM compiled them with NVCC 13.4. On CPU, NVRTC 13.4 with
`nvrtc.py`'s options rebuilds the five others byte for byte and the two `vllm_ik` builds with the same SASS as μLLM's
cubins (`cpu_rebuild`); NVRTC 13.1 rejects the `vllm_ik` builds.

## Status in the specialized decode

At TP16 these kernels run through the W16 executor, `runtime/w16_decode.py` (`W16Decode`), which the specialized decode
selects with `DecodeConfig.w16` (the TP16 requirements are in `unsupported()`, the package's `__init__.py`; see its
`AGENTS.md`). The executor is being added: inside the FULL CUDA graph of a one-request decode step of 4 rows (DSpark
K = 3) it launches the 60 layers' kernels in `launch_order.json`'s `decode` order without the control, sampler, DSpark
and LM-head kernels, on the paged builds `front_msa_vllm_ik`, `back_vllm_kv` and `back_route_vllm_kv` (the lo graph, no
AF-SP4). vLLM's embedding, LM head, logits gather, rejection sampler and DSpark drafter stay its own. It builds on:

- Launch preparation, ports of μLLM's host code (below): `attention/host.py` (the paged fronts and backs),
  `comm/host.py` (the receives), `moe/host.py` (the per-row MoE FFN), `gemv/host.py` and `gemv/bf16_host.py` (the
  MXFP8 and BF16 GEMVs), `mlp/host.py` (SwiGLU-OAI), `allreduce/host.py` (the Lamport all-reduce with Gemma norm) and
  `lm_head/host.py`, over `_launch.py` (cubin load, `cuLaunchKernelEx` with clusters and PDL, TMA maps) and
  `_buffers.py` (every peer-memory slice and persistent word, allocated over a `_comm.PeerTransport`).
- Weight packers from the loaded vLLM layers (vLLM keeps its own copies): `attention/weights.py`, `moe/weights.py`,
  `gemv/weights.py` and `lm_head/weights.py`.
- vLLM's own step kernels (`step/`): the step start, which writes `control[0]` and advances the epoch (in μLLM the
  cycle commit and the token sampler do), and layer 0's input norm (μLLM's prologue without its token gather); and the
  operands no packer produces (`glue/weights.py`: the norm gains and the RoPE table).
- The NVRTC selection in `nvrtc.py`: before the build compiles, `select_nvrtc(MIN_NVRTC_VERSION)` chooses the library
  every compile loads and checks its version (13.4): the one the `W16_NVRTC_LIB` environment variable names (the
  deployment's knob; `use_nvrtc(path)` from Python), else the one `cuda.bindings` loads or, when that one is older (it
  takes the NVRTC of PyTorch's CUDA wheels first), the CUDA toolkit's `lib64/libnvrtc.so.13`, the toolkit whose headers
  the builds include.

GPU-verified, on one GB300:

- Five paged attention builds (`front_msa_vllm_kv`, `front_msa_vllm_ik` and the three backs): bit-identical to their
  served twins (above; evidence E6229).
- The single-GPU non-attention launchers: outputs bit-identical to μLLM's own launches of the same kernels on the same
  inputs, 8 of 8 (the four MXFP8 GEMV shapes, the BF16 GEMV, SwiGLU-OAI, the LM head's logits, the per-row MoE).

Not verified yet:

- `attention/host.py`'s launches (checked against μLLM's argument lists on CPU only), the cross-GPU launches
  (`comm/host.py`, `allreduce/host.py`, the backs' publish) over the TP16 transport (symmetric memory across the four
  trays), the `step/` kernels, and the weight packers on the real checkpoint.
- The two sp4 fronts as builds, and `control/step_control` and `dspark/markov` (NVRTC's SASS differs from nvcc's); the
  executor uses none of them.
- The executor end to end, on any GPU. vLLM also refuses an NVFP4 KV cache at TP16 before the workers start (its NVFP4
  attention needs 16 query heads per KV head; TP16 has 4), so how prefill runs at TP16 is open.

μLLM's host launch preparation for these kernels (one `main.cpp` per build, written against μLLM's runtime and
tvm-ffi) is in the official's kernel cache and, as source, in mullm-dev at `7893c5d4ea` under
`examples/minimax-m31-flash-fp4/gb300/kernels/<family>/` (`kernels.json` names each build's μLLM family and build id).
The scripts that traced and verified this set (CPU replay of the official's prebuild, fresh rebuild, NVRTC and nvcc
comparisons) are kept with that work, outside vLLM.
