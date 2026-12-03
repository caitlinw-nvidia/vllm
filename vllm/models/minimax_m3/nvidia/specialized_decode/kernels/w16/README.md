# W16 (TP16) decode kernels of MiniMax-M3.1, as NVRTC sources

The kernels that the W16 executor (`runtime/w16_decode.py`) launches at TP16 on four GB300 trays: NVIDIA's low-latency
MiniMax-M3 TP16 decode kernels for MiniMax-M3.1-Flash FP4, as CUDA C++ that NVRTC compiles on its own (no Cake, no
nvcc, no separate build system), and vLLM's own step kernels (`step/`).

- Source: the reference build of these kernels, with the DSpark K = 3 draft, the MSA cache rule, attention `s3a` and
  the MoE `ffn` with the per-row `split_q` router; ranks 0-15, one decode slot, 4 verify rows per step.
  `kernels.json` records the reference and Cake revisions (`source`) and, for each build, its file, shape defines,
  compile options, entries, kernel symbols, launch configuration and how it was verified (`verification`).
- Only the original low-context decode graph is ported: its AF-SP4 graph (the sharded index scan it switches to above
  196,608 keys) and its DSpark draft kernels are not; vLLM's DSpark drafter runs after the step.
- The step has no separate GQA-decode or index-select launch: MSA's attention-back kernels select and attend inside.

## Layout

| Folder | Kernels | Original compiler |
| --- | --- | --- |
| `attention/` | `front_msa_vllm_ik`, `back_vllm_kv`, `back_route_vllm_kv`: the MSA attention front and back (select and attend; the routed back adds the router records) on vLLM's paged NVFP4 caches | Cake |
| `comm/` | `receive`, `receive_route` (receive the cross-GPU exchange; the second for the per-row MoE routing) | Cake |
| `moe/` | `experts` (MoE FFN with the per-row router) | Cake |
| `gemv/` | `mxfp8_gemv` (the dense MLP's two shapes, n1536 x k6144 and n6144 x k768; its device primitives in `mx.h`) | nvcc |
| `allreduce/` | `lamport` (Lamport all-reduce with Gemma norm) | nvcc |
| `mlp/` | `swiglu_oai` | nvcc |
| `lm_head/` | `lm_head` (the in-graph verify's LM head) | nvcc |
| `sampler/` | `token_sampler` (the in-graph verify's top-p sampler) | Cake |
| `control/` | `cycle_control` (the in-graph verify's commit; vLLM's sampling random numbers in `vllm_random.h`) | nvcc |
| `step/` | vLLM's own: `step_start` and `input_norm` (the head of every step), `verify` (the in-graph verify's glue) | - |
| `_lamport.h`, `_gemma_norm.h` | device headers shared across folders: Lamport mailbox primitives and the cluster Gemma RMSNorm | |
| `shim/` | NVRTC shims: `<cstdint>`, `<stdint.h>`, `<stdlib.h>` and `nvrtc_prelude.h` (`INFINITY`, `NAN`) | |

A hand-written kernel's `.cu` is the original kernel source with its `#include` lines pointing at this folder's
headers, and comments that referred to the original build reworded (the compiled code is unchanged); the build's
shape `#define`s are in `kernels.json` and go in front of it. `kernels.json` records the hash of that text
(`source_sha256`, checked by `nvrtc.py`) and of the source the reference build compiled (`reference_source_sha256`). A
Cake kernel's `.cu` is the complete generated source. The `step/` builds are vLLM's, defined in `step/host.py` and
`step/verify.py` rather than `kernels.json`. Each folder's `host.py` prepares the launches of its kernels in Python
(`kernels.json` names each build's `family` and `reference_build_id`).

## Compiling

`nvrtc.py` is the loader: `builds()` lists the `kernels.json` builds, `compile_build` compiles one with NVRTC,
`matches_served` checks it against the cubin the reference build loaded, `load_function` loads it through the CUDA
driver. The builds need NVRTC 13.4 or newer (`MIN_NVRTC_VERSION`): the `vllm_ik` front's index scan converts NVFP4
with PTX `mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4` (SASS QMUL4), and NVRTC 13.1's ptxas rejects the backs' `cvt` forms.
Before the executor's build compiles, `select_nvrtc` chooses the NVRTC every compile loads: the library
`VLLM_W16_NVRTC_LIB` names, else the one `cuda.bindings` loads or, when that one is older (it takes the NVRTC of
PyTorch's CUDA wheels first), the CUDA toolkit's `lib64/libnvrtc.so.13` (`CUDA_HOME`, `CUDA_PATH` or
`/usr/local/cuda`, the toolkit whose headers the builds include).

- Cake kernels: `-std=c++17 -default-device --device-int128`, the CUDA include paths, and the kernel's own Cake options
  (`--fmad=false` for the two comm receive kernels; without it NVRTC fuses their multiply-adds, which changes rounding).
- Hand-written kernels: `-std=c++17 -default-device`, `-I shim --pre-include=shim/nvrtc_prelude.h`, this
  folder as the include root, the CUDA include paths. NVRTC has no host C library, so the shims supply what nvcc
  takes from it; `-default-device` lets `cuda.h`'s host declarations parse (Cake uses the same flag).

## Verification

- The builds the reference build served, compiled from these sources with NVRTC 13.4, against the cubins it loaded:
  `cake_exact` (byte-identical cubin) for the Cake kernels, `hand_sass` (the same SASS; the ELF bytes differ only by
  nvcc's line tables) for the hand-written ones.
- The three paged attention builds are the original MSA attention with its K/V cache, and in the front its index
  keys, in vLLM's paged NVFP4 planes (`u8 [blocks, 2, 128, 72]` and `u8 [blocks, 128, 72]`, read through the
  request's int32 block-table row) instead of its contiguous E4M3 caches. On one GB300 they were bit-identical to the
  original E4M3 builds on the same inputs under shuffled block tables. Their entries record the build
  (`reference_build`) instead of a served cubin.
- The single-GPU non-attention launchers (the MXFP8 GEMV, SwiGLU-OAI, the LM head's logits, the per-row MoE) gave
  outputs bit-identical to the reference build's launches of the same kernels on the same inputs.
- End to end, the W16 executor ran on four GB300 trays and passed correctness checks against the stock TP16 decode:
  GSM8K (1,319 questions) 0.9697 strict match, and DSpark acceptance under real verification within 3% of the stock
  decode's.
