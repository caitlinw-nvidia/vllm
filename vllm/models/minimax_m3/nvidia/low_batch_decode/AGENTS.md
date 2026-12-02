# MiniMax-M3 low-batch decode (NVIDIA)

Kernels for small decode batches of MiniMax-M3.1-Flash on B200 and B300
(SM100 and SM103): for decode steps of 1-32 rows (up to four requests with the
seven-token DSpark draft), a low-batch sparse attention core (index scores,
top-k, sparse attention and o_proj, after the stock qkv projection and KV
insert) and a low-batch FFN half of the MoE layers.

## Builds

`moe.build_low_batch_ffn` builds the FFN of a MoE layer with processed weights
when the layer can take it (`moe.unsupported_reason`):
    - TRT-LLM-gen monolithic NVFP4 experts with per-token activations;
    - a FlashInfer MXFP8 shared expert;
    - the SwiGLU-OAI constants the kernels are compiled with.

`attention.build_low_batch_attention` builds none for a sparse attention layer
without 16 query heads on one KV head and one index head of 128, an NVFP4 KV
cache, 16 top-k blocks, unit KV global scales and a FlashInfer `cute-dsl` MXFP8
o_proj (it returns None); the layer keeps its stock modules.

## Structure

| Path | Contents |
| --- | --- |
| `attention/__init__.py` | `build_low_batch_attention`, `LowBatchAttention` (`accepts`, `run`), `prepare_step`, `MAX_ROWS` |
| `attention/indexer_cute.py` | The step's list of pages to score and each query row's record (`prepare_step`), and the index scores, one persistent launch a layer (TMA page copies) |
| `attention/sparse_cute.py` | Eight CTAs a row: top-15 (ranked by the CTA's 256 threads) + local page, attention over them; the row's last CTA merges and writes o_proj's MXFP8 input |
| `attention/o_proj.py` | o_proj on FlashInfer's low-latency MXFP8 GEMM, one tactic per 8-, 16- or 32-row tile |
| `attention/ptx.py` | NVFP4 decode (QMUL4), warp MMAs, loads and stores in PTX |
| `moe/__init__.py` | `build_low_batch_ffn`, `LowBatchFfn` (`accepts`, `run`), `unsupported_reason`, `MAX_ROWS` |
| `moe/front_cute.py` | Routing + per-token NVFP4 input + routing record in one launch, one build per width (8, 16, 32 rows) |
| `moe/gemm_cute.py` | Routed FC1 (SwiGLU-OAI epilogue, FC2's input quantized per token tile) and FC2 on persistent `tcgen05` NVFP4 GEMMs |
| `moe/shared_cute.py` | The MXFP8 shared expert: input quantization, split-K FC1, SwiGLU-OAI + MXFP8, FC2 on the same GEMM, up to four 8-row tiles |

The routing record (`build_record` and its helpers, the ready words), the
persistent GEMM skeleton (`RoutedExpertGemm`: `gather_b_warp`,
`signal_ready`, `ready_target`) and the front's widths (`width`)
are imported from the DeepSeek-V4.1 low-batch MoE
(`deepseek_v41/nvidia/specialized_decode/moe/`); `test_kernels.py` builds every
kernel against them, so a change there that breaks these fails it.
A `LowBatchFfn` is built per MoE layer once the weights are processed; it
compiles the kernels then, outside any CUDA graph capture, and binds the routed
and shared expert weights in place (no copies). A `LowBatchAttention` is built
the same way for a sparse attention layer whose impl takes the CUTLASS decode
(whose query is E4M3). The kernels compile once per process, the scratch
buffers are allocated then, and o_proj's weights are read in place. CUDA
graphs captured over them keep those weight addresses, so a weight reload
needs new captures. `attention/o_proj.py` builds FlashInfer's
`LowLatencyBlockscaledGemmKernel` from its module path with fixed tactics, so
a FlashInfer upgrade that moves or changes that class must update it.

## Paths

| Path | Rows |
| --- | --- |
| qkv projection, QK norm, RoPE and KV insert: stock | all |
| Index scores of every history page (E4M3 query, NVFP4 keys, max over the page) of the requests whose last query has more than 15 history pages, contexts up to 8192 pages (1M tokens) | 1-32, up to 32 requests of up to 8 queries |
| Per row the top-15 history pages (all of them when at most 15) and the local page, the causal attention over them (NVFP4 K/V, E4M3 query), the output quantized to MXFP8 as o_proj's input; padding requests (seq_len 0) write zeros | 1-32 |
| o_proj: FlashInfer's low-latency MXFP8 GEMM; its weight loads do not wait for the attention, its activation loads do. Past eight rows (its CTAs find room only as the attention's CTAs exit) each attention CTA prefetches a share of its weights into L2 once its page loads are done | 1-32 |
| Gate: stock `GateLinear` (FP32 logits) | all |
| Front: top-4 of `sigmoid(logit) + bias`, BF16 weights from the recovered scores, per-token NVFP4 of the input, routing record | 1-32 |
| Routed FC1 and FC2 on the record's work items; the last FC1 item of each token tile quantizes its BF16 output per token for FC2 | 1-32 |
| FC2 waits for the FC1 grid | 1-8 |
| FC2 starts on each token tile once FC1's items of it are counted (the record's ready words) | 9-32 |
| Shared expert on the aux stream, joined before `run` returns: MXFP8 input, FC1 split over K into 12 slices (144 work items per 8-row tile), BF16 gate_up and SwiGLU-OAI to MXFP8 `h`, FC2 | 1-32 |
| Top-k finalize, all-reduce, next input norm: the fused boundary kernel | up to 32 |
