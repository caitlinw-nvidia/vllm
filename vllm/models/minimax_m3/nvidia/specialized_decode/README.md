# MiniMax-M3.1 specialized decode (NVIDIA)

An opt-in decode path for small decode batches of MiniMax-M3.1-Flash on
Blackwell. FULL-graph decode steps run a decode executor over vLLM's loaded
weights and caches instead of the stock layers; prefill, mixed batches and
every other step run the stock forward. The executor depends on the tensor
parallel size:

- TP4 (B200/GB200 or B300/GB300): CuTe DSL kernels, compiled at startup, for
  decode steps of up to 64 rows (8 requests of 1 + K rows for K DSpark draft
  tokens).
- TP16 (four GB300 trays, the "W16" executor): NVIDIA's low-latency
  MiniMax-M3 TP16 decode kernels,
  compiled with NVRTC at startup, for decode steps of one request with 3
  DSpark draft tokens. It also verifies the drafts inside the CUDA graph (see
  below).

## Enabling

```bash
--additional-config '{"decode_backend": "latency_specialized"}'
```

The default, `decode_backend=auto`, runs vLLM's decode. With the switch on,
every rank raises at startup if the deployment misses a requirement below, and
the error names each one.

## Supported deployments

Both executors need async scheduling; tensor parallelism over the whole world
(no pipeline, data, expert or context parallelism, no micro-batching); the
MiniMax-M3.1 checkpoint format (MXFP8 attention and dense linears, NVFP4 routed
experts) on the default MoE backend; FULL CUDA graphs for decode batches only
(`FULL_AND_PIECEWISE` or `FULL_DECODE_ONLY`); `--block-size 128`; no stock
`torch.compile` of the model, sleep mode, LoRA or batch invariance; and no KV
transfer other than CPU KV offload (`SimpleCPUOffloadConnector`).

TP4:

- B200/GB200 (SM100) or B300/GB300 (SM103);
- no speculative decoding, or DSpark with at most 7 draft tokens, without
  adaptive verification;
- fp8 KV and index-K caches (`--kv-cache-dtype fp8`,
  `--attention-config '{"indexer_kv_dtype": "fp8"}'`), without indexer context
  parallelism;
- at least one CUDA graph capture size of at most 8 requests' rows;
- a max model length of at most 1,048,576 tokens.

TP16:

- B300/GB300 (SM103), four trays of four GPUs;
- DSpark with exactly 3 draft tokens, without adaptive verification;
- NVFP4 KV and index-K caches (`--kv-cache-dtype nvfp4`,
  `--attention-config '{"indexer_kv_dtype": "nvfp4"}'`), without indexer
  context parallelism;
- capture size 4, a FULL decode graph of one request
  (`decode_cudagraph_capture_request_sizes`, if set, includes 1);
- `--num-gpu-blocks-override` of at most 116,508 (a layer's cache plane holds
  the whole per-rank pool, which the kernels address with 32-bit offsets);
- a max model length of at most 1,052,672 tokens;
- the per-layer-contiguous KV cache layout (`VLLM_KV_CACHE_LAYOUT` unset,
  `LBHNC` or `HND`);
- `VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=1`: a TP16 rank holds 4 query heads
  per KV head, and the stock NVFP4 attention, which runs prefill and every
  step the executor does not, serves them only with its query zero-padded (to
  16 heads per KV head in prefill, 8 in decode). Without it, the config check
  refuses an NVFP4 KV cache at TP16 before the executor is reached (the
  deployment check lists it too);
- NVRTC 13.4 or newer: the library `VLLM_W16_NVRTC_LIB` names, else the one
  `cuda.bindings` loads or, when that one is older, the CUDA toolkit's
  (`CUDA_HOME`, `CUDA_PATH` or `/usr/local/cuda`). Without one, the executor
  stays off on every rank (logged) and the stock decode runs.

The TP16 in-graph verify runs the original LM head, top-p sampler and acceptance at
the end of the step, in place of vLLM's LM head, sampler and rejection
sampler. It needs `--max-num-seqs 1` and standard, block or synthetic
rejection sampling, and no custom logits processors, masked token ids,
sampling masks, watermarking or batch-sharded sampling; a deployment without
these runs the W16 executor without it (logged at startup). It serves a step
whose request uses temperature and top-p only (no top-k, min-p, penalties,
logprobs or structured output), and with standard or block verification only
greedy requests; vLLM samples every other step.

## Serving

TP4 on one GB300 tray:

```bash
vllm serve MiniMaxAI/MiniMax-M3.1-Flash -tp 4 --block-size 128 \
  --disable-hybrid-kv-cache-manager --async-scheduling \
  --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype": "fp8"}' \
  --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' \
  --speculative-config '{"method": "dspark", "num_speculative_tokens": 7, "attention_backend": "FLASHINFER_TS"}' \
  --additional-config '{"decode_backend": "latency_specialized"}'
```

TP16 on four GB300 trays, with vLLM's multi-node multiprocessing launch: run
this on tray `R` = 0..3, adding `--headless` on trays 1-3.

```bash
VLLM_KV_CACHE_LAYOUT=LBHNC VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS=1 \
vllm serve MiniMaxAI/MiniMax-M3.1-Flash -tp 16 \
  --nnodes 4 --node-rank R --master-addr <tray 0 address> \
  --block-size 128 --num-gpu-blocks-override 8224 --max-model-len 1048576 \
  --disable-hybrid-kv-cache-manager --async-scheduling --max-num-seqs 1 \
  --kv-cache-dtype nvfp4 --attention-config '{"indexer_kv_dtype": "nvfp4"}' \
  --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE", "decode_cudagraph_capture_request_sizes": [1]}' \
  --speculative-config '{"method": "dspark", "num_speculative_tokens": 3, "attention_backend": "FLASHINFER_TS", "kv_cache_dtype": "fp8"}' \
  --additional-config '{"decode_backend": "latency_specialized"}'
```

The log shows `MiniMax-M3.1 specialized decode on` at startup and, at TP16,
`MiniMax-M3.1 W16 decode on` once the executor's build agreed on every rank.
