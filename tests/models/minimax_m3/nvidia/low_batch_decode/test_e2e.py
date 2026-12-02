# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`decode_backend=low_batch` end to end: a four-layer MiniMax-M3 with the
per-rank shapes of MiniMax-M3.1-Flash at TP4 (hidden 6144, 128 experts,
top-4, 768 intermediate columns and 16 query heads a rank) in the
checkpoint's formats (NVFP4 routed experts, MXFP8 linears), dummy weights,
NVFP4 KV and index caches, served at TP4 with FULL decode graphs.

Every layer goes through the executor's step in the captured decode graphs:
the sparse attention layers through the low-batch attention, the MoE layers
that defer their finalize through the low-batch FFN. The greedy tokens must
match the stock decode's (`auto`) up to the first token where they differ,
and there each must be in the other's top 5 (`check_logprobs_close`).

The dummy weights are conditioned first (`_condition`), so that both decodes
give finite, untied outputs. FP8 rounding still moves the last hidden state
by 10-40% between the two decodes, so this test catches gross errors in the
low-batch decode only; test_attention.py and test_kernels.py check the
kernels' numbers.

Needs four SM100 or SM103 GPUs with NVLink multicast (the fused MoE
finalize the low-batch FFN feeds).
"""

import pytest
import torch
from transformers import MiniMaxM3VLConfig

from tests.models.utils import check_logprobs_close
from vllm.platforms import current_platform

TP = 4

pytestmark = [
    pytest.mark.distributed(num_gpus=TP),
    pytest.mark.skipif(
        not (
            current_platform.is_cuda()
            and (
                current_platform.is_device_capability(100)
                or current_platform.is_device_capability(103)
            )
            and torch.accelerator.device_count() >= TP
        ),
        reason="the low-batch decode needs four SM100 or SM103 GPUs",
    ),
]

LAYERS = 4
# Layer 0 dense, layers 1-3 MoE: layers 1 and 2 defer their finalize to the
# next layer's input norm (the low-batch FFN), layer 3 finalizes itself.
TEXT_CONFIG = {
    "num_hidden_layers": LAYERS,
    "hidden_size": 6144,
    "intermediate_size": 768 * TP,
    "dense_intermediate_size": 768 * TP,
    "num_local_experts": 128,
    "num_experts_per_tok": 4,
    "num_attention_heads": 16 * TP,
    "num_key_value_heads": TP,
    "index_n_heads": TP,
    "head_dim": 128,
    "vocab_size": 2048,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "max_position_embeddings": 4096,
    "mlp_layer_types": ["dense"] + ["sparse"] * (LAYERS - 1),
    "layer_types": ["minimax_m3_sparse"] * LAYERS,
    "scoring_func": "sigmoid",
    "use_routing_bias": True,
    "routed_scaling_factor": 2.0,
    "n_shared_experts": 1,
    "hidden_act": "swigluoai",
    "swiglu_limit": 7.0,
    "swiglu_alpha": 1.702,
    "swiglu_beta": 1.0,
}
# The checkpoint's formats, as the kernel tests build them.
QUANTIZATION = {
    "quant_method": "mxfp8",
    "weight_block_size": [1, 32],
    "activation_scheme": "dynamic",
    "moe_quant_algo": "NVFP4",
    "moe_quant_format": "nvfp4-pack-quantized",
    "group_size": 16,
    "ignored_layers": [],
}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("minimax_m3_low_batch")
    MiniMaxM3VLConfig(
        architectures=["MiniMaxM3SparseForCausalLM"],
        text_config=TEXT_CONFIG,
        quantization_config=QUANTIZATION,
    ).save_pretrained(path)
    return str(path)


def _low_batch_paths(model):
    """Per rank: whether each sparse attention layer and each MoE layer built
    its low-batch path (None without the low-batch decode)."""
    executor = model.model.low_batch_decode
    if executor is None:
        return None
    attention = [attn.low_batch_attention is not None for attn in executor.sparse]
    ffn = [
        layer.block_sparse_moe.low_batch_ffn is not None
        for layer in executor.layers
        if layer.is_moe_layer
    ]
    return attention, ffn


# Root-mean-square of random E4M3 codes (the dummy MXFP8 weights) and of
# random E2M1 codes (the dummy NVFP4 experts).
_E4M3_RMS, _E2M1_RMS = 99.666, 2.9262
# Output gain of each layer's o_proj and FFN down projections against the
# token embeddings, which are scaled to O(1): the residual stream keeps the
# embedding as its base and every sublayer adds an O(_GAIN) term.
_GAIN = 0.5
_EMBED_SCALE = 2048.0


def _condition(model):
    """Make the dummy model a well-conditioned comparison of the two decode
    paths, in place on the tensors both paths read (the captured graphs read
    them at replay). Dummy loading leaves:

    - the device Q/K/V/prob scales MiniMaxM3SparseAttention registers at 1.0
      (persistent buffers) at a random value (-7.5e-4), while their host
      copies stay 1.0: the stock decode returns NaN. Back to 1.0, as a
      checkpoint without KV scales has them.
    - the NVFP4 experts' global scales random-signed around +-1e3 and their
      block scales random E4M3 codes: expert outputs up to ~1e17. Block
      scales 1.0 and per-expert alphas for O(1) FC1 and FC2 outputs, with the
      constants the TRT-LLM kernel derived from the FC1 alpha (g1_scale_c,
      clamp limit, beta) rescaled alike; every expert a copy of expert 0, so
      that a routing choice between near-equal scores (the dummy router's
      scores differ by ~1e-3) changes no output.
    - MXFP8 weights of random E4M3 codes at 2^-7: each linear's output ~60x
      its input. E8M0 scales for O(1) outputs (_GAIN for o_proj and the down
      projections), x4 for the LM head.
    - every TP rank's LM head shard identical: four-way ties that leave the
      top-5 logprobs only two distinct candidates. Shard r is negated when r
      is odd and doubled from r = 2.
    - token embeddings of ~6e-4: scaled to O(1).
    """
    import math

    from vllm.distributed import get_tensor_model_parallel_rank

    rank = get_tensor_model_parallel_rank()
    for module in model.modules():
        for name in ("_q_scale", "_k_scale", "_v_scale", "_prob_scale"):
            scale = module._buffers.get(name)
            if scale is not None:
                scale.fill_(1.0)
    fc1 = 1.0 / (math.sqrt(6144) * _E2M1_RMS)
    fc2 = _GAIN / (math.sqrt(768) * _E2M1_RMS)
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        experts = getattr(getattr(method, "moe_kernel", None), "fused_experts", None)
        quant = getattr(experts, "quant_config", None)
        if getattr(quant, "g1_alphas", None) is None:
            continue
        ratio = fc1 / quant.g1_alphas
        experts.g1_scale_c.mul_(ratio)
        experts.gemm1_clamp_limit.div_(ratio)
        experts.gemm1_beta.div_(ratio)
        quant.g1_alphas.fill_(fc1)
        quant.g2_alphas.fill_(fc2)
        quant.w1_scale.view(torch.uint8).fill_(0x38)  # E4M3 1.0
        quant.w2_scale.view(torch.uint8).fill_(0x38)
        for weight in (module.w13_weight, module.w2_weight):
            weight.data[1:].copy_(weight.data[:1].expand_as(weight.data[1:]))
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        scale = getattr(module, "weight_scale", None)
        if (
            getattr(weight, "dtype", None) == torch.float8_e4m3fn
            and getattr(scale, "dtype", None) == torch.uint8
            and scale.numel() * 32 == weight.numel()
        ):
            k = getattr(module, "input_size_per_partition", None) or getattr(
                module, "embedding_dim", None
            )
            gain = _GAIN if name.endswith(("o_proj", "down_proj")) else 1.0
            if "lm_head" in name:
                gain = 4.0 * 2 ** (rank // 2)
                if rank % 2:
                    weight.view(torch.uint8).bitwise_xor_(0x80)
            scale.fill_(127 + round(math.log2(gain / (math.sqrt(k) * _E4M3_RMS))))
        if name.endswith("embed_tokens"):
            module.weight.data.mul_(_EMBED_SCALE)


def test_low_batch_matches_stock(
    vllm_runner, checkpoint, enable_pickle, monkeypatch
):
    from vllm import SamplingParams

    # The engine core in this process: every request is added before the
    # first step, so both runs batch the prompts alike. With a separate core
    # process the first step may hold one prompt or all four, depending on
    # timing, and this dummy model's greedy tokens differ between such runs
    # of the same decode path.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    sampling = SamplingParams(
        temperature=0, max_tokens=8, ignore_eos=True, logprobs=5, detokenize=False
    )
    # One request past 15 history pages (the index scores pick its pages),
    # one within them, and two short ones: decode steps of 1-4 rows.
    lengths = (2200, 1000, 40, 3)
    prompts = [
        {"prompt_token_ids": [3 + (7 * i + j) % 2000 for j in range(n)]}
        for i, n in enumerate(lengths)
    ]
    outputs = {}
    for backend in ("auto", "low_batch"):
        with vllm_runner(
            checkpoint,
            load_format="dummy",
            skip_tokenizer_init=True,
            tensor_parallel_size=TP,
            dtype="bfloat16",
            max_model_len=4096,
            block_size=128,
            max_num_seqs=4,
            max_num_batched_tokens=4096,
            kv_cache_dtype="nvfp4",
            attention_config={"indexer_kv_dtype": "nvfp4"},
            compilation_config={
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "cudagraph_capture_sizes": [1, 2, 4, 8],
            },
            gpu_memory_utilization=0.5,
            enable_prefix_caching=False,
            generation_config="vllm",
            additional_config={"decode_backend": backend},
            seed=0,
        ) as runner:
            paths = runner.apply_model(_low_batch_paths)
            if backend == "low_batch":
                expected = ([True] * LAYERS, [True] * (LAYERS - 2) + [False])
                assert paths == [expected] * TP, paths
            else:
                assert paths == [None] * TP, paths
            runner.apply_model(_condition)
            outputs[backend] = runner.generate_w_logprobs(
                prompts, sampling, use_tqdm=False
            )
    check_logprobs_close(
        outputs_0_lst=outputs["auto"],
        outputs_1_lst=outputs["low_batch"],
        name_0="auto",
        name_1="low_batch",
    )
