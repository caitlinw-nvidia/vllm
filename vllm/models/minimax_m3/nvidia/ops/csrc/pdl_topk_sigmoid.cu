// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Derived from vLLM's csrc/moe/topk_softmax_kernels.cu, which carries this
// notice:
// clang-format off
/*
 * Adapted from https://github.com/NVIDIA/TensorRT-LLM/blob/v0.7.1/cpp/tensorrt_llm/kernels/mixtureOfExperts/moe_kernels.cu
 * Copyright (c) 2024, The vLLM team.
 * SPDX-FileCopyrightText: Copyright (c) 1993-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// clang-format on
//
// PDL copy of vLLM's topkGating (csrc/moe/topk_softmax_kernels.cu) for the
// MiniMax-M3.1 router: fp32 logits, SCORING_SIGMOID, int32 ids, no `finished`.
// Same math and outputs; the only changes are that the (constant) correction
// bias is read before griddepcontrol.wait, every other global access after it,
// and launch_dependents fires right after the wait.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <optional>

namespace minimax_m3_pdl {

template <typename T, int N, int Alignment = sizeof(T) * N>
struct alignas(Alignment) AlignedArray {
  T data[N];
};

template <int VPT, int NUM_EXPERTS, int WARPS_PER_CTA, int BYTES_PER_LDG,
          int WARP_SIZE_PARAM>
__launch_bounds__(WARPS_PER_CTA* WARP_SIZE_PARAM) __global__
    void topkGatingSigmoidPdl(const float* input, float* output,
                              const int num_rows, int* indices,
                              int* source_rows, const int k,
                              const int start_expert, const int end_expert,
                              const bool renormalize, const float* bias,
                              const double routed_scaling_factor,
                              const bool* is_padding) {
  static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(float);
  static constexpr int ELTS_PER_ROW = NUM_EXPERTS;
  static constexpr int THREADS_PER_ROW = ELTS_PER_ROW / VPT;
  static constexpr int LDG_PER_THREAD = VPT / ELTS_PER_LDG;
  static_assert(VPT % ELTS_PER_LDG == 0, "");
  static_assert(WARP_SIZE_PARAM % THREADS_PER_ROW == 0, "");
  static_assert(THREADS_PER_ROW == (THREADS_PER_ROW & -THREADS_PER_ROW), "");
  static constexpr int ELTS_PER_WARP = WARP_SIZE_PARAM * VPT;
  static constexpr int ROWS_PER_WARP = ELTS_PER_WARP / ELTS_PER_ROW;
  static constexpr int ROWS_PER_CTA = WARPS_PER_CTA * ROWS_PER_WARP;
  static_assert(ELTS_PER_WARP % ELTS_PER_ROW == 0, "");
  static constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * THREADS_PER_ROW;

  const int cta_base_row = blockIdx.x * ROWS_PER_CTA;
  const int warp_base_row = cta_base_row + threadIdx.y * ROWS_PER_WARP;
  const int thread_row_in_warp = threadIdx.x / THREADS_PER_ROW;
  const int thread_row = warp_base_row + thread_row_in_warp;
  const int thread_group_idx = threadIdx.x % THREADS_PER_ROW;
  if (thread_row >= num_rows) return;  // exited threads count as triggered
  const int first_elt_read_by_thread = thread_group_idx * ELTS_PER_LDG;

  // the correction bias is a weight (never written in a forward), so it may be
  // read before the wait
  float bias_v[VPT];
  if (bias != nullptr) {
#pragma unroll
    for (int ldg = 0; ldg < LDG_PER_THREAD; ++ldg) {
#pragma unroll
      for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
        const int expert =
            first_elt_read_by_thread + ldg * COLS_PER_GROUP_LDG + ii;
        bias_v[ldg * ELTS_PER_LDG + ii] =
            expert < NUM_EXPERTS ? bias[expert] : 0.0f;
      }
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const float* thread_read_ptr =
      input + thread_row * ELTS_PER_ROW + first_elt_read_by_thread;
  float row_chunk[VPT];
  {
    using VecType = AlignedArray<float, ELTS_PER_LDG>;
    VecType* row_chunk_vec_ptr = reinterpret_cast<VecType*>(&row_chunk);
    const VecType* vec_thread_read_ptr =
        reinterpret_cast<const VecType*>(thread_read_ptr);
#pragma unroll
    for (int ii = 0; ii < LDG_PER_THREAD; ++ii)
      row_chunk_vec_ptr[ii] = vec_thread_read_ptr[ii * THREADS_PER_ROW];
  }
#pragma unroll
  for (int ii = 0; ii < VPT; ++ii)
    row_chunk[ii] = 1.0f / (1.0f + __expf(-row_chunk[ii]));
#pragma unroll
  for (int ii = 0; ii < VPT; ++ii) {
    if (isnan(row_chunk[ii]) || isinf(row_chunk[ii])) row_chunk[ii] = 0.f;
  }

  float row_chunk_for_choice[VPT];
  if (bias != nullptr) {
#pragma unroll
    for (int ii = 0; ii < VPT; ++ii)
      row_chunk_for_choice[ii] = row_chunk[ii] + bias_v[ii];
  } else {
#pragma unroll
    for (int ii = 0; ii < VPT; ++ii) row_chunk_for_choice[ii] = row_chunk[ii];
  }

  const int start_col = first_elt_read_by_thread;
  float selected_sum = 0.f;
  for (int k_idx = 0; k_idx < k; ++k_idx) {
    float max_val_for_choice = row_chunk_for_choice[0];
    float max_val = row_chunk[0];
    int expert = start_col;
#pragma unroll
    for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD;
         ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
      for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
        float val_for_choice = row_chunk_for_choice[ldg * ELTS_PER_LDG + ii];
        float val = row_chunk[ldg * ELTS_PER_LDG + ii];
        if (val_for_choice > max_val_for_choice) {
          max_val_for_choice = val_for_choice;
          max_val = val;
          expert = col + ii;
        }
      }
    }
#pragma unroll
    for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
      float other_max_for_choice = __shfl_xor_sync(
          0xffffffffu, max_val_for_choice, mask, THREADS_PER_ROW);
      float other_max =
          __shfl_xor_sync(0xffffffffu, max_val, mask, THREADS_PER_ROW);
      int other_expert =
          __shfl_xor_sync(0xffffffffu, expert, mask, THREADS_PER_ROW);
      if (other_max_for_choice > max_val_for_choice ||
          (other_max_for_choice == max_val_for_choice &&
           other_expert < expert)) {
        max_val_for_choice = other_max_for_choice;
        max_val = other_max;
        expert = other_expert;
      }
    }
    if (thread_group_idx == 0) {
      const bool node_uses_expert =
          expert >= start_expert && expert < end_expert;
      const bool is_pad_row = is_padding != nullptr && is_padding[thread_row];
      const int idx = k * thread_row + k_idx;
      output[idx] = max_val;
      indices[idx] = is_pad_row ? -1
                                : (node_uses_expert ? (expert - start_expert)
                                                    : NUM_EXPERTS);
      source_rows[idx] = k_idx * num_rows + thread_row;
      if (renormalize) selected_sum += max_val;
    }
    if (k_idx + 1 < k) {
      const int ldg_group_for_expert = expert / COLS_PER_GROUP_LDG;
      const int thread_to_clear_in_group =
          (expert / ELTS_PER_LDG) % THREADS_PER_ROW;
      if (thread_group_idx == thread_to_clear_in_group) {
        const int offset_for_expert = expert % ELTS_PER_LDG;
        row_chunk_for_choice[ldg_group_for_expert * ELTS_PER_LDG +
                             offset_for_expert] = -10000.f;
      }
    }
  }
  if (thread_group_idx == 0) {
    float scale = static_cast<float>(routed_scaling_factor);
    if (renormalize) {
      const float denom = selected_sum > 0.f ? selected_sum : 1.f;
      scale /= denom;
    }
    for (int k_idx = 0; k_idx < k; ++k_idx) {
      const int idx = k * thread_row + k_idx;
      output[idx] = output[idx] * scale;
    }
  }
}

template <int EXPERTS>
void launch(const float* in, float* w, int* ids, int* src, int rows, int topk,
            bool renorm, const float* bias, double scale,
            const bool* is_padding, cudaStream_t stream) {
  // vLLM's topkGatingLauncherHelper constants for fp32: 16-byte loads, 4 warps
  // per CTA, warp 32
  constexpr int WARP = 32, WARPS_PER_TB = 4;
  constexpr int BYTES_PER_LDG = (16 < 4 * EXPERTS ? 16 : 4 * EXPERTS);
  constexpr int ELTS_PER_LDG = BYTES_PER_LDG / 4;
  constexpr int VECS = (EXPERTS / (ELTS_PER_LDG * WARP)) > 1
                           ? EXPERTS / (ELTS_PER_LDG * WARP)
                           : 1;
  constexpr int VPT = VECS * ELTS_PER_LDG;
  constexpr int ROWS_PER_WARP = WARP / (EXPERTS / VPT);
  const int num_warps = (rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
  const int num_blocks = (num_warps + WARPS_PER_TB - 1) / WARPS_PER_TB;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<unsigned>(num_blocks));
  cfg.blockDim = dim3(WARP, WARPS_PER_TB);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &cfg,
      topkGatingSigmoidPdl<VPT, EXPERTS, WARPS_PER_TB, BYTES_PER_LDG, WARP>, in,
      w, rows, ids, src, topk, 0, EXPERTS, renorm, bias, scale, is_padding));
}

void topk_sigmoid(at::Tensor& topk_weights, at::Tensor& topk_ids,
                  at::Tensor& token_expert_indices,
                  const at::Tensor& gating_output, bool renormalize,
                  const std::optional<at::Tensor>& bias,
                  double routed_scaling_factor,
                  const std::optional<at::Tensor>& is_padding) {
  TORCH_CHECK(gating_output.scalar_type() == at::kFloat &&
                  gating_output.is_contiguous(),
              "fp32 contiguous logits");
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt &&
                  topk_weights.scalar_type() == at::kFloat,
              "ids int32, w fp32");
  TORCH_CHECK(topk_weights.is_contiguous() && topk_ids.is_contiguous() &&
              token_expert_indices.is_contiguous());
  const int E = static_cast<int>(gating_output.size(-1));
  const int rows = static_cast<int>(gating_output.numel() / E);
  const int topk = static_cast<int>(topk_weights.size(-1));
  if (rows == 0) return;
  const float* b = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == at::kFloat && bias->dim() == 1 &&
                bias->size(0) == E && bias->is_contiguous());
    b = bias->data_ptr<float>();
  }
  const bool* pad = nullptr;
  if (is_padding.has_value()) {
    TORCH_CHECK(is_padding->scalar_type() == at::kBool &&
                is_padding->dim() == 1 && is_padding->size(0) == rows &&
                is_padding->is_contiguous());
    pad = is_padding->data_ptr<bool>();
  }
  const c10::cuda::OptionalCUDAGuard guard(gating_output.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  switch (E) {
    case 128:
      launch<128>(gating_output.data_ptr<float>(),
                  topk_weights.data_ptr<float>(), topk_ids.data_ptr<int>(),
                  token_expert_indices.data_ptr<int>(), rows, topk, renormalize,
                  b, routed_scaling_factor, pad, stream);
      break;
    case 256:
      launch<256>(gating_output.data_ptr<float>(),
                  topk_weights.data_ptr<float>(), topk_ids.data_ptr<int>(),
                  token_expert_indices.data_ptr<int>(), rows, topk, renormalize,
                  b, routed_scaling_factor, pad, stream);
      break;
    default:
      TORCH_CHECK(false,
                  "minimax_m3_pdl topk_sigmoid: 128 or 256 experts only, got ",
                  E);
  }
}

}  // namespace minimax_m3_pdl

TORCH_LIBRARY(minimax_m3_pdl, m) {
  m.def(
      "topk_sigmoid(Tensor(a!) topk_weights, Tensor(b!) topk_ids, Tensor(c!) "
      "token_expert_indices, "
      "Tensor gating_output, bool renormalize, Tensor? bias, float "
      "routed_scaling_factor, Tensor? is_padding) -> ()");
}

TORCH_LIBRARY_IMPL(minimax_m3_pdl, CUDA, m) {
  m.impl("topk_sigmoid", &minimax_m3_pdl::topk_sigmoid);
}
