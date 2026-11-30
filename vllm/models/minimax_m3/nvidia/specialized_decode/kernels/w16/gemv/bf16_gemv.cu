// BF16 GEMV and SiLU-and-mul of the MiniMax-M3 EAGLE3 draft layer (SM103a).
//
// kernel.py explains the operators. Build constants: MM3_N, MM3_K, MM3_ROWS
// (Bf16GemvShape) and the derived MM3_SPLITS, MM3_BATCH (Bf16GemvShape.plan_defines).
//
// mm3_bf16_gemv  y[r][n] = bf16(sum_k x[r][k] * w[n][k]), fp32 sums, r < MM3_ROWS <= 4.
//   The structure follows the DSv4.1 nvcc v0 BF16 GEMV (examples/dsv41-flash-fp4/
//   gb300-tp4/kernels/bf16_gemv): a warp owns one 16-row weight tile (the m16n8k16 A
//   operand) and the query rows are the B operand's columns. Inside every 32-column chunk
//   lane (g, t) (g = lane / 4, t = lane % 4) loads eight consecutive values 8t..8t+7 of
//   weight rows g and g + 8 and of query row g; the chunk's two MMAs take the even and
//   odd register pairs of those loads. Weights and queries share that permutation of the
//   reduction index, so every dot product is unchanged and every load is 16 contiguous
//   bytes.
//   Grid (MM3_SPLITS, N / 16), 4 warps per CTA. The tile's K chunks are cut into
//   4 * MM3_SPLITS contiguous runs, one per warp, accumulated in increasing chunk order.
//   The CTA adds its four warps in warp order; with MM3_SPLITS > 1 the split CTAs form a
//   cluster and CTA rank 0 adds the CTAs' sums in rank order through distributed shared
//   memory, then stores one BF16 rounding. The order depends on (N, K) only, so a 1-row
//   and a 4-row build agree bitwise on every row (an MMA output column depends only on
//   its own B column). No global state, no atomics.
//   The weight (a load-time tensor) is read with ld.global.nc and the L2 evict-first
//   policy, its first batch before griddepcontrol.wait; the activation is written by the
//   chained producer and read after the wait with coherent L2 loads (__ldcg).
//   bf16_gemv_cat2 is the same kernel with x = [xa | xb] along K: chunks below
//   `split_chunk` read xa, the rest xb.
//
// mm3_silu_mul   h[r][i] = vLLM's silu_and_mul (csrc/libtorch_stable/activation_kernels.cu,
//   act_and_mul_kernel with act_first, packed_silu_kernel, alpha = 1, beta = 0): the SiLU
//   of the gate is rounded to BF16 first, then multiplied by (up + beta) in fp32 and
//   rounded again:
//     s = g / (1.0f + expf(-g * alpha));   h = bf16(float(bf16(s)) * (u + beta)).
//   alpha and beta are kernel arguments, as in vLLM, so the compiler sees the same
//   operations (u + 0.0f turns -0 into +0). Width-generic: any multiple of 8.

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cstdint>

#if !defined(MM3_N) || !defined(MM3_K) || !defined(MM3_ROWS) || !defined(MM3_SPLITS) || \
    !defined(MM3_BATCH)
#error "build kernels/bf16_gemv through kernel.py (Bf16GemvShape and plan defines)"
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1030
#error "MiniMax-M3 kernels target SM103a (GB300)"
#endif

namespace cg = cooperative_groups;

namespace {

constexpr int kN = MM3_N;
constexpr int kK = MM3_K;
constexpr int kRows = MM3_ROWS;
constexpr int kSplits = MM3_SPLITS;
constexpr int kBatch = MM3_BATCH;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kChunks = kK / 32;
constexpr int kChunksPerWarp = (kChunks + kWarps * kSplits - 1) / (kWarps * kSplits);
constexpr int kBatches = (kChunksPerWarp + kBatch - 1) / kBatch;
constexpr int kSiluThreads = 128;

static_assert(kN % 16 == 0 && kK % 32 == 0, "16-row tiles of 32-column chunks");
static_assert(kRows >= 1 && kRows <= 4, "one to four query rows");
static_assert(kSplits >= 1 && kSplits <= 8, "at most a portable 8-CTA cluster");
static_assert(kBatch >= 1 && kBatch <= 8, "at most 8 chunks per batch");

__device__ __forceinline__ void GridDependencyWait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void LaunchDependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// `createpolicy.fractional.L2::evict_first` over the whole access (fraction 1.0).
__device__ __forceinline__ uint64_t EvictFirstPolicy() {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

// A 16-byte weight load: read-only path, no L1 allocation, L2 evict-first.
__device__ __forceinline__ uint4 LoadWeight16(const void* address, uint64_t policy) {
  uint4 value;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
      : "l"(address), "l"(policy));
  return value;
}

// D = A(16x16, row) * B(16x8, col) + D, BF16 inputs, fp32 accumulation.
__device__ __forceinline__ void MmaBf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                        uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

}  // namespace

// xa [rows][xa_stride], xb [rows][xb_stride] BF16 (xb == xa, split_chunk == K / 32 for the
// plain GEMV); w [N][K] BF16; y [rows][N] BF16.
extern "C" __global__ void __launch_bounds__(kThreads)
    mm3_bf16_gemv(const __nv_bfloat16* xa, const __nv_bfloat16* xb,
                  const __nv_bfloat16* __restrict__ w, __nv_bfloat16* y, int split_chunk,
                  int xa_stride, int xb_stride) {
  __shared__ float partial[kWarps][16][4];  // [warp][tile row][query row]
  __shared__ float cta_sum[16][4];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int split = static_cast<int>(blockIdx.x);  // the cluster rank when kSplits > 1
  const int tile = static_cast<int>(blockIdx.y);
  const int first = (split * kWarps + warp) * kChunksPerWarp;
  const int count = max(0, min(kChunksPerWarp, kChunks - first));
  const __nv_bfloat16* row0 = w + static_cast<int64_t>(tile * 16 + g) * kK + 8 * t;
  const __nv_bfloat16* row8 = row0 + static_cast<int64_t>(8) * kK;
  const uint64_t policy = EvictFirstPolicy();

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint4 w0[kBatch];
  uint4 w8[kBatch];
  // The first batch of weights may stream before the wait.
#pragma unroll
  for (int u = 0; u < kBatch; ++u) {
    if (u < count) {
      w0[u] = LoadWeight16(row0 + (first + u) * 32, policy);
      w8[u] = LoadWeight16(row8 + (first + u) * 32, policy);
    }
  }
  GridDependencyWait();
  LaunchDependents();

#pragma unroll
  for (int b = 0; b < kBatches; ++b) {
    if (b > 0) {
#pragma unroll
      for (int u = 0; u < kBatch; ++u) {
        if (b * kBatch + u < count) {
          w0[u] = LoadWeight16(row0 + (first + b * kBatch + u) * 32, policy);
          w8[u] = LoadWeight16(row8 + (first + b * kBatch + u) * 32, policy);
        }
      }
    }
    uint4 q[kBatch];
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      const int chunk = first + b * kBatch + u;
      q[u] = make_uint4(0u, 0u, 0u, 0u);
      if (b * kBatch + u < count && g < kRows) {
        const __nv_bfloat16* source =
            chunk < split_chunk
                ? xa + static_cast<int64_t>(g) * xa_stride + chunk * 32 + 8 * t
                : xb + static_cast<int64_t>(g) * xb_stride + (chunk - split_chunk) * 32 + 8 * t;
        q[u] = __ldcg(reinterpret_cast<const uint4*>(source));
      }
    }
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      if (b * kBatch + u < count) {
        MmaBf16(acc, w0[u].x, w8[u].x, w0[u].y, w8[u].y, q[u].x, q[u].y);
        MmaBf16(acc, w0[u].z, w8[u].z, w0[u].w, w8[u].w, q[u].z, q[u].w);
      }
    }
  }

  // acc = (tile row g, query 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1).
  if (t < 2) {
    partial[warp][g][2 * t] = acc[0];
    partial[warp][g][2 * t + 1] = acc[1];
    partial[warp][g + 8][2 * t] = acc[2];
    partial[warp][g + 8][2 * t + 1] = acc[3];
  }
  __syncthreads();
  const int feature = static_cast<int>(threadIdx.x) >> 2;
  const int query = static_cast<int>(threadIdx.x) & 3;
  float sum = 0.0f;
  if (threadIdx.x < 64) {
    sum = partial[0][feature][query];
#pragma unroll
    for (int other = 1; other < kWarps; ++other) sum += partial[other][feature][query];
  }
  if constexpr (kSplits > 1) {
    cg::cluster_group cluster = cg::this_cluster();
    if (threadIdx.x < 64) cta_sum[feature][query] = sum;
    cluster.sync();
    if (split == 0 && threadIdx.x < 64) {
#pragma unroll
      for (int rank = 1; rank < kSplits; ++rank) {
        sum += *cluster.map_shared_rank(&cta_sum[feature][query], rank);
      }
    }
    cluster.sync();  // the other CTAs' shared memory stays alive until rank 0 has read it
    if (split != 0) return;
  }
  if (threadIdx.x < 64 && query < kRows) {
    y[static_cast<int64_t>(query) * kN + tile * 16 + feature] = __float2bfloat16_rn(sum);
  }
}

// gu [rows][2 * width] BF16 (gate columns, then up); h [rows][width] BF16. Grid
// (ceil(width / 8 / 128), rows); thread i handles values 8i .. 8i + 7 of one row.
extern "C" __global__ void __launch_bounds__(kSiluThreads)
    mm3_silu_mul(const __nv_bfloat16* gu, __nv_bfloat16* h, int width, float alpha,
                 float beta) {
  GridDependencyWait();
  LaunchDependents();
  const int row = static_cast<int>(blockIdx.y);
  const int index = static_cast<int>(blockIdx.x) * kSiluThreads + static_cast<int>(threadIdx.x);
  if (index * 8 >= width) return;
  const __nv_bfloat16* gate = gu + static_cast<int64_t>(row) * 2 * width + index * 8;
  const uint4 g4 = __ldcg(reinterpret_cast<const uint4*>(gate));
  const uint4 u4 = __ldcg(reinterpret_cast<const uint4*>(gate + width));
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&g4);
  const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u4);
  uint4 out;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    float2 fg = __bfloat1622float2(gp[pair]);
    const float2 fu = __bfloat1622float2(up[pair]);
    fg.x = fg.x / (1.0f + expf(-fg.x * alpha));
    fg.y = fg.y / (1.0f + expf(-fg.y * alpha));
    float2 activated = __bfloat1622float2(__float22bfloat162_rn(fg));
    activated.x *= fu.x + beta;
    activated.y *= fu.y + beta;
    op[pair] = __float22bfloat162_rn(activated);
  }
  *reinterpret_cast<uint4*>(h + static_cast<int64_t>(row) * width + index * 8) = out;
}
