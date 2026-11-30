// MiniMax-M3.1 DSpark draft KV writers (kernel.py explains the operators; DSparkKvShape's fields arrive as MM3_*
// defines). Both write the rank's KV head of the draft layers into the ring `draft_kv [L][ring][128][256]`
// (E4M3, K then V per row): position p lives in ring page (p / 128) % ring, row p % 128 (model.dspark_ring_pages).
//
// mm3d_dspark_context_kv: grid (rows, layers), one warp. The context K/V of the verify rows, from the rank's slice of
// the stacked K/V projection `kv_rows [R][L * 256]` (layer-major, K then V), exactly as vLLM's fused writer
// fusedMiniMaxM3DSparkContextKVKernel (csrc/fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu:1956-2118):
//   lanes 0..7 (K): lane l holds dims A = [8l, 8l + 8) and B = [64 + 8l, 64 + 8l + 8);
//     sumsq = fmaf chain over A then B (from 0), xor butterfly 4, 2, 1 (:2067-2084);
//     rr = rsqrt.approx.ftz(sumsq * (1 / 128) + eps) (:1887-1892, :2085);
//     kn = bf16((x * rr) * (1 + w)) (:2086-2095);
//     A is rotated: bf16(fma(kn, cos, kn_partner * (-+sin))), partner lane l ^ 4 (:2096-2109);
//     store E4M3_satfinite of the BF16 values (:1933-1954).
//   lanes 8..15 (V): E4M3 of the BF16 values, the same 16 dims per lane.
// mm3d_dspark_block_qk: grid (rows), one warp per 128-wide head slot [q x Hq | k | v] (the dense insert of
// kernels/qk_rope_insert, vLLM's normAndRope :126-183): q -> E4M3(bf16(q)) with the -448 floor
// (storeUnitScaleQElemsFp8, :274-300), K -> E4M3(bf16(k)) and V -> E4M3(v) into the ring (the non-indexed layer's
// BF16 materialization, :899-906, 1428-1433).
//
// Positions: row r is at control[word] + r (the context: the verify base; the block: the committed length). Rows at
// or beyond `limit` (the RoPE table's capacity) are skipped. Every non-weight input is read after the grid
// dependency wait.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
#error "MiniMax-M3.1 dspark_kv targets sm_103a"
#endif

namespace {

constexpr int kHeadDim = 128;
constexpr int kRowBytes = 2 * kHeadDim;
constexpr int kRotaryHalf = 32;
constexpr int kRopeRow = 64;
constexpr int kRows = MM3_ROWS;
constexpr int kLayers = MM3_LAYERS;
constexpr int kQHeads = MM3_Q_HEADS;
constexpr int kRing = MM3_RING_PAGES;
constexpr int kSlots = kQHeads + 2;
constexpr float kEps = 1e-6f;
constexpr float kFp8Max = 448.0f;

static_assert(kSlots <= 32, "one warp per head slot, at most 32 warps");

__device__ __forceinline__ void GridDependencyWait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ float RsqrtApproxFtz(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float Bf16Round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// E4M3 satfinite of two values that are exact BF16 (so the BF16 step is exact).
__device__ __forceinline__ uint16_t E4m3x2(float a, float b) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ int64_t RingRow(int layer, int position) {
  const int page = (position >> 7) % kRing;
  return (static_cast<int64_t>(layer) * kRing + page) * 128 + (position & 127);
}

__device__ __forceinline__ void LoadBf16(const __nv_bfloat16* source, float* out, int count) {
  for (int i = 0; i < count; i += 2) {
    const __nv_bfloat162 pair = __ldcg(reinterpret_cast<const __nv_bfloat162*>(source + i));
    const float2 f = __bfloat1622float2(pair);
    out[i] = f.x;
    out[i + 1] = f.y;
  }
}

__device__ __forceinline__ float WarpSum(float value) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
  return value;
}

}  // namespace

// kv_rows [R][L * 256] BF16; control int32 [16]; gamma [L][128] fp32 (1 + w of each layer's k_norm);
// rope [capacity][64] BF16; draft_kv [L][ring][128][256] E4M3.
extern "C" __global__ void __launch_bounds__(32) mm3d_dspark_context_kv(
    const __nv_bfloat16* kv_rows, const int32_t* control, const float* __restrict__ gamma,
    const __nv_bfloat16* rope, uint8_t* draft_kv, int32_t word, int32_t limit) {
  const int lane = static_cast<int>(threadIdx.x);
  const int row = static_cast<int>(blockIdx.x);
  const int layer = static_cast<int>(blockIdx.y);
  const bool is_k = lane < 8;
  const bool is_v = lane >= 8 && lane < 16;
  const int l = lane & 7;
  const int dim_a = 8 * l;
  const int dim_b = 64 + 8 * l;

  float g[2][8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    g[0][i] = is_k ? gamma[layer * kHeadDim + dim_a + i] : 0.0f;
    g[1][i] = is_k ? gamma[layer * kHeadDim + dim_b + i] : 0.0f;
  }

  GridDependencyWait();
  const int position = __ldcg(control + word) + row;
  const bool in_range = position >= 0 && position < limit;

  float x[2][8] = {};
  if (is_k || is_v) {
    const __nv_bfloat16* source =
        kv_rows + static_cast<int64_t>(row) * kLayers * kRowBytes + layer * kRowBytes + (is_v ? kHeadDim : 0);
    LoadBf16(source + dim_a, x[0], 8);
    LoadBf16(source + dim_b, x[1], 8);
  }

  // K: the 8-lane Gemma norm (every lane takes part in the shuffles; groups of 8 never mix).
  float sumsq = 0.0f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) sumsq = fmaf(x[c][i], x[c][i], sumsq);
  }
#pragma unroll
  for (int mask = 4; mask > 0; mask >>= 1) sumsq += __shfl_xor_sync(0xffffffffu, sumsq, mask, 32);
  const float rr = RsqrtApproxFtz(sumsq * (1.0f / kHeadDim) + kEps);
  float kn[2][8];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) kn[c][i] = Bf16Round(x[c][i] * rr * g[c][i]);
  }
  float partner[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) partner[i] = __shfl_xor_sync(0xffffffffu, kn[0][i], 4, 32);

  if (!in_range || !(is_k || is_v)) return;
  uint8_t* out = draft_kv + RingRow(layer, position) * kRowBytes + (is_v ? kHeadDim : 0);
  float y[2][8];
  if (is_k) {
    const bool first_half = dim_a < kRotaryHalf;
    const int base = first_half ? dim_a : dim_a - kRotaryHalf;
    float c[8], s[8];
    LoadBf16(rope + static_cast<int64_t>(position) * kRopeRow + base, c, 8);
    LoadBf16(rope + static_cast<int64_t>(position) * kRopeRow + kRotaryHalf + base, s, 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float signed_sin = first_half ? -s[i] : s[i];
      y[0][i] = Bf16Round(__fmaf_rn(kn[0][i], c[i], __fmul_rn(partner[i], signed_sin)));
      y[1][i] = kn[1][i];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      y[0][i] = x[0][i];
      y[1][i] = x[1][i];
    }
  }
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    uint2 packed;
    packed.x = static_cast<uint32_t>(E4m3x2(y[c][0], y[c][1])) | (static_cast<uint32_t>(E4m3x2(y[c][2], y[c][3])) << 16);
    packed.y = static_cast<uint32_t>(E4m3x2(y[c][4], y[c][5])) | (static_cast<uint32_t>(E4m3x2(y[c][6], y[c][7])) << 16);
    *reinterpret_cast<uint2*>(out + (c ? dim_b : dim_a)) = packed;
  }
}

// qkv [R][(Hq + 2) * 128] BF16; control int32 [16]; rope [capacity][64] BF16; gamma [2][128] fp32 (q, k);
// draft_kv [L][ring][128][256] E4M3; q8 [R][Hq][128] E4M3.
extern "C" __global__ void __launch_bounds__(kSlots * 32) mm3d_dspark_block_qk(
    const __nv_bfloat16* qkv, const int32_t* control, const __nv_bfloat16* rope, const float* __restrict__ gamma,
    uint8_t* draft_kv, uint8_t* q8, int32_t word, int32_t layer, int32_t limit) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int slot = static_cast<int>(threadIdx.x) >> 5;
  const int row = static_cast<int>(blockIdx.x);
  const int dim0 = lane * 4;
  const bool is_q = slot < kQHeads;
  const bool is_k = slot == kQHeads;
  const bool is_v = slot == kQHeads + 1;

  float w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (!is_v) {
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = gamma[(is_q ? 0 : 1) * kHeadDim + dim0 + i];
  }

  GridDependencyWait();
  const int position = __ldcg(control + word) + row;
  const bool in_range = position >= 0 && position < limit;

  float x[4];
  LoadBf16(qkv + static_cast<int64_t>(row) * kSlots * kHeadDim + slot * kHeadDim + dim0, x, 4);
  if (!is_v) {
    float sumsq = x[0] * x[0];
    sumsq = fmaf(x[1], x[1], sumsq);
    sumsq = fmaf(x[2], x[2], sumsq);
    sumsq = fmaf(x[3], x[3], sumsq);
    sumsq = WarpSum(sumsq);
    const float rms = rsqrtf(sumsq / static_cast<float>(kHeadDim) + kEps);
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = x[i] * rms * w[i];
    float partner[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) partner[i] = __shfl_xor_sync(0xffffffffu, x[i], 8, 32);
    if (dim0 < 2 * kRotaryHalf && in_range) {
      const bool first_half = dim0 < kRotaryHalf;
      const int base = first_half ? dim0 : dim0 - kRotaryHalf;
      float c[4], s[4];
      LoadBf16(rope + static_cast<int64_t>(position) * kRopeRow + base, c, 4);
      LoadBf16(rope + static_cast<int64_t>(position) * kRopeRow + kRotaryHalf + base, s, 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        x[i] = first_half ? fmaf(x[i], c[i], -(partner[i] * s[i])) : fmaf(x[i], c[i], partner[i] * s[i]);
      }
    }
  }
  float y[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    y[i] = Bf16Round(x[i]);
    if (is_q) y[i] = fmaxf(y[i], -kFp8Max);
  }
  const uint32_t packed = static_cast<uint32_t>(E4m3x2(y[0], y[1])) | (static_cast<uint32_t>(E4m3x2(y[2], y[3])) << 16);
  if (is_q) {
    *reinterpret_cast<uint32_t*>(q8 + (static_cast<int64_t>(row) * kQHeads + slot) * kHeadDim + dim0) = packed;
    return;
  }
  if (!in_range) return;
  *reinterpret_cast<uint32_t*>(draft_kv + RingRow(layer, position) * kRowBytes + (is_v ? kHeadDim : 0) + dim0) =
      packed;
}
