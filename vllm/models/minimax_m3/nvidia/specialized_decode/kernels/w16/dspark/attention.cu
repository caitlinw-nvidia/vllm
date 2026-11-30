// MiniMax-M3.1 DSpark window attention of the block's query rows (kernel.py explains the operators;
// DSparkAttentionShape's fields arrive as MM3_* defines).
//
// vLLM runs FLASHINFER_TS's prims_ts paged decode with a dense mask over the page-aligned window suffix
// [128 * start_page, P + K), start_page = max(0, floor((P + K - (W + K - 1)) / 128)) (flashinfer_ts.py:226-251):
// every query row sees every key of that range (non-causal), FP8 Q and K/V, scores scaled by 128^-0.5, an FP16
// result. Here, in two launches per layer:
//
//   mm3d_dspark_attention_partial  grid (Hq, splits), 256 threads: one query head, all R rows, one chunk of
//     kChunk keys. Scores in fp32 from the exact E4M3 values, the chunk's row maxima m, l = sum exp(s - m) and
//     acc = sum exp(s - m) v, written as fp32 partials [Hq][splits][R][2 + 128].
//   mm3d_dspark_attention_combine  grid (Hq, R), 128 threads: M = max m, out = sum e^(m - M) acc / sum e^(m - M) l,
//     rounded to FP16.
//   mm3d_dspark_attention_combine_xq  grid (Hq, R), 128 threads: the same FP16 values (the same merge, Merge below),
//     then o_proj's MXFP8 input from them, as vLLM quantizes FLASHINFER_TS's FP16 output for its MXFP8 o_proj
//     (FlashInfer's cute-dsl mxfp8_quantize; scripts/validation/reference/quant.py): per 32 values (one warp) the
//     absolute maximum m, the scale code e = UE8M0-ceil(m * fp32(1/448)), each value E4M3 (round to nearest even,
//     saturating) of its clamped product with 2^(127 - e). xq [R][X] u8: a row's Hq * 128 codes, then its
//     Hq * 4 scale codes, zero-padded to 16 bytes (kernels/cake/katt_f/proj_shape.py: xq_row_bytes).
//
// Rows. A build launches R = MM3_ROWS query rows, of which the first K = MM3_DRAFT_TOKENS are the block's real rows.
// R = K + 1 is the W16 cycle's padded block (graph/dspark.py): its last row is computed like the others and its
// outputs are dropped. Every row's keys end at P + K, never at P + R, so the padding row's key at P + K (which
// mm3d.dspark_block_qk stores before this launch) is never read (docs/m31-dspark.md §2.3;
// tests/reference/test_dspark_padding.py).
//
// The ring is the rank's KV head of every draft layer: draft_kv [L][ring][128][256] E4M3, position p in page
// (p / 128) % ring. P = control[word] (the anchor's position, the committed length).
//
// Ordering (the W16 cycle chains q8 and draft_kv from the block insert, and partial from the partial launch, under
// PDL): every kernel waits for its grid dependency (griddepcontrol.wait) before it reads any pointer argument, and
// reads them with coherent loads (ld.global.cg). No kernel here signals, polls or spins: a CTA's work depends only
// on data complete at its grid wait, so this file has no cross-CTA or cross-GPU protocol.
// kernels/dspark_glue/test_source.py checks the wait-first rule on this source.

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1030
#error "MiniMax-M3.1 dspark_attention targets sm_103a"
#endif

namespace {

constexpr int kHeadDim = 128;
constexpr int kRowBytes = 2 * kHeadDim;
constexpr int kRows = MM3_ROWS;
constexpr int kDraftTokens = MM3_DRAFT_TOKENS;
constexpr int kQHeads = MM3_Q_HEADS;
constexpr int kRing = MM3_RING_PAGES;
constexpr int kLayers = MM3_LAYERS;
constexpr int kWindow = MM3_WINDOW;
constexpr int kChunk = 256;
constexpr int kSpan = kWindow + kDraftTokens - 1;
// Keys of the window: at most span + 127 (the page-aligned start).
constexpr int kSplits = (kSpan + 127 + kChunk - 1) / kChunk;
constexpr int kPartial = 2 + kHeadDim;
constexpr float kScale = 0.08838834764831845f;  // 128^-0.5
// o_proj's xq row: the codes, then one scale code per 32 values, zero-padded to 16 bytes.
constexpr int kWidth = kQHeads * kHeadDim;
constexpr int kScales = kWidth / 32;
constexpr int kXqRow = kWidth + (kScales + 15) / 16 * 16;
constexpr float kFp8Max = 448.0f;

static_assert(kRows >= 1 && kRows <= 8, "one to eight query rows");
static_assert(kDraftTokens >= 1 && kDraftTokens <= kRows, "K real rows, padded to at most R");

__device__ __forceinline__ void GridDependencyWait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ float E4m3(uint8_t byte) {
  __nv_fp8_e4m3 value;
  value.__x = byte;
  return static_cast<float>(value);
}

__device__ __forceinline__ int64_t RingRow(int layer, int position) {
  const int page = (position >> 7) % kRing;
  return (static_cast<int64_t>(layer) * kRing + page) * 128 + (position & 127);
}

// The window's keys [start, end): end = P + K (the real rows'), start its page-aligned window start.
__device__ __forceinline__ void KeyRange(const int32_t* control, int word, int& start, int& end) {
  const int first = __ldcg(control + word);
  end = first + kDraftTokens;
  const int from = end - kSpan;
  start = from <= 0 ? 0 : (from / 128) * 128;
}

// The log-sum-exp merge of (head, row)'s chunks at dim d: sum_s e^(m_s - M) acc_s / sum_s e^(m_s - M) l_s in fp32.
// Both combines call it, so their FP16 values are the same.
__device__ __forceinline__ float Merge(const float* partial, int head, int row, int d) {
  const float* base = partial + (static_cast<int64_t>(head) * kSplits * kRows + row) * kPartial;
  float m = -INFINITY;
  for (int s = 0; s < kSplits; ++s) m = fmaxf(m, __ldcg(base + static_cast<int64_t>(s) * kRows * kPartial));
  float l = 0.0f, acc = 0.0f;
  for (int s = 0; s < kSplits; ++s) {
    const float* p = base + static_cast<int64_t>(s) * kRows * kPartial;
    const float ms = __ldcg(p);
    if (ms == -INFINITY) continue;
    const float w = expf(ms - m);
    l = fmaf(w, __ldcg(p + 1), l);
    acc = fmaf(w, __ldcg(p + 2 + d), acc);
  }
  return acc / l;
}

// FlashInfer's float_to_ue8m0_fast and ue8m0_to_inv_scale_fast (scripts/validation/reference/quant.py).
__device__ __forceinline__ uint32_t Ue8m0(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint32_t exponent = (bits >> 23) & 0xFFu;
  const uint32_t mantissa = bits & 0x7FFFFFu;
  uint32_t bump = mantissa != 0u ? 1u : 0u;
  if (exponent == 0u && mantissa <= 0x400000u) bump = 0u;
  uint32_t code = exponent + bump;
  if (code > 254u) code = 254u;
  return value <= 0.0f ? 0u : code;
}

__device__ __forceinline__ float InverseScale(uint32_t code) {
  if (code == 0u) return 0.0f;
  const int exponent = max(0, 254 - static_cast<int>(code));
  return __uint_as_float(static_cast<uint32_t>(exponent) << 23);
}

}  // namespace

// q8 [R][Hq][128] E4M3; draft_kv [L][ring][128][256] E4M3; control int32 [16]; partial [Hq][splits][R][130] fp32.
extern "C" __global__ void __launch_bounds__(kChunk) mm3d_dspark_attention_partial(
    const uint8_t* q8, const uint8_t* draft_kv, const int32_t* control, float* partial, int32_t word, int32_t layer) {
  __shared__ float q[kRows][kHeadDim];
  __shared__ float scores[kRows][kChunk];
  __shared__ uint8_t values[kChunk][kHeadDim];
  __shared__ float stats[kRows][2];

  const int head = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int t = static_cast<int>(threadIdx.x);

  GridDependencyWait();
  int start, end;
  KeyRange(control, word, start, end);
  const int first = start + split * kChunk;
  const int count = max(0, min(kChunk, end - first));
  float* out = partial + ((static_cast<int64_t>(head) * kSplits + split) * kRows) * kPartial;

  for (int i = t; i < kRows * kHeadDim; i += kChunk) {
    const int r = i / kHeadDim, d = i % kHeadDim;
    q[r][d] = E4m3(__ldcg(q8 + (static_cast<int64_t>(r) * kQHeads + head) * kHeadDim + d));
  }
  // One key per thread: its K row (dot products of every query row) and its V row (into shared memory).
  float s[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) s[r] = -INFINITY;
  __syncthreads();
  if (t < count) {
    const uint8_t* row = draft_kv + RingRow(layer, first + t) * kRowBytes;
    float acc[kRows] = {};
    for (int d0 = 0; d0 < kHeadDim; d0 += 16) {
      const uint4 kbytes = __ldcg(reinterpret_cast<const uint4*>(row + d0));
      const uint4 vbytes = __ldcg(reinterpret_cast<const uint4*>(row + kHeadDim + d0));
      *reinterpret_cast<uint4*>(&values[t][d0]) = vbytes;
      const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kbytes);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float k = E4m3(kb[j]);
#pragma unroll
        for (int r = 0; r < kRows; ++r) acc[r] = fmaf(q[r][d0 + j], k, acc[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) s[r] = acc[r] * kScale;
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) scores[r][t] = s[r];
  __syncthreads();
  // Row maxima and sums: warp r reduces row r.
  const int warp = t >> 5, lane = t & 31;
  if (warp < kRows) {
    float m = -INFINITY;
    for (int j = lane; j < kChunk; j += 32) m = fmaxf(m, scores[warp][j]);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, mask));
    float l = 0.0f;
    for (int j = lane; j < kChunk; j += 32) {
      const float p = j < count ? expf(scores[warp][j] - m) : 0.0f;
      scores[warp][j] = p;
      l += p;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) l += __shfl_xor_sync(0xffffffffu, l, mask);
    if (lane == 0) {
      stats[warp][0] = m;
      stats[warp][1] = l;
    }
  }
  __syncthreads();
  // acc[r][d] = sum_j p[r][j] v[j][d]: each thread owns (row, 4 dims) pairs.
  for (int i = t; i < kRows * (kHeadDim / 4); i += kChunk) {
    const int r = i / (kHeadDim / 4), d = 4 * (i % (kHeadDim / 4));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = 0; j < count; ++j) {
      const float p = scores[r][j];
      a0 = fmaf(p, E4m3(values[j][d]), a0);
      a1 = fmaf(p, E4m3(values[j][d + 1]), a1);
      a2 = fmaf(p, E4m3(values[j][d + 2]), a2);
      a3 = fmaf(p, E4m3(values[j][d + 3]), a3);
    }
    float* dst = out + r * kPartial + 2 + d;
    dst[0] = a0;
    dst[1] = a1;
    dst[2] = a2;
    dst[3] = a3;
  }
  if (t < kRows) {
    out[t * kPartial] = count ? stats[t][0] : -INFINITY;
    out[t * kPartial + 1] = count ? stats[t][1] : 0.0f;
  }
}

// partial [Hq][splits][R][130] fp32; out [R][Hq * 128] FP16.
extern "C" __global__ void __launch_bounds__(kHeadDim) mm3d_dspark_attention_combine(const float* partial,
                                                                                     __half* out) {
  const int head = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  GridDependencyWait();
  out[static_cast<int64_t>(r) * kQHeads * kHeadDim + head * kHeadDim + d] =
      __float2half_rn(Merge(partial, head, r, d));
}

// partial [Hq][splits][R][130] fp32; xq [R][X] u8 (the codes, then the scale codes and their zero padding).
extern "C" __global__ void __launch_bounds__(kHeadDim) mm3d_dspark_attention_combine_xq(const float* partial,
                                                                                        uint8_t* xq) {
  const int head = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  GridDependencyWait();
  // The FP16 value the plain combine writes, exactly (fp32 holds every FP16 value).
  const float value = __half2float(__float2half_rn(Merge(partial, head, r, d)));
  // Warp w holds values 32 w .. 32 w + 31 of the head: one 32-value block of the row.
  float amax = fabsf(value);
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  const uint32_t code = Ue8m0(__fmul_rn(amax, 1.0f / 448.0f));
  const float scaled = fminf(fmaxf(__fmul_rn(value, InverseScale(code)), -kFp8Max), kFp8Max);
  uint8_t* row = xq + static_cast<int64_t>(r) * kXqRow;
  row[head * kHeadDim + d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
  if ((d & 31) == 0) row[kWidth + head * (kHeadDim / 32) + d / 32] = static_cast<uint8_t>(code);
  // The row's scale padding: zero bytes (none when Hq is a multiple of 4).
  if (head == kQHeads - 1 && d < kXqRow - kWidth - kScales) row[kWidth + kScales + d] = 0;
}
