// vLLM 0.31.0's sampling random numbers and temperature division, bit for bit (SM103a).
//
// vLLM's V2 rejection sampler draws two kinds of random numbers, both counter-based so
// that every rank of a decode computes the same values without communicating:
//
// * the acceptance uniform u = tl_rand32(seed, position, includes_zero=False)
//   (vllm/v1/worker/gpu/sample/gumbel.py): Triton 3.7's tl.rand, i.e. the first word of
//   Philox4x32-10 keyed by the int64 seed with the int64 position split into the
//   counters (lo, hi, 0, 0), folded to [0, 2^31) and scaled by 0x2FFFFFFF, then
//   clamped below at that scale;
// * the Gumbel noise of token `id` at `position` (gumbel_noised_argmax, 32-bit path):
//   u = murmur3_uniform32(seed, position, id) and g = -log(-log1p_neg_stable(u)).
//
// The functions below reproduce the PTX that Triton 3.7.1 emits for those Python
// functions on sm_103a (dumped and transcribed; the GPU tests in tests/acceptance
// compare them with Triton kernels calling vLLM's functions over 10^6 inputs):
//
// * tl.log is libdevice's __nv_logf inlined: a denormal input is scaled by 2^23, the
//   exponent is split off around 0x3f2aaaab, and a degree-9 polynomial is evaluated with
//   fma.rn.ftz; an input >= +inf (as bits) returns fma(x, inf, inf);
// * log1p_neg_stable's Horner chain is contracted to fma.rn.f32 (Triton's default fp
//   fusion), and every negation is a subtraction from +0;
// * the temperature division x / T is div.full.f32 (Triton's default fp32 division).
//
// Every floating-point operation is written as inline PTX so nvcc can neither contract
// nor reorder it (the example builds without --use_fast_math, but nvcc contracts a*b+c
// by default).
#pragma once

#include <cstdint>

namespace mm3v {

// tl.rand's int32 -> [0, 1) scale (the fp32 below 2^-31) and vLLM's tl_rand32 floor.
constexpr float kRandScale = 4.6566127342e-10f;

__device__ __forceinline__ float FmaRn(float a, float b, float c) {
  float d;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}

__device__ __forceinline__ float FmaRnFtz(float a, float b, float c) {
  float d;
  asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}

__device__ __forceinline__ float MulRn(float a, float b) {
  float d;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ float AddRn(float a, float b) {
  float d;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ float SubRn(float a, float b) {
  float d;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ float MaxF32(float a, float b) {
  float d;
  asm("max.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

// Triton's fp32 `x / y` (div.full.f32: full-range approximation, at most 2 ulp from
// the IEEE quotient). vLLM's temperature kernel and gumbel_noised_argmax divide so.
__device__ __forceinline__ float TritonDivide(float x, float y) {
  float d;
  asm("div.full.f32 %0, %1, %2;" : "=f"(d) : "f"(x), "f"(y));
  return d;
}

// ---- Philox4x32-10 (triton/language/random.py philox_impl, 32-bit counters) -------

__device__ __forceinline__ uint32_t PhiloxFirst(uint64_t seed, uint32_t c0, uint32_t c1,
                                                uint32_t c2, uint32_t c3) {
  uint32_t k0 = static_cast<uint32_t>(seed);
  uint32_t k1 = static_cast<uint32_t>(seed >> 32);
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const uint32_t p0 = c0;
    const uint32_t p2 = c2;
    c0 = __umulhi(0xCD9E8D57U, p2) ^ c1 ^ k0;
    c2 = __umulhi(0xD2511F53U, p0) ^ c3 ^ k1;
    c1 = 0xCD9E8D57U * p2;
    c3 = 0xD2511F53U * p0;
    k0 += 0x9E3779B9U;
    k1 += 0xBB67AE85U;
  }
  return c0;
}

// tl.rand(seed, offset) for an int64 offset: counters (lo, hi, 0, 0), the first word
// read as int32, folded (x < 0 ? -x - 1 : x) and scaled; always < 1.
__device__ __forceinline__ float TritonRand(uint64_t seed, int64_t offset) {
  const uint64_t bits = static_cast<uint64_t>(offset);
  const int32_t x = static_cast<int32_t>(
      PhiloxFirst(seed, static_cast<uint32_t>(bits), static_cast<uint32_t>(bits >> 32), 0U, 0U));
  const int32_t folded = x < 0 ? ~x : x;
  return MulRn(__int2float_rn(folded), kRandScale);
}

// vLLM's tl_rand32(seed, offset, includes_zero=False): the acceptance uniform.
__device__ __forceinline__ float Rand32(uint64_t seed, int64_t offset) {
  return MaxF32(TritonRand(seed, offset), kRandScale);
}

// ---- murmur3 noise (vllm/v1/worker/gpu/sample/gumbel.py) ---------------------------

__device__ __forceinline__ uint32_t Rotl32(uint32_t value, int shift) {
  return (value << shift) | (value >> (32 - shift));
}

__device__ __forceinline__ uint32_t Murmur3Mix(uint32_t h, uint32_t key) {
  key *= 0xCC9E2D51U;
  key = Rotl32(key, 15);
  key *= 0x1B873593U;
  h ^= key;
  h = Rotl32(h, 13);
  return h * 5U + 0xE6546B64U;
}

__device__ __forceinline__ uint32_t Murmur3Fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85EBCA6BU;
  h ^= h >> 13;
  h *= 0xC2B2AE35U;
  return h ^ (h >> 16);
}

// murmur3_hash32(seed, pos, offset, domain=0): only the position's low word is mixed.
__device__ __forceinline__ uint32_t Murmur3Hash32(uint64_t seed, int64_t position, uint32_t key) {
  uint32_t h = 0U;
  h = Murmur3Mix(h, static_cast<uint32_t>(seed));
  h = Murmur3Mix(h, static_cast<uint32_t>(seed >> 32));
  h = Murmur3Mix(h, static_cast<uint32_t>(static_cast<uint64_t>(position)));
  h = Murmur3Mix(h, key);
  return Murmur3Fmix32(h ^ 16U);
}

// murmur3_uniform32: hi16 * 2^-16 + (lo16 + 0.5) * 2^-32 in (0, 1). Both products are
// exact, so the fused form Triton emits rounds once, as written here.
__device__ __forceinline__ float Murmur3Uniform32(uint64_t seed, int64_t position, uint32_t key) {
  const uint32_t random = Murmur3Hash32(seed, position, key);
  const float hi = __uint2float_rn(random >> 16);
  const float lo = AddRn(__uint2float_rn(random & 0xFFFFU), 0.5f);
  return FmaRn(hi, 1.52587890625e-05f, MulRn(lo, 2.3283064365386963e-10f));
}

__device__ __forceinline__ float Bits(uint32_t bits) { return __uint_as_float(bits); }

// tl.log as Triton 3.7.1 inlines libdevice's __nv_logf on sm_103a (constants as the
// PTX holds them).
__device__ __forceinline__ float TritonLog(float x) {
  float scaled = x;
  float exponent_bias = 0.0f;
  if (x < Bits(0x00800000U)) {  // a denormal input is scaled by 2^23
    scaled = MulRn(x, Bits(0x4B000000U));
    exponent_bias = Bits(0xC1B80000U);  // -23
  }
  const int32_t bits = __float_as_int(scaled);
  const int32_t exponent = (bits - 0x3F2AAAAB) & static_cast<int32_t>(0xFF800000U);
  const float mantissa = __int_as_float(bits - exponent);
  const float i = FmaRnFtz(__int2float_rn(exponent), Bits(0x34000000U), exponent_bias);
  const float f = AddRn(mantissa, Bits(0xBF800000U));  // m - 1
  float p = FmaRnFtz(Bits(0xBE055027U), f, Bits(0x3E1039F6U));
  p = FmaRnFtz(p, f, Bits(0xBDF8CDCCU));
  p = FmaRnFtz(p, f, Bits(0x3E0F2955U));
  p = FmaRnFtz(p, f, Bits(0xBE2AD8B9U));
  p = FmaRnFtz(p, f, Bits(0x3E4CED0BU));
  p = FmaRnFtz(p, f, Bits(0xBE7FFF22U));
  p = FmaRnFtz(p, f, Bits(0x3EAAAA78U));
  p = FmaRnFtz(p, f, Bits(0xBF000000U));  // -0.5
  p = FmaRnFtz(MulRn(f, p), f, f);
  float result = FmaRnFtz(i, Bits(0x3F317218U), p);  // + e * ln 2
  if (!(static_cast<uint32_t>(bits) < 0x7F800000U)) {  // +inf, NaN or negative
    result = FmaRnFtz(scaled, Bits(0x7F800000U), Bits(0x7F800000U));
  }
  return result;
}

// _log1p_neg_stable(value) = log(1 - value): a degree-8 series below 0.25, else a log.
// The Horner constants are the fp32 roundings of 1/8 .. 1/2 and 1.
__device__ __forceinline__ float Log1pNegStable(float value) {
  float p = FmaRn(value, Bits(0x3E000000U), Bits(0x3E124925U));  // 1/8, 1/7
  p = FmaRn(value, p, Bits(0x3E2AAAABU));                        // 1/6
  p = FmaRn(value, p, Bits(0x3E4CCCCDU));                        // 1/5
  p = FmaRn(value, p, Bits(0x3E800000U));                        // 1/4
  p = FmaRn(value, p, Bits(0x3EAAAAABU));                        // 1/3
  p = FmaRn(value, p, Bits(0x3F000000U));                        // 1/2
  p = FmaRn(value, p, Bits(0x3F800000U));                        // 1
  const float series = MulRn(SubRn(0.0f, value), p);
  const float direct = TritonLog(MaxF32(SubRn(Bits(0x3F800000U), value), Bits(0x33800000U)));
  return value < 0.25f ? series : direct;
}

// The Gumbel noise of token `id` at `position`: -log(-log1p_neg_stable(u)).
__device__ __forceinline__ float GumbelNoise(uint64_t seed, int64_t position, uint32_t id) {
  const float u = Murmur3Uniform32(seed, position, id);
  return SubRn(0.0f, TritonLog(SubRn(0.0f, Log1pNegStable(u))));
}

}  // namespace mm3v
