#ifndef GUFO_MODELS_MISTRAL5_KERNELS_ROCM_COMMON_HIP_HPP_
#define GUFO_MODELS_MISTRAL5_KERNELS_ROCM_COMMON_HIP_HPP_

// Device helpers shared by the Mistral 5 kernels: number formats and wave
// reductions. Waves are 32 lanes (gfx11).

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::mistral5::rocm {

constexpr int kWave = 32;

__device__ __forceinline__ float Bf16ToF32(std::uint16_t bits) {
  return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

/// FP32 to BF16, round to nearest even; NaN stays a quiet NaN.
__device__ __forceinline__ std::uint16_t F32ToBf16(float x) {
  std::uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<std::uint16_t>((bits >> 16) | 0x40U);
  bits += 0x7FFFU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

/// The value FP32 x takes once stored as BF16.
__device__ __forceinline__ float RoundBf16(float x) {
  return Bf16ToF32(F32ToBf16(x));
}

/// Low and high BF16 of a 32-bit word.
__device__ __forceinline__ float Bf16Lo(std::uint32_t w) {
  return __uint_as_float(w << 16);
}
__device__ __forceinline__ float Bf16Hi(std::uint32_t w) {
  return __uint_as_float(w & 0xFFFF0000U);
}

/// OCP float8_e4m3fn code to FP32 (0x7F/0xFF are NaN).
__device__ __forceinline__ float E4m3ToF32(std::uint32_t code) {
  const std::uint32_t e = (code >> 3) & 15U;
  const std::uint32_t m = code & 7U;
  float v = e == 0 ? static_cast<float>(m) * 0x1p-9F
                   : __uint_as_float(((e + 120U) << 23) | (m << 20));
  if ((code & 0x7FU) == 0x7FU)
    v = __uint_as_float(0x7FC00000U);
  return (code & 0x80U) != 0 ? -v : v;
}

/// FP32 to float8_e4m3fn: clamped to +-448, then rounded to nearest even
/// (the reference's `clamp(...).to(float8_e4m3fn)`).
__device__ __forceinline__ std::uint32_t F32ToE4m3(float x) {
  const std::uint32_t sign = (__float_as_uint(x) >> 24) & 0x80U;
  const float a = fminf(fabsf(x), 448.0F);
  if (a < 0x1p-6F)
    return sign | static_cast<std::uint32_t>(__builtin_rintf(a * 512.0F));
  const std::uint32_t bits = __float_as_uint(a);
  const std::uint32_t r = (bits + 0x7FFFFU + ((bits >> 20) & 1U)) >> 20;
  return sign | (r - (120U << 3));
}

/// E2M1 nibble to FP32: {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 the sign.
__device__ __forceinline__ float E2m1ToF32(std::uint32_t nibble) {
  // Twice the magnitude is an integer: {0, 1, 2, 3, 4, 6, 8, 12}.
  const std::uint32_t twice =
      __builtin_amdgcn_perm(0x0C080604U, 0x03020100U, nibble & 7U) & 0xFFU;
  const float v = static_cast<float>(twice) * 0.5F;
  return (nibble & 8U) != 0 ? -v : v;
}

/// E8M0 scale code to FP32: 2^(code - 127); code 0 is 2^-127 (subnormal).
__device__ __forceinline__ float E8m0ToF32(std::uint32_t code) {
  return code == 0 ? 0x1p-127F : __uint_as_float(code << 23);
}

/// Smallest power of two >= y for normal y, 0 for 0 (the fp8 cache rule).
__device__ __forceinline__ float Pow2Ceil(float y) {
  return __uint_as_float((__float_as_uint(y) + 0x007FFFFFU) & 0x7F800000U);
}

/// Sum over a wave; every lane gets the same sum. That needs the sources'
/// -ffp-contract=off: contracted, `WaveSum(a * b)` fuses the product into
/// the first step's add, and each lane keeps its own product unrounded.
__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = kWave / 2; offset > 0; offset >>= 1)
    v += __shfl_xor(v, offset, kWave);
  return v;
}

__device__ __forceinline__ float WaveMax(float v) {
#pragma unroll
  for (int offset = kWave / 2; offset > 0; offset >>= 1)
    v = fmaxf(v, __shfl_xor(v, offset, kWave));
  return v;
}

/// Sum over a block of `threads` (a multiple of 32, at most 1024); every
/// thread gets the result. `scratch` holds threads / 32 floats.
__device__ __forceinline__ float BlockSum(float v, float* scratch,
                                          int threads) {
  v = WaveSum(v);
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  __syncthreads();
  if (lane == 0)
    scratch[wave] = v;
  __syncthreads();
  float total = 0.0F;
  for (int w = 0; w < threads / kWave; ++w)
    total += scratch[w];
  return total;
}

__device__ __forceinline__ float BlockMax(float v, float* scratch,
                                          int threads) {
  v = WaveMax(v);
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  __syncthreads();
  if (lane == 0)
    scratch[wave] = v;
  __syncthreads();
  float m = scratch[0];
  for (int w = 1; w < threads / kWave; ++w)
    m = fmaxf(m, scratch[w]);
  return m;
}

// ------------------------------------------------------------ matrix cores
//
// __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c): lane l holds row
// l % 16 of A and column l % 16 of B, 16 consecutive reduction elements each
// (lanes l and l + 16 hold the same ones); element i of the accumulator is
// row 2i + l / 16, column l % 16.

using Fragment = unsigned short __attribute__((ext_vector_type(16)));
using Accumulator = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ Fragment Load16(const void* p) {
  union {
    Fragment v;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *static_cast<const uint4*>(p);
  cvt.u[1] = *(static_cast<const uint4*>(p) + 1);
  return cvt.v;
}

/// Two exact BF16 values (at most 8 significant bits) as a packed pair.
__device__ __forceinline__ std::uint32_t Pack(float lo, float hi) {
  return __builtin_amdgcn_perm(__float_as_uint(hi), __float_as_uint(lo),
                               0x07060302U);
}

union FragmentWords {
  Fragment v;
  std::uint32_t w[8];
};

// Widening to BF16. Every weight times its E8M0 scale 2^(e - 127) is exact
// in FP32 (FP32 subnormals included), and its BF16 is the upper half (Pack);
// every path below computes that product.

/// Two e4m3 codes (bits 0-7 and 16-23 of `x`) times `f` * `g` as a BF16
/// pair. Moved to bits 7-15, a code is an FP16 number of 2^-8 times its
/// value (subnormal codes subnormal FP16 numbers), which converts exactly.
template <bool kTwoFactors>
__device__ __forceinline__ std::uint32_t E4m3Pair(std::uint32_t x, float f,
                                                  float g) {
  const std::uint32_t h = ((x & 0x007F007FU) << 7) | ((x & 0x00800080U) << 8);
  float lo = static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<std::uint16_t>(h)));
  float hi = static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<std::uint16_t>(h >> 16)));
  lo *= f;
  hi *= f;
  if constexpr (kTwoFactors) {
    lo *= g;
    hi *= g;
  }
  return Pack(lo, hi);
}

/// Sixteen e4m3 codes (byte j = column j) as eight BF16 pairs.
__device__ __forceinline__ void WidenE4m3(uint4 codes, std::uint32_t e,
                                          std::uint32_t* w) {
  const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
  if (e <= 246U) {
    // 2^8 * 2^(e - 127) is a normal FP32 number.
    const float f = __uint_as_float((e + 8U) << 23);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[2 * i] = E4m3Pair<false>(
          __builtin_amdgcn_perm(0U, words[i], 0x0C010C00U), f, 1.0F);
      w[2 * i + 1] = E4m3Pair<false>(
          __builtin_amdgcn_perm(0U, words[i], 0x0C030C02U), f, 1.0F);
    }
  } else {
    const float g = __uint_as_float(e << 23);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[2 * i] = E4m3Pair<true>(
          __builtin_amdgcn_perm(0U, words[i], 0x0C010C00U), 256.0F, g);
      w[2 * i + 1] = E4m3Pair<true>(
          __builtin_amdgcn_perm(0U, words[i], 0x0C030C02U), 256.0F, g);
    }
  }
}

}  // namespace gufo::models::mistral5::rocm

#endif  // GUFO_MODELS_MISTRAL5_KERNELS_ROCM_COMMON_HIP_HPP_
