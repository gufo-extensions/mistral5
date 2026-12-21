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
/// (A select, not a branch: inside other control flow the compiler keeps
/// an early return as one.)
__device__ __forceinline__ std::uint16_t F32ToBf16(float x) {
  const std::uint32_t bits = __float_as_uint(x);
  const std::uint32_t rounded = bits + 0x7FFFU + ((bits >> 16) & 1U);
  const std::uint32_t nan = bits | 0x00400000U;
  return static_cast<std::uint16_t>(
      ((bits & 0x7FFFFFFFU) > 0x7F800000U ? nan : rounded) >> 16);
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

/// A block barrier for LDS: waits for the wave's own LDS operations only.
/// __syncthreads' workgroup fence also waits for every global load in
/// flight (s_waitcnt vmcnt(0)), so loads issued ahead (a prefetched step of
/// weights) would complete at each barrier instead of while the products
/// run. (As the LdsBarrier of Gufo's native NemoChonk kernels.)
__device__ __forceinline__ void LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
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

/// Sixteen e4m3 codes (byte j = column j) as eight FP16 pairs of 2^-8 times
/// their values, exactly: FP16's exponent bias is 8 more than e4m3's, so a
/// code's 7 magnitude bits move under FP16's and its sign to FP16's (codes
/// with a zero exponent give FP16 subnormals of the same mantissa).
__device__ __forceinline__ void E4m3AsHalf(uint4 codes, std::uint32_t* w) {
  const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const std::uint32_t z = __builtin_amdgcn_perm(
          0U, words[i], j == 0 ? 0x0C010C00U : 0x0C030C02U);
      // The sign (bit 7) carries into bit 8, then everything moves up by 7.
      w[2 * i + j] = (z + (z & 0x00800080U)) << 7;
    }
  }
}

/// Sixteen MXINT8 codes (biased by 128; byte j = column j) times
/// 2^(e - 127) as eight BF16 pairs, for 1 <= e <= 247 (QuantizeMxint8Rows):
/// u * 2^(e - 127) and -128 * 2^(e - 127) are exact, so the FMA's sum
/// (u - 128) * 2^(e - 127) is too, a normal number with at most 7
/// significant bits.
__device__ __forceinline__ void WidenI8(uint4 codes, std::uint32_t e,
                                        std::uint32_t* w) {
  const float scale = __uint_as_float(e << 23);
  const float bias = -128.0F * scale;
  const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t x = words[i];
    const float v0 = fmaf(static_cast<float>(x & 0xFFU), scale, bias);
    const float v1 = fmaf(static_cast<float>((x >> 8) & 0xFFU), scale, bias);
    const float v2 = fmaf(static_cast<float>((x >> 16) & 0xFFU), scale, bias);
    const float v3 = fmaf(static_cast<float>(x >> 24), scale, bias);
    w[2 * i] = Pack(v0, v1);
    w[2 * i + 1] = Pack(v2, v3);
  }
}

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));

/// Sixteen Q8_0 codes (biased by 128; byte j = column j) times their F16
/// scale `d` as eight F16 pairs (the matrix cores' Q8_0 operands), each
/// product rounded once to nearest even: a code's byte u under 0x64 is the
/// F16 number 1024 + u, and minus 1152 the code itself. A product's error is
/// at most 2^-11 of it (d / 16 for codes up to 128) or, as an F16 subnormal,
/// 2^-25: below Q8_0's own step d for every scale from 2^-21 on.
__device__ __forceinline__ void WidenQ8Half(uint4 codes, _Float16 d,
                                            std::uint32_t* w) {
  const HalfPair bias = {static_cast<_Float16>(-1152.0F),
                         static_cast<_Float16>(-1152.0F)};
  const HalfPair scale = {d, d};
  const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t lo =
        __builtin_amdgcn_perm(0x64646464U, words[i], 0x04010400U);
    const std::uint32_t hi =
        __builtin_amdgcn_perm(0x64646464U, words[i], 0x04030402U);
    w[2 * i] = __builtin_bit_cast(
        std::uint32_t, (__builtin_bit_cast(HalfPair, lo) + bias) * scale);
    w[2 * i + 1] = __builtin_bit_cast(
        std::uint32_t, (__builtin_bit_cast(HalfPair, hi) + bias) * scale);
  }
}

/// Eight BF16 values (16 bytes) as F16, rounded toward zero: exact for zero
/// and every magnitude from 2^-17 up to 65504 (BF16 keeps 8 significant
/// bits); smaller ones lose bits below 2^-24, larger ones become 65504.
__device__ __forceinline__ uint4 Bf16ToHalf(uint4 v) {
  const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
  std::uint32_t h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    h[i] = __builtin_bit_cast(
        std::uint32_t,
        __builtin_amdgcn_cvt_pkrtz(__uint_as_float(words[i] << 16),
                                   __uint_as_float(words[i] & 0xFFFF0000U)));
  return uint4{h[0], h[1], h[2], h[3]};
}

using Bf16Pair = __bf16 __attribute__((ext_vector_type(2)));

/// acc + a.lo * b.lo + a.hi * b.hi for two BF16 pairs.
__device__ __forceinline__ float Dot2(std::uint32_t a, std::uint32_t b,
                                      float acc) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(Bf16Pair, a),
                                         __builtin_bit_cast(Bf16Pair, b), acc,
                                         false);
}

/// Sixteen BF16 activations (32 bytes) as eight pairs.
__device__ __forceinline__ void LoadPairs(const std::uint16_t* x,
                                          std::uint32_t* p) {
  const auto* q = reinterpret_cast<const uint4*>(x);
  const uint4 a = q[0];
  const uint4 b = q[1];
  p[0] = a.x;
  p[1] = a.y;
  p[2] = a.z;
  p[3] = a.w;
  p[4] = b.x;
  p[5] = b.y;
  p[6] = b.z;
  p[7] = b.w;
}

/// The decode products' sum of one lane's sixteen values for one activation
/// row (gemm.hip's GemvKernel, and the exact rows of the screened head):
/// the eight pair products from zero, in order.
__device__ __forceinline__ float GemvBlock(const std::uint32_t* pairs,
                                           const std::uint32_t* xs) {
  float block = 0.0F;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    block = Dot2(pairs[i], xs[i], block);
  return block;
}

}  // namespace gufo::models::mistral5::rocm

#endif  // GUFO_MODELS_MISTRAL5_KERNELS_ROCM_COMMON_HIP_HPP_
