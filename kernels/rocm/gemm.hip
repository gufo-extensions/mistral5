#include "kernels/rocm/gemm.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "kernels/rocm/common.hip.hpp"

namespace gufo::models::mistral5::rocm {
namespace {

/// Waves of a matrix-core block by default (GemmKernel), 16 weight rows
/// (output columns) each.
constexpr int kWaves = 4;
/// Reduction columns per step.
constexpr int kTileK = 64;
/// Steps per precision segment: a WMMA chain that adds into a large
/// accumulator rounds toward zero on gfx11, so the reduction columns run as
/// chains of kSegmentSteps steps (sixteen WMMAs) from zero, added in order in
/// FP32. Measured at K = 3072 (N(0, 1) activations, N(0, 0.02) weights), the
/// mean error relative to sum |ab| is 8.0e-8 for one chain over all columns,
/// 4.6e-9 for chains of 16 WMMAs and 3.1e-9 for chains of 8 (an FP32 FMA
/// chain: 9.4e-9); chains of 8 cost the prefill products about 3 %, chains
/// of 16 about 1 %.
constexpr int kSegmentSteps = 4;
/// Row blocks of a dense product's block group (GemmKernel).
constexpr int kDenseGroupBlocks = 4;
/// Row stride of the activation tile in LDS: 144 bytes keeps the 16-byte
/// reads of eight consecutive rows on distinct banks.
constexpr int kLdsStride = kTileK + 8;

using Format = WeightFormat;

enum class Epilogue {
  kBf16,          ///< bf16(acc)
  kF32,           ///< acc
  kClampedRelu2,  ///< ProductOut::kBf16ClampedRelu2
  kExpertUp,      ///< ExpertUpKernel's activation
  kExpertDown,    ///< bf16(acc * gate)
};

struct Weights {
  const void* data{nullptr};             ///< BF16 rows or codes
  /// Per 32 columns: E8M0 (MX formats) or F16 (kQ8_0), [rows][cols / 32].
  const std::uint8_t* scales{nullptr};
  int rows{0};
  int cols{0};
  int per_split{0};        ///< steps per decode wave, kSegmentSteps * n
  /// kSegmentSteps as an argument of the prefill kernel: as a constant the
  /// compiler unrolls its step loop by segments and spills (BF16: 223 -> 256
  /// VGPRs and 92 bytes of scratch per lane).
  int segment_steps{kSegmentSteps};
  std::size_t pitch{0};    ///< bytes from one row of `data` to the next
};

/// The activation rows of a product. Dense: rows first.. of x and out.
/// Grouped: the chunk's assignments a read x row a / x_divisor and write
/// out row a.
struct Rows {
  const std::uint16_t* x{nullptr};
  int x_stride{0};
  void* out{nullptr};
  int out_stride{0};
  int rows{0};
  const std::int32_t* order{nullptr};
  const std::int32_t* chunks{nullptr};
  const std::int32_t* chunk_count{nullptr};
  int x_divisor{1};
  const float* gates{nullptr};
};

/// Byte tables of the BF16 magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} times
/// 2^(e - 127), indexed by the magnitude code: valid for 2 <= e <= 252,
/// where all of them are normal numbers.
struct E2m1Table {
  std::uint32_t lo_a, lo_b, hi_a, hi_b;
};

__device__ __forceinline__ E2m1Table E2m1TableFor(std::uint32_t e) {
  const std::uint32_t d = (e - 127U) << 7;  // modulo 2^32
  const std::uint32_t t1 = 0x3F00U + d, t2 = 0x3F80U + d, t3 = 0x3FC0U + d,
                      t4 = 0x4000U + d, t5 = 0x4040U + d, t6 = 0x4080U + d,
                      t7 = 0x40C0U + d;
  E2m1Table t;
  t.lo_a = ((t1 & 0xFFU) << 8) | ((t2 & 0xFFU) << 16) | ((t3 & 0xFFU) << 24);
  t.lo_b = (t4 & 0xFFU) | ((t5 & 0xFFU) << 8) | ((t6 & 0xFFU) << 16) |
           ((t7 & 0xFFU) << 24);
  t.hi_a = (((t1 >> 8) & 0xFFU) << 8) | (((t2 >> 8) & 0xFFU) << 16) |
           (((t3 >> 8) & 0xFFU) << 24);
  t.hi_b = ((t4 >> 8) & 0xFFU) | (((t5 >> 8) & 0xFFU) << 8) |
           (((t6 >> 8) & 0xFFU) << 16) | (((t7 >> 8) & 0xFFU) << 24);
  return t;
}

/// Eight e2m1 values (byte j holds column 2j in its low nibble and 2j + 1 in
/// its high nibble) as four BF16 pairs.
__device__ __forceinline__ void WidenE2m1(std::uint32_t codes,
                                          const E2m1Table& t,
                                          std::uint32_t* w) {
  const std::uint32_t even = codes & 0x0F0F0F0FU;
  const std::uint32_t odd = (codes >> 4) & 0x0F0F0F0FU;
  const std::uint32_t me = even & 0x07070707U;
  const std::uint32_t mo = odd & 0x07070707U;
  const std::uint32_t lo_e = __builtin_amdgcn_perm(t.lo_b, t.lo_a, me);
  const std::uint32_t hi_e = __builtin_amdgcn_perm(t.hi_b, t.hi_a, me) |
                             ((even & 0x08080808U) << 4);
  const std::uint32_t lo_o = __builtin_amdgcn_perm(t.lo_b, t.lo_a, mo);
  const std::uint32_t hi_o = __builtin_amdgcn_perm(t.hi_b, t.hi_a, mo) |
                             ((odd & 0x08080808U) << 4);
  // (lo, hi) byte pairs: columns 0, 2 | 4, 6 and 1, 3 | 5, 7.
  const std::uint32_t e01 = __builtin_amdgcn_perm(hi_e, lo_e, 0x05010400U);
  const std::uint32_t e23 = __builtin_amdgcn_perm(hi_e, lo_e, 0x07030602U);
  const std::uint32_t o01 = __builtin_amdgcn_perm(hi_o, lo_o, 0x05010400U);
  const std::uint32_t o23 = __builtin_amdgcn_perm(hi_o, lo_o, 0x07030602U);
  w[0] = __builtin_amdgcn_perm(o01, e01, 0x05040100U);
  w[1] = __builtin_amdgcn_perm(o01, e01, 0x07060302U);
  w[2] = __builtin_amdgcn_perm(o23, e23, 0x05040100U);
  w[3] = __builtin_amdgcn_perm(o23, e23, 0x07060302U);
}

/// Thirty-two e2m1 values (16 bytes) of one scale as sixteen BF16 pairs.
__device__ __forceinline__ void WidenE2m1(uint4 codes, std::uint32_t e,
                                          std::uint32_t* w) {
  const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
  if (e >= 2U && e <= 252U) {
    const E2m1Table t = E2m1TableFor(e);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      WidenE2m1(words[i], t, w + 4 * i);
  } else {
    const float scale = E8m0ToF32(e);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const std::uint32_t byte = (words[j / 4] >> (8 * (j % 4))) & 0xFFU;
      w[j] = Pack(E2m1ToF32(byte & 15U) * scale, E2m1ToF32(byte >> 4) * scale);
    }
  }
}

// The weights of one step (kTileK columns) of the lane's row as loaded,
// widened when used: loads in flight do not wait for the widening. BF16: all
// 64 columns. MXFP8, MXINT8, MXFP4 and Q8_0: half-wave h loads columns 32h ..
// 32h + 31 and widens them with their scale (BF16 values; Q8_0: F16 values,
// WidenQ8Half, multiplied with F16 activations); the halves exchange the
// results.
template <Format kFormat>
struct RawStep;

template <>
struct RawStep<Format::kBf16> {
  uint4 v[8];
};

template <>
struct RawStep<Format::kMxfp8> {
  uint4 v[2];
  std::uint32_t e;      ///< the word holding the scale
  std::uint32_t shift;  ///< of the scale byte in it
};

template <>
struct RawStep<Format::kMxint8> : RawStep<Format::kMxfp8> {};

template <>
struct RawStep<Format::kMxfp4> {
  uint4 v;
  std::uint32_t e;
  std::uint32_t shift;
};

template <>
struct RawStep<Format::kMxfp4Planes> : RawStep<Format::kMxfp4> {};

template <>
struct RawStep<Format::kQ8_0> {
  uint4 v[2];
  /// The F16 scales of the step's two blocks of 32 columns (low half: the
  /// first), one aligned word: k0 / 32 and cols / 32 are even.
  std::uint32_t d;
};

/// v from lane L ^ kMask of the same row of 16 lanes (DPP row_xmask).
template <int kMask>
__device__ __forceinline__ std::uint32_t XorRow16(std::uint32_t v) {
  return static_cast<std::uint32_t>(__builtin_amdgcn_update_dpp(
      0, static_cast<int>(v), 0x160 | kMask, 0xF, 0xF, false));
}

/// Swaps the low bit of the lane with the low bit of the byte position in d
/// (byte p % 4 of d[p / 4]) across each pair of lanes: an even lane sends
/// bytes 1 and 3 of each word and receives its partner's bytes 0 and 2 in
/// their place.
__device__ __forceinline__ void SwapOddBytes(std::uint32_t* d, int j) {
  const bool odd = (j & 1) != 0;
#pragma unroll
  for (int q = 0; q < 4; q += 2) {
    const std::uint32_t a = d[q];
    const std::uint32_t b = d[q + 1];
    const std::uint32_t send =
        odd ? (a & 0xFFU) | ((a >> 8) & 0xFF00U) | ((b & 0xFFU) << 16) |
                  ((b << 8) & 0xFF000000U)
            : ((a >> 8) & 0xFFU) | ((a >> 16) & 0xFF00U) |
                  ((b << 8) & 0xFF0000U) | (b & 0xFF000000U);
    const std::uint32_t r = XorRow16<1>(send);
    if (odd) {
      d[q] = (a & 0xFF00FF00U) | (r & 0xFFU) | ((r & 0xFF00U) << 8);
      d[q + 1] =
          (b & 0xFF00FF00U) | ((r >> 16) & 0xFFU) | ((r >> 8) & 0xFF0000U);
    } else {
      d[q] = (a & 0x00FF00FFU) | ((r & 0xFFU) << 8) | ((r & 0xFF00U) << 16);
      d[q + 1] = (b & 0x00FF00FFU) | ((r >> 8) & 0xFF00U) | (r & 0xFF000000U);
    }
  }
}

template <Format kFormat>
__device__ __forceinline__ void LoadRaw(const Weights& w, std::size_t row,
                                        int k0, int half,
                                        RawStep<kFormat>& r) {
  const auto* data = static_cast<const std::uint8_t*>(w.data) + row * w.pitch;
  if constexpr (kFormat == Format::kBf16) {
    const auto* p = reinterpret_cast<const uint4*>(data + k0 * 2);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      r.v[i] = p[i];
  } else if constexpr (kFormat == Format::kQ8_0) {
    const std::size_t at = row * (w.cols / 32) + k0 / 32;
    r.d = *reinterpret_cast<const std::uint32_t*>(w.scales + at * 2);
    const auto* p = reinterpret_cast<const uint4*>(data + k0 + 32 * half);
    r.v[0] = p[0];
    r.v[1] = p[1];
  } else if constexpr (kFormat == Format::kMxfp4Planes) {
    // Row `row` of the experts' rows (expert * rows + its row). Lane j of a
    // row of 16 lanes loads two rows (its own and its partner's, j ^ 1) of
    // planes j % 2, j % 2 + 2, ..., 16 contiguous bytes of each plane per
    // row of lanes; Widen's exchange (SwapOddBytes) then hands each lane its
    // own row's sixteen bytes (here it would wait for the loads and stall
    // the loads queued behind them). Measured with the products bench at
    // 2048 rows: 16.4 ms against 16.8 for one byte per load, 16.5 for four
    // or eight bytes (two or three exchanges), 20.4 for sixteen (four), and
    // 15.5 ms for the row layout.
    const auto all = static_cast<std::uint32_t>(row);
    const auto rows = static_cast<std::uint32_t>(w.rows);
    const std::uint32_t expert = all / rows;
    const std::uint32_t own = all - expert * rows;
    const auto b = static_cast<std::uint32_t>(k0 / 32 + half);
    const auto* first =
        static_cast<const std::uint8_t*>(w.data) +
        ((static_cast<std::size_t>(expert) * (w.cols / 32) + b) * 16 +
         threadIdx.x % 2U) *
            rows +
        (own & ~1U);
    std::uint32_t t[8];
#pragma unroll
    for (int u = 0; u < 8; ++u)
      t[u] = *reinterpret_cast<const std::uint16_t*>(first + 2 * u * rows);
    r.v = uint4{t[0] | (t[1] << 16), t[2] | (t[3] << 16), t[4] | (t[5] << 16),
                t[6] | (t[7] << 16)};
    r.e = *reinterpret_cast<const std::uint32_t*>(
        w.scales +
        ((static_cast<std::size_t>(expert) * (w.cols / 128) + b / 4) * rows +
         own) *
            4);
    r.shift = (b % 4) * 8U;
  } else {
    // The scale byte from its aligned word: byte loads get packed into the
    // halves of one register (d16 loads), which makes every later load of
    // the pair wait for the earlier one.
    const std::size_t at = row * (w.cols / 32) + k0 / 32 + half;
    const std::uint32_t word =
        *reinterpret_cast<const std::uint32_t*>(w.scales + (at & ~std::size_t{3}));
    if constexpr (kFormat == Format::kMxfp8 || kFormat == Format::kMxint8) {
      const auto* p = reinterpret_cast<const uint4*>(data + k0 + 32 * half);
      r.v[0] = p[0];
      r.v[1] = p[1];
    } else {
      r.v = *reinterpret_cast<const uint4*>(data + k0 / 2 + 16 * half);
    }
    r.e = word;
    r.shift = static_cast<std::uint32_t>(at & 3U) * 8U;
  }
}

/// The step's four fragments of sixteen columns from RawStep.
template <Format kFormat>
__device__ __forceinline__ void Widen(const RawStep<kFormat>& r, int half,
                                      Fragment* b) {
  if constexpr (kFormat == Format::kBf16) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      union {
        Fragment v;
        uint4 u[2];
      } cvt;
      cvt.u[0] = r.v[2 * s];
      cvt.u[1] = r.v[2 * s + 1];
      b[s] = cvt.v;
    }
  } else {
    FragmentWords mine[2];
    std::uint32_t e = 0;
    if constexpr (kFormat != Format::kQ8_0)
      e = (r.e >> r.shift) & 0xFFU;
    if constexpr (kFormat == Format::kMxfp8) {
      WidenE4m3(r.v[0], e, mine[0].w);
      WidenE4m3(r.v[1], e, mine[1].w);
    } else if constexpr (kFormat == Format::kMxint8) {
      WidenI8(r.v[0], e, mine[0].w);
      WidenI8(r.v[1], e, mine[1].w);
    } else if constexpr (kFormat == Format::kQ8_0) {
      const auto d = __builtin_bit_cast(
          _Float16, static_cast<std::uint16_t>(half == 0 ? r.d & 0xFFFFU
                                                         : r.d >> 16));
      WidenQ8Half(r.v[0], d, mine[0].w);
      WidenQ8Half(r.v[1], d, mine[1].w);
    } else {
      uint4 codes = r.v;
      if constexpr (kFormat == Format::kMxfp4Planes) {
        std::uint32_t t[4] = {codes.x, codes.y, codes.z, codes.w};
        SwapOddBytes(t, static_cast<int>(threadIdx.x));
        codes = uint4{t[0], t[1], t[2], t[3]};
      }
      std::uint32_t words[16];
      WidenE2m1(codes, e, words);
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        mine[0].w[d] = words[d];
        mine[1].w[d] = words[8 + d];
      }
    }
    // Half 0 widened fragments 0 and 1, half 1 fragments 2 and 3.
    FragmentWords own[2];
    FragmentWords other[2];
#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const std::uint32_t theirs = __builtin_amdgcn_permlanex16(
            mine[f].w[d], mine[f].w[d], 0x76543210U, 0xFEDCBA98U, false,
            false);
        own[f].w[d] = half == 0 ? mine[f].w[d] : theirs;
        other[f].w[d] = half == 0 ? theirs : mine[f].w[d];
      }
    }
    b[0] = own[0].v;
    b[1] = own[1].v;
    b[2] = other[0].v;
    b[3] = other[1].v;
  }
}

/// a * b + c on the matrix cores: BF16 operands, Q8_0's F16 (Widen).
template <Format kFormat>
__device__ __forceinline__ Accumulator Mma(Fragment a, Fragment b,
                                           Accumulator c) {
  if constexpr (kFormat == Format::kQ8_0)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
        __builtin_bit_cast(Half16, a), __builtin_bit_cast(Half16, b), c);
  else
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

/// An activation tile's 16-byte piece as the matrix cores read it: F16 for
/// Q8_0 (Bf16ToHalf), BF16 otherwise.
template <Format kFormat>
__device__ __forceinline__ uint4 Stage(uint4 piece) {
  if constexpr (kFormat == Format::kQ8_0)
    return Bf16ToHalf(piece);
  else
    return piece;
}

/// One step's products into the tiles' segment sums: four WMMAs per tile
/// (b the step's fragments, the activation tile `tile` in LDS).
template <Format kFormat, int kMTiles, int kActive>
__device__ __forceinline__ void StepProducts(Accumulator* acc,
                                             const std::uint16_t* tile,
                                             int column, const Fragment* b) {
#pragma unroll
  for (int s = 0; s < 4; ++s) {
#pragma unroll
    for (int t = 0; t < kMTiles; ++t) {
      if (t < kActive) {
        const Fragment a =
            Load16(tile + (t * 16 + column) * kLdsStride + s * 16);
        acc[t] = Mma<kFormat>(a, b[s], acc[t]);
      }
    }
  }
}

/// The experts' activation of an up-product sum, as BF16 bits: bf16(t^2),
/// t = relu(bf16(16 tanh(h / 16))), h = bf16(acc).
__device__ __forceinline__ std::uint16_t ExpertUpBits(float acc) {
  const float h = RoundBf16(acc);
  float t = RoundBf16(16.0F * tanhf(h / 16.0F));
  t = t < 0.0F ? 0.0F : t;
  return F32ToBf16(t * t);
}

/// ExpertUpBits with a table of its values for h in [1, 64): the BF16 bits
/// of h from kUpTableFirst on index it. Below 1, 16 tanh(h / 16) rounds to
/// h, so the activation is bf16(h^2) (0 for h <= 0); from 64 on it rounds
/// to 16 (bf16(256)). CheckActivationTables compares every BF16 h with
/// ExpertUpBits.
constexpr std::uint32_t kUpTableFirst = 0x3F80U;
constexpr int kUpTable = 768;

__device__ __forceinline__ void FillUpTable(std::uint16_t* table, int thread,
                                            int threads) {
  for (int i = thread; i < kUpTable; i += threads)
    table[i] = ExpertUpBits(
        __uint_as_float((kUpTableFirst + static_cast<std::uint32_t>(i)) << 16));
}

__device__ __forceinline__ std::uint16_t ExpertUpBits(
    float acc, const std::uint16_t* table) {
  // Every candidate computed, then selected (the compiler keeps a
  // conditional arm or load as a branch).
  const float h = RoundBf16(acc);
  const std::uint32_t i = (__float_as_uint(h) >> 16) - kUpTableFirst;
  constexpr auto kLast = static_cast<std::uint32_t>(kUpTable - 1);
  const std::uint16_t listed = table[i < kLast ? i : kLast];
  const std::uint16_t square = F32ToBf16(h * h);
  std::uint16_t v = h <= 0.0F ? std::uint16_t{0} : square;
  v = h >= 64.0F ? std::uint16_t{0x4380U} : v;
  return i <= kLast ? listed : v;
}

/// The dense products' clamped relu2 as BF16 bits: bf16(t^2),
/// t = relu(16 tanh(a / 16)), a = bf16(acc).
__device__ __forceinline__ std::uint16_t ClampedRelu2Bits(float acc) {
  const float a = RoundBf16(acc);
  float t = 16.0F * tanhf(a * (1.0F / 16.0F));
  t = t < 0.0F ? 0.0F : t;  // relu keeps NaN
  return F32ToBf16(t * t);
}

/// ClampedRelu2Bits with a table of its values for a in [2^-8, 64) (the
/// BF16 bits of a from kRelu2TableFirst on index it): below 2^-8, tanhf
/// returns its argument, so the activation is bf16(a^2) (0 for a <= 0);
/// from 64 on t^2 rounds to 256. CheckActivationTables compares every BF16
/// a with ClampedRelu2Bits.
constexpr std::uint32_t kRelu2TableFirst = 0x3B80U;
constexpr int kRelu2Table = 0x4280 - 0x3B80;

__device__ __forceinline__ void FillRelu2Table(std::uint16_t* table,
                                               int thread, int threads) {
  for (int i = thread; i < kRelu2Table; i += threads)
    table[i] = ClampedRelu2Bits(__uint_as_float(
        (kRelu2TableFirst + static_cast<std::uint32_t>(i)) << 16));
}

__device__ __forceinline__ std::uint16_t ClampedRelu2Bits(
    float acc, const std::uint16_t* table) {
  // As ExpertUpBits with its table: every candidate, then a select.
  const float a = RoundBf16(acc);
  const std::uint32_t i = (__float_as_uint(a) >> 16) - kRelu2TableFirst;
  constexpr auto kLast = static_cast<std::uint32_t>(kRelu2Table - 1);
  const std::uint16_t listed = table[i < kLast ? i : kLast];
  const std::uint16_t square = F32ToBf16(a * a);
  std::uint16_t v = a <= 0.0F ? std::uint16_t{0} : square;
  v = a >= 64.0F ? std::uint16_t{0x4380U} : v;
  return i <= kLast ? listed : v;
}

template <Epilogue kEpilogue>
__device__ __forceinline__ void Store(const Rows& r, int out_row, int n,
                                      float acc) {
  const std::size_t i = static_cast<std::size_t>(out_row) * r.out_stride + n;
  if constexpr (kEpilogue == Epilogue::kF32) {
    static_cast<float*>(r.out)[i] = acc;
  } else if constexpr (kEpilogue == Epilogue::kBf16) {
    static_cast<std::uint16_t*>(r.out)[i] = F32ToBf16(acc);
  } else if constexpr (kEpilogue == Epilogue::kClampedRelu2) {
    static_cast<std::uint16_t*>(r.out)[i] = ClampedRelu2Bits(acc);
  } else if constexpr (kEpilogue == Epilogue::kExpertUp) {
    static_cast<std::uint16_t*>(r.out)[i] = ExpertUpBits(acc);
  } else {
    static_cast<std::uint16_t*>(r.out)[i] = F32ToBf16(acc * r.gates[out_row]);
  }
}

// A block of kBlockWaves waves computes 16 weight rows per wave for up to
// 16 * kMTiles activation rows. Each step stages 64 columns of the
// activation rows in LDS, shared by the waves; every wave reads its own
// weight rows from memory and widens them in registers (BF16; Q8_0: F16). A lane L holds activation row
// L % 16 and weight row L % 16 with sixteen consecutive columns (both
// half-waves alike); element i of its accumulator is activation row
// 2i + L / 16 and weight row L % 16. Rows beyond the block's count are zero
// and not stored.
template <Format kFormat, Epilogue kEpilogue, bool kGrouped, int kMTiles,
          int kBlockWaves = kWaves>
__global__ __launch_bounds__(kBlockWaves* kWave) void GemmKernel(Weights w,
                                                                 Rows r) {
  constexpr int kRows = 16 * kMTiles;
  constexpr int kBlockThreads = kBlockWaves * kWave;
  constexpr int kBlockN = 16 * kBlockWaves;
  // The thread's 16-byte pieces of each step's activation tile.
  constexpr int kPieces = kRows * (kTileK / 8) / kBlockThreads;
  static_assert(kPieces >= 1 && kRows * (kTileK / 8) % kBlockThreads == 0);
  // Two tiles but for BF16's dense loop (run_dense).
  constexpr bool kSteps = kGrouped || kFormat != Format::kBf16;
  __shared__ __attribute__((aligned(16)))
  std::uint16_t tiles[kSteps ? 2 : 1][kRows * kLdsStride];
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  int first = 0;
  int count = 0;
  std::size_t base = 0;
  // Grouped: a chunk's weight tiles first, so that its activation rows stay
  // in the cache while every weight row of its expert is read once. Dense
  // (one-dimensional grid): groups of kDenseGroupBlocks row blocks, each
  // group over all weight tiles, its row blocks first: the blocks in flight
  // share a few row blocks of activations, which then stay in L2, and each
  // tile of weight rows is read once per group. With all row blocks first,
  // the GDP input product of 2035 rows missed L2 for 2.8e7 lines per call
  // (the whole activation matrix for every few weight tiles); in groups of
  // four, 6.9e6, and the products of 2035 rows run 4 to 10 % faster.
  int row_block = 0;
  int n_tile = 0;
  if constexpr (kGrouped) {
    row_block = static_cast<int>(blockIdx.y);
    n_tile = static_cast<int>(blockIdx.x);
  } else {
    const int row_blocks = (r.rows + kRows - 1) / kRows;
    const int n_tiles = static_cast<int>(gridDim.x) / row_blocks;
    const int pid = static_cast<int>(blockIdx.x);
    const int per_group = kDenseGroupBlocks * n_tiles;
    const int group_first = pid / per_group * kDenseGroupBlocks;
    const int group = min(row_blocks - group_first, kDenseGroupBlocks);
    const int local = pid % per_group;
    row_block = group_first + local % group;
    n_tile = local / group;
  }
  if constexpr (kGrouped) {
    const int c = row_block;
    if (c >= *r.chunk_count)
      return;
    base = static_cast<std::size_t>(r.chunks[3 * c]) * w.rows;
    first = r.chunks[3 * c + 1];
    count = r.chunks[3 * c + 2];
  } else {
    first = row_block * kRows;
    count = min(kRows, r.rows - first);
  }
  const int column = lane % 16;
  const int n_first = n_tile * kBlockN + wave * 16;
  const int n = min(n_first + column, w.rows - 1);

  // The thread's 16-byte pieces of the activation tile: piece q = threadIdx.x
  // + i * kBlockThreads is row q / 8, columns (q % 8) * 8 .. + 8.
  const std::uint16_t* source[kPieces];
#pragma unroll
  for (int i = 0; i < kPieces; ++i) {
    const int q = threadIdx.x + i * kBlockThreads;
    const int row = q / 8;
    source[i] = nullptr;
    if (row < count) {
      const int x_row = kGrouped ? r.order[first + row] / r.x_divisor
                                 : first + row;
      source[i] =
          r.x + static_cast<std::size_t>(x_row) * r.x_stride + (q % 8) * 8;
    }
  }
  const int m_tiles = (count + 15) / 16;
  Accumulator acc[kMTiles];
  Accumulator total[kMTiles];
#pragma unroll
  for (int t = 0; t < kMTiles; ++t)
    total[t] = Accumulator{};

  const int steps = w.cols / kTileK;
  const int half = lane / 16;
  const std::size_t row = base + static_cast<std::size_t>(n);
  // The step loop for kActive tiles of 16 activation rows: a condition per
  // tile inside it would make every product a branch of its own that waits
  // for its own LDS reads.
  // Grouped and the dense 8-bit formats (kSteps, run_grouped): two
  // activation tiles, the step's, read by the products, and the next step's,
  // written meanwhile, while the next but one loads from memory: one LDS
  // barrier per step (__syncthreads would also wait for the loads in
  // flight). The raw weights of kAhead steps are in use while the next
  // kAhead load (the experts' products wait for memory: one step ahead
  // leaves them at 17.2 ms per layer of 2048 tokens, two at 15.6). Measured
  // with the products bench at 14167 rows, the dense Q8_0 products with
  // 4096 or 12288 columns ran 8 to 24 % faster than with run_dense.
  // Dense BF16 (the router, run_dense): one tile, two barriers per step
  // (with two tiles, 10 % slower).
  constexpr int kAhead = kFormat == Format::kBf16 ? 1 : 2;
  const auto load_pieces = [&](int step, uint4* pieces) {
    const int k0 = step * kTileK;
#pragma unroll
    for (int i = 0; i < kPieces; ++i)
      pieces[i] = source[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(source[i] + k0)
                      : uint4{0U, 0U, 0U, 0U};
  };
  const auto store_pieces = [&](std::uint16_t* tile, const uint4* pieces) {
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
      const int q = threadIdx.x + i * kBlockThreads;
      *reinterpret_cast<uint4*>(tile + (q / 8) * kLdsStride + (q % 8) * 8) =
          Stage<kFormat>(pieces[i]);
    }
  };
  const auto run_grouped = [&]<int kActive>() {
    // Raw weights of kAhead steps in use and of the next kAhead in flight.
    RawStep<kFormat> raw[kAhead];
#pragma unroll
    for (int u = 0; u < kAhead; ++u)
      LoadRaw<kFormat>(w, row, min(u, steps - 1) * kTileK, half, raw[u]);
    uint4 pieces[kPieces];
    load_pieces(0, pieces);
    store_pieces(tiles[0], pieces);
    if (steps > 1)
      load_pieces(1, pieces);
    LdsBarrier();
    for (int step0 = 0; step0 < steps; step0 += kAhead) {
      RawStep<kFormat> next[kAhead];
      if constexpr (kFormat != Format::kBf16) {
#pragma unroll
        for (int u = 0; u < kAhead; ++u)
          LoadRaw<kFormat>(w, row, min(step0 + kAhead + u, steps - 1) * kTileK,
                           half, next[u]);
      }
#pragma unroll
      for (int u = 0; u < kAhead; ++u) {
        const int step = step0 + u;
        if (step >= steps)
          break;
        const int k0 = step * kTileK;
        const std::uint16_t* tile = tiles[step & 1];
        if (step % w.segment_steps == 0) {
#pragma unroll
          for (int t = 0; t < kMTiles; ++t)
            acc[t] = Accumulator{};
        }
        Fragment b[4];
        if constexpr (kFormat == Format::kBf16) {
          LoadRaw<kFormat>(w, row, k0, half, raw[0]);
          Widen<kFormat>(raw[0], half, b);
        } else {
          Widen<kFormat>(raw[u], half, b);
        }
        StepProducts<kFormat, kMTiles, kActive>(acc, tile, column, b);
        if ((step + 1) % w.segment_steps == 0 || step + 1 == steps) {
          const bool first_segment = step < w.segment_steps;
#pragma unroll
          for (int t = 0; t < kMTiles; ++t)
            total[t] = first_segment ? acc[t] : total[t] + acc[t];
        }
        if (step + 1 < steps) {
          store_pieces(tiles[(step + 1) & 1], pieces);
          if (step + 2 < steps)
            load_pieces(step + 2, pieces);
        }
        LdsBarrier();
      }
      if constexpr (kFormat != Format::kBf16) {
#pragma unroll
        for (int u = 0; u < kAhead; ++u)
          raw[u] = next[u];
      }
    }
  };
  const auto run_dense = [&]<int kActive>() {
    RawStep<kFormat> raw;
    LoadRaw<kFormat>(w, row, 0, half, raw);
    for (int step = 0; step < steps; ++step) {
      const int k0 = step * kTileK;
      if (step % w.segment_steps == 0) {
#pragma unroll
        for (int t = 0; t < kMTiles; ++t)
          acc[t] = Accumulator{};
      }
      uint4 pieces[kPieces];
#pragma unroll
      for (int i = 0; i < kPieces; ++i)
        pieces[i] = source[i] != nullptr
                        ? *reinterpret_cast<const uint4*>(source[i] + k0)
                        : uint4{0U, 0U, 0U, 0U};
      Fragment b[4];
      if constexpr (kFormat == Format::kBf16) {
        LoadRaw<kFormat>(w, row, k0, half, raw);
        Widen<kFormat>(raw, half, b);
      } else {
        // The next step's codes load while this one is widened.
        RawStep<kFormat> next;
        LoadRaw<kFormat>(w, row, min(step + 1, steps - 1) * kTileK, half, next);
        Widen<kFormat>(raw, half, b);
        raw = next;
      }
      __syncthreads();  // the previous step's reads of the tile are done
#pragma unroll
      for (int i = 0; i < kPieces; ++i) {
        const int q = threadIdx.x + i * kBlockThreads;
        *reinterpret_cast<uint4*>(tiles[0] + (q / 8) * kLdsStride +
                                  (q % 8) * 8) = Stage<kFormat>(pieces[i]);
      }
      __syncthreads();
      StepProducts<kFormat, kMTiles, kActive>(acc, tiles[0], column, b);
      // A segment ends: the first is the total, later ones are added to it.
      if ((step + 1) % w.segment_steps == 0 || step + 1 == steps) {
        const bool first_segment = step < w.segment_steps;
#pragma unroll
        for (int t = 0; t < kMTiles; ++t)
          total[t] = first_segment ? acc[t] : total[t] + acc[t];
      }
    }
  };
  const auto run = [&]<int kActive>() {
    if constexpr (kSteps)
      run_grouped.template operator()<kActive>();
    else
      run_dense.template operator()<kActive>();
  };
  if constexpr (kGrouped) {
    // A chunk's tiles, dispatched once: m_tiles is 1 to kMTiles.
    [&]<int... kIndex>(std::integer_sequence<int, kIndex...>) {
      (void)((m_tiles == kIndex + 1 &&
              (run.template operator()<kIndex + 1>(), true)) ||
             ...);
    }(std::make_integer_sequence<int, kMTiles>{});
  } else {
    // A dense block's rows past its count are zero: all tiles run.
    run.template operator()<kMTiles>();
  }

  const int n_out = n_first + column;
  if (n_out >= w.rows)
    return;
#pragma unroll
  for (int t = 0; t < kMTiles; ++t) {
    if (t >= m_tiles)
      break;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = t * 16 + 2 * i + lane / 16;
      if (row < count) {
        const int out_row = kGrouped ? r.order[first + row] : first + row;
        Store<kEpilogue>(r, out_row, n_out, total[t][i]);
      }
    }
  }
}

// The dense products of the 8-bit formats with many rows (DenseRegKernel),
// in the design of the Q8_0 kernel of Gufo's native NemoChonk support
// (GemmQ8RegWKernel, gufo-org/gufo, MIT; THIRD_PARTY_NOTICES.md): a block of
// kRegWaves waves covers 16 kRegWaves weight rows and 16 kMTiles activation
// rows. Every lane loads its weight row's blocks of 32 columns straight
// from memory (both half-waves alike) in a ring of two blocks, each
// reloaded as soon as it is widened, widens each block once (no exchange)
// and multiplies the activation tiles from LDS (double buffered per step,
// one barrier per step). The WMMA chains are GemmKernel's (kSegmentSteps
// steps of kTileK columns from zero, in column order, added in order in
// FP32), so are the outputs, bit for bit.

/// Waves of a DenseRegKernel block, 16 weight rows each, and its tiles of
/// 16 activation rows. Measured with the products bench at 14167 rows (Q8_0,
/// Mistral 5 Nano's shapes): ten tiles ran the GDP input product in 48.3 ms,
/// eight in 49.7 (GemmKernel: 51.3 to 51.9); eight waves with ten tiles in
/// 49.2; sixteen waves with six tiles (two blocks per WGP) in 57.3.
constexpr int kRegWaves = 16;
constexpr int kRegRows = 16 * kRegWaves;
constexpr int kRegMTiles = 10;
/// Reduction columns DenseRegKernel takes: with 4096 or 12288 columns
/// GemmKernel's steps ran 1 to 11 % faster.
constexpr int kRegMaxCols = 3072;

/// One block of 32 columns of a lane's weight row, as loaded.
struct RegBlock {
  uint4 v[2];
  std::uint32_t s;  ///< its scale: F16 bits (Q8_0) or E8M0
};

template <Format kFormat>
__device__ __forceinline__ void LoadRegBlock(const std::uint8_t* codes,
                                             const std::uint8_t* scales,
                                             int b, RegBlock& r) {
  const auto* p = reinterpret_cast<const uint4*>(codes + b * 32);
  r.v[0] = p[0];
  r.v[1] = p[1];
  if constexpr (kFormat == Format::kQ8_0)
    r.s = reinterpret_cast<const std::uint16_t*>(scales)[b];
  else
    r.s = scales[b];
}

/// A block's fragments of columns 0-15 and 16-31: Widen's values.
template <Format kFormat>
__device__ __forceinline__ void WidenRegBlock(const RegBlock& r, Fragment& f0,
                                              Fragment& f1) {
  FragmentWords out[2];
  if constexpr (kFormat == Format::kQ8_0) {
    const auto d =
        __builtin_bit_cast(_Float16, static_cast<std::uint16_t>(r.s));
    WidenQ8Half(r.v[0], d, out[0].w);
    WidenQ8Half(r.v[1], d, out[1].w);
  } else if constexpr (kFormat == Format::kMxint8) {
    WidenI8(r.v[0], r.s, out[0].w);
    WidenI8(r.v[1], r.s, out[1].w);
  } else {
    static_assert(kFormat == Format::kMxfp8);
    WidenE4m3(r.v[0], r.s, out[0].w);
    WidenE4m3(r.v[1], r.s, out[1].w);
  }
  f0 = out[0].v;
  f1 = out[1].v;
}

template <Format kFormat, Epilogue kEpilogue, int kMTiles>
__global__ __launch_bounds__(kRegWaves* kWave) void DenseRegKernel(Weights w,
                                                                  Rows r) {
  constexpr int kRows = 16 * kMTiles;
  constexpr int kThreads = kRegWaves * kWave;
  // 16-byte pieces of a step's activations: piece q is row q / 8, columns
  // (q % 8) * 8 .. + 8.
  constexpr int kAll = kRows * (kTileK / 8);
  constexpr int kPieces = (kAll + kThreads - 1) / kThreads;
  constexpr int kScaleBytes = kFormat == Format::kQ8_0 ? 2 : 1;
  constexpr bool kRelu2 = kEpilogue == Epilogue::kClampedRelu2;
  __shared__ __attribute__((aligned(16)))
  std::uint16_t tiles[2][kRows * kLdsStride];
  // ClampedRelu2Bits' table (visible after the first step's barrier).
  __shared__ std::uint16_t relu2_table[kRelu2 ? kRelu2Table : 1];
  if constexpr (kRelu2)
    FillRelu2Table(relu2_table, static_cast<int>(threadIdx.x), kThreads);
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int column = lane % 16;
  // GemmKernel's order: groups of kDenseGroupBlocks row blocks over all
  // weight tiles, the row blocks first.
  const int row_blocks = (r.rows + kRows - 1) / kRows;
  const int n_tiles = static_cast<int>(gridDim.x) / row_blocks;
  const int pid = static_cast<int>(blockIdx.x);
  const int per_group = kDenseGroupBlocks * n_tiles;
  const int group_first = pid / per_group * kDenseGroupBlocks;
  const int group = min(row_blocks - group_first, kDenseGroupBlocks);
  const int local = pid % per_group;
  const int first = (group_first + local % group) * kRows;
  const int count = min(kRows, r.rows - first);
  const int n_first = local / group * kRegRows + wave * 16;
  const int n = min(n_first + column, w.rows - 1);
  const std::uint8_t* codes =
      static_cast<const std::uint8_t*>(w.data) + static_cast<std::size_t>(n) * w.pitch;
  const std::uint8_t* scales =
      w.scales + static_cast<std::size_t>(n) * (w.cols / 32) * kScaleBytes;

  // Element offsets into r.x (below 2^31: LaunchDense), -1 past the rows.
  int source[kPieces];
#pragma unroll
  for (int i = 0; i < kPieces; ++i) {
    const int q = threadIdx.x + i * kThreads;
    source[i] = -1;
    if (q < kAll && q / 8 < count)
      source[i] = (first + q / 8) * r.x_stride + (q % 8) * 8;
  }
  uint4 pieces[kPieces];
  const auto load_pieces = [&](int step) {
#pragma unroll
    for (int i = 0; i < kPieces; ++i)
      pieces[i] = source[i] >= 0 ? *reinterpret_cast<const uint4*>(
                                       r.x + source[i] + step * kTileK)
                                 : uint4{0U, 0U, 0U, 0U};
  };
  const auto store_pieces = [&](std::uint16_t* tile) {
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
      const int q = threadIdx.x + i * kThreads;
      if (kAll % kThreads == 0 || q < kAll)
        *reinterpret_cast<uint4*>(tile + (q / 8) * kLdsStride + (q % 8) * 8) =
            Stage<kFormat>(pieces[i]);
    }
  };

  const int steps = w.cols / kTileK;
  const int blocks = 2 * steps;
  RegBlock ring[2];
  LoadRegBlock<kFormat>(codes, scales, 0, ring[0]);
  LoadRegBlock<kFormat>(codes, scales, 1, ring[1]);
  load_pieces(0);
  store_pieces(tiles[0]);
  LdsBarrier();

  Accumulator acc[kMTiles];
  Accumulator total[kMTiles];
#pragma unroll
  for (int t = 0; t < kMTiles; ++t) {
    acc[t] = Accumulator{};
    total[t] = Accumulator{};
  }
  const auto run_step = [&](int step) {
    load_pieces(min(step + 1, steps - 1));
    const std::uint16_t* tile = tiles[step & 1] + column * kLdsStride;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      // Opaque here, so that neither this block's widening nor its LDS
      // reads move above the previous block's products.
#pragma unroll
      for (int t = 0; t < kMTiles; ++t)
        asm volatile("" : "+v"(acc[t]));
      Fragment f0;
      Fragment f1;
      WidenRegBlock<kFormat>(ring[h], f0, f1);
      LoadRegBlock<kFormat>(codes, scales, min(2 * step + 2 + h, blocks - 1),
                            ring[h]);
      // Tiles in pairs (an odd count ends with one).
#pragma unroll
      for (int t0 = 0; t0 < kMTiles; t0 += 2) {
        constexpr int kPair = 2;
        const int pair = min(kPair, kMTiles - t0);
        Fragment a0[kPair];
        Fragment a1[kPair];
#pragma unroll
        for (int u = 0; u < pair; ++u) {
          const std::uint16_t* p = tile + (t0 + u) * 16 * kLdsStride + h * 32;
          a0[u] = Load16(p);
          a1[u] = Load16(p + 16);
        }
#pragma unroll
        for (int u = 0; u < pair; ++u)
          acc[t0 + u] = Mma<kFormat>(a0[u], f0, acc[t0 + u]);
#pragma unroll
        for (int u = 0; u < pair; ++u)
          acc[t0 + u] = Mma<kFormat>(a1[u], f1, acc[t0 + u]);
      }
    }
    if (step + 1 < steps)
      store_pieces(tiles[(step + 1) & 1]);
    LdsBarrier();
  };
  // Segments of kSegmentSteps steps (LaunchDense: columns of 256), added to
  // the total in order (+0 + acc is acc: a chain from +0 never ends in -0).
  static_assert(kSegmentSteps == 4);
  for (int step = 0; step < steps; step += kSegmentSteps) {
    run_step(step);
    run_step(step + 1);
    run_step(step + 2);
    run_step(step + 3);
#pragma unroll
    for (int t = 0; t < kMTiles; ++t) {
      total[t] += acc[t];
      acc[t] = Accumulator{};
    }
  }

  const int n_out = n_first + column;
  if (n_out >= w.rows)
    return;
#pragma unroll
  for (int t = 0; t < kMTiles; ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = t * 16 + 2 * i + lane / 16;
      if (row < count) {
        if constexpr (kRelu2)
          static_cast<std::uint16_t*>(
              r.out)[static_cast<std::size_t>(first + row) * r.out_stride +
                     n_out] = ClampedRelu2Bits(total[t][i], relu2_table);
        else
          Store<kEpilogue>(r, first + row, n_out, total[t][i]);
      }
    }
  }
}

constexpr int kSkinnyWaves = 4;

// The matrix-core kernel of up to kSkinnyRows activation rows. A wave
// computes 16 weight rows over one
// range of whole segments of the reduction columns (blockIdx.y), each lane
// reading its activation row and weight row directly. With one range the
// wave adds the segments' sums in registers and stores its outputs;
// otherwise it stores every segment's sums (of the rows below `count`), and
// the tile's last wave to finish (a counter) adds them in order and stores.
template <Format kFormat, Epilogue kEpilogue>
__global__ __launch_bounds__(kSkinnyWaves* kWave) void SkinnyKernel(
    Weights w, Rows r, float* partials, unsigned* counters, int stage_cols) {
  // The activation rows, `stage_cols` columns of the segment at a time.
  // Reading them from LDS keeps the weight loads in flight: global loads
  // complete in order, so waiting for an activation load from memory would
  // wait for every weight load issued before it.
  extern __shared__ __attribute__((aligned(16))) std::uint16_t staged[];
  const int lane = threadIdx.x % kWave;
  const int tiles = (w.rows + 15) / 16;
  const int tile = static_cast<int>(blockIdx.x) * kSkinnyWaves +
                   static_cast<int>(threadIdx.x) / kWave;
  // A wave past the last tile only helps staging.
  const bool active = tile < tiles;
  const int split = static_cast<int>(blockIdx.y);
  const int splits = static_cast<int>(gridDim.y);
  const int count = r.rows;
  const std::uint16_t* x = r.x;
  const int column = lane % 16;
  const int n_first = tile * 16;
  const int n = min(n_first + column, w.rows - 1);
  const int row = lane % 16;
  // Row `count` of the staging area is zero: lanes without an activation
  // row read it, so that every lane loads the same way.
  const std::uint16_t* xs = staged + min(row, count) * stage_cols;

  const int steps = w.cols / kTileK;
  const int step_begin = split * w.per_split;
  const int step_end = min(step_begin + w.per_split, steps);
  const int segments = (steps + kSegmentSteps - 1) / kSegmentSteps;
  const int chunk_steps = stage_cols / kTileK;
  for (int i = static_cast<int>(threadIdx.x); i < stage_cols / 8;
       i += kSkinnyWaves * kWave)
    *reinterpret_cast<uint4*>(staged + count * stage_cols + i * 8) =
        uint4{0U, 0U, 0U, 0U};
  Accumulator acc{};
  Accumulator total{};
  const std::size_t slot = tile;
  float* const own = partials + slot * segments * 256;
  // Ends the segment if one ends at `step`: its sums are added to the total
  // or stored for the tile's last wave.
  const auto end_segment = [&](int step) {
    if ((step + 1) % kSegmentSteps != 0 && step + 1 != step_end)
      return;
    const int segment = step / kSegmentSteps;
    if (splits == 1) {
      total = segment == 0 ? acc : total + acc;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (2 * i + lane / 16 < count)
          __hip_atomic_store(own + segment * 256 + i * kWave + lane, acc[i],
                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    acc = Accumulator{};
  };
  const int half = lane / 16;
  const std::size_t w_row = static_cast<std::size_t>(n);
  // kDepth steps of raw weights in flight; chunk_steps is a multiple of it,
  // so only a range's last chunk ends in a partial group.
  constexpr int kDepth = kFormat == Format::kBf16 ? 2 : 4;
  RawStep<kFormat> ring[kDepth];
  if (active) {
#pragma unroll
    for (int j = 0; j < kDepth; ++j)
      LoadRaw<kFormat>(w, w_row, min(step_begin + j, step_end - 1) * kTileK,
                       half, ring[j]);
  }
  const auto compute = [&](const RawStep<kFormat>& raw, int offset) {
    Fragment a[4];
#pragma unroll
    for (int s = 0; s < 4; ++s)
      a[s] = Load16(xs + offset + s * 16);
    Fragment b[4];
    Widen<kFormat>(raw, half, b);
    // As StepProducts.
    return [=](Accumulator c) {
#pragma unroll
      for (int s = 0; s < 4; ++s)
        c = Mma<kFormat>(a[s], b[s], c);
      return c;
    };
  };
  for (int chunk = step_begin; chunk < step_end; chunk += chunk_steps) {
    const int chunk_end = min(chunk + chunk_steps, step_end);
    const int per_row = (chunk_end - chunk) * (kTileK / 8);
    if (chunk != step_begin)
      __syncthreads();  // the previous chunk's reads are done
    for (int i = static_cast<int>(threadIdx.x); i < count * per_row;
         i += kSkinnyWaves * kWave) {
      const int rr = i / per_row;
      const int c8 = i % per_row;
      *reinterpret_cast<uint4*>(staged + rr * stage_cols + c8 * 8) =
          Stage<kFormat>(*reinterpret_cast<const uint4*>(
              x + static_cast<std::size_t>(rr) * r.x_stride + chunk * kTileK +
              c8 * 8));
    }
    __syncthreads();
    if (!active)
      continue;
    // Whole groups: every path through the loop issues the same loads, so
    // the waits before each step's widening count only the older ones.
    int step0 = chunk;
    for (; step0 + kDepth <= chunk_end; step0 += kDepth) {
#pragma unroll
      for (int j = 0; j < kDepth; ++j) {
        const int step = step0 + j;
        const auto product = compute(ring[j], (step - chunk) * kTileK);
        LoadRaw<kFormat>(w, w_row,
                         min(step + kDepth, step_end - 1) * kTileK, half,
                         ring[j]);
        acc = product(acc);
        end_segment(step);
      }
    }
    // The range's last steps.
#pragma unroll
    for (int j = 0; j < kDepth - 1; ++j)
      if (step0 + j < chunk_end) {
        acc = compute(ring[j], (step0 + j - chunk) * kTileK)(acc);
        end_segment(step0 + j);
      }
  }
  if (!active)
    return;

  const int n_out = n_first + column;
  if (splits == 1) {
    acc = total;
  } else {
    unsigned previous = 0;
    if (lane == 0)
      previous = __hip_atomic_fetch_add(counters + slot, 1U, __ATOMIC_ACQ_REL,
                                        __HIP_MEMORY_SCOPE_AGENT);
    previous = __shfl(previous, 0, kWave);
    if (previous + 1 != static_cast<unsigned>(splits))
      return;
    (void)__hip_atomic_load(counters + slot, __ATOMIC_ACQUIRE,
                            __HIP_MEMORY_SCOPE_AGENT);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (2 * i + lane / 16 >= count)
        continue;
      float sum = __hip_atomic_load(own + i * kWave + lane, __ATOMIC_RELAXED,
                                    __HIP_MEMORY_SCOPE_AGENT);
      for (int s = 1; s < segments; ++s)
        sum += __hip_atomic_load(own + s * 256 + i * kWave + lane,
                                 __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      acc[i] = sum;
    }
    if (lane == 0)
      __hip_atomic_store(counters + slot, 0U, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_AGENT);
  }
  if (n_out >= w.rows)
    return;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out = 2 * i + lane / 16;
    if (out < count)
      Store<kEpilogue>(r, out, n_out, acc[i]);
  }
}

// ------------------------------------------------------------ decode GEMV

constexpr int kGemvWaves = 8;
/// Columns of a GEMV stripe: sixteen per lane.
constexpr int kGemvStripe = 16 * kWave;

/// One lane's sixteen values of a stripe as loaded, and their scale (E8M0
/// code or F16 bits).
template <Format kFormat>
struct GemvRaw {
  uint4 v[kFormat == Format::kBf16 ? 2 : 1];
  std::uint32_t s;
};

template <Format kFormat>
__device__ __forceinline__ void GemvLoad(const Weights& w, int row, int col,
                                         GemvRaw<kFormat>& g) {
  const auto* data = static_cast<const std::uint8_t*>(w.data) +
                     static_cast<std::size_t>(row) * w.pitch;
  if constexpr (kFormat == Format::kBf16) {
    const auto* p = reinterpret_cast<const uint4*>(data + col * 2);
    g.v[0] = p[0];
    g.v[1] = p[1];
    g.s = 0;
  } else {
    g.v[0] = *reinterpret_cast<const uint4*>(data + col);
    const std::size_t at =
        static_cast<std::size_t>(row) * (w.cols / 32) + col / 32;
    if constexpr (kFormat == Format::kQ8_0)
      g.s = *reinterpret_cast<const std::uint16_t*>(w.scales + at * 2);
    else
      g.s = w.scales[at];
  }
}

/// The sixteen values as eight BF16 pairs: times their E8M0 scale (exact,
/// as for the matrix cores), Q8_0 the codes alone.
template <Format kFormat>
__device__ __forceinline__ void GemvWiden(const GemvRaw<kFormat>& g,
                                          std::uint32_t* p) {
  if constexpr (kFormat == Format::kBf16) {
    const std::uint32_t words[8] = {g.v[0].x, g.v[0].y, g.v[0].z, g.v[0].w,
                                    g.v[1].x, g.v[1].y, g.v[1].z, g.v[1].w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      p[i] = words[i];
  } else if constexpr (kFormat == Format::kMxint8) {
    WidenI8(g.v[0], g.s, p);
  } else if constexpr (kFormat == Format::kQ8_0) {
    WidenI8(g.v[0], 127U, p);
  } else {
    static_assert(kFormat == Format::kMxfp8);
    WidenE4m3(g.v[0], g.s, p);
  }
}

// The decode and verification products, up to kTokens activation rows (at
// most kGemvRows): one wave per weight row. Lane l takes columns 16 l ..
// 16 l + 15 of every 512-column stripe, widens them to BF16 pairs, sums the
// eight pair products of each activation row from zero in order
// (v_dot2_f32_bf16) and adds that sum to its accumulator (Q8_0: times the
// block's scale, one FMA); the wave then sums its lanes in a fixed tree.
// v_dot2_f32_bf16 errs by up to about two units in the last place of its
// largest term, slightly biased (measured on Strix Halo): as the running
// accumulator it would carry that error at the accumulator's magnitude
// through the whole row, so it only forms the sixteen-term sums. An output depends only on its own activation row and weight row,
// whatever the number of rows of the launch. Measured with the products
// bench, one weight row per wave beats two on every shape of the model.
template <Format kFormat, Epilogue kEpilogue, int kTokens>
__global__ __launch_bounds__(kGemvWaves* kWave) void GemvKernel(Weights w,
                                                                Rows r) {
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int row = static_cast<int>(blockIdx.x) * kGemvWaves +
                  static_cast<int>(threadIdx.x) / kWave;
  if (row >= w.rows)
    return;
  const int count = r.rows;
  float acc[kTokens] = {};
  for (int col = lane * 16; col < w.cols; col += kGemvStripe) {
    GemvRaw<kFormat> raw;
    GemvLoad<kFormat>(w, row, col, raw);
    std::uint32_t xs[kTokens][8];
#pragma unroll
    for (int t = 0; t < kTokens; ++t)
      LoadPairs(r.x + static_cast<std::size_t>(min(t, count - 1)) * r.x_stride +
                    col,
                xs[t]);
    std::uint32_t pairs[8];
    GemvWiden<kFormat>(raw, pairs);
    float d = 0.0F;
    if constexpr (kFormat == Format::kQ8_0)
      d = static_cast<float>(
          __builtin_bit_cast(_Float16, static_cast<std::uint16_t>(raw.s)));
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      const float block = GemvBlock(pairs, xs[t]);
      if constexpr (kFormat == Format::kQ8_0)
        acc[t] = fmaf(d, block, acc[t]);
      else
        acc[t] += block;
    }
  }
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
    const float sum = WaveSum(acc[t]);
    if (lane == t && t < count)
      Store<kEpilogue>(r, t, row, sum);
  }
}

template <Format kFormat, Epilogue kEpilogue>
hipError_t LaunchGemv(const Weights& w, const Rows& r, hipStream_t stream) {
  if (w.cols % 32 != 0)
    return hipErrorInvalidValue;
  const dim3 grid((w.rows + kGemvWaves - 1) / kGemvWaves);
  const dim3 block(kGemvWaves * kWave);
  if (r.rows == 1)
    GemvKernel<kFormat, kEpilogue, 1><<<grid, block, 0, stream>>>(w, r);
  else if (r.rows == 2)
    GemvKernel<kFormat, kEpilogue, 2><<<grid, block, 0, stream>>>(w, r);
  else if (r.rows <= 4)
    GemvKernel<kFormat, kEpilogue, 4><<<grid, block, 0, stream>>>(w, r);
  else
    GemvKernel<kFormat, kEpilogue, 8><<<grid, block, 0, stream>>>(w, r);
  return hipGetLastError();
}

// The routed experts of a decode or verification pass: one assignment per
// blockIdx.y, whose activation row is x row y / x_divisor. kLanes lanes
// share a weight row (MXFP4, 16 bytes per block of 32 columns): lane j of a
// row takes blocks j, j + kLanes, ..., widens each to BF16 pairs with its
// scale, sums the sixteen pair products from zero (v_dot2_f32_bf16, as in
// GemvKernel) and adds the sum to its accumulator;
// the row's lanes are then summed in a fixed tree. An assignment's outputs
// do not depend on the other assignments of the launch.
template <Epilogue kEpilogue, int kLanes>
__global__ __launch_bounds__(kGemvWaves* kWave) void ExpertGemvKernel(
    Weights w, Rows r, const std::int32_t* ids) {
  constexpr int kRowsPerWave = kWave / kLanes;
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int row = (static_cast<int>(blockIdx.x) * kGemvWaves +
                   static_cast<int>(threadIdx.x) / kWave) *
                      kRowsPerWave +
                  lane / kLanes;
  const int a = static_cast<int>(blockIdx.y);
  const int j = lane % kLanes;
  const int valid_row = min(row, w.rows - 1);
  const std::size_t w_row =
      static_cast<std::size_t>(ids[a]) * w.rows + valid_row;
  const auto* codes = static_cast<const std::uint8_t*>(w.data) + w_row * w.pitch;
  const std::uint8_t* scales = w.scales + w_row * (w.cols / 32);
  const std::uint16_t* x =
      r.x + static_cast<std::size_t>(a / r.x_divisor) * r.x_stride;
  float acc = 0.0F;
  for (int blk = j; blk < w.cols / 32; blk += kLanes) {
    const uint4 c = *reinterpret_cast<const uint4*>(codes + blk * 16);
    const std::uint32_t e = scales[blk];
    std::uint32_t xs[16];
    LoadPairs(x + blk * 32, xs);
    LoadPairs(x + blk * 32 + 16, xs + 8);
    std::uint32_t pairs[16];
    WidenE2m1(c, e, pairs);
    float block = 0.0F;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      block = Dot2(pairs[i], xs[i], block);
    acc += block;
  }
#pragma unroll
  for (int offset = kLanes / 2; offset > 0; offset >>= 1)
    acc += __shfl_xor(acc, offset, kWave);
  if (j == 0 && row < w.rows)
    Store<kEpilogue>(r, a, row, acc);
}

template <Epilogue kEpilogue>
hipError_t LaunchExpertGemv(const Weights& w, const Rows& r,
                            const std::int32_t* ids, int assignments,
                            hipStream_t stream) {
  if (w.cols % 32 != 0)
    return hipErrorInvalidValue;
  const dim3 block(kGemvWaves * kWave);
  // Lanes per row: a row's blocks spread over at most a wave, at least
  // three blocks per lane.
  const int blocks = w.cols / 32;
  if (blocks >= 3 * kWave) {
    const dim3 grid((w.rows + kGemvWaves - 1) / kGemvWaves, assignments);
    ExpertGemvKernel<kEpilogue, kWave><<<grid, block, 0, stream>>>(w, r, ids);
  } else {
    constexpr int kRowsPerBlock = kGemvWaves * kWave / 8;
    const dim3 grid((w.rows + kRowsPerBlock - 1) / kRowsPerBlock, assignments);
    ExpertGemvKernel<kEpilogue, 8><<<grid, block, 0, stream>>>(w, r, ids);
  }
  return hipGetLastError();
}

/// Weight rows of a pair-plane block: four per lane.
constexpr int kPlaneRows = 4 * kWave;
constexpr int kPlaneWaves = 8;

// The down products of pair-plane experts (kMxfp4Planes), one assignment
// per blockIdx.y: lane l takes weight rows row0 + 4 l .. + 3 (one word per
// plane), wave w the blocks w, w + kPlaneWaves, ... A plane is read only
// when one of its two inputs is not zero. Per row and block, the e2m1 pairs
// (unscaled, exact in BF16) times the input pairs are summed from zero in
// pair order (v_dot2_f32_bf16, the pairs with zero inputs left out) and
// added times the block's scale (exact); the waves' sums are then added in
// wave order. The skipped pairs depend only on the assignment's own input,
// so its results do not depend on the other assignments of the launch.
template <Epilogue kEpilogue>
__global__ __launch_bounds__(kPlaneWaves* kWave) void ExpertPlanesKernel(
    Weights w, Rows r, const std::int32_t* ids) {
  __shared__ float part[kPlaneWaves][4][kWave];
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int wave = static_cast<int>(threadIdx.x) / kWave;
  const int a = static_cast<int>(blockIdx.y);
  const int row0 = static_cast<int>(blockIdx.x) * kPlaneRows + 4 * lane;
  const int blocks = w.cols / 32;
  const auto rows = static_cast<std::size_t>(w.rows);
  const std::size_t expert = static_cast<std::size_t>(ids[a]);
  const auto* codes = static_cast<const std::uint8_t*>(w.data) +
                      expert * blocks * 16 * rows + row0;
  const std::uint8_t* scales =
      w.scales + (expert * (blocks / 4) * rows + row0) * 4;
  const std::uint16_t* x =
      r.x + static_cast<std::size_t>(a / r.x_divisor) * r.x_stride;
  const E2m1Table unit = E2m1TableFor(127U);
  float acc[4] = {};
  for (int b = wave; b < blocks; b += kPlaneWaves) {
    std::uint32_t xs[16];
    LoadPairs(x + b * 32, xs);
    LoadPairs(x + b * 32 + 16, xs + 8);
    std::uint32_t need = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k)
      need |= ((xs[k] & 0x7FFF7FFFU) != 0 ? 1U : 0U) << k;
    need = __builtin_amdgcn_readfirstlane(need);
    if (need == 0)
      continue;
    const uint4 sw = *reinterpret_cast<const uint4*>(
        scales + static_cast<std::size_t>(b / 4) * rows * 4);
    std::uint32_t planes[16];
#pragma unroll
    for (int k = 0; k < 16; ++k)
      planes[k] = (need >> k) & 1U
                      ? *reinterpret_cast<const std::uint32_t*>(
                            codes + (static_cast<std::size_t>(b) * 16 + k) *
                                        rows)
                      : 0U;
    float block[4] = {};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      if (((need >> k) & 1U) == 0)
        continue;
      std::uint32_t pairs[4];
      WidenE2m1(planes[k], unit, pairs);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        block[i] = Dot2(pairs[i], xs[k], block[i]);
    }
    const std::uint32_t words[4] = {sw.x, sw.y, sw.z, sw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      acc[i] = fmaf(E8m0ToF32((words[i] >> (8 * (b % 4))) & 0xFFU), block[i],
                    acc[i]);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    part[wave][i][lane] = acc[i];
  __syncthreads();
  if (wave != 0)
    return;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float sum = part[0][i][lane];
#pragma unroll
    for (int v = 1; v < kPlaneWaves; ++v)
      sum += part[v][i][lane];
    if (row0 + i < w.rows)
      Store<kEpilogue>(r, a, row0 + i, sum);
  }
}

template <Epilogue kEpilogue>
hipError_t LaunchExpertPlanes(const Weights& w, const Rows& r,
                              const std::int32_t* ids, int assignments,
                              hipStream_t stream) {
  if (w.cols % 128 != 0 || w.rows % 4 != 0)
    return hipErrorInvalidValue;
  const dim3 grid((w.rows + kPlaneRows - 1) / kPlaneRows, assignments);
  ExpertPlanesKernel<kEpilogue>
      <<<grid, kPlaneWaves * kWave, 0, stream>>>(w, r, ids);
  return hipGetLastError();
}

// ------------------------------------------------------------ column GEMV

/// Weight rows per thread of a column product: one 32-bit word per column.
constexpr int kColumnRowsPerThread = 4;
constexpr int kColumnThreads = 64;
constexpr int kColumnTileRows = kColumnThreads * kColumnRowsPerThread;

struct ColumnArgs {
  const std::uint8_t* codes{nullptr};   ///< [cols][rows]
  const std::uint8_t* scales{nullptr};  ///< [cols / 32][rows], 1 or 2 bytes
  int rows{0};
  int cols{0};
  const std::uint16_t* x{nullptr};
  int x_stride{0};
  int count{0};
  float* partials{nullptr};  ///< [count][kColumnSlices][rows]
};

/// The value of a 1-byte code without its scale.
template <Format kFormat>
__device__ __forceinline__ float CodeValue(std::uint32_t byte) {
  if constexpr (kFormat == Format::kMxfp8)
    return E4m3ToF32(byte);
  else
    return static_cast<float>(byte) - 128.0F;
}

// The decode products of an input with many exact zeros from the column
// copy, up to kTokens activation rows: block (tile, slice) computes slice
// blockIdx.y's partial sums of kColumnTileRows weight rows, a thread four
// rows (one word per column). Per block of 32 columns, the columns whose
// input is not zero in some row are read; each row's block sum adds their
// code * input products in column order (FP32 FMAs) and goes into the
// slice's sum times the block's scale (one FMA). A column whose input is
// zero in the token's row adds an exact zero (or is skipped), so a token's
// sums do not depend on the other rows of the launch.
template <Format kFormat, int kTokens>
__global__ __launch_bounds__(kColumnThreads) void ColumnGemvKernel(
    ColumnArgs a) {
  const int slice = static_cast<int>(blockIdx.y);
  const int r0 = (static_cast<int>(blockIdx.x) * kColumnThreads +
                  static_cast<int>(threadIdx.x)) *
                 kColumnRowsPerThread;
  const bool live = r0 < a.rows;
  const int r = live ? r0 : 0;
  const int per_slice = a.cols / kColumnSlices;
  const int count = a.count;
  float acc[kTokens][kColumnRowsPerThread] = {};
  for (int col0 = slice * per_slice; col0 < (slice + 1) * per_slice;
       col0 += 32) {
    // The block's inputs (the same for every thread), packed BF16 pairs.
    std::uint32_t xs[kTokens][16];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      const std::uint16_t* x =
          a.x + static_cast<std::size_t>(min(t, count - 1)) * a.x_stride + col0;
      LoadPairs(x, xs[t]);
      LoadPairs(x + 16, xs[t] + 8);
    }
    std::uint32_t need = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      std::uint32_t any = 0;
#pragma unroll
      for (int t = 0; t < kTokens; ++t)
        any |= t < count ? xs[t][i] : 0U;
      need |= ((any & 0x7FFFU) != 0 ? 1U : 0U) << (2 * i);
      need |= ((any & 0x7FFF0000U) != 0 ? 2U : 0U) << (2 * i);
    }
    if (need == 0)
      continue;  // every product of the block is an exact zero
    float block[kTokens][kColumnRowsPerThread] = {};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      std::uint32_t w[16];
#pragma unroll
      for (int i = 0; i < 16; ++i)
        w[i] = (need >> (16 * half + i)) & 1U
                   ? *reinterpret_cast<const std::uint32_t*>(
                         a.codes +
                         static_cast<std::size_t>(col0 + 16 * half + i) *
                             a.rows +
                         r)
                   : 0U;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (((need >> (16 * half + i)) & 1U) == 0)
          continue;
        const int c = 16 * half + i;
#pragma unroll
        for (int k = 0; k < kColumnRowsPerThread; ++k) {
          const float q = CodeValue<kFormat>((w[i] >> (8 * k)) & 0xFFU);
#pragma unroll
          for (int t = 0; t < kTokens; ++t) {
            const std::uint32_t pair = xs[t][c / 2];
            const float x = c % 2 == 0 ? Bf16Lo(pair) : Bf16Hi(pair);
            block[t][k] = fmaf(q, x, block[t][k]);
          }
        }
      }
    }
    float scale[kColumnRowsPerThread];
    const std::size_t at = static_cast<std::size_t>(col0 / 32) * a.rows + r;
    if constexpr (kFormat == Format::kQ8_0) {
      const uint2 d = *reinterpret_cast<const uint2*>(a.scales + at * 2);
      const std::uint32_t dw[2] = {d.x, d.y};
#pragma unroll
      for (int k = 0; k < kColumnRowsPerThread; ++k)
        scale[k] = static_cast<float>(__builtin_bit_cast(
            _Float16,
            static_cast<std::uint16_t>(dw[k / 2] >> (16 * (k % 2)))));
    } else {
      const std::uint32_t e =
          *reinterpret_cast<const std::uint32_t*>(a.scales + at);
#pragma unroll
      for (int k = 0; k < kColumnRowsPerThread; ++k)
        scale[k] = E8m0ToF32((e >> (8 * k)) & 0xFFU);
    }
#pragma unroll
    for (int t = 0; t < kTokens; ++t)
#pragma unroll
      for (int k = 0; k < kColumnRowsPerThread; ++k)
        acc[t][k] = fmaf(scale[k], block[t][k], acc[t][k]);
  }
  if (!live)
    return;
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
    if (t >= count)
      break;
    *reinterpret_cast<float4*>(
        a.partials +
        (static_cast<std::size_t>(t) * kColumnSlices + slice) * a.rows + r0) =
        make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
  }
}

/// One thread per (weight row, activation row): the slices' sums added in
/// slice order, then stored.
template <Epilogue kEpilogue>
__global__ __launch_bounds__(256) void ColumnReduceKernel(const float* partials,
                                                          int rows, Rows r) {
  const int row = static_cast<int>(blockIdx.x) * 256 +
                  static_cast<int>(threadIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  if (row >= rows)
    return;
  const float* p =
      partials + static_cast<std::size_t>(t) * kColumnSlices * rows + row;
  float sum = p[0];
  for (int s = 1; s < kColumnSlices; ++s)
    sum += p[static_cast<std::size_t>(s) * rows];
  Store<kEpilogue>(r, t, row, sum);
}

template <Format kFormat, Epilogue kEpilogue>
hipError_t LaunchColumns(const DenseMatrix& w, const Rows& r,
                         const ProductScratch& scratch, hipStream_t stream) {
  if (scratch.partial_floats < ColumnPartialFloats(w.rows))
    return hipErrorInvalidValue;
  const ColumnArgs a{.codes = w.col_codes,
                     .scales = w.col_scales,
                     .rows = w.rows,
                     .cols = w.cols,
                     .x = r.x,
                     .x_stride = r.x_stride,
                     .count = r.rows,
                     .partials = scratch.partials};
  const dim3 grid((w.rows + kColumnTileRows - 1) / kColumnTileRows,
                  kColumnSlices);
  if (r.rows == 1)
    ColumnGemvKernel<kFormat, 1><<<grid, kColumnThreads, 0, stream>>>(a);
  else if (r.rows == 2)
    ColumnGemvKernel<kFormat, 2><<<grid, kColumnThreads, 0, stream>>>(a);
  else if (r.rows <= 4)
    ColumnGemvKernel<kFormat, 4><<<grid, kColumnThreads, 0, stream>>>(a);
  else
    ColumnGemvKernel<kFormat, 8><<<grid, kColumnThreads, 0, stream>>>(a);
  ColumnReduceKernel<kEpilogue>
      <<<dim3((w.rows + 255) / 256, r.rows), 256, 0, stream>>>(
          scratch.partials, w.rows, r);
  return hipGetLastError();
}

/// 32 x 32 tiles of codes (and the scales of 32 columns blocks) moved from
/// rows to columns.
__global__ __launch_bounds__(256) void BuildColumnsKernel(
    const std::uint8_t* codes, int pitch, const std::uint8_t* scales,
    int scale_bytes, int rows, int cols, std::uint8_t* col_codes,
    std::uint8_t* col_scales) {
  __shared__ std::uint8_t tile[32][33];
  const int c0 = static_cast<int>(blockIdx.x) * 32;
  const int row0 = static_cast<int>(blockIdx.y) * 32;
  const int tx = static_cast<int>(threadIdx.x) % 32;
  const int ty = static_cast<int>(threadIdx.x) / 32;
  for (int i = ty; i < 32; i += 8)
    if (row0 + i < rows)
      tile[i][tx] = codes[static_cast<std::size_t>(row0 + i) * pitch + c0 + tx];
  __syncthreads();
  for (int i = ty; i < 32; i += 8)
    if (row0 + tx < rows)
      col_codes[static_cast<std::size_t>(c0 + i) * rows + row0 + tx] =
          tile[tx][i];
  if (ty == 0 && row0 + tx < rows)
    for (int b = 0; b < scale_bytes; ++b)
      col_scales[(static_cast<std::size_t>(c0 / 32) * rows + row0 + tx) *
                     scale_bytes +
                 b] =
          scales[(static_cast<std::size_t>(row0 + tx) * (cols / 32) + c0 / 32) *
                     scale_bytes +
                 b];
}

constexpr int kDenseMTiles = kGemmBlockRows / 16;
/// Waves of a dense product's block, 16 weight rows each, sharing the
/// block's activation tile. Measured with the products bench at 8192 rows:
/// eight run the widened formats' products 2 to 16 % faster than four
/// (Q8_0: 3.77 s per pass against 3.94; MXINT8: 3.70 against 3.78), sixteen
/// 10 % slower (they run out of registers); BF16 (the router) runs 34 %
/// slower with eight.
template <Format kFormat>
constexpr int kDenseWaves = kFormat == Format::kBf16 ? 4 : 8;
constexpr int kExpertMTiles = kExpertChunkRows / 16;
/// Waves of an expert product's block, 16 weight rows each, sharing the
/// chunk's activation tiles. Measured with the products bench: eight run
/// the experts of 2048 tokens in 15.2 ms against 16.0 for four, sixteen in
/// 19.2.
constexpr int kExpertWaves = 8;
// Split policy, measured with the products bench on Strix Halo (padded
// rows, one activation row): one wave per tile is fastest for every BF16
// product, whose waves only wait for memory, and for widened formats with
// enough tiles; an MXFP8 or MXFP4 product with few tiles is bound by the
// widening in its few waves and gains from splitting the reduction columns
// (indexer wq_b: 43 -> 19 us).
constexpr int kWidenedTargetWaves = 256;
constexpr int kMaxSplits = 16;

/// Steps of kTileK columns per decode wave: whole segments.
int PerSplit(Format format, int rows, int cols, int copies) {
  const int steps = cols / kTileK;
  const int tiles = (rows + 15) / 16 * copies;
  if (format == Format::kBf16 || tiles >= kWidenedTargetWaves)
    return steps;
  const int splits = std::max(
      1, std::min({(kWidenedTargetWaves + tiles - 1) / tiles, steps,
                   kMaxSplits}));
  const int per_split = (steps + splits - 1) / splits;
  return (per_split + kSegmentSteps - 1) / kSegmentSteps * kSegmentSteps;
}

/// LDS bytes a decode block may stage activation rows in.
constexpr int kStageBytes = 16384;

/// Columns of `count` activation rows (and a zero row) staged at a time: a
/// multiple of 256 (four steps), the whole segment where it fits.
int StageCols(int count, int per_split) {
  const int segment = (per_split * kTileK + 255) / 256 * 256;
  const int fit = std::max(256, kStageBytes / 2 / (count + 1) / 256 * 256);
  return std::min(segment, fit);
}

/// Decode waves per tile.
int Splits(int cols, int per_split) {
  const int steps = cols / kTileK;
  return (steps + per_split - 1) / per_split;
}

/// Precision segments of `cols` reduction columns.
int SegmentCount(int cols) {
  const int steps = cols / kTileK;
  return (steps + kSegmentSteps - 1) / kSegmentSteps;
}

template <Format kFormat, Epilogue kEpilogue>
hipError_t LaunchDense(const Weights& w, const Rows& r,
                       const ProductScratch& scratch, hipStream_t stream,
                       bool prefill) {
  if (r.rows <= kGemvRows && !prefill)
    return LaunchGemv<kFormat, kEpilogue>(w, r, stream);
  if (r.rows <= kSkinnyRows) {
    const int splits = Splits(w.cols, w.per_split);
    const int tiles = (w.rows + 15) / 16;
    if (splits > 1 &&
        (scratch.partial_floats <
             static_cast<std::size_t>(tiles) * SegmentCount(w.cols) * 256 ||
         scratch.counter_count < static_cast<std::size_t>(tiles)))
      return hipErrorInvalidValue;
    const dim3 grid((tiles + kSkinnyWaves - 1) / kSkinnyWaves, splits, 1);
    const int stage_cols = StageCols(r.rows, w.per_split);
    SkinnyKernel<kFormat, kEpilogue>
        <<<grid, kSkinnyWaves * kWave, (r.rows + 1) * stage_cols * 2,
           stream>>>(w, r, scratch.partials, scratch.counters, stage_cols);
    return hipGetLastError();
  }
  if constexpr (kFormat == Format::kQ8_0 || kFormat == Format::kMxint8 ||
                kFormat == Format::kMxfp8) {
    // DenseRegKernel: whole segments, 32-bit activation offsets, at most
    // kRegMaxCols columns.
    constexpr int kRegBlockRows = 16 * kRegMTiles;
    if (w.cols % (kSegmentSteps * kTileK) == 0 && w.cols <= kRegMaxCols &&
        static_cast<std::size_t>(r.rows) * r.x_stride <
            (std::size_t{1} << 31)) {
      const dim3 grid((r.rows + kRegBlockRows - 1) / kRegBlockRows *
                      ((w.rows + kRegRows - 1) / kRegRows));
      DenseRegKernel<kFormat, kEpilogue, kRegMTiles>
          <<<grid, kRegWaves * kWave, 0, stream>>>(w, r);
      return hipGetLastError();
    }
  }
  constexpr int kBlockRows = 16 * kDenseMTiles;
  constexpr int kBlockWaves = kDenseWaves<kFormat>;
  constexpr int kN = 16 * kBlockWaves;
  const dim3 grid((r.rows + kBlockRows - 1) / kBlockRows *
                  ((w.rows + kN - 1) / kN));
  GemmKernel<kFormat, kEpilogue, false, kDenseMTiles, kBlockWaves>
      <<<grid, kBlockWaves * kWave, 0, stream>>>(w, r);
  return hipGetLastError();
}

template <Format kFormat>
hipError_t Dense(Weights w, const ProductArgs& a, const ProductScratch& scratch,
                 hipStream_t stream) {
  if (w.cols % kTileK != 0 || a.x_stride % 8 != 0 || a.rows <= 0)
    return hipErrorInvalidValue;
  w.per_split = PerSplit(kFormat, w.rows, w.cols, 1);
  Rows r;
  r.x = a.x;
  r.x_stride = a.x_stride;
  r.out = a.out;
  r.out_stride = a.out_stride;
  r.rows = a.rows;
  switch (a.kind) {
    case ProductOut::kBf16:
      return LaunchDense<kFormat, Epilogue::kBf16>(w, r, scratch, stream,
                                                   a.prefill);
    case ProductOut::kF32:
      return LaunchDense<kFormat, Epilogue::kF32>(w, r, scratch, stream,
                                                   a.prefill);
    case ProductOut::kBf16ClampedRelu2:
      return LaunchDense<kFormat, Epilogue::kClampedRelu2>(w, r, scratch,
                                                           stream, a.prefill);
  }
  return hipErrorInvalidValue;
}

/// GroupExpertsKernel: waves of one block, each over a contiguous segment of
/// the assignments, and the most experts (one thread each).
constexpr int kGroupWaves = 16;
constexpr int kGroupExperts = kGroupWaves * kWave;

// A stable counting sort in one block: wave w counts the experts of its
// segment of the assignments into its own histogram, a scan over the
// experts and, per expert, over the waves turns the histograms into each
// segment's first position per expert, and each wave then writes its
// assignments in index order, 32 at a time (a lane's rank among the lanes
// before it with the same expert). Thread e writes expert e's chunks of at
// most `chunk_rows` assignments (at least kExpertChunkRows: MaxExpertChunks).
__global__ __launch_bounds__(kGroupExperts) void GroupExpertsKernel(
    const std::int32_t* ids, int assignments, int experts, int chunk_rows,
    std::int32_t* order, std::int32_t* chunks, std::int32_t* chunk_count) {
  __shared__ int hist[kGroupWaves][kGroupExperts];
  __shared__ int scan[2][kGroupExperts];
  __shared__ int batch[kGroupWaves][kWave];
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  for (int w = 0; w < kGroupWaves; ++w)
    hist[w][tid] = 0;
  const int per_wave =
      (assignments + kGroupWaves * kWave - 1) / (kGroupWaves * kWave) * kWave;
  const int begin = min(wave * per_wave, assignments);
  const int end = min(begin + per_wave, assignments);
  __syncthreads();
  for (int i = begin + lane; i < end; i += kWave)
    atomicAdd(&hist[wave][ids[i]], 1);
  __syncthreads();
  // Thread e: expert e's count, chunks and first position per segment.
  int count = 0;
  for (int w = 0; w < kGroupWaves; ++w) {
    const int c = hist[w][tid];
    hist[w][tid] = count;
    count += c;
  }
  const int own_chunks = (count + chunk_rows - 1) / chunk_rows;
  scan[0][tid] = count;
  scan[1][tid] = own_chunks;
  __syncthreads();
  for (int offset = 1; offset < kGroupExperts; offset <<= 1) {
    const int a = tid >= offset ? scan[0][tid - offset] : 0;
    const int c = tid >= offset ? scan[1][tid - offset] : 0;
    __syncthreads();
    scan[0][tid] += a;
    scan[1][tid] += c;
    __syncthreads();
  }
  const int start = scan[0][tid] - count;
  for (int w = 0; w < kGroupWaves; ++w)
    hist[w][tid] += start;
  __syncthreads();
  for (int i0 = begin; i0 < end; i0 += kWave) {
    const int i = i0 + lane;
    const int e = i < end ? ids[i] : -1;
    batch[wave][lane] = e;
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    int rank = 0;
    bool last = true;
    for (int j = 0; j < kWave; ++j) {
      const bool same = batch[wave][j] == e;
      rank += same && j < lane ? 1 : 0;
      last = last && !(same && j > lane);
    }
    if (e >= 0)
      order[hist[wave][e] + rank] = i;
    __builtin_amdgcn_wave_barrier();
    if (e >= 0 && last)
      hist[wave][e] += rank + 1;
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  }
  if (tid < experts && count > 0) {
    const int chunk0 = scan[1][tid] - own_chunks;
    for (int c = 0; c < own_chunks; ++c) {
      std::int32_t* chunk = chunks + 3 * (chunk0 + c);
      chunk[0] = tid;
      chunk[1] = start + c * chunk_rows;
      chunk[2] = min(chunk_rows, count - c * chunk_rows);
    }
  }
  if (tid == 0)
    *chunk_count = scan[1][kGroupExperts - 1];
}

// ------------------------------------------------------------ fold experts
//
// The grouped expert products with F16 weights (ExpertFoldKernel), adapted
// from the MoE kernel of Gufo's native NemoChonk support (MoeRegWKernel,
// gufo-org/gufo, MIT; THIRD_PARTY_NOTICES.md). Each block's E8M0 scale
// 2^(e - 127) is folded into its weights: they are the F16 values kvalue *
// 2^(e - b), kvalue = 2 |e2m1| in {0, 1, 2, 3, 4, 6, 8, 12} with the e2m1
// sign (zero codes -0 or +0 as in WidenE2m1), b a bias of the weight row.
// Every such value's low byte is zero, so a byte table indexed by the
// magnitude code gives the high byte, and both half-waves decode all of a
// block (no exchange). The sums are 2^(128 - b) times the products' and are
// scaled back once in FP32. Exact while every nonzero block of a row has
// e - b in [kFoldLow, kFoldHigh] (FoldExact checks it at load; experts
// where it fails take GemmKernel): every product is then exact, as in
// GemmKernel, and the chains of WMMAs are GemmKernel's (kSegmentSteps steps
// of kTileK columns from zero, in column order, added in order in FP32).
// The activations are staged as F16 (Bf16ToHalf: exact from 2^-17 up).

/// Waves of a fold block, 16 weight rows each: a chunk's activation tiles,
/// staged once, serve 256 weight rows.
constexpr int kFoldWaves = 16;
constexpr int kFoldThreads = kFoldWaves * kWave;
constexpr int kFoldRows = 16 * kFoldWaves;
/// Reduction columns per stage: four blocks, whose scales are one word in
/// both layouts.
constexpr int kFoldK = 128;
static_assert(2 * kFoldK == kSegmentSteps * kTileK,
              "a precision segment is two stages");
/// LDS row stride in halves: 272 bytes keep the 16-byte reads of 16 rows
/// on distinct banks.
constexpr int kFoldStride = kFoldK + 8;
constexpr int kFoldTiles = kFoldChunkRows / 16;
/// Waves per SIMD the fold kernel must allow: two blocks per WGP (at most
/// 192 VGPRs; one block, 16 waves on 4 SIMDs, leaves the matrix cores idle
/// while its waves wait at the barrier).
constexpr int kFoldWavesPerSimd = 8;
/// The window of e - b in which every nonzero weight is a normal F16:
/// 1 * 2^-14 is the smallest, 12 * 2^12 = 49152 below the largest.
constexpr int kFoldLow = -14;
constexpr int kFoldHigh = 12;

/// The bias of a weight row from the exponents of its first two blocks
/// (as the native kernel): its window is their mean +- 13.
__device__ __host__ __forceinline__ int FoldBias(std::uint32_t e0,
                                                 std::uint32_t e1) {
  return static_cast<int>((e0 + e1) >> 1) + 1;
}

/// The byte tables of the F16 high bytes for exponent e: magnitude codes
/// 0 to 3 (x), 4 to 7 (y), the exponent field moved by e - b (clamped to
/// the window: no byte wraps; code 0 stays zero).
__device__ __forceinline__ uint2 FoldTable(std::uint32_t e, int bias) {
  const int d =
      min(max(static_cast<int>(e) - bias, kFoldLow), kFoldHigh);
  const std::uint32_t d4 = static_cast<std::uint32_t>(d) * 4U;
  return uint2{0x42403C00U + d4 * 0x01010100U, 0x4A484644U + d4 * 0x01010101U};
}

/// One block's 16 bytes (column 2j in the low nibble of byte j, 2j + 1 in
/// the high one) as F16 fragments of its columns 0-15 and 16-31.
__device__ __forceinline__ void FoldBlock(uint4 codes, uint2 t, Fragment& f0,
                                          Fragment& f1) {
  const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
  FragmentWords out[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t w = words[i];
    // High bytes of the even columns (low nibbles) and the odd ones.
    const std::uint32_t lo =
        __builtin_amdgcn_perm(t.y, t.x, w & 0x07070707U) |
        ((w << 4) & 0x80808080U);
    const std::uint32_t hi =
        __builtin_amdgcn_perm(t.y, t.x, (w >> 4) & 0x07070707U) |
        (w & 0x80808080U);
    std::uint32_t* h = out[i / 2].w + 4 * (i % 2);
    h[0] = __builtin_amdgcn_perm(hi, lo, 0x040C000CU);
    h[1] = __builtin_amdgcn_perm(hi, lo, 0x050C010CU);
    h[2] = __builtin_amdgcn_perm(hi, lo, 0x060C020CU);
    h[3] = __builtin_amdgcn_perm(hi, lo, 0x070C030CU);
  }
  f0 = out[0].v;
  f1 = out[1].v;
}

/// The lane-dependent v_perm selectors of Transpose4.
struct Transpose4Sel {
  std::uint32_t send2, lo2, hi2, send1, lo1, hi1;
};

__device__ __forceinline__ Transpose4Sel MakeTranspose4Sel(int l) {
  const bool h2 = (l & 2) != 0;
  const bool h1 = (l & 1) != 0;
  return Transpose4Sel{
      h2 ? 0x05040100U : 0x07060302U, h2 ? 0x07060100U : 0x01000504U,
      h2 ? 0x07060302U : 0x03020504U, h1 ? 0x06040200U : 0x07050301U,
      h1 ? 0x07010500U : 0x01060004U, h1 ? 0x07030502U : 0x03060204U};
}

/// Word i of lane l (of each 4) is row l of a 4 x 4 byte matrix; returns
/// column l of each: exchanges of 2- and 1-byte blocks with lanes l ^ 2
/// and l ^ 1.
__device__ __forceinline__ uint4 Transpose4(uint4 v, const Transpose4Sel& t) {
  std::uint32_t d0 = v.x, d1 = v.y, d2 = v.z, d3 = v.w;
  {
    const std::uint32_t r0 = XorRow16<2>(__builtin_amdgcn_perm(d1, d0, t.send2));
    const std::uint32_t r1 = XorRow16<2>(__builtin_amdgcn_perm(d3, d2, t.send2));
    d0 = __builtin_amdgcn_perm(d0, r0, t.lo2);
    d1 = __builtin_amdgcn_perm(d1, r0, t.hi2);
    d2 = __builtin_amdgcn_perm(d2, r1, t.lo2);
    d3 = __builtin_amdgcn_perm(d3, r1, t.hi2);
  }
  {
    const std::uint32_t r0 = XorRow16<1>(__builtin_amdgcn_perm(d1, d0, t.send1));
    const std::uint32_t r1 = XorRow16<1>(__builtin_amdgcn_perm(d3, d2, t.send1));
    d0 = __builtin_amdgcn_perm(d0, r0, t.lo1);
    d1 = __builtin_amdgcn_perm(d1, r0, t.hi1);
    d2 = __builtin_amdgcn_perm(d2, r1, t.lo1);
    d3 = __builtin_amdgcn_perm(d3, r1, t.hi1);
  }
  return uint4{d0, d1, d2, d3};
}

__device__ __forceinline__ Accumulator MmaHalf(Fragment a, Fragment b,
                                               Accumulator c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
      __builtin_bit_cast(Half16, a), __builtin_bit_cast(Half16, b), c);
}

// A block computes kFoldRows weight rows of one chunk (blockIdx.y) of up to
// kFoldChunkRows assignments; wave w its rows 16 w .. 16 w + 15, both
// half-waves alike (lane L: weight row L % 16). Each stage of kFoldK
// columns stages the chunk's activations in LDS (double buffered, one
// barrier per stage) while every lane loads its row's next stage, a whole
// stage ahead. kPlanes: the experts in pair planes (lane 4q + a loads word
// i of plane 4i + a of rows 4q .. 4q + 3, Transpose4 hands each lane its
// row's bytes). The epilogue reads the chunk's assignments (and gates)
// from LDS, staged once per block (a load per output row made every store
// wait for memory), and takes up's activation from ExpertUpBits' table:
// with tanhf for every output and those loads, up took 43.0 ms per layer
// of 14167 tokens (products bench), now 34.5.
template <bool kPlanes, Epilogue kEpilogue>
__global__ __launch_bounds__(kFoldThreads, kFoldWavesPerSimd) void ExpertFoldKernel(Weights w,
                                                                 Rows r) {
  constexpr bool kUp = kEpilogue == Epilogue::kExpertUp;
  static_assert(kUp || kEpilogue == Epilogue::kExpertDown);
  static_assert(kFoldChunkRows <= kFoldThreads);
  __shared__ __attribute__((aligned(16)))
  std::uint16_t tiles[2][kFoldChunkRows * kFoldStride];
  // Visible after the first stage's barrier: ExpertUpBits' table, the
  // chunk's assignments and (down) their gates, for the epilogue.
  __shared__ std::uint16_t up_table[kUp ? kUpTable : 1];
  __shared__ int out_rows[kFoldChunkRows];
  __shared__ float row_gates[kUp ? 1 : kFoldChunkRows];
  const int c = static_cast<int>(blockIdx.y);
  if (c >= *r.chunk_count)
    return;
  const int expert = r.chunks[3 * c];
  const int first = r.chunks[3 * c + 1];
  const int count = r.chunks[3 * c + 2];
  if constexpr (kUp)
    FillUpTable(up_table, static_cast<int>(threadIdx.x), kFoldThreads);
  if (static_cast<int>(threadIdx.x) < count) {
    const int a = r.order[first + static_cast<int>(threadIdx.x)];
    out_rows[threadIdx.x] = a;
    if constexpr (!kUp)
      row_gates[threadIdx.x] = r.gates[a];
  }
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int column = lane % 16;
  const int n = static_cast<int>(blockIdx.x) * kFoldRows + wave * 16 + column;
  const int stages = w.cols / kFoldK;
  const auto rows = static_cast<std::size_t>(w.rows);
  const std::size_t all = static_cast<std::size_t>(expert) * rows + n;

  // The lane's codes and scales.
  const std::uint8_t* codes = nullptr;
  const std::uint8_t* scales = nullptr;
  if constexpr (kPlanes) {
    codes = static_cast<const std::uint8_t*>(w.data) +
            (static_cast<std::size_t>(expert) * (w.cols / 32) * 16 +
             (column & 3)) *
                rows +
            (n & ~3);
    scales = w.scales +
             (static_cast<std::size_t>(expert) * (w.cols / kFoldK) * rows +
              n) *
                 4;
  } else {
    codes = static_cast<const std::uint8_t*>(w.data) + all * w.pitch;
    scales = w.scales + all * (w.cols / 32);
  }
  const auto load_codes = [&](int stage, int bb) {
    if constexpr (kPlanes) {
      const std::uint8_t* p =
          codes + static_cast<std::size_t>(4 * stage + bb) * 16 * rows;
      return uint4{*reinterpret_cast<const std::uint32_t*>(p),
                   *reinterpret_cast<const std::uint32_t*>(p + 4 * rows),
                   *reinterpret_cast<const std::uint32_t*>(p + 8 * rows),
                   *reinterpret_cast<const std::uint32_t*>(p + 12 * rows)};
    } else {
      return *reinterpret_cast<const uint4*>(codes + stage * (kFoldK / 2) +
                                             bb * 16);
    }
  };
  const auto load_scales = [&](int stage) {
    if constexpr (kPlanes)
      return *reinterpret_cast<const std::uint32_t*>(
          scales + static_cast<std::size_t>(stage) * rows * 4);
    else
      return *reinterpret_cast<const std::uint32_t*>(scales + stage * 4);
  };
  const Transpose4Sel tsel = MakeTranspose4Sel(column);

  const auto run = [&]<int kTiles>() {
    constexpr int kTileRows = 16 * kTiles;
    // 16-byte pieces of a stage's activations: piece q is row q / 16,
    // columns (q % 16) * 8 .. + 8.
    constexpr int kRowPieces = kFoldK / 8;
    constexpr int kAll = kTileRows * kRowPieces;
    constexpr int kPieces = (kAll + kFoldThreads - 1) / kFoldThreads;
    // Element offsets into r.x (below 2^31: ExpertProductsWmma), -1 for
    // rows past the chunk.
    int source[kPieces];
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
      const int q = threadIdx.x + i * kFoldThreads;
      const int row = q / kRowPieces;
      source[i] = -1;
      if (q < kAll && row < count)
        source[i] = r.order[first + row] / r.x_divisor * r.x_stride +
                    (q % kRowPieces) * 8;
    }
    uint4 pieces[kPieces];
    const auto load_pieces = [&](int stage) {
#pragma unroll
      for (int i = 0; i < kPieces; ++i)
        pieces[i] = source[i] >= 0
                        ? *reinterpret_cast<const uint4*>(r.x + source[i] +
                                                          stage * kFoldK)
                        : uint4{0U, 0U, 0U, 0U};
    };
    const auto store_pieces = [&](std::uint16_t* tile) {
#pragma unroll
      for (int i = 0; i < kPieces; ++i) {
        const int q = threadIdx.x + i * kFoldThreads;
        if (kAll % kFoldThreads == 0 || q < kAll)
          *reinterpret_cast<uint4*>(tile + (q / kRowPieces) * kFoldStride +
                                    (q % kRowPieces) * 8) =
              Bf16ToHalf(pieces[i]);
      }
    };

    // The stage's codes and scales, reloaded with the next stage's as soon
    // as each block is taken.
    uint4 slot[4];
#pragma unroll
    for (int bb = 0; bb < 4; ++bb)
      slot[bb] = load_codes(0, bb);
    std::uint32_t slot_e = load_scales(0);
    load_pieces(0);
    store_pieces(tiles[0]);
    const int bias = FoldBias(slot_e & 0xFFU, (slot_e >> 8) & 0xFFU);
    LdsBarrier();

    Accumulator acc[kTiles];
    Accumulator total[kTiles];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      acc[t] = Accumulator{};
      total[t] = Accumulator{};
    }
    const auto run_stage = [&](int s) {
      const int next = min(s + 1, stages - 1);
      load_pieces(next);
      const std::uint32_t e = slot_e;
      slot_e = load_scales(next);
      const std::uint16_t* tile = tiles[s & 1] + column * kFoldStride;
#pragma unroll
      for (int bb = 0; bb < 4; ++bb) {
        // Opaque here, so that neither this block's decode nor its LDS
        // reads move above the previous block's products (the fragments of
        // all four blocks would be live at once).
#pragma unroll
        for (int t = 0; t < kTiles; ++t)
          asm volatile("" : "+v"(acc[t]));
        uint4 q = slot[bb];
        asm volatile("" : "+v"(q.x), "+v"(q.y), "+v"(q.z), "+v"(q.w));
        slot[bb] = load_codes(next, bb);
        if constexpr (kPlanes)
          q = Transpose4(q, tsel);
        Fragment f0;
        Fragment f1;
        FoldBlock(q, FoldTable((e >> (8 * bb)) & 0xFFU, bias), f0, f1);
        // Tiles in pairs (an odd count ends with one): both fragments of
        // two tiles' activations live.
#pragma unroll
        for (int t0 = 0; t0 < kTiles; t0 += 2) {
          constexpr int kPair = 2;
          const int pair = min(kPair, kTiles - t0);
          Fragment a0[kPair];
          Fragment a1[kPair];
#pragma unroll
          for (int u = 0; u < pair; ++u) {
            const std::uint16_t* p =
                tile + (t0 + u) * 16 * kFoldStride + bb * 32;
            a0[u] = Load16(p);
            a1[u] = Load16(p + 16);
          }
#pragma unroll
          for (int u = 0; u < pair; ++u)
            acc[t0 + u] = MmaHalf(a0[u], f0, acc[t0 + u]);
#pragma unroll
          for (int u = 0; u < pair; ++u)
            acc[t0 + u] = MmaHalf(a1[u], f1, acc[t0 + u]);
        }
      }
      if (s + 1 < stages)
        store_pieces(tiles[(s + 1) & 1]);
      LdsBarrier();
    };
    // A precision segment is two stages (FoldShape: columns of 256), added
    // to the total in order (+0 + acc is acc: a chain from +0 never ends in
    // -0).
    for (int s = 0; s < stages; s += 2) {
      run_stage(s);
      run_stage(s + 1);
#pragma unroll
      for (int t = 0; t < kTiles; ++t) {
        total[t] += acc[t];
        acc[t] = Accumulator{};
      }
    }

    // 2^(b - 128) undoes the fold (2 <= b <= 255: FoldExact).
    const float unscale = __uint_as_float(static_cast<std::uint32_t>(bias - 1)
                                          << 23);
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = t * 16 + 2 * i + lane / 16;
        if (row < count) {
          const float sum = total[t][i] * unscale;
          // A byte offset below 2^32 (ExpertProductsWmma: elements below
          // 2^31), so that the store takes it as a 32-bit offset.
          const std::uint32_t at =
              static_cast<std::uint32_t>(out_rows[row] * r.out_stride + n) *
              2U;
          // As Store<kEpilogue>.
          *reinterpret_cast<std::uint16_t*>(static_cast<char*>(r.out) + at) =
              kUp ? ExpertUpBits(sum, up_table)
                  : F32ToBf16(sum * row_gates[row]);
        }
      }
    }
  };
  const int m_tiles = (count + 15) / 16;
  [&]<int... kIndex>(std::integer_sequence<int, kIndex...>) {
    (void)((m_tiles == kIndex + 1 &&
            (run.template operator()<kIndex + 1>(), true)) ||
           ...);
  }(std::make_integer_sequence<int, kFoldTiles>{});
}

/// FoldExact's check: one thread per weight row; `inexact` set when a
/// row's bias or a nonzero block's exponent is outside the fold.
__global__ __launch_bounds__(256) void FoldCheckKernel(Weights w, int experts,
                                                       bool planes,
                                                       unsigned* inexact) {
  const std::size_t all =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto rows = static_cast<std::size_t>(w.rows);
  if (all >= static_cast<std::size_t>(experts) * rows)
    return;
  const std::size_t expert = all / rows;
  const std::size_t own = all - expert * rows;
  const int blocks = w.cols / 32;
  const auto* data = static_cast<const std::uint8_t*>(w.data);
  const auto scale = [&](int b) -> int {
    return planes ? w.scales[((expert * (blocks / 4) + b / 4) * rows + own) *
                                 4 +
                             b % 4]
                  : w.scales[all * blocks + b];
  };
  const auto nonzero = [&](int b) {
    std::uint32_t any = 0;
    for (int j = 0; j < 16; ++j)
      any |= planes ? data[((expert * blocks + b) * 16 + j) * rows + own]
                    : data[all * w.pitch + b * 16 + j];
    return (any & 0x77U) != 0;  // a magnitude code is nonzero
  };
  const int bias = FoldBias(scale(0), scale(1));
  bool exact = bias >= 2 && bias <= 255;
  for (int b = 0; b < blocks && exact; ++b) {
    const int d = scale(b) - bias;
    exact = (d >= kFoldLow && d <= kFoldHigh) || !nonzero(b);
  }
  if (!exact)
    atomicOr(inexact, 1U);
}

}  // namespace

int ProductPitch(int row_bytes) {
  // Measured with the products bench: padding 64, 128 or 256 bytes all give
  // 190 GB/s over the decode products, against 112 GB/s unpadded.
  return row_bytes % 1024 == 0 ? row_bytes + 64 : row_bytes;
}

int ProductSplits(WeightFormat format, int rows, int cols, int copies) {
  return Splits(cols, PerSplit(format, rows, cols, copies));
}

std::size_t ProductPartialFloats(WeightFormat format, int rows, int cols,
                                 int copies, int launch_copies) {
  if (ProductSplits(format, rows, cols, copies) == 1)
    return 0;
  return static_cast<std::size_t>((rows + 15) / 16) * launch_copies *
         SegmentCount(cols) * 256;
}

std::size_t ProductCounters(int rows, int launch_copies) {
  return static_cast<std::size_t>((rows + 15) / 16) * launch_copies;
}

bool ColumnProduct(const DenseMatrix& w) {
  return w.col_codes != nullptr && w.col_scales != nullptr &&
         (w.format == Format::kQ8_0 || w.format == Format::kMxint8 ||
          w.format == Format::kMxfp8) &&
         w.rows % kColumnRowsPerThread == 0 &&
         w.cols % (32 * kColumnSlices) == 0;
}

std::size_t ColumnPartialFloats(int rows) {
  return static_cast<std::size_t>(kGemvRows) * kColumnSlices * rows;
}

hipError_t BuildColumns(const DenseMatrix& w, std::uint8_t* codes,
                        std::uint8_t* scales, hipStream_t stream) {
  if (w.format == Format::kBf16 || w.cols % 32 != 0 || w.data == nullptr ||
      w.scales == nullptr)
    return hipErrorInvalidValue;
  const int pitch = w.pitch != 0 ? w.pitch : w.cols;
  BuildColumnsKernel<<<dim3(w.cols / 32, (w.rows + 31) / 32), 256, 0,
                       stream>>>(
      static_cast<const std::uint8_t*>(w.data), pitch, w.scales,
      w.format == Format::kQ8_0 ? 2 : 1, w.rows, w.cols, codes, scales);
  return hipGetLastError();
}

hipError_t ProductBf16(const Bf16Matrix& w, const ProductArgs& args,
                       const ProductScratch& scratch, hipStream_t stream) {
  if (w.data == nullptr)
    return hipErrorInvalidValue;
  return Dense<Format::kBf16>(
      {.data = w.data,
       .scales = nullptr,
       .rows = w.rows,
       .cols = w.cols,
       .pitch = static_cast<std::size_t>(w.pitch != 0 ? w.pitch : w.cols) * 2},
      args, scratch, stream);
}

hipError_t ProductDense(const DenseMatrix& w, const ProductArgs& args,
                        const ProductScratch& scratch, hipStream_t stream) {
  if (w.data == nullptr)
    return hipErrorInvalidValue;
  const auto element_bytes = w.format == Format::kBf16 ? 2 : 1;
  const Weights weights{
      .data = w.data,
      .scales = w.scales,
      .rows = w.rows,
      .cols = w.cols,
      .pitch = static_cast<std::size_t>(w.pitch != 0 ? w.pitch
                                                     : w.cols * element_bytes)};
  if (w.format != Format::kBf16 && w.scales == nullptr)
    return hipErrorInvalidValue;
  if (args.rows >= 1 && args.rows <= kGemvRows && !args.prefill &&
      ColumnProduct(w)) {
    if (args.x_stride % 8 != 0)
      return hipErrorInvalidValue;
    Rows r;
    r.x = args.x;
    r.x_stride = args.x_stride;
    r.out = args.out;
    r.out_stride = args.out_stride;
    r.rows = args.rows;
    const auto launch = [&]<Format kFormat>() {
      switch (args.kind) {
        case ProductOut::kBf16:
          return LaunchColumns<kFormat, Epilogue::kBf16>(w, r, scratch, stream);
        case ProductOut::kF32:
          return LaunchColumns<kFormat, Epilogue::kF32>(w, r, scratch, stream);
        case ProductOut::kBf16ClampedRelu2:
          return LaunchColumns<kFormat, Epilogue::kClampedRelu2>(w, r, scratch,
                                                                 stream);
      }
      return hipErrorInvalidValue;
    };
    switch (w.format) {
      case Format::kQ8_0:
        return launch.template operator()<Format::kQ8_0>();
      case Format::kMxint8:
        return launch.template operator()<Format::kMxint8>();
      default:
        return launch.template operator()<Format::kMxfp8>();
    }
  }
  switch (w.format) {
    case Format::kBf16:
      return Dense<Format::kBf16>(weights, args, scratch, stream);
    case Format::kMxint8:
      return Dense<Format::kMxint8>(weights, args, scratch, stream);
    case Format::kMxfp8:
      return Dense<Format::kMxfp8>(weights, args, scratch, stream);
    case Format::kQ8_0:
      return Dense<Format::kQ8_0>(weights, args, scratch, stream);
    default:
      return hipErrorInvalidValue;
  }
}

namespace {

/// The shapes ExpertFoldKernel takes: whole blocks of kFoldRows weight
/// rows, whole precision segments of two stages.
bool FoldShape(const Mxfp4Experts& w) {
  return (w.format == Format::kMxfp4 || w.format == Format::kMxfp4Planes) &&
         w.rows > 0 && w.rows % kFoldRows == 0 && w.cols > 0 &&
         w.cols % (2 * kFoldK) == 0;
}

/// CheckActivationTables' kernel: thread i compares the activations of the
/// BF16 bits i.
__global__ __launch_bounds__(256) void ActivationTablesKernel(
    unsigned* mismatches) {
  __shared__ std::uint16_t up[kUpTable];
  __shared__ std::uint16_t relu2[kRelu2Table];
  FillUpTable(up, static_cast<int>(threadIdx.x), 256);
  FillRelu2Table(relu2, static_cast<int>(threadIdx.x), 256);
  __syncthreads();
  const std::uint32_t bits = blockIdx.x * 256U + threadIdx.x;
  const float h = __uint_as_float(bits << 16);
  if (ExpertUpBits(h, up) != ExpertUpBits(h))
    atomicAdd(mismatches, 1U);
  if (ClampedRelu2Bits(h, relu2) != ClampedRelu2Bits(h))
    atomicAdd(mismatches + 1, 1U);
}

}  // namespace

hipError_t CheckActivationTables(unsigned* up, unsigned* relu2,
                                 hipStream_t stream) {
  *up = ~0U;
  *relu2 = ~0U;
  unsigned* count = nullptr;
  hipError_t e = hipMalloc(&count, 2 * sizeof(unsigned));
  if (e != hipSuccess)
    return e;
  unsigned host[2] = {~0U, ~0U};
  e = hipMemsetAsync(count, 0, 2 * sizeof(unsigned), stream);
  if (e == hipSuccess) {
    ActivationTablesKernel<<<256, 256, 0, stream>>>(count);
    e = hipGetLastError();
  }
  if (e == hipSuccess)
    e = hipMemcpyAsync(host, count, 2 * sizeof(unsigned),
                       hipMemcpyDeviceToHost, stream);
  if (e == hipSuccess)
    e = hipStreamSynchronize(stream);
  const hipError_t freed = hipFree(count);
  *up = host[0];
  *relu2 = host[1];
  return e == hipSuccess ? freed : e;
}

hipError_t FoldExact(const Mxfp4Experts& w, bool* exact, hipStream_t stream) {
  *exact = false;
  if (!FoldShape(w) || w.experts <= 0)
    return hipSuccess;
  const Weights weights{
      .data = w.codes,
      .scales = w.scales,
      .rows = w.rows,
      .cols = w.cols,
      .pitch = static_cast<std::size_t>(w.pitch != 0 ? w.pitch : w.cols / 2)};
  unsigned* inexact = nullptr;
  hipError_t e = hipMalloc(&inexact, sizeof(unsigned));
  if (e != hipSuccess)
    return e;
  unsigned host = 1;
  e = hipMemsetAsync(inexact, 0, sizeof(unsigned), stream);
  const std::size_t rows = static_cast<std::size_t>(w.experts) * w.rows;
  if (e == hipSuccess) {
    FoldCheckKernel<<<static_cast<unsigned>((rows + 255) / 256), 256, 0,
                      stream>>>(weights, w.experts,
                                w.format == Format::kMxfp4Planes, inexact);
    e = hipGetLastError();
  }
  if (e == hipSuccess)
    e = hipMemcpyAsync(&host, inexact, sizeof(unsigned),
                       hipMemcpyDeviceToHost, stream);
  if (e == hipSuccess)
    e = hipStreamSynchronize(stream);
  const hipError_t freed = hipFree(inexact);
  if (e == hipSuccess)
    e = freed;
  *exact = e == hipSuccess && host == 0;
  return e;
}

hipError_t ExpertProductsWmma(const Mxfp4Experts& w1, const Mxfp4Experts& w2,
                              const ExpertArgs& a, const ExpertGroups& groups,
                              hipStream_t stream) {
  if (a.tokens <= 0 || a.slots <= 0 || w1.cols % kTileK != 0 ||
      w2.cols % kTileK != 0 || w1.rows != w2.cols || w2.rows != w1.cols ||
      w1.format != Format::kMxfp4 ||
      (w2.format != Format::kMxfp4 && w2.format != Format::kMxfp4Planes) ||
      (w2.format == Format::kMxfp4Planes && w2.rows % 16 != 0))
    return hipErrorInvalidValue;
  const int assignments = a.tokens * a.slots;
  const Weights up_w{
      .data = w1.codes,
      .scales = w1.scales,
      .rows = w1.rows,
      .cols = w1.cols,
      .pitch = static_cast<std::size_t>(w1.pitch != 0 ? w1.pitch : w1.cols / 2)};
  const Weights down_w{
      .data = w2.codes,
      .scales = w2.scales,
      .rows = w2.rows,
      .cols = w2.cols,
      .pitch = static_cast<std::size_t>(w2.pitch != 0 ? w2.pitch : w2.cols / 2)};
  Rows up;
  up.x = a.latent;
  up.x_stride = w1.cols;
  up.out = a.hidden;
  up.out_stride = w1.rows;
  up.x_divisor = a.slots;
  Rows down = up;
  down.x = a.hidden;
  down.x_stride = w2.cols;
  down.out = a.out;
  down.out_stride = w2.rows;
  down.x_divisor = 1;
  down.gates = a.gates;

  const bool planes = w2.format == Format::kMxfp4Planes;
  if (a.tokens <= kExpertGemvTokens && !a.prefill) {
    const hipError_t e = LaunchExpertGemv<Epilogue::kExpertUp>(
        up_w, up, a.ids, assignments, stream);
    if (e != hipSuccess)
      return e;
    if (planes)
      return LaunchExpertPlanes<Epilogue::kExpertDown>(down_w, down, a.ids,
                                                       assignments, stream);
    return LaunchExpertGemv<Epilogue::kExpertDown>(down_w, down, a.ids,
                                                   assignments, stream);
  }

  if (assignments > kMaxGroupedAssignments || w1.experts > kGroupExperts)
    return hipErrorInvalidValue;
  // The fold kernel addresses activations and outputs with 32-bit offsets.
  const auto below31 = [](std::size_t rows, int cols) {
    return rows * static_cast<std::size_t>(cols) < (std::size_t{1} << 31);
  };
  const bool offsets32 =
      below31(static_cast<std::size_t>(a.tokens), w1.cols) &&
      below31(static_cast<std::size_t>(assignments), w1.rows) &&
      below31(static_cast<std::size_t>(assignments), w2.rows);
  const bool fold_up = w1.fold && FoldShape(w1) && offsets32;
  const bool fold_down = w2.fold && FoldShape(w2) && offsets32;
  // GemmKernel takes chunks of up to kExpertChunkRows assignments.
  const int chunk_rows =
      fold_up && fold_down ? kFoldChunkRows : kExpertChunkRows;
  GroupExpertsKernel<<<1, kGroupExperts, 0, stream>>>(
      a.ids, assignments, w1.experts, chunk_rows, groups.order, groups.chunks,
      groups.chunk_count);
  const int chunks = MaxExpertChunks(assignments, w1.experts);
  for (Rows* r : {&up, &down}) {
    r->order = groups.order;
    r->chunks = groups.chunks;
    r->chunk_count = groups.chunk_count;
  }
  constexpr int kN = 16 * kExpertWaves;
  if (fold_up)
    ExpertFoldKernel<false, Epilogue::kExpertUp>
        <<<dim3(w1.rows / kFoldRows, chunks), kFoldThreads, 0, stream>>>(up_w,
                                                                         up);
  else
    GemmKernel<Format::kMxfp4, Epilogue::kExpertUp, true, kExpertMTiles,
               kExpertWaves>
        <<<dim3((w1.rows + kN - 1) / kN, chunks), kExpertWaves * kWave, 0,
           stream>>>(up_w, up);
  const dim3 fold_down_grid(w2.rows / kFoldRows, chunks);
  if (fold_down && planes)
    ExpertFoldKernel<true, Epilogue::kExpertDown>
        <<<fold_down_grid, kFoldThreads, 0, stream>>>(down_w, down);
  else if (fold_down)
    ExpertFoldKernel<false, Epilogue::kExpertDown>
        <<<fold_down_grid, kFoldThreads, 0, stream>>>(down_w, down);
  else if (planes)
    GemmKernel<Format::kMxfp4Planes, Epilogue::kExpertDown, true,
               kExpertMTiles, kExpertWaves>
        <<<dim3((w2.rows + kN - 1) / kN, chunks), kExpertWaves * kWave, 0,
           stream>>>(down_w, down);
  else
    GemmKernel<Format::kMxfp4, Epilogue::kExpertDown, true, kExpertMTiles,
               kExpertWaves>
        <<<dim3((w2.rows + kN - 1) / kN, chunks), kExpertWaves * kWave, 0,
           stream>>>(down_w, down);
  return hipGetLastError();
}

}  // namespace gufo::models::mistral5::rocm
