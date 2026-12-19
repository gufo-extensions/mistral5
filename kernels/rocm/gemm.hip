#include "kernels/rocm/gemm.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "kernels/rocm/common.hip.hpp"

namespace gufo::models::mistral5::rocm {
namespace {

constexpr int kWaves = 4;
constexpr int kThreads = kWaves * kWave;
/// Weight rows (output columns) per block: 16 per wave.
constexpr int kTileN = 16 * kWaves;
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
  const std::uint8_t* scales{nullptr};   ///< E8M0 per 32 columns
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

// The weights of one step (kTileK columns) of the lane's row as loaded,
// widened when used: loads in flight do not wait for the widening. BF16: all
// 64 columns. MXFP8, MXINT8 and MXFP4: half-wave h loads columns 32h .. 32h
// + 31 (one scale) and widens them; the halves exchange the results.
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
    const std::uint32_t e = (r.e >> r.shift) & 0xFFU;
    if constexpr (kFormat == Format::kMxfp8) {
      WidenE4m3(r.v[0], e, mine[0].w);
      WidenE4m3(r.v[1], e, mine[1].w);
    } else if constexpr (kFormat == Format::kMxint8) {
      WidenI8(r.v[0], e, mine[0].w);
      WidenI8(r.v[1], e, mine[1].w);
    } else {
      std::uint32_t words[16];
      WidenE2m1(r.v, e, words);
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

template <Epilogue kEpilogue>
__device__ __forceinline__ void Store(const Rows& r, int out_row, int n,
                                      float acc) {
  const std::size_t i = static_cast<std::size_t>(out_row) * r.out_stride + n;
  if constexpr (kEpilogue == Epilogue::kF32) {
    static_cast<float*>(r.out)[i] = acc;
  } else if constexpr (kEpilogue == Epilogue::kBf16) {
    static_cast<std::uint16_t*>(r.out)[i] = F32ToBf16(acc);
  } else if constexpr (kEpilogue == Epilogue::kClampedRelu2) {
    const float a = RoundBf16(acc);
    float t = 16.0F * tanhf(a * (1.0F / 16.0F));
    t = t < 0.0F ? 0.0F : t;  // relu keeps NaN
    static_cast<std::uint16_t*>(r.out)[i] = F32ToBf16(t * t);
  } else if constexpr (kEpilogue == Epilogue::kExpertUp) {
    const float h = RoundBf16(acc);
    float t = RoundBf16(16.0F * tanhf(h / 16.0F));
    t = t < 0.0F ? 0.0F : t;
    static_cast<std::uint16_t*>(r.out)[i] = F32ToBf16(t * t);
  } else {
    static_cast<std::uint16_t*>(r.out)[i] = F32ToBf16(acc * r.gates[out_row]);
  }
}

// A block computes kTileN weight rows (16 per wave) for up to 16 * kMTiles
// activation rows. Each step stages 64 columns of the activation rows in
// LDS, shared by the four waves; every wave reads its own weight rows from
// memory and widens them to BF16 in registers. A lane L holds activation row
// L % 16 and weight row L % 16 with sixteen consecutive columns (both
// half-waves alike); element i of its accumulator is activation row
// 2i + L / 16 and weight row L % 16. Rows beyond the block's count are zero
// and not stored.
template <Format kFormat, Epilogue kEpilogue, bool kGrouped, int kMTiles>
__global__ __launch_bounds__(kThreads) void GemmKernel(Weights w, Rows r) {
  constexpr int kRows = 16 * kMTiles;
  constexpr int kBuffers = kGrouped ? 2 : 1;
  __shared__ __attribute__((aligned(16)))
  std::uint16_t tiles[kBuffers][kRows * kLdsStride];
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
  const int n_first = n_tile * kTileN + wave * 16;
  const int n = min(n_first + column, w.rows - 1);

  // The thread's 16-byte pieces of the activation tile: piece q = threadIdx.x
  // + i * kThreads is row q / 8, columns (q % 8) * 8 .. + 8.
  const std::uint16_t* source[kMTiles];
#pragma unroll
  for (int i = 0; i < kMTiles; ++i) {
    const int q = threadIdx.x + i * kThreads;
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
  // Grouped: two activation tiles, the step's, read by the products, and the
  // next step's, written meanwhile, while the next but one loads from
  // memory: one barrier per step. The raw weights of kAhead steps are in use
  // while the next kAhead load (the experts' products wait for memory: one
  // step ahead leaves them at 17.2 ms per layer of 2048 tokens, two at 15.6).
  // Dense: one tile (two would halve the occupancy of its 128-row blocks),
  // two barriers per step.
  constexpr int kAhead = kFormat == Format::kBf16 ? 1 : 2;
  const auto load_pieces = [&](int step, uint4* pieces) {
    const int k0 = step * kTileK;
#pragma unroll
    for (int i = 0; i < kMTiles; ++i)
      pieces[i] = source[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(source[i] + k0)
                      : uint4{0U, 0U, 0U, 0U};
  };
  const auto store_pieces = [&](std::uint16_t* tile, const uint4* pieces) {
#pragma unroll
    for (int i = 0; i < kMTiles; ++i) {
      const int q = threadIdx.x + i * kThreads;
      *reinterpret_cast<uint4*>(tile + (q / 8) * kLdsStride + (q % 8) * 8) =
          pieces[i];
    }
  };
  const auto run_grouped = [&]<int kActive>() {
    // Raw weights of kAhead steps in use and of the next kAhead in flight.
    RawStep<kFormat> raw[kAhead];
#pragma unroll
    for (int u = 0; u < kAhead; ++u)
      LoadRaw<kFormat>(w, row, min(u, steps - 1) * kTileK, half, raw[u]);
    uint4 pieces[kMTiles];
    load_pieces(0, pieces);
    store_pieces(tiles[0], pieces);
    if (steps > 1)
      load_pieces(1, pieces);
    __syncthreads();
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
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
          for (int t = 0; t < kMTiles; ++t) {
            if (t < kActive) {
              const Fragment a =
                  Load16(tile + (t * 16 + column) * kLdsStride + s * 16);
              acc[t] =
                  __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b[s], acc[t]);
            }
          }
        }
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
        __syncthreads();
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
      uint4 pieces[kMTiles];
#pragma unroll
      for (int i = 0; i < kMTiles; ++i)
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
      for (int i = 0; i < kMTiles; ++i) {
        const int q = threadIdx.x + i * kThreads;
        *reinterpret_cast<uint4*>(tiles[0] + (q / 8) * kLdsStride +
                                  (q % 8) * 8) = pieces[i];
      }
      __syncthreads();
#pragma unroll
      for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int t = 0; t < kMTiles; ++t) {
          if (t < kActive) {
            const Fragment a =
                Load16(tiles[0] + (t * 16 + column) * kLdsStride + s * 16);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b[s], acc[t]);
          }
        }
      }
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
    if constexpr (kGrouped)
      run_grouped.template operator()<kActive>();
    else
      run_dense.template operator()<kActive>();
  };
  if constexpr (kGrouped) {
    switch (m_tiles) {
      case 1:
        run.template operator()<1>();
        break;
      case 2:
        run.template operator()<2 < kMTiles ? 2 : kMTiles>();
        break;
      case 3:
        run.template operator()<3 < kMTiles ? 3 : kMTiles>();
        break;
      default:
        run.template operator()<kMTiles>();
        break;
    }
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

constexpr int kSkinnyWaves = 4;

// The decode kernel: up to 16 activation rows (kExpert: one routed
// assignment per blockIdx.z, row 0). A wave computes 16 weight rows over one
// range of whole segments of the reduction columns (blockIdx.y), each lane
// reading its activation row and weight row directly. With one range the
// wave adds the segments' sums in registers and stores its outputs;
// otherwise it stores every segment's sums (of the rows below `count`), and
// the tile's last wave to finish (a counter) adds them in order and stores.
template <Format kFormat, Epilogue kEpilogue, bool kExpert>
__global__ __launch_bounds__(kSkinnyWaves* kWave) void SkinnyKernel(
    Weights w, Rows r, const std::int32_t* ids, float* partials,
    unsigned* counters, int stage_cols) {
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
  const int copy = static_cast<int>(blockIdx.z);
  int count = r.rows;
  std::size_t base = 0;
  const std::uint16_t* x = r.x;
  if constexpr (kExpert) {
    count = 1;
    base = static_cast<std::size_t>(ids[copy]) * w.rows;
    x += static_cast<std::size_t>(copy / r.x_divisor) * r.x_stride;
  }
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
  const std::size_t slot = static_cast<std::size_t>(copy) * tiles + tile;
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
  const std::size_t w_row = base + static_cast<std::size_t>(n);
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
    return [=](Accumulator c) {
#pragma unroll
      for (int s = 0; s < 4; ++s)
        c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[s], b[s], c);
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
          *reinterpret_cast<const uint4*>(
              x + static_cast<std::size_t>(rr) * r.x_stride + chunk * kTileK +
              c8 * 8);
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
      Store<kEpilogue>(r, kExpert ? copy : out, n_out, acc[i]);
  }
}

constexpr int kDenseMTiles = kGemmBlockRows / 16;
constexpr int kExpertMTiles = kExpertChunkRows / 16;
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
                       const ProductScratch& scratch, hipStream_t stream) {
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
    SkinnyKernel<kFormat, kEpilogue, false>
        <<<grid, kSkinnyWaves * kWave, (r.rows + 1) * stage_cols * 2,
           stream>>>(
            w, r, nullptr, scratch.partials, scratch.counters, stage_cols);
    return hipGetLastError();
  }
  const dim3 grid((r.rows + kGemmBlockRows - 1) / kGemmBlockRows *
                  ((w.rows + kTileN - 1) / kTileN));
  GemmKernel<kFormat, kEpilogue, false, kDenseMTiles>
      <<<grid, kThreads, 0, stream>>>(w, r);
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
      return LaunchDense<kFormat, Epilogue::kBf16>(w, r, scratch, stream);
    case ProductOut::kF32:
      return LaunchDense<kFormat, Epilogue::kF32>(w, r, scratch, stream);
    case ProductOut::kBf16ClampedRelu2:
      return LaunchDense<kFormat, Epilogue::kClampedRelu2>(w, r, scratch,
                                                           stream);
  }
  return hipErrorInvalidValue;
}

// One block of 1024 threads: thread e counts expert e's assignments, the
// counts and chunk counts are scanned, and each thread writes its
// assignments in index order and its chunks. The expert ids sit in LDS as
// 16-bit values (-1 past the end), read eight at a time.
__global__ __launch_bounds__(1024) void GroupExpertsKernel(
    const std::int32_t* ids, int assignments, int experts,
    std::int32_t* order, std::int32_t* chunks, std::int32_t* chunk_count) {
  __shared__ uint4 packed[kMaxGroupedAssignments / 8];
  __shared__ int scan[2][1024];
  auto* expert_of = reinterpret_cast<std::int16_t*>(packed);
  const int tid = threadIdx.x;
  const int words = (assignments + 7) / 8;
  for (int i = tid; i < words * 8; i += blockDim.x)
    expert_of[i] = static_cast<std::int16_t>(i < assignments ? ids[i] : -1);
  __syncthreads();
  const auto matches = [tid](std::uint32_t pair) {
    return ((pair & 0xFFFFu) == static_cast<std::uint32_t>(tid) ? 1 : 0) +
           ((pair >> 16) == static_cast<std::uint32_t>(tid) ? 1 : 0);
  };
  int count = 0;
  if (tid < experts)
    for (int j = 0; j < words; ++j) {
      const uint4 v = packed[j];
      count += matches(v.x) + matches(v.y) + matches(v.z) + matches(v.w);
    }
  const int own_chunks = (count + kExpertChunkRows - 1) / kExpertChunkRows;
  scan[0][tid] = count;
  scan[1][tid] = own_chunks;
  __syncthreads();
  for (int offset = 1; offset < 1024; offset <<= 1) {
    const int a = tid >= offset ? scan[0][tid - offset] : 0;
    const int c = tid >= offset ? scan[1][tid - offset] : 0;
    __syncthreads();
    scan[0][tid] += a;
    scan[1][tid] += c;
    __syncthreads();
  }
  if (tid < experts && count > 0) {
    const int start = scan[0][tid] - count;
    int at = start;
    for (int j = 0; j < words; ++j) {
      const uint4 v = packed[j];
      if (matches(v.x) + matches(v.y) + matches(v.z) + matches(v.w) == 0)
        continue;
      for (int k = 0; k < 8; ++k)
        if (expert_of[8 * j + k] == tid)
          order[at++] = 8 * j + k;
    }
    const int chunk0 = scan[1][tid] - own_chunks;
    for (int c = 0; c < own_chunks; ++c) {
      std::int32_t* chunk = chunks + 3 * (chunk0 + c);
      chunk[0] = tid;
      chunk[1] = start + c * kExpertChunkRows;
      chunk[2] = min(kExpertChunkRows, count - c * kExpertChunkRows);
    }
  }
  if (tid == 0)
    *chunk_count = scan[1][1023];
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
      .scales = w.exponents,
      .rows = w.rows,
      .cols = w.cols,
      .pitch = static_cast<std::size_t>(w.pitch != 0 ? w.pitch
                                                     : w.cols * element_bytes)};
  switch (w.format) {
    case Format::kBf16:
      return Dense<Format::kBf16>(weights, args, scratch, stream);
    case Format::kMxint8:
      if (w.exponents == nullptr)
        return hipErrorInvalidValue;
      return Dense<Format::kMxint8>(weights, args, scratch, stream);
    default:
      return hipErrorInvalidValue;
  }
}

hipError_t ProductMxfp8(const Mxfp8Matrix& w, const ProductArgs& args,
                        const ProductScratch& scratch, hipStream_t stream) {
  if (w.codes == nullptr)
    return hipErrorInvalidValue;
  return Dense<Format::kMxfp8>(
      {.data = w.codes,
       .scales = w.exponents,
       .rows = w.rows,
       .cols = w.cols,
       .pitch = static_cast<std::size_t>(w.pitch != 0 ? w.pitch : w.cols)},
      args, scratch, stream);
}

hipError_t ExpertProductsWmma(const Mxfp4Experts& w1, const Mxfp4Experts& w2,
                              const ExpertArgs& a, const ExpertGroups& groups,
                              const ProductScratch& scratch,
                              hipStream_t stream) {
  if (a.tokens <= 0 || a.slots <= 0 || w1.cols % kTileK != 0 ||
      w2.cols % kTileK != 0 || w1.rows != w2.cols || w2.rows != w1.cols)
    return hipErrorInvalidValue;
  const int assignments = a.tokens * a.slots;
  const Weights up_w{
      .data = w1.codes,
      .scales = w1.scales,
      .rows = w1.rows,
      .cols = w1.cols,
      .per_split = PerSplit(Format::kMxfp4, w1.rows, w1.cols, a.slots),
      .pitch = static_cast<std::size_t>(w1.pitch != 0 ? w1.pitch : w1.cols / 2)};
  const Weights down_w{
      .data = w2.codes,
      .scales = w2.scales,
      .rows = w2.rows,
      .cols = w2.cols,
      .per_split = PerSplit(Format::kMxfp4, w2.rows, w2.cols, a.slots),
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

  if (a.tokens <= kSkinnyExpertTokens) {
    for (const auto* w : {&up_w, &down_w}) {
      const int splits = Splits(w->cols, w->per_split);
      const int tiles = (w->rows + 15) / 16;
      if (splits > 1 &&
          (scratch.partial_floats < static_cast<std::size_t>(tiles) *
                                        assignments * SegmentCount(w->cols) *
                                        256 ||
           scratch.counter_count <
               static_cast<std::size_t>(tiles) * assignments))
        return hipErrorInvalidValue;
    }
    const auto grid = [&](const Weights& w) {
      return dim3(((w.rows + 15) / 16 + kSkinnyWaves - 1) / kSkinnyWaves,
                  Splits(w.cols, w.per_split), assignments);
    };
    const int up_stage = StageCols(1, up_w.per_split);
    const int down_stage = StageCols(1, down_w.per_split);
    SkinnyKernel<Format::kMxfp4, Epilogue::kExpertUp, true>
        <<<grid(up_w), kSkinnyWaves * kWave, 2 * up_stage * 2, stream>>>(
            up_w, up, a.ids, scratch.partials, scratch.counters, up_stage);
    SkinnyKernel<Format::kMxfp4, Epilogue::kExpertDown, true>
        <<<grid(down_w), kSkinnyWaves * kWave, 2 * down_stage * 2,
           stream>>>(
            down_w, down, a.ids, scratch.partials, scratch.counters,
            down_stage);
    return hipGetLastError();
  }

  if (assignments > kMaxGroupedAssignments || w1.experts > 1024)
    return hipErrorInvalidValue;
  GroupExpertsKernel<<<1, 1024, 0, stream>>>(a.ids, assignments, w1.experts,
                                             groups.order, groups.chunks,
                                             groups.chunk_count);
  const int chunks = MaxExpertChunks(assignments, w1.experts);
  for (Rows* r : {&up, &down}) {
    r->order = groups.order;
    r->chunks = groups.chunks;
    r->chunk_count = groups.chunk_count;
  }
  GemmKernel<Format::kMxfp4, Epilogue::kExpertUp, true, kExpertMTiles>
      <<<dim3((w1.rows + kTileN - 1) / kTileN, chunks), kThreads, 0,
         stream>>>(up_w, up);
  GemmKernel<Format::kMxfp4, Epilogue::kExpertDown, true, kExpertMTiles>
      <<<dim3((w2.rows + kTileN - 1) / kTileN, chunks), kThreads, 0,
         stream>>>(down_w, down);
  return hipGetLastError();
}

}  // namespace gufo::models::mistral5::rocm
