#include "kernels/rocm/head_screen.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "kernels/rocm/common.hip.hpp"

namespace gufo::models::mistral5::rocm {
namespace {

using Format = WeightFormat;

constexpr int kThreads = 256;
constexpr int kBlockWaves = kThreads / kWave;
/// Head rows per wave and per block of the screen kernel.
constexpr int kScreenRowsPerWave = 4;
constexpr int kScreenBlockRows = kBlockWaves * kScreenRowsPerWave;
/// Screen blocks per shard (one wave reduces a shard): each shard's best
/// screened row is computed exactly, and the largest of those logits is the
/// threshold.
constexpr int kShardBlocks = kWave;
constexpr int kExactBlocks = 256;
/// Columns of a GemvKernel stripe: sixteen per lane.
constexpr int kStripe = 16 * kWave;
/// Bytes before the candidate list in the scratch.
constexpr std::size_t kScratchHeader = 256;

/// The rounding margin of both dot products relative to |w| |x|: each is
/// about 30 roundings deep (2^-24 each, v_dot2_f32_bf16 up to two units),
/// so 4e-5 leaves a factor of about 20.
constexpr double kRoundingMargin = 4e-5;
/// The margin of the bound's own arithmetic, relative to the logit.
constexpr float kBoundMargin = 1e-4F;

struct Scratch {
  float norm[kScreenTokens];               ///< |x[t]|, rounded up
  std::uint32_t threshold[kScreenTokens];  ///< Key of the threshold logit
  int count;                               ///< candidates in the list
};
static_assert(sizeof(Scratch) <= kScratchHeader);

/// A 1-byte head as the kernels read it.
struct Head {
  const std::uint8_t* codes;
  const std::uint8_t* scales;
  std::size_t pitch;
  int rows;
  int cols;
};

/// Order-preserving unsigned key of a float (larger float, larger key).
__device__ __forceinline__ std::uint32_t Key(float f) {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
}

__device__ __forceinline__ float Unkey(std::uint32_t k) {
  return __uint_as_float((k & 0x80000000U) != 0 ? (k & 0x7FFFFFFFU) : ~k);
}

__device__ __forceinline__ double WaveSumD(double v) {
#pragma unroll
  for (int offset = kWave / 2; offset > 0; offset >>= 1)
    v += __shfl_xor(v, offset, kWave);
  return v;
}

/// Row `row`'s logit for the BF16 row x, in GemvKernel's arithmetic
/// (gemm.hip: the same lanes, widening, block sums, accumulation order and
/// wave sum), so it equals the full head's bit for bit. Every lane gets it.
template <Format kFormat>
__device__ __forceinline__ float ExactLogit(const Head& w, int row,
                                            const std::uint16_t* x, int lane) {
  const std::uint8_t* data = w.codes + static_cast<std::size_t>(row) * w.pitch;
  float acc = 0.0F;
  for (int col = lane * 16; col < w.cols; col += kStripe) {
    const uint4 v = *reinterpret_cast<const uint4*>(data + col);
    const std::size_t at =
        static_cast<std::size_t>(row) * (w.cols / 32) + col / 32;
    std::uint32_t xs[8];
    LoadPairs(x + col, xs);
    std::uint32_t pairs[8];
    if constexpr (kFormat == Format::kQ8_0) {
      const auto s = *reinterpret_cast<const std::uint16_t*>(w.scales + at * 2);
      WidenI8(v, 127U, pairs);
      const float d = static_cast<float>(__builtin_bit_cast(_Float16, s));
      acc = fmaf(d, GemvBlock(pairs, xs), acc);
    } else {
      WidenI8(v, w.scales[at], pairs);
      acc += GemvBlock(pairs, xs);
    }
  }
  return WaveSum(acc);
}

// One wave per row: lane l takes blocks l, l + 32, ... A block's scale is
// its largest magnitude over 7.5 in F16; each weight becomes the nearest of
// -8 .. 7 times it. The bound sums the squared errors against the stored
// scale in FP64.
template <Format kFormat>
__global__ __launch_bounds__(kThreads) void BuildScreenKernel(
    Head w, std::uint8_t* __restrict__ codes, std::uint16_t* __restrict__ scales,
    float* __restrict__ bound) {
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int row = static_cast<int>(blockIdx.x) * kBlockWaves +
                  static_cast<int>(threadIdx.x) / kWave;
  if (row >= w.rows)
    return;
  const int blocks = w.cols / 32;
  double e2 = 0.0;
  double n8 = 0.0;
  double n4 = 0.0;
  for (int b = lane; b < blocks; b += kWave) {
    const std::uint8_t* q =
        w.codes + static_cast<std::size_t>(row) * w.pitch + b * 32;
    const std::size_t at = static_cast<std::size_t>(row) * blocks + b;
    float d = 0.0F;
    if constexpr (kFormat == Format::kQ8_0)
      d = static_cast<float>(__builtin_bit_cast(
          _Float16, reinterpret_cast<const std::uint16_t*>(w.scales)[at]));
    else
      d = E8m0ToF32(w.scales[at]);
    // (code - 128) * d is exact in FP32 for both formats.
    float v[32];
    float amax = 0.0F;
    for (int i = 0; i < 32; ++i) {
      v[i] = static_cast<float>(static_cast<int>(q[i]) - 128) * d;
      amax = fmaxf(amax, fabsf(v[i]));
    }
    const auto dh = static_cast<_Float16>(fminf(amax / 7.5F, 65504.0F));
    const auto ds = static_cast<float>(dh);
    std::uint32_t words[4] = {};
    for (int j = 0; j < 16; ++j) {
      std::uint32_t pair = 0;
      for (int k = 0; k < 2; ++k) {
        const float x = v[2 * j + k];
        int n = ds != 0.0F ? static_cast<int>(rintf(x / ds)) : 0;
        n = min(7, max(-8, n));
        pair |= static_cast<std::uint32_t>(n + 8) << (4 * k);
        const auto w8 = static_cast<double>(x);
        const double w4 = static_cast<double>(ds) * n;
        e2 += (w8 - w4) * (w8 - w4);
        n8 += w8 * w8;
        n4 += w4 * w4;
      }
      words[j / 4] |= pair << (8 * (j % 4));
    }
    *reinterpret_cast<uint4*>(codes +
                              static_cast<std::size_t>(row) * (w.cols / 2) +
                              b * 16) = uint4{words[0], words[1], words[2],
                                              words[3]};
    scales[at] = __builtin_bit_cast(std::uint16_t, dh);
  }
  e2 = WaveSumD(e2);
  n8 = WaveSumD(n8);
  n4 = WaveSumD(n4);
  if (lane == 0)
    bound[row] = static_cast<float>(
        (sqrt(e2) + kRoundingMargin * (sqrt(n8) + sqrt(n4))) * 1.0001);
}

/// |x[t]| (rounded up), and the reset of the threshold, the argmax key and
/// the candidate count.
__global__ __launch_bounds__(kThreads) void ScreenNormKernel(
    const std::uint16_t* __restrict__ x, int x_stride, int cols,
    Scratch* __restrict__ sc, std::uint64_t* __restrict__ argmax) {
  __shared__ float red[kBlockWaves];
  const int t = static_cast<int>(blockIdx.x);
  const std::uint16_t* row = x + static_cast<std::size_t>(t) * x_stride;
  float v = 0.0F;
  for (int i = static_cast<int>(threadIdx.x); i < cols; i += kThreads) {
    const float f = Bf16ToF32(row[i]);
    v = fmaf(f, f, v);
  }
  v = BlockSum(v, red, kThreads);
  if (threadIdx.x == 0) {
    sc->norm[t] = sqrtf(v) * 1.0001F;
    sc->threshold[t] = Key(-INFINITY);
    argmax[t] = 0;
    if (t == 0)
      sc->count = 0;
  }
}

// The screened values of the block's rows for every activation row, and the
// block's best row of each (best[t][block], the lowest row on ties). Lane l
// takes the 16-column halves of blocks l, l + 32, ... of four rows (eight
// code bytes each); a value is (q - 8) * scale, summed in FP32.
template <int kT>
__global__ __launch_bounds__(kThreads) void ScreenKernel(
    const std::uint8_t* __restrict__ codes,
    const std::uint16_t* __restrict__ scales, int rows, int cols,
    const std::uint16_t* __restrict__ x, int x_stride, int tokens,
    float* __restrict__ logits, int2* __restrict__ best) {
  __shared__ float best_value[kBlockWaves][kT];
  __shared__ int best_row[kBlockWaves][kT];
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int wave = static_cast<int>(threadIdx.x) / kWave;
  const int row0 =
      (static_cast<int>(blockIdx.x) * kBlockWaves + wave) * kScreenRowsPerWave;
  const int halves = cols / 16;
  float acc[kScreenRowsPerWave][kT] = {};
  for (int half = lane; half < halves; half += kWave) {
    float v[kScreenRowsPerWave][16];
    float ds[kScreenRowsPerWave];
#pragma unroll
    for (int r = 0; r < kScreenRowsPerWave; ++r) {
      const int row = min(row0 + r, rows - 1);
      const uint2 q = *reinterpret_cast<const uint2*>(
          codes + static_cast<std::size_t>(row) * (cols / 2) + half * 8);
      ds[r] = static_cast<float>(__builtin_bit_cast(
          _Float16,
          scales[static_cast<std::size_t>(row) * (cols / 32) + half / 2]));
      const std::uint32_t words[2] = {q.x, q.y};
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const std::uint32_t byte = (words[b / 4] >> (8 * (b % 4))) & 0xFFU;
        v[r][2 * b] = static_cast<float>(byte & 15U) - 8.0F;
        v[r][2 * b + 1] = static_cast<float>(byte >> 4) - 8.0F;
      }
    }
#pragma unroll
    for (int t = 0; t < kT; ++t) {
      std::uint32_t xs[8];
      LoadPairs(x + static_cast<std::size_t>(min(t, tokens - 1)) * x_stride +
                    half * 16,
                xs);
      float xf[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        xf[2 * i] = Bf16Lo(xs[i]);
        xf[2 * i + 1] = Bf16Hi(xs[i]);
      }
#pragma unroll
      for (int r = 0; r < kScreenRowsPerWave; ++r) {
        float s = 0.0F;
#pragma unroll
        for (int i = 0; i < 16; ++i)
          s = fmaf(v[r][i], xf[i], s);
        acc[r][t] = fmaf(ds[r], s, acc[r][t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kT; ++t) {
    float value = -INFINITY;
    int index = -1;
#pragma unroll
    for (int r = 0; r < kScreenRowsPerWave; ++r) {
      const float a = WaveSum(acc[r][t]);
      const int row = row0 + r;
      if (row < rows && t < tokens) {
        if (lane == 0)
          logits[static_cast<std::size_t>(t) * rows + row] = a;
        if (index < 0 || a > value) {
          value = a;
          index = row;
        }
      }
    }
    if (lane == 0) {
      best_value[wave][t] = value;
      best_row[wave][t] = index;
    }
  }
  __syncthreads();
  const int t = static_cast<int>(threadIdx.x);
  if (t < kT && t < tokens) {
    float value = -INFINITY;
    int index = -1;
    for (int w = 0; w < kBlockWaves; ++w)
      if (best_row[w][t] >= 0 && (index < 0 || best_value[w][t] > value)) {
        value = best_value[w][t];
        index = best_row[w][t];
      }
    best[static_cast<std::size_t>(t) * gridDim.x + blockIdx.x] =
        make_int2(__float_as_int(value), index);
  }
}

/// Each shard's best screened row, computed exactly: the largest of those
/// logits (a logit of the activation row) is its threshold.
template <Format kFormat>
__global__ __launch_bounds__(kThreads) void ScreenPeakKernel(
    Head w, const std::uint16_t* __restrict__ x, int x_stride,
    const int2* __restrict__ best, int blocks, Scratch* __restrict__ sc) {
  const int t = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int shard = static_cast<int>(blockIdx.x) * kBlockWaves +
                    static_cast<int>(threadIdx.x) / kWave;
  const int b0 = shard * kShardBlocks;
  if (b0 >= blocks)
    return;
  int2 entry = make_int2(__float_as_int(-INFINITY), -1);
  if (b0 + lane < blocks)
    entry = best[static_cast<std::size_t>(t) * blocks + b0 + lane];
  float value = __int_as_float(entry.x);
  int index = entry.y;
#pragma unroll
  for (int offset = kWave / 2; offset > 0; offset >>= 1) {
    const float other_value = __shfl_xor(value, offset, kWave);
    const int other = __shfl_xor(index, offset, kWave);
    if (other >= 0 && (index < 0 || other_value > value ||
                       (other_value == value && other < index))) {
      value = other_value;
      index = other;
    }
  }
  if (index < 0)
    return;
  const float exact = ExactLogit<kFormat>(
      w, index, x + static_cast<std::size_t>(t) * x_stride, lane);
  if (lane == 0 && exact == exact)  // a NaN logit sets no threshold
    atomicMax(&sc->threshold[t], Key(exact));
}

/// Rows whose upper bound reaches their activation row's threshold become
/// candidates; every other logit is -inf.
__global__ __launch_bounds__(kThreads) void ScreenSelectKernel(
    const float* __restrict__ bound, int rows, float* __restrict__ logits,
    Scratch* __restrict__ sc, std::int32_t* __restrict__ list) {
  const int i = static_cast<int>(blockIdx.x) * kThreads +
                static_cast<int>(threadIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  if (i >= rows)
    return;
  const std::size_t at = static_cast<std::size_t>(t) * rows + i;
  const float a = logits[at];
  const float upper = a + bound[i] * sc->norm[t] + kBoundMargin * (1.0F + fabsf(a));
  if (upper >= Unkey(sc->threshold[t]))
    list[atomicAdd(&sc->count, 1)] = static_cast<std::int32_t>(at);
  else
    logits[at] = -INFINITY;
}

/// The candidates' logits (one wave each, ExactLogit), and each activation
/// row's argmax key: (Key(logit) << 32) | ~row, so that the largest key is
/// the largest logit with the lowest row.
template <Format kFormat>
__global__ __launch_bounds__(kThreads) void ScreenExactKernel(
    Head w, const std::uint16_t* __restrict__ x, int x_stride,
    float* __restrict__ logits, const Scratch* __restrict__ sc,
    const std::int32_t* __restrict__ list,
    unsigned long long* __restrict__ argmax) {
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int waves = static_cast<int>(gridDim.x) * kBlockWaves;
  const int count = sc->count;
  for (int j = static_cast<int>(blockIdx.x) * kBlockWaves +
               static_cast<int>(threadIdx.x) / kWave;
       j < count; j += waves) {
    const int at = list[j];
    const int t = at / w.rows;
    const int row = at - t * w.rows;
    const float v = ExactLogit<kFormat>(
        w, row, x + static_cast<std::size_t>(t) * x_stride, lane);
    if (lane == 0) {
      logits[at] = v;
      atomicMax(&argmax[t],
                (static_cast<unsigned long long>(Key(v)) << 32) |
                    static_cast<unsigned long long>(
                        ~static_cast<std::uint32_t>(row)));
    }
  }
}

int Blocks(int n, int per) { return (n + per - 1) / per; }

Head HeadOf(const DenseMatrix& head) {
  return Head{.codes = static_cast<const std::uint8_t*>(head.data),
              .scales = head.scales,
              .pitch = static_cast<std::size_t>(
                  head.pitch != 0 ? head.pitch : head.cols),
              .rows = head.rows,
              .cols = head.cols};
}

template <int kT>
void LaunchScreen(const ScreenMatrix& screen, const std::uint16_t* x,
                  int x_stride, int tokens, float* logits, int2* best,
                  hipStream_t stream) {
  ScreenKernel<kT><<<Blocks(screen.rows, kScreenBlockRows), kThreads, 0,
                     stream>>>(screen.codes, screen.scales, screen.rows,
                               screen.cols, x, x_stride, tokens, logits, best);
}

template <Format kFormat>
void LaunchExact(const Head& w, const ScreenMatrix& screen,
                 const std::uint16_t* x, int x_stride, int tokens,
                 float* logits, Scratch* sc, std::int32_t* list, int2* best,
                 std::uint64_t* argmax, hipStream_t stream) {
  const int blocks = Blocks(w.rows, kScreenBlockRows);
  const int shards = Blocks(blocks, kShardBlocks);
  ScreenPeakKernel<kFormat>
      <<<dim3(Blocks(shards, kBlockWaves), tokens), kThreads, 0, stream>>>(
          w, x, x_stride, best, blocks, sc);
  ScreenSelectKernel<<<dim3(Blocks(w.rows, kThreads), tokens), kThreads, 0,
                       stream>>>(screen.bound, w.rows, logits, sc, list);
  ScreenExactKernel<kFormat><<<kExactBlocks, kThreads, 0, stream>>>(
      w, x, x_stride, logits, sc, list,
      reinterpret_cast<unsigned long long*>(argmax));
}

}  // namespace

bool ScreenSupported(const DenseMatrix& head) {
  return head.rows > 0 && head.cols > 0 && head.cols % kStripe == 0 &&
         (head.format == Format::kMxint8 || head.format == Format::kQ8_0);
}

std::size_t ScreenCodeBytes(const DenseMatrix& head) {
  return static_cast<std::size_t>(head.rows) * (head.cols / 2);
}

std::size_t ScreenScaleBytes(const DenseMatrix& head) {
  return static_cast<std::size_t>(head.rows) * (head.cols / 32) * 2;
}

std::size_t ScreenBoundBytes(const DenseMatrix& head) {
  return static_cast<std::size_t>(head.rows) * sizeof(float);
}

hipError_t BuildScreen(const DenseMatrix& head, const ScreenMatrix& screen,
                       hipStream_t stream) {
  if (!ScreenSupported(head) || head.data == nullptr ||
      head.scales == nullptr || screen.codes == nullptr ||
      screen.scales == nullptr || screen.bound == nullptr ||
      screen.rows != head.rows || screen.cols != head.cols)
    return hipErrorInvalidValue;
  const Head w = HeadOf(head);
  const int grid = Blocks(head.rows, kBlockWaves);
  if (head.format == Format::kQ8_0)
    BuildScreenKernel<Format::kQ8_0><<<grid, kThreads, 0, stream>>>(
        w, screen.codes, screen.scales, screen.bound);
  else
    BuildScreenKernel<Format::kMxint8><<<grid, kThreads, 0, stream>>>(
        w, screen.codes, screen.scales, screen.bound);
  return hipGetLastError();
}

std::size_t ScreenScratchBytes(int rows) {
  const auto blocks =
      static_cast<std::size_t>(Blocks(rows, kScreenBlockRows));
  return kScratchHeader +
         static_cast<std::size_t>(kScreenTokens) * rows * sizeof(std::int32_t) +
         blocks * kScreenTokens * sizeof(int2);
}

hipError_t ScreenedHead(const DenseMatrix& head, const ScreenMatrix& screen,
                        const std::uint16_t* x, int x_stride, int tokens,
                        float* logits, void* scratch, std::uint64_t* argmax,
                        hipStream_t stream) {
  if (!ScreenSupported(head) || head.data == nullptr ||
      head.scales == nullptr || screen.codes == nullptr ||
      screen.rows != head.rows || screen.cols != head.cols || tokens < 1 ||
      tokens > kScreenTokens ||
      x_stride % 16 != 0 || scratch == nullptr || argmax == nullptr)
    return hipErrorInvalidValue;
  auto* sc = static_cast<Scratch*>(scratch);
  auto* list = reinterpret_cast<std::int32_t*>(static_cast<std::byte*>(scratch) +
                                               kScratchHeader);
  auto* best = reinterpret_cast<int2*>(
      list + static_cast<std::size_t>(kScreenTokens) * head.rows);
  ScreenNormKernel<<<tokens, kThreads, 0, stream>>>(x, x_stride, head.cols, sc,
                                                    argmax);
  if (tokens == 1)
    LaunchScreen<1>(screen, x, x_stride, tokens, logits, best, stream);
  else if (tokens == 2)
    LaunchScreen<2>(screen, x, x_stride, tokens, logits, best, stream);
  else if (tokens <= 4)
    LaunchScreen<4>(screen, x, x_stride, tokens, logits, best, stream);
  else
    LaunchScreen<8>(screen, x, x_stride, tokens, logits, best, stream);
  const Head w = HeadOf(head);
  if (head.format == Format::kQ8_0)
    LaunchExact<Format::kQ8_0>(w, screen, x, x_stride, tokens, logits, sc,
                               list, best, argmax, stream);
  else
    LaunchExact<Format::kMxint8>(w, screen, x, x_stride, tokens, logits, sc,
                                 list, best, argmax, stream);
  return hipGetLastError();
}

}  // namespace gufo::models::mistral5::rocm
