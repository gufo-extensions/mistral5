#include "kernels/rocm/draft_head.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "kernels/rocm/common.hip.hpp"

namespace gufo::models::mistral5::rocm {
namespace {

using Format = WeightFormat;

constexpr int kSignWords = kSignCols / 32;  // 32-bit words of a row
constexpr int kSignQuads = kSignWords / 4;  // uint4 loads of a row
constexpr int kSignGroups = kSignCols / 4;  // groups of four columns
constexpr int kScoreThreads = kSignChunk / 2;
constexpr int kBuildWaves = 8;
constexpr int kGatherWaves = 8;
constexpr int kPickThreads = 1024;

/// Weight (row, col) of a 1-byte head: (code - 128) times its scale.
template <Format kFormat>
__device__ __forceinline__ float Scale(const std::uint8_t* scales,
                                       std::size_t at) {
  if constexpr (kFormat == Format::kQ8_0)
    return static_cast<float>(__builtin_bit_cast(
        _Float16, reinterpret_cast<const std::uint16_t*>(scales)[at]));
  else
    return E8m0ToF32(scales[at]);
}

// One wave per row: lane l takes the row's 32-column words l, l + 32, ...
// Bit i of a word is set for weight >= 0 (a zero code counts as positive),
// the row's scale is the mean of its absolute weights.
template <Format kFormat>
__global__ __launch_bounds__(kBuildWaves* kWave) void BuildSignKernel(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    int rows, std::size_t pitch, std::uint32_t* __restrict__ bits,
    float* __restrict__ scale) {
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int row = static_cast<int>(blockIdx.x) * kBuildWaves +
                  static_cast<int>(threadIdx.x) / kWave;
  if (row >= rows)
    return;
  float sum = 0.0F;
  for (int w = lane; w < kSignWords; w += kWave) {
    const std::uint8_t* q = codes + static_cast<std::size_t>(row) * pitch + w * 32;
    const float d =
        Scale<kFormat>(scales, static_cast<std::size_t>(row) * kSignWords + w);
    std::uint32_t word = 0;
    float a = 0.0F;
    for (int i = 0; i < 32; ++i) {
      const int code = static_cast<int>(q[i]) - 128;
      word |= (code >= 0 ? 1U : 0U) << i;
      a += fabsf(static_cast<float>(code) * d);
    }
    // [quads][rows][4]: word w of a row is word w % 4 of its quad w / 4.
    bits[(static_cast<std::size_t>(w / 4) * rows + row) * 4 + w % 4] = word;
    sum += a;
  }
  sum = WaveSum(sum);
  if (lane == 0)
    scale[row] = sum / static_cast<float>(kSignCols);
}

/// Score of one row from its uint4 sign words and the block's table.
__device__ __forceinline__ float SignScore(const uint4* __restrict__ bits,
                                           int rows, int row,
                                           const float* lut) {
  float acc = 0.0F;
#pragma unroll 4
  for (int q = 0; q < kSignQuads; ++q) {
    const uint4 v = bits[static_cast<std::size_t>(q) * rows + row];
    const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float* l = lut + (q * 4 + k) * 8 * 16;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc += l[j * 16 + ((words[k] >> (4 * j)) & 15U)];
    }
  }
  return acc;
}

__device__ __forceinline__ bool Better(float v, int i, float w, int j) {
  return v > w || (v == w && i < j);
}

// Persistent blocks over chunks of kSignChunk rows, two rows a thread. The
// block first tabulates, for every group of four columns, the signed sums
// of x for the 16 sign patterns; a row's score is the sum of its groups'
// entries in column order, times its scale. Then `per_chunk` rounds pick
// the chunk's best row (larger score, then lower row; NaN counts as -inf)
// into ids[chunk * per_chunk + round], best first.
__global__ __launch_bounds__(kScoreThreads, 1) void SignTopKernel(
    const uint4* __restrict__ bits, const float* __restrict__ scale, int rows,
    const std::uint16_t* __restrict__ x, int per_chunk,
    std::int32_t* __restrict__ ids) {
  __shared__ float lut[kSignGroups * 16];
  __shared__ float wave_value[kScoreThreads / kWave];
  __shared__ int wave_index[kScoreThreads / kWave];
  __shared__ int picked;
  for (int e = static_cast<int>(threadIdx.x); e < kSignGroups * 16;
       e += kScoreThreads) {
    const int g = e / 16;
    const int v = e % 16;
    const std::uint16_t* xp = x + 4 * g;
    float t = (v & 1) != 0 ? Bf16ToF32(xp[0]) : -Bf16ToF32(xp[0]);
    t += (v & 2) != 0 ? Bf16ToF32(xp[1]) : -Bf16ToF32(xp[1]);
    t += (v & 4) != 0 ? Bf16ToF32(xp[2]) : -Bf16ToF32(xp[2]);
    t += (v & 8) != 0 ? Bf16ToF32(xp[3]) : -Bf16ToF32(xp[3]);
    lut[e] = t;
  }
  __syncthreads();
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int wave = static_cast<int>(threadIdx.x) / kWave;
  const int chunks = (rows + kSignChunk - 1) / kSignChunk;
  for (int chunk = static_cast<int>(blockIdx.x); chunk < chunks;
       chunk += static_cast<int>(gridDim.x)) {
    const int base = chunk * kSignChunk;
    const int r0 = base + static_cast<int>(threadIdx.x);
    const int r1 = r0 + kScoreThreads;
    float v0 = -INFINITY;
    float v1 = -INFINITY;
    if (r0 < rows)
      v0 = scale[r0] * SignScore(bits, rows, r0, lut);
    if (r1 < rows)
      v1 = scale[r1] * SignScore(bits, rows, r1, lut);
    if (v0 != v0)
      v0 = -INFINITY;
    if (v1 != v1)
      v1 = -INFINITY;
    for (int round = 0; round < per_chunk; ++round) {
      float best = v0;
      int index = r0;
      if (Better(v1, r1, best, index)) {
        best = v1;
        index = r1;
      }
#pragma unroll
      for (int offset = kWave / 2; offset > 0; offset >>= 1) {
        const float v = __shfl_xor(best, offset, kWave);
        const int i = __shfl_xor(index, offset, kWave);
        if (Better(v, i, best, index)) {
          best = v;
          index = i;
        }
      }
      if (lane == 0) {
        wave_value[wave] = best;
        wave_index[wave] = index;
      }
      __syncthreads();
      if (wave == 0) {
        best = wave_value[lane];
        index = wave_index[lane];
#pragma unroll
        for (int offset = kWave / 2; offset > 0; offset >>= 1) {
          const float v = __shfl_xor(best, offset, kWave);
          const int i = __shfl_xor(index, offset, kWave);
          if (Better(v, i, best, index)) {
            best = v;
            index = i;
          }
        }
        if (lane == 0) {
          // A chunk shorter than per_chunk repeats its first row.
          const int pick = index < rows ? index : base;
          ids[chunk * per_chunk + round] = pick;
          picked = pick;
        }
      }
      __syncthreads();
      const int pick = picked;
      if (r0 == pick)
        v0 = -INFINITY;
      if (r1 == pick)
        v1 = -INFINITY;
    }
  }
}

// One wave per shortlisted row: lane l takes the row's 32-column blocks
// l, l + 32, ...; each block's code products are summed from zero in
// column order and added times the block's scale (one FMA).
template <Format kFormat>
__global__ __launch_bounds__(kGatherWaves* kWave) void GatherKernel(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    std::size_t pitch, const std::int32_t* __restrict__ ids, int count,
    const std::uint16_t* __restrict__ x, float* __restrict__ logits) {
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int j = static_cast<int>(blockIdx.x) * kGatherWaves +
                static_cast<int>(threadIdx.x) / kWave;
  if (j >= count)
    return;
  const int row = ids[j];
  float acc = 0.0F;
  for (int b = lane; b < kSignWords; b += kWave) {
    const auto* q = reinterpret_cast<const uint4*>(
        codes + static_cast<std::size_t>(row) * pitch + b * 32);
    const auto* xp = reinterpret_cast<const uint4*>(x + b * 32);
    float s = 0.0F;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 c = q[h];
      const std::uint32_t cw[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        // Four codes of word k, columns 16 h + 4 k .. + 3, and their inputs
        // (two 32-bit words of BF16 pairs).
        const uint2 xw = reinterpret_cast<const uint2*>(xp)[h * 4 + k];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float code =
              static_cast<float>(static_cast<int>((cw[k] >> (8 * i)) & 0xFFU) -
                                 128);
          const std::uint32_t pair = i < 2 ? xw.x : xw.y;
          const float xv = (i % 2) == 0 ? Bf16Lo(pair) : Bf16Hi(pair);
          s = fmaf(code, xv, s);
        }
      }
    }
    acc = fmaf(Scale<kFormat>(scales,
                              static_cast<std::size_t>(row) * kSignWords + b),
               s, acc);
  }
  acc = WaveSum(acc);
  if (lane == 0)
    logits[j] = acc;
}

// One block: the largest logit (the lowest token id on ties; NaN never
// wins), its token and its softmax probability over the shortlist.
__global__ __launch_bounds__(kPickThreads) void PickKernel(
    const float* __restrict__ logits, const std::int32_t* __restrict__ ids,
    int count, std::int32_t* __restrict__ token, float* __restrict__ prob) {
  __shared__ float wave_value[kPickThreads / kWave];
  __shared__ int wave_index[kPickThreads / kWave];
  __shared__ float top;
  float best = -INFINITY;
  int index = 0x7FFFFFFF;
  for (int i = static_cast<int>(threadIdx.x); i < count; i += kPickThreads) {
    const float v = logits[i];
    if (Better(v, ids[i], best, index)) {
      best = v;
      index = ids[i];
    }
  }
#pragma unroll
  for (int offset = kWave / 2; offset > 0; offset >>= 1) {
    const float v = __shfl_xor(best, offset, kWave);
    const int i = __shfl_xor(index, offset, kWave);
    if (Better(v, i, best, index)) {
      best = v;
      index = i;
    }
  }
  const int lane = static_cast<int>(threadIdx.x) % kWave;
  const int wave = static_cast<int>(threadIdx.x) / kWave;
  if (lane == 0) {
    wave_value[wave] = best;
    wave_index[wave] = index;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < kPickThreads / kWave; ++w)
      if (Better(wave_value[w], wave_index[w], best, index)) {
        best = wave_value[w];
        index = wave_index[w];
      }
    *token = index != 0x7FFFFFFF ? index : ids[0];
    top = best;
  }
  __syncthreads();
  const float m = top;
  float sum = 0.0F;
  for (int i = static_cast<int>(threadIdx.x); i < count; i += kPickThreads)
    sum += __expf(logits[i] - m);
  sum = BlockSum(sum, wave_value, kPickThreads);
  if (threadIdx.x == 0)
    *prob = 1.0F / sum;
}

int ScoreBlocks(int chunks) {
  static const int units = [] {
    int device = 0;
    int count = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&count, hipDeviceAttributeMultiprocessorCount,
                              device) != hipSuccess ||
        count < 1)
      return 40;
    return count;
  }();
  return chunks < units ? chunks : units;
}

std::size_t Pitch(const DenseMatrix& w) {
  return static_cast<std::size_t>(w.pitch != 0 ? w.pitch : w.cols);
}

}  // namespace

bool SignCopySupported(const DenseMatrix& head) {
  return head.cols == kSignCols && head.rows > 0 &&
         (head.format == Format::kMxint8 || head.format == Format::kQ8_0);
}

int ShortlistPerChunk(int rows) {
  const int chunks = (rows + kSignChunk - 1) / kSignChunk;
  const int per = (kShortlistTarget + chunks - 1) / chunks;
  return per < kSignChunk ? per : kSignChunk;
}

int ShortlistRows(int rows) {
  return (rows + kSignChunk - 1) / kSignChunk * ShortlistPerChunk(rows);
}

hipError_t BuildSignCopy(const DenseMatrix& head, std::uint32_t* bits,
                         float* scale, hipStream_t stream) {
  if (!SignCopySupported(head) || head.data == nullptr ||
      head.scales == nullptr || bits == nullptr || scale == nullptr)
    return hipErrorInvalidValue;
  const dim3 grid((head.rows + kBuildWaves - 1) / kBuildWaves);
  const dim3 block(kBuildWaves * kWave);
  const auto* codes = static_cast<const std::uint8_t*>(head.data);
  if (head.format == Format::kQ8_0)
    BuildSignKernel<Format::kQ8_0><<<grid, block, 0, stream>>>(
        codes, head.scales, head.rows, Pitch(head), bits, scale);
  else
    BuildSignKernel<Format::kMxint8><<<grid, block, 0, stream>>>(
        codes, head.scales, head.rows, Pitch(head), bits, scale);
  return hipGetLastError();
}

hipError_t ShortlistDraft(const SignMatrix& signs, const DenseMatrix& head,
                          const std::uint16_t* x, std::int32_t* shortlist,
                          float* logits, std::int32_t* token, float* prob,
                          hipStream_t stream) {
  if (!SignCopySupported(head) || head.data == nullptr ||
      head.scales == nullptr || signs.bits == nullptr ||
      signs.rows != head.rows || signs.cols != head.cols)
    return hipErrorInvalidValue;
  const int rows = head.rows;
  const int chunks = (rows + kSignChunk - 1) / kSignChunk;
  const int per_chunk = ShortlistPerChunk(rows);
  const int count = chunks * per_chunk;
  SignTopKernel<<<ScoreBlocks(chunks), kScoreThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(signs.bits), signs.scale, rows, x,
      per_chunk, shortlist);
  const dim3 grid((count + kGatherWaves - 1) / kGatherWaves);
  const dim3 block(kGatherWaves * kWave);
  const auto* codes = static_cast<const std::uint8_t*>(head.data);
  if (head.format == Format::kQ8_0)
    GatherKernel<Format::kQ8_0><<<grid, block, 0, stream>>>(
        codes, head.scales, Pitch(head), shortlist, count, x, logits);
  else
    GatherKernel<Format::kMxint8><<<grid, block, 0, stream>>>(
        codes, head.scales, Pitch(head), shortlist, count, x, logits);
  PickKernel<<<1, kPickThreads, 0, stream>>>(logits, shortlist, count, token,
                                             prob);
  return hipGetLastError();
}

}  // namespace gufo::models::mistral5::rocm
