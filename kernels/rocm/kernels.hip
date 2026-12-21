#include "kernels/rocm/kernels.hpp"

#include <cstddef>
#include <cstdint>

#include "kernels/rocm/common.hip.hpp"

namespace gufo::models::mistral5::rocm {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxWidth = 4096;  ///< Widest row a norm kernel takes.

// ------------------------------------------------------------ wide residual

/// One embedding value: BF16 as stored, or Q8_0 as bf16((code - 128) d).
template <bool kQ8>
struct EmbedRow {
  const void* data;
  const std::uint8_t* scales;
  int cols;
  int pitch;  ///< Q8_0: bytes per row
  std::int64_t row;

  __device__ __forceinline__ std::uint16_t operator()(int h) const {
    if constexpr (kQ8) {
      const std::uint8_t code =
          static_cast<const std::uint8_t*>(data)[row * pitch + h];
      const std::uint16_t d_bits = *reinterpret_cast<const std::uint16_t*>(
          scales + (row * (cols / 32) + h / 32) * 2);
      const float d = static_cast<float>(__builtin_bit_cast(_Float16, d_bits));
      return F32ToBf16(
          __fmul_rn(static_cast<float>(static_cast<int>(code) - 128), d));
    } else {
      return static_cast<const std::uint16_t*>(data)[row * cols + h];
    }
  }
};

template <bool kQ8>
__device__ __forceinline__ EmbedRow<kQ8> RowOf(const DenseMatrix& table,
                                               std::int32_t token) {
  return {table.data, table.scales, table.cols, table.pitch, token};
}

template <bool kQ8>
__global__ __launch_bounds__(kThreads) void EmbedStreamsKernel(
    DenseMatrix table, const std::int32_t* tokens, std::uint16_t* streams) {
  const int t = blockIdx.x;
  const int hidden = table.cols;
  const EmbedRow<kQ8> row = RowOf<kQ8>(table, tokens[t]);
  std::uint16_t* out = streams + static_cast<std::size_t>(t) * 3 * hidden;
  for (int h = threadIdx.x; h < hidden; h += kThreads) {
    const std::uint16_t v = row(h);
    out[h] = v;
    out[hidden + h] = v;
    out[2 * hidden + h] = v;
  }
}

__global__ __launch_bounds__(kThreads) void ReplaceStreamRowsKernel(
    const std::uint16_t* __restrict__ rows, std::uint16_t* streams,
    int hidden) {
  const int t = blockIdx.x;
  const std::uint16_t* row = rows + static_cast<std::size_t>(t) * hidden;
  std::uint16_t* out = streams + static_cast<std::size_t>(t) * 3 * hidden;
  for (int h = threadIdx.x; h < hidden; h += kThreads) {
    const std::uint16_t v = row[h];
    out[h] = v;
    out[hidden + h] = v;
    out[2 * hidden + h] = v;
  }
}

/// Four BF16 values (8 bytes) as floats, and back.
__device__ __forceinline__ void LoadBf16x4(const std::uint16_t* p, float* v) {
  const uint2 w = *reinterpret_cast<const uint2*>(p);
  v[0] = Bf16Lo(w.x);
  v[1] = Bf16Hi(w.x);
  v[2] = Bf16Lo(w.y);
  v[3] = Bf16Hi(w.y);
}
__device__ __forceinline__ void StoreBf16x4(std::uint16_t* p, const float* v) {
  uint2 w;
  w.x = static_cast<std::uint32_t>(F32ToBf16(v[0])) |
        (static_cast<std::uint32_t>(F32ToBf16(v[1])) << 16);
  w.y = static_cast<std::uint32_t>(F32ToBf16(v[2])) |
        (static_cast<std::uint32_t>(F32ToBf16(v[3])) << 16);
  *reinterpret_cast<uint2*>(p) = w;
}

/// One block per row (hidden a multiple of 4): the mix of the three streams
/// four columns per thread, the sum of squares per thread over columns tid,
/// tid + kThreads, ... from LDS.
__global__ __launch_bounds__(kThreads) void ReadNormKernel(
    const std::uint16_t* __restrict__ streams, ConnectionFactors f,
    const float* __restrict__ weight, std::uint16_t* out, int hidden,
    float eps) {
  __shared__ __attribute__((aligned(16))) float x[kMaxWidth];
  __shared__ float scratch[kThreads / kWave];
  const int t = blockIdx.x;
  const std::uint16_t* s = streams + static_cast<std::size_t>(t) * 3 * hidden;
  for (int h = 4 * threadIdx.x; h < hidden; h += 4 * kThreads) {
    float a[4];
    float b[4];
    float c[4];
    LoadBf16x4(s + h, a);
    LoadBf16x4(s + hidden + h, b);
    LoadBf16x4(s + 2 * hidden + h, c);
    float4 v;
    float* vv = &v.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float mix = __fmul_rn(f.read[0], a[i]);
      mix = __fadd_rn(mix, __fmul_rn(f.read[1], b[i]));
      mix = __fadd_rn(mix, __fmul_rn(f.read[2], c[i]));
      vv[i] = RoundBf16(mix);
    }
    *reinterpret_cast<float4*>(x + h) = v;
  }
  __syncthreads();
  float ss = 0.0F;
  for (int h = threadIdx.x; h < hidden; h += kThreads)
    ss = fmaf(x[h], x[h], ss);
  const float total = BlockSum(ss, scratch, kThreads);
  const float var = __fdiv_rn(total, static_cast<float>(hidden));
  const float inv = __fdiv_rn(1.0F, sqrtf(__fadd_rn(var, eps)));
  std::uint16_t* o = out + static_cast<std::size_t>(t) * hidden;
  for (int h = 4 * threadIdx.x; h < hidden; h += 4 * kThreads) {
    const float4 xv = *reinterpret_cast<const float4*>(x + h);
    const float r[4] = {__fmul_rn(__fmul_rn(xv.x, inv), weight[h]),
                        __fmul_rn(__fmul_rn(xv.y, inv), weight[h + 1]),
                        __fmul_rn(__fmul_rn(xv.z, inv), weight[h + 2]),
                        __fmul_rn(__fmul_rn(xv.w, inv), weight[h + 3])};
    StoreBf16x4(o + h, r);
  }
}

/// Four columns per thread (hidden a multiple of 4).
__global__ __launch_bounds__(kThreads) void WriteStreamsKernel(
    std::uint16_t* streams, const std::uint16_t* __restrict__ u1,
    const std::uint16_t* __restrict__ u2, ConnectionFactors f, int hidden) {
  const int t = blockIdx.y;
  const int h = 4 * (blockIdx.x * kThreads + threadIdx.x);
  if (h >= hidden)
    return;
  const std::size_t row = static_cast<std::size_t>(t) * hidden + h;
  float u[4];
  LoadBf16x4(u1 + row, u);
  if (u2 != nullptr) {
    float u_2[4];
    LoadBf16x4(u2 + row, u_2);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      u[i] = __fadd_rn(u[i], u_2[i]);
  }
  std::uint16_t* s = streams + static_cast<std::size_t>(t) * 3 * hidden + h;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    float old[4];
    LoadBf16x4(s + k * hidden, old);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      old[i] = __fadd_rn(__fmul_rn(old[i], f.rho[k]),
                         __fmul_rn(u[i], f.omega[k]));
    StoreBf16x4(s + k * hidden, old);
  }
}

__global__ __launch_bounds__(kThreads) void RmsNormBKernel(
    const std::uint16_t* __restrict__ x, int x_stride,
    const float* __restrict__ weight, std::uint16_t* out, int out_stride,
    int width, float eps) {
  __shared__ float scratch[kThreads / kWave];
  const int t = blockIdx.x;
  const std::uint16_t* xr = x + static_cast<std::size_t>(t) * x_stride;
  float ss = 0.0F;
  for (int i = threadIdx.x; i < width; i += kThreads) {
    const float v = Bf16ToF32(xr[i]);
    ss = fmaf(v, v, ss);
  }
  const float mean =
      __fdiv_rn(BlockSum(ss, scratch, kThreads), static_cast<float>(width));
  const float inv = __fdiv_rn(1.0F, sqrtf(__fadd_rn(mean, eps)));
  std::uint16_t* o = out + static_cast<std::size_t>(t) * out_stride;
  for (int i = threadIdx.x; i < width; i += kThreads) {
    const float y = RoundBf16(__fmul_rn(Bf16ToF32(xr[i]), inv));
    o[i] = F32ToBf16(__fmul_rn(y, weight[i]));
  }
}

/// vLLM's fused add + RMSNorm (IR reference, spec model.md 4): s = a (+ b,
/// rounded to BF16 first) + residual in FP32; the new residual is bf16(s),
/// the norm reads the unrounded s.
__global__ __launch_bounds__(kThreads) void AddRmsNormBKernel(
    const std::uint16_t* __restrict__ a, const std::uint16_t* __restrict__ b,
    const std::uint16_t* residual, const float* __restrict__ weight,
    std::uint16_t* residual_out, std::uint16_t* out, int width, float eps) {
  __shared__ float sum[kMaxWidth];
  __shared__ float scratch[kThreads / kWave];
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * width;
  float ss = 0.0F;
  for (int i = threadIdx.x; i < width; i += kThreads) {
    float v = Bf16ToF32(a[row + i]);
    if (b != nullptr)
      v = RoundBf16(__fadd_rn(v, Bf16ToF32(b[row + i])));
    v = __fadd_rn(v, Bf16ToF32(residual[row + i]));
    sum[i] = v;
    ss = fmaf(v, v, ss);
  }
  const float mean =
      __fdiv_rn(BlockSum(ss, scratch, kThreads), static_cast<float>(width));
  const float inv = __fdiv_rn(1.0F, sqrtf(__fadd_rn(mean, eps)));
  for (int i = threadIdx.x; i < width; i += kThreads) {
    if (residual_out != nullptr)
      residual_out[row + i] = F32ToBf16(sum[i]);
    const float y = RoundBf16(__fmul_rn(sum[i], inv));
    out[row + i] = F32ToBf16(__fmul_rn(y, weight[i]));
  }
}

template <bool kQ8>
__global__ __launch_bounds__(kThreads) void EmbedRowsKernel(
    DenseMatrix table, const std::int32_t* tokens, std::uint16_t* out,
    int out_stride) {
  const int t = blockIdx.x;
  const EmbedRow<kQ8> row = RowOf<kQ8>(table, tokens[t]);
  std::uint16_t* o = out + static_cast<std::size_t>(t) * out_stride;
  for (int h = threadIdx.x; h < table.cols; h += kThreads)
    o[h] = row(h);
}

constexpr int kArgmaxThreads = 1024;

/// One block per row: the index of the largest value, the lowest index on
/// ties (torch.argmax); NaN is never the largest. With `prob`, also its
/// softmax probability.
__global__ __launch_bounds__(kArgmaxThreads) void ArgmaxKernel(
    const float* __restrict__ values, int width, std::int32_t* out,
    float* prob) {
  __shared__ float best_value[kArgmaxThreads / kWave];
  __shared__ int best_index[kArgmaxThreads / kWave];
  __shared__ float row_best;
  const float* row = values + static_cast<std::size_t>(blockIdx.x) * width;
  float best = -INFINITY;
  int index = width;
  for (int i = threadIdx.x; i < width; i += kArgmaxThreads) {
    const float v = row[i];
    if (v > best) {  // the first (lowest) index of this thread's maximum
      best = v;
      index = i;
    }
  }
  const auto better = [](float v, int i, float w, int j) {
    return v > w || (v == w && i < j);
  };
#pragma unroll
  for (int offset = kWave / 2; offset > 0; offset >>= 1) {
    const float v = __shfl_xor(best, offset, kWave);
    const int i = __shfl_xor(index, offset, kWave);
    if (better(v, i, best, index)) {
      best = v;
      index = i;
    }
  }
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  if (lane == 0) {
    best_value[wave] = best;
    best_index[wave] = index;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < kArgmaxThreads / kWave; ++w)
      if (better(best_value[w], best_index[w], best, index)) {
        best = best_value[w];
        index = best_index[w];
      }
    out[blockIdx.x] = index < width ? index : 0;
    row_best = best;
  }
  if (prob == nullptr)
    return;
  __syncthreads();
  const float top = row_best;
  float sum = 0.0F;
  for (int i = threadIdx.x; i < width; i += kArgmaxThreads)
    sum += __expf(row[i] - top);
  sum = BlockSum(sum, best_value, kArgmaxThreads);
  if (threadIdx.x == 0)
    prob[blockIdx.x] = 1.0F / sum;
}

__global__ __launch_bounds__(kThreads) void LayerNormKernel(
    const std::uint16_t* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ bias, std::uint16_t* out, int width, float eps) {
  __shared__ float scratch[kThreads / kWave];
  const int t = blockIdx.x;
  const std::uint16_t* xr = x + static_cast<std::size_t>(t) * width;
  float sum = 0.0F;
  for (int i = threadIdx.x; i < width; i += kThreads)
    sum += Bf16ToF32(xr[i]);
  const float mean =
      __fdiv_rn(BlockSum(sum, scratch, kThreads), static_cast<float>(width));
  float ss = 0.0F;
  for (int i = threadIdx.x; i < width; i += kThreads) {
    const float d = Bf16ToF32(xr[i]) - mean;
    ss = fmaf(d, d, ss);
  }
  const float var =
      __fdiv_rn(BlockSum(ss, scratch, kThreads), static_cast<float>(width));
  const float inv = __fdiv_rn(1.0F, sqrtf(__fadd_rn(var, eps)));
  std::uint16_t* o = out + static_cast<std::size_t>(t) * width;
  for (int i = threadIdx.x; i < width; i += kThreads) {
    const float d = Bf16ToF32(xr[i]) - mean;
    o[i] = F32ToBf16(fmaf(__fmul_rn(d, inv), weight[i], bias[i]));
  }
}

// ----------------------------------------------------------------------- GDP

__global__ __launch_bounds__(kThreads) void GdpConvKernel(
    const std::uint16_t* __restrict__ proj, const float* __restrict__ weight,
    std::uint16_t* state, std::uint16_t* out, std::uint16_t* snapshots,
    int tokens) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= kGdpChannels)
    return;
  const float w0 = weight[c * 4 + 0];
  const float w1 = weight[c * 4 + 1];
  const float w2 = weight[c * 4 + 2];
  const float w3 = weight[c * 4 + 3];
  std::uint16_t h0 = state[c];
  std::uint16_t h1 = state[kGdpChannels + c];
  std::uint16_t h2 = state[2 * kGdpChannels + c];
  for (int t = 0; t < tokens; ++t) {
    const std::uint16_t xc = proj[static_cast<std::size_t>(t) * kGdpProj + c];
    float acc = __fmul_rn(Bf16ToF32(h0), w0);
    acc = __fadd_rn(acc, __fmul_rn(Bf16ToF32(h1), w1));
    acc = __fadd_rn(acc, __fmul_rn(Bf16ToF32(h2), w2));
    acc = __fadd_rn(acc, __fmul_rn(Bf16ToF32(xc), w3));
    out[static_cast<std::size_t>(t) * kGdpChannels + c] =
        F32ToBf16(__fdiv_rn(acc, __fadd_rn(1.0F, expf(-acc))));
    h0 = h1;
    h1 = h2;
    h2 = xc;
    if (snapshots != nullptr && t + 1 < tokens) {
      std::uint16_t* snap = snapshots + static_cast<std::size_t>(t) *
                                            (kGdpConv - 1) * kGdpChannels;
      snap[c] = h0;
      snap[kGdpChannels + c] = h1;
      snap[2 * kGdpChannels + c] = h2;
    }
  }
  state[c] = h0;
  state[kGdpChannels + c] = h1;
  state[2 * kGdpChannels + c] = h2;
}

static_assert(1 + 2 * kGdpSteps + 1 <= kGdpPrepFloats &&
              kGdpKeyDim == 4 * kWave && kGdpValueDim == 2 * kWave &&
              (1 + kGdpSteps) * kGdpKeyDim == 2 * kThreads &&
              kGdpSteps * kGdpValueDim / 2 <= kThreads);

/// Tokens per thread of GdpConvTokensKernel, and the pass length from which
/// GdpConv uses it (passes without snapshots).
constexpr int kGdpConvGroup = 64;

/// GdpConvKernel's outputs with the tokens split into groups of
/// kGdpConvGroup (blockIdx.y): a thread starts from the three inputs before
/// its group (the window for the first). Leaves the window as it is.
__global__ __launch_bounds__(kThreads) void GdpConvTokensKernel(
    const std::uint16_t* __restrict__ proj, const float* __restrict__ weight,
    const std::uint16_t* __restrict__ state, std::uint16_t* out, int tokens) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= kGdpChannels)
    return;
  const int t0 = static_cast<int>(blockIdx.y) * kGdpConvGroup;
  const int t1 = min(tokens, t0 + kGdpConvGroup);
  const auto input = [&](int t) {
    return t >= 0 ? proj[static_cast<std::size_t>(t) * kGdpProj + c]
                  : state[(kGdpConv - 1 + t) * kGdpChannels + c];
  };
  const float w0 = weight[c * 4 + 0];
  const float w1 = weight[c * 4 + 1];
  const float w2 = weight[c * 4 + 2];
  const float w3 = weight[c * 4 + 3];
  std::uint16_t h0 = input(t0 - 3);
  std::uint16_t h1 = input(t0 - 2);
  std::uint16_t h2 = input(t0 - 1);
  for (int t = t0; t < t1; ++t) {
    const std::uint16_t xc = proj[static_cast<std::size_t>(t) * kGdpProj + c];
    float acc = __fmul_rn(Bf16ToF32(h0), w0);
    acc = __fadd_rn(acc, __fmul_rn(Bf16ToF32(h1), w1));
    acc = __fadd_rn(acc, __fmul_rn(Bf16ToF32(h2), w2));
    acc = __fadd_rn(acc, __fmul_rn(Bf16ToF32(xc), w3));
    out[static_cast<std::size_t>(t) * kGdpChannels + c] =
        F32ToBf16(__fdiv_rn(acc, __fadd_rn(1.0F, expf(-acc))));
    h0 = h1;
    h1 = h2;
    h2 = xc;
  }
}

/// The window after GdpConvTokensKernel: the last three inputs (tokens >= 3).
__global__ __launch_bounds__(kThreads) void GdpConvWindowKernel(
    const std::uint16_t* __restrict__ proj, std::uint16_t* state, int tokens) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= kGdpChannels)
    return;
#pragma unroll
  for (int i = 0; i < kGdpConv - 1; ++i)
    state[i * kGdpChannels + c] =
        proj[static_cast<std::size_t>(tokens - (kGdpConv - 1) + i) * kGdpProj +
             c];
}

/// The windows of in-pass checkpoints (GdpCaptures): the inputs of tokens
/// rows[i] - 3 .. rows[i] - 1, those before the pass from the window it
/// starts with. Runs before the pass moves the window on.
__global__ __launch_bounds__(kThreads) void GdpConvCaptureKernel(
    const std::uint16_t* __restrict__ proj,
    const std::uint16_t* __restrict__ state, GdpCaptures captures) {
  const int c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= kGdpChannels)
    return;
  const int i = static_cast<int>(blockIdx.y);
  const int rows = captures.rows[i];
#pragma unroll
  for (int j = 0; j < kGdpConv - 1; ++j) {
    const int t = rows - (kGdpConv - 1) + j;
    captures.conv[i][j * kGdpChannels + c] =
        t >= 0 ? proj[static_cast<std::size_t>(t) * kGdpProj + c]
               : state[(kGdpConv - 1 + t) * kGdpChannels + c];
  }
}

/// Tokens whose inputs the recurrence stages in LDS at a time.
constexpr int kGdpChunk = 8;
/// Staged q and keys: each 32-column group is followed by 4 floats of padding,
/// so that the four lanes of a state row, which read their groups at once,
/// hit different LDS banks.
constexpr int kGdpGroupStride = kGdpKeyDim / 4 + 4;
constexpr int kGdpVectorStride = 4 * kGdpGroupStride;

/// Phase 1 for one token, head and vector (0 = q, 1.. = keys), by one wave:
/// 1 / |x| into `prep`.
__device__ __forceinline__ void GdpPrepNorm(const GdpArgs& a, int t, int h,
                                            int j, int lane) {
  const std::uint16_t* y =
      a.conv_out + static_cast<std::size_t>(t) * kGdpChannels +
      (j == 0 ? h * kGdpKeyDim : kGdpQ + (h * kGdpSteps + j - 1) * kGdpKeyDim);
  float ss = 0.0F;
  for (int d = lane; d < kGdpKeyDim; d += kWave) {
    const float x = Bf16ToF32(y[d]);
    ss = fmaf(x, x, ss);
  }
  ss = WaveSum(ss);
  if (lane == 0)
    a.prep[(static_cast<std::size_t>(t) * kGdpHeads + h) * kGdpPrepFloats + j] =
        __fdiv_rn(1.0F, sqrtf(__fadd_rn(ss, 1e-6F)));
}

/// Phase 1 for one token and head: beta j (j < kGdpSteps) or the decay
/// (j == kGdpSteps) into `prep`.
__device__ __forceinline__ void GdpPrepCoef(const GdpArgs& a, int t, int h,
                                            int j) {
  const std::uint16_t* p = a.proj + static_cast<std::size_t>(t) * kGdpProj;
  float value;
  if (j < kGdpSteps) {
    const float b = Bf16ToF32(p[kGdpBeta + h * kGdpSteps + j]);
    value = __fdiv_rn(1.0F, __fadd_rn(1.0F, expf(-b)));
  } else {
    const float xg = __fadd_rn(Bf16ToF32(p[kGdpDecay + h]), a.dt_bias[h]);
    const float sp = xg > 20.0F ? xg : log1pf(expf(xg));
    value = expf(__fmul_rn(a.a[h], sp));
  }
  a.prep[(static_cast<std::size_t>(t) * kGdpHeads + h) * kGdpPrepFloats +
         1 + kGdpSteps + j] = value;
}

/// Phase 1 of the recurrence for one token per block, every head.
__global__ __launch_bounds__(kThreads) void GdpPrepKernel(GdpArgs a) {
  constexpr int kVectors = 1 + kGdpSteps;
  const int t = blockIdx.x;
  const int lane = threadIdx.x % kWave;
  for (int task = threadIdx.x / kWave; task < kGdpHeads * kVectors;
       task += kThreads / kWave)
    GdpPrepNorm(a, t, task / kVectors, task % kVectors, lane);
  for (int i = threadIdx.x; i < kGdpHeads * (kGdpSteps + 1); i += kThreads)
    GdpPrepCoef(a, t, i / (kGdpSteps + 1), i % (kGdpSteps + 1));
}

/// Phase 3 of the recurrence for one token and head, by one wave (lane l
/// channels l and l + 32): g = o silu(z), n = bf16(g rsqrt(mean g^2 + eps)
/// w) in place of the output row.
__device__ __forceinline__ void GdpGateNorm(const GdpArgs& a, int t, int h,
                                            int lane) {
  std::uint16_t* o =
      a.out + static_cast<std::size_t>(t) * kGdpOut + h * kGdpValueDim;
  const std::uint16_t* z = a.proj + static_cast<std::size_t>(t) * kGdpProj +
                           kGdpChannels + h * kGdpValueDim;
  float g[2];
  float sums[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float zz = Bf16ToF32(z[lane + i * kWave]);
    g[i] = __fmul_rn(Bf16ToF32(o[lane + i * kWave]),
                     __fdiv_rn(zz, __fadd_rn(1.0F, expf(-zz))));
    sums[i] = WaveSum(__fmul_rn(g[i], g[i]));
  }
  const float mean = __fdiv_rn(__fadd_rn(sums[0], sums[1]),
                               static_cast<float>(kGdpValueDim));
  const float r = __fdiv_rn(1.0F, sqrtf(__fadd_rn(mean, 1e-5F)));
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int ch = h * kGdpValueDim + lane + i * kWave;
    o[lane + i * kWave] =
        F32ToBf16(__fmul_rn(__fmul_rn(g[i], r), a.o_norm[ch]));
  }
}

/// Adds lanes l and l ^ 1, then l and l ^ 2 (a sum over each quad, the same
/// on all four lanes).
__device__ __forceinline__ float QuadSum(float v) {
  v += __int_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, false));
  v += __int_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, false));
  return v;
}

/// Passes of up to kMaxPassTokens tokens (decoding, verification; prefill
/// passes take GdpScanKernel): one block per head, three phases over the
/// tokens of the pass:
///  1. for every token at once, the L2 norms of q and the keys, the betas
///     and the decay (`prep`);
///  2. one token at a time, the delta-product update of the state (thread t
///     owns state row t / 4, columns (t % 4) * 32 .. +32, in registers) and
///     the output row (`out`, BF16-rounded). The inputs of kGdpChunk tokens
///     (normalized q and keys, values, betas, decay) sit in LDS, one buffer
///     in use while the next chunk's load from memory; a barrier per chunk;
///  3. for every token at once, the gated per-head RMSNorm of the output.
/// Every token takes the same steps in any pass.
__global__ __launch_bounds__(kThreads) void GdpRecurrenceKernel(GdpArgs a) {
  constexpr int kCols = kGdpKeyDim / 4;
  constexpr int kVectors = 1 + kGdpSteps;  // q and the keys
  // Normalized q (vector 0) and keys, the values, betas and decay of two
  // chunks: the one being processed and the next.
  __shared__ __attribute__((aligned(16)))
  float qk[2][kGdpChunk][kVectors * kGdpVectorStride];
  __shared__ float v[2][kGdpChunk][kGdpSteps][kGdpValueDim];
  __shared__ float coef[2][kGdpChunk][kGdpSteps + 1];  // betas, alpha

  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  constexpr int kWaves = kThreads / kWave;
  float* prep = a.prep;

  // Phase 1: wave w takes (token, vector) pairs w, w + kWaves, ...
  for (int task = wave; task < a.tokens * kVectors; task += kWaves)
    GdpPrepNorm(a, task / kVectors, h, task % kVectors, lane);
  for (int i = tid; i < a.tokens * (kGdpSteps + 1); i += kThreads)
    GdpPrepCoef(a, i / (kGdpSteps + 1), h, i % (kGdpSteps + 1));
  __syncthreads();

  // Phase 2. A chunk's raw inputs: per token, thread i holds q|k elements
  // 2i, 2i + 1 and their vector's norm, threads below kGdpSteps *
  // kGdpValueDim / 2 two values, threads below kGdpSteps + 1 a coefficient.
  std::uint32_t raw_qk[kGdpChunk];
  std::uint32_t raw_v[kGdpChunk];
  float raw_coef[kGdpChunk];
  float raw_norm[kGdpChunk];
  const int vector = (2 * tid) / kGdpKeyDim;
  const int d = (2 * tid) % kGdpKeyDim;
  const std::size_t qk_offset =
      vector == 0 ? h * kGdpKeyDim
                  : kGdpQ + (h * kGdpSteps + vector - 1) * kGdpKeyDim;
  const bool has_v = tid < kGdpSteps * kGdpValueDim / 2;
  const auto load = [&](int t0) {
#pragma unroll
    for (int i = 0; i < kGdpChunk; ++i) {
      const int t = min(t0 + i, a.tokens - 1);
      const std::uint16_t* y =
          a.conv_out + static_cast<std::size_t>(t) * kGdpChannels;
      const float* pr = prep + (static_cast<std::size_t>(t) * kGdpHeads + h) *
                                   kGdpPrepFloats;
      raw_qk[i] = *reinterpret_cast<const std::uint32_t*>(y + qk_offset + d);
      raw_norm[i] = pr[vector];
      if (has_v)
        raw_v[i] = *reinterpret_cast<const std::uint32_t*>(
            y + kGdpQ + kGdpK + h * kGdpSteps * kGdpValueDim + 2 * tid);
      if (tid <= kGdpSteps)
        raw_coef[i] = pr[kVectors + tid];
    }
  };
  const auto store = [&](int buffer) {
#pragma unroll
    for (int i = 0; i < kGdpChunk; ++i) {
      float x0 = __fmul_rn(Bf16Lo(raw_qk[i]), raw_norm[i]);
      float x1 = __fmul_rn(Bf16Hi(raw_qk[i]), raw_norm[i]);
      if (vector == 0) {
        x0 = __fmul_rn(x0, 0.08838834764831845F);
        x1 = __fmul_rn(x1, 0.08838834764831845F);
      }
      float* dst = qk[buffer][i] + vector * kGdpVectorStride +
                   (d / kCols) * kGdpGroupStride + d % kCols;
      dst[0] = x0;
      dst[1] = x1;
      if (has_v) {
        const int j = (2 * tid) / kGdpValueDim;
        const int e = (2 * tid) % kGdpValueDim;
        v[buffer][i][j][e] = Bf16Lo(raw_v[i]);
        v[buffer][i][j][e + 1] = Bf16Hi(raw_v[i]);
      }
      if (tid <= kGdpSteps)
        coef[buffer][i][tid] = raw_coef[i];
    }
  };

  const int row = tid / 4;
  const int group = tid % 4;
  const int col0 = group * kCols;
  float* state_rows = a.state + static_cast<std::size_t>(h) * kGdpValueDim *
                                    kGdpKeyDim;
  float s[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c)
    s[c] = state_rows[row * kGdpKeyDim + col0 + c];
  if (a.tokens > 0) {
    load(0);
    store(0);
  }
  __syncthreads();
  for (int t0 = 0; t0 < a.tokens; t0 += kGdpChunk) {
    const int buffer = (t0 / kGdpChunk) & 1;
    const bool more = t0 + kGdpChunk < a.tokens;
    if (more)
      load(t0 + kGdpChunk);
    const int count = min(kGdpChunk, a.tokens - t0);
    for (int i = 0; i < count; ++i) {
      const int t = t0 + i;
      const float al = coef[buffer][i][kGdpSteps];
#pragma unroll
      for (int c = 0; c < kCols; ++c)
        s[c] = __fmul_rn(s[c], al);
#pragma unroll
      for (int j = 0; j < kGdpSteps; ++j) {
        const float* k = qk[buffer][i] + (1 + j) * kGdpVectorStride +
                         group * kGdpGroupStride;
        float u = 0.0F;
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          u = fmaf(s[c], k[c], u);
        u = QuadSum(u);
        const float cf = __fmul_rn(coef[buffer][i][j],
                                   __fsub_rn(v[buffer][i][j][row], u));
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          s[c] = fmaf(cf, k[c], s[c]);
      }
      const float* q = qk[buffer][i] + group * kGdpGroupStride;
      float out = 0.0F;
#pragma unroll
      for (int c = 0; c < kCols; ++c)
        out = fmaf(s[c], q[c], out);
      out = QuadSum(out);
      if (group == 0)
        a.out[static_cast<std::size_t>(t) * kGdpOut + h * kGdpValueDim + row] =
            F32ToBf16(out);
      if (a.state_snapshots != nullptr && t + 1 < a.tokens) {
        float* snap = a.state_snapshots +
                      static_cast<std::size_t>(t) * kGdpStateFloats +
                      static_cast<std::size_t>(h) * kGdpValueDim * kGdpKeyDim;
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          snap[row * kGdpKeyDim + col0 + c] = s[c];
      }
    }
    // The other buffer's chunk was read before the previous barrier.
    if (more)
      store(buffer ^ 1);
    __syncthreads();
  }
#pragma unroll
  for (int c = 0; c < kCols; ++c)
    state_rows[row * kGdpKeyDim + col0 + c] = s[c];

  // Phase 3: wave w takes tokens w, w + kWaves, ...
  for (int t = wave; t < a.tokens; t += kWaves)
    GdpGateNorm(a, t, h, lane);
}

/// v plus lane l ^ mask's v (a DPP row operation the add takes as its
/// operand: the old value is the add's identity).
template <int kCtrl>
__device__ __forceinline__ float AddDpp(float v) {
  return v + __int_as_float(__builtin_amdgcn_update_dpp(
                 0, __float_as_int(v), kCtrl, 0xF, 0xF, true));
}

/// Sum over the 16 lanes of a DPP row (xor 1, 2, 4, 8): the same bits on
/// every lane, since each step adds a pair in both orders.
__device__ __forceinline__ float RowSum16(float v) {
  v = AddDpp<0xB1>(v);
  v = AddDpp<0x4E>(v);
  v = AddDpp<0x164>(v);
  return AddDpp<0x168>(v);
}

/// GdpScanKernel: lanes per state row (one DPP row), keys per lane, state
/// rows per lane (they share the lane's keys), rows per block of one wave,
/// and tokens whose inputs are in flight.
constexpr int kScanLanes = 16;
constexpr int kScanKeys = kGdpKeyDim / kScanLanes;
constexpr int kScanLaneRows = 4;
constexpr int kScanRows = kWave / kScanLanes * kScanLaneRows;
constexpr int kScanAhead = 6;
static_assert(kScanKeys == 8 && kScanLaneRows == 4 &&
              kGdpValueDim % kScanRows == 0);

/// Phase 2 of the recurrence for passes of more than kMaxPassTokens tokens
/// (prefill), after GdpPrepKernel: one wave per head and 8 state rows, the
/// 16 lanes of a half wave holding 4 rows x 8 keys each (the rows share the
/// keys' loads), no barriers; the next kScanAhead tokens' inputs load while
/// a token updates the state (the serial chain is bound by load latency
/// otherwise). Per token and row the steps of GdpRecurrenceKernel (row sums
/// over 16 lanes instead of 4), output rows BF16-rounded; phase 3 follows
/// in GdpGateNormKernel. A token's steps do not depend on the pass.
__global__ __launch_bounds__(kWave) void GdpScanKernel(
    const std::uint16_t* __restrict__ conv, const float* __restrict__ prep,
    float* __restrict__ state, std::uint16_t* __restrict__ out, int tokens) {
  const int h = blockIdx.x;
  const int lane = threadIdx.x;
  const int row0 = static_cast<int>(blockIdx.y) * kScanRows +
                   lane / kScanLanes * kScanLaneRows;
  const int key0 = lane % kScanLanes * kScanKeys;
  struct In {
    uint4 q;
    uint4 k[kGdpSteps];
    uint2 v[kGdpSteps];  // the 4 rows' values
    float4 p[2];         // 1 / |q|, 1 / |k_j|, betas, decay
  };
  const auto load = [&](int t, In& in) {
    const std::uint16_t* y = conv + static_cast<std::size_t>(t) * kGdpChannels;
    in.q = *reinterpret_cast<const uint4*>(y + h * kGdpKeyDim + key0);
#pragma unroll
    for (int j = 0; j < kGdpSteps; ++j) {
      in.k[j] = *reinterpret_cast<const uint4*>(
          y + kGdpQ + (h * kGdpSteps + j) * kGdpKeyDim + key0);
      in.v[j] = *reinterpret_cast<const uint2*>(
          y + kGdpQ + kGdpK + (h * kGdpSteps + j) * kGdpValueDim + row0);
    }
    const float4* pr = reinterpret_cast<const float4*>(
        prep + (static_cast<std::size_t>(t) * kGdpHeads + h) * kGdpPrepFloats);
    in.p[0] = pr[0];
    in.p[1] = pr[1];
  };
  // 8 BF16 values times a norm (and q's 1 / sqrt(128)), as
  // GdpRecurrenceKernel's staging rounds them.
  const auto widen = [](uint4 raw, float norm, bool query, float* x) {
    const std::uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = __fmul_rn(Bf16Lo(w[i]), norm);
      x[2 * i + 1] = __fmul_rn(Bf16Hi(w[i]), norm);
      if (query) {
        x[2 * i] = __fmul_rn(x[2 * i], 0.08838834764831845F);
        x[2 * i + 1] = __fmul_rn(x[2 * i + 1], 0.08838834764831845F);
      }
    }
  };
  float* st = state +
              (static_cast<std::size_t>(h) * kGdpValueDim + row0) * kGdpKeyDim +
              key0;
  float s[kScanLaneRows][kScanKeys];
#pragma unroll
  for (int r = 0; r < kScanLaneRows; ++r) {
#pragma unroll
    for (int i = 0; i < kScanKeys; ++i)
      s[r][i] = st[r * kGdpKeyDim + i];
  }
  // The state is in registers before the first inputs load: otherwise the
  // wait for it at the loop's head would also wait for every input in
  // flight, in every iteration.
  __builtin_amdgcn_s_waitcnt(0);
  __builtin_amdgcn_sched_barrier(0);
  // One token's update; every lane of a half wave stores its rows' (same)
  // outputs, so that the unrolled loop has no branches (the wait counts
  // stay exact).
  const auto step = [&](const In& in, int t) {
    const float norms[4] = {in.p[0].x, in.p[0].y, in.p[0].z, in.p[0].w};
    const float betas[3] = {in.p[1].x, in.p[1].y, in.p[1].z};
    const float al = in.p[1].w;
#pragma unroll
    for (int r = 0; r < kScanLaneRows; ++r) {
#pragma unroll
      for (int i = 0; i < kScanKeys; ++i)
        s[r][i] = __fmul_rn(s[r][i], al);
    }
#pragma unroll
    for (int j = 0; j < kGdpSteps; ++j) {
      float k[kScanKeys];
      widen(in.k[j], norms[1 + j], false, k);
      const float v[4] = {Bf16Lo(in.v[j].x), Bf16Hi(in.v[j].x),
                          Bf16Lo(in.v[j].y), Bf16Hi(in.v[j].y)};
#pragma unroll
      for (int r = 0; r < kScanLaneRows; ++r) {
        // Two chains of 4 (half the latency of one of 8).
        float u0 = 0.0F;
        float u1 = 0.0F;
#pragma unroll
        for (int i = 0; i < kScanKeys / 2; ++i) {
          u0 = fmaf(s[r][i], k[i], u0);
          u1 = fmaf(s[r][i + kScanKeys / 2], k[i + kScanKeys / 2], u1);
        }
        const float u = RowSum16(__fadd_rn(u0, u1));
        const float cf = __fmul_rn(betas[j], __fsub_rn(v[r], u));
#pragma unroll
        for (int i = 0; i < kScanKeys; ++i)
          s[r][i] = fmaf(cf, k[i], s[r][i]);
      }
    }
    float q[kScanKeys];
    widen(in.q, norms[0], true, q);
    std::uint16_t o[kScanLaneRows];
#pragma unroll
    for (int r = 0; r < kScanLaneRows; ++r) {
      float sum0 = 0.0F;
      float sum1 = 0.0F;
#pragma unroll
      for (int i = 0; i < kScanKeys / 2; ++i) {
        sum0 = fmaf(s[r][i], q[i], sum0);
        sum1 = fmaf(s[r][i + kScanKeys / 2], q[i + kScanKeys / 2], sum1);
      }
      o[r] = F32ToBf16(RowSum16(__fadd_rn(sum0, sum1)));
    }
    *reinterpret_cast<uint2*>(out + static_cast<std::size_t>(t) * kGdpOut +
                              h * kGdpValueDim + row0) =
        uint2{o[0] | static_cast<std::uint32_t>(o[1]) << 16,
              o[2] | static_cast<std::uint32_t>(o[3]) << 16};
  };
  In buf[kScanAhead];
#pragma unroll
  for (int d = 0; d < kScanAhead; ++d)
    load(min(d, tokens - 1), buf[d]);
  const int full = tokens / kScanAhead * kScanAhead;
  for (int t0 = 0; t0 < full; t0 += kScanAhead) {
#pragma unroll
    for (int d = 0; d < kScanAhead; ++d) {
      step(buf[d], t0 + d);
      load(min(t0 + d + kScanAhead, tokens - 1), buf[d]);
    }
  }
#pragma unroll
  for (int d = 0; d < kScanAhead; ++d) {
    if (full + d < tokens)
      step(buf[d], full + d);
  }
#pragma unroll
  for (int r = 0; r < kScanLaneRows; ++r) {
#pragma unroll
    for (int i = 0; i < kScanKeys; ++i)
      st[r * kGdpKeyDim + i] = s[r][i];
  }
}

/// Phase 3 after GdpScanKernel: one block per token, a wave per head.
__global__ __launch_bounds__(kThreads) void GdpGateNormKernel(GdpArgs a) {
  const int lane = threadIdx.x % kWave;
  for (int h = threadIdx.x / kWave; h < kGdpHeads; h += kThreads / kWave)
    GdpGateNorm(a, blockIdx.x, h, lane);
}

// ----------------------------------------------------------------- attention

/// Quantizes one group of 128 values held one per thread (128 threads):
/// power-of-two scale ceil(amax / 448), e4m3 codes. Returns the code; the
/// scale goes to *scale_out from thread 0.
__device__ __forceinline__ std::uint32_t QuantizeGroup128(float a,
                                                          float* scratch,
                                                          float* scale_out) {
  const float amax = BlockMax(fabsf(a), scratch, 128);
  const float sigma = Pow2Ceil(__fdiv_rn(amax, 448.0F));
  const float inv = sigma == 0.0F ? 0.0F : __fdiv_rn(1.0F, sigma);
  if (threadIdx.x == 0)
    *scale_out = sigma;
  return F32ToE4m3(__fmul_rn(a, inv));
}

__global__ __launch_bounds__(128) void AttentionAppendKernel(AttentionArgs a) {
  __shared__ float scratch[4];
  const int t = blockIdx.x;
  const int i = threadIdx.x;
  const std::size_t pos = static_cast<std::size_t>(a.position) + t;
  const std::uint16_t* qkv = a.qkv + static_cast<std::size_t>(t) * kAttnQkv;
  // K0 K1 V0 V1: groups of 128 after the query heads.
  for (int g = 0; g < 4; ++g) {
    const float x = Bf16ToF32(qkv[kAttnHeads * kAttnDim + g * 128 + i]);
    const std::uint32_t code =
        QuantizeGroup128(x, scratch, &a.cache.kv_scales[pos * 4 + g]);
    a.cache.kv[pos * kKvRowBytes + g * 128 + i] =
        static_cast<std::uint8_t>(code);
  }
  // Indexer key: LayerNorm (eps 1e-6) in FP32, rounded to BF16, quantized.
  const std::uint16_t* kw =
      a.index_kw + static_cast<std::size_t>(t) * (kIndexDim + kIndexHeads);
  const float x = Bf16ToF32(kw[i]);
  const float mean = __fdiv_rn(BlockSum(x, scratch, 128), 128.0F);
  const float d = __fsub_rn(x, mean);
  const float var =
      __fdiv_rn(BlockSum(__fmul_rn(d, d), scratch, 128), 128.0F);
  const float inv = __fdiv_rn(1.0F, sqrtf(__fadd_rn(var, a.index_eps)));
  const float kn =
      RoundBf16(fmaf(__fmul_rn(d, inv), a.k_norm_w[i], a.k_norm_b[i]));
  const std::uint32_t code =
      QuantizeGroup128(kn, scratch, &a.cache.index_scales[pos]);
  a.cache.index[pos * kIndexDim + i] = static_cast<std::uint8_t>(code);
}

/// Prefill rows' query layout in index_query (IndexScoresWmmaKernel): the
/// codes as FP16 numbers of 2^-8 times their values ([head][dim], the first
/// kIndexHeads * kIndexDim / 2 floats), then per head sigma * 2^16, then the
/// head weights.
constexpr int kQueryHalfScale = kIndexHeads * kIndexDim / 2;
constexpr int kQueryHalfWeight = kQueryHalfScale + kIndexHeads;

/// Quantized indexer query and head weights of the rows that select: for
/// decode and verify passes dequantized ([head][dim], then the weights), for
/// prefill passes in the kQueryHalfScale layout.
__global__ __launch_bounds__(128) void IndexQueryKernel(AttentionArgs a) {
  __shared__ float scratch[4];
  __shared__ float sigma;
  const int t = blockIdx.x;
  const int i = threadIdx.x;
  if (a.position + t + 1 <= a.top_k)
    return;
  float* out = a.index_query + static_cast<std::size_t>(t) * kIndexQueryFloats;
  for (int h = 0; h < kIndexHeads; ++h) {
    const float x = Bf16ToF32(
        a.index_q[static_cast<std::size_t>(t) * kIndexHeads * kIndexDim +
                  h * kIndexDim + i]);
    const std::uint32_t code = QuantizeGroup128(x, scratch, &sigma);
    __syncthreads();
    if (a.prefill) {
      reinterpret_cast<std::uint16_t*>(out)[h * kIndexDim + i] =
          static_cast<std::uint16_t>(((code & 0x7FU) << 7) |
                                     ((code & 0x80U) << 8));
      if (i == 0)
        out[kQueryHalfScale + h] = sigma * 0x1p16F;
    } else {
      out[h * kIndexDim + i] = __fmul_rn(E4m3ToF32(code), sigma);
    }
    __syncthreads();
  }
  if (i < kIndexHeads) {
    const float w = Bf16ToF32(
        a.index_kw[static_cast<std::size_t>(t) * (kIndexDim + kIndexHeads) +
                   kIndexDim + i]);
    out[(a.prefill ? kQueryHalfWeight : kIndexHeads * kIndexDim) + i] =
        __fmul_rn(w, 0.044194173824159216F);
  }
}

/// scores[t][s] = sum_h w_h relu(q_h . k_s) for every s <= position + t.
/// A block takes kIndexQueryTile queries (blockIdx.y) and kKeys * kThreads
/// keys, kKeys per thread: the thread widens its keys once for all queries.
/// The queries are read with addresses uniform over the block, so they come
/// through the scalar cache into SGPRs, not LDS. Every dot product is one FMA
/// chain over the dimensions in order, whatever the tile.
template <int kIndexQueryTile, int kKeys>
__global__ __launch_bounds__(kThreads) void IndexScoresKernel(AttentionArgs a) {
  constexpr int kStep = 16;  // dimensions widened at a time
  const int t0 = static_cast<int>(blockIdx.y) * kIndexQueryTile;
  const int tile = min(kIndexQueryTile, a.tokens - t0);
  // Queries whose keys all fit top_k select without scores.
  const int last_length = a.position + t0 + tile;
  if (last_length <= a.top_k)
    return;
  const float* qrows =
      a.index_query + static_cast<std::size_t>(t0) * kIndexQueryFloats;
  const int s0 = static_cast<int>(blockIdx.x) * kThreads * kKeys + threadIdx.x;
  if (s0 >= last_length)
    return;
  const std::uint8_t* key[kKeys];
  float sigma[kKeys];
#pragma unroll
  for (int k = 0; k < kKeys; ++k) {
    const int s = min(s0 + k * kThreads, last_length - 1);
    key[k] = a.cache.index + static_cast<std::size_t>(s) * kIndexDim;
    sigma[k] = a.cache.index_scales[s];
  }
  float dots[kKeys][kIndexQueryTile][kIndexHeads];
#pragma unroll
  for (int k = 0; k < kKeys; ++k)
#pragma unroll
    for (int q = 0; q < kIndexQueryTile; ++q)
#pragma unroll
      for (int h = 0; h < kIndexHeads; ++h)
        dots[k][q][h] = 0.0F;
  for (int d = 0; d < kIndexDim; d += kStep) {
    float kv[kKeys][kStep];
#pragma unroll
    for (int k = 0; k < kKeys; ++k) {
      const uint4 c = *reinterpret_cast<const uint4*>(key[k] + d);
      const std::uint32_t words[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
      for (int i = 0; i < kStep; ++i)
        kv[k][i] = __fmul_rn(
            E4m3ToF32((words[i / 4] >> (8 * (i % 4))) & 0xFFU), sigma[k]);
    }
#pragma unroll
    for (int q = 0; q < kIndexQueryTile; ++q) {
      // Rows past the tile repeat its last (their results are dropped).
      const float* qr = qrows + min(q, tile - 1) * kIndexQueryFloats + d;
#pragma unroll
      for (int h = 0; h < kIndexHeads; ++h) {
#pragma unroll
        for (int j = 0; j < kStep; ++j) {
          const float qv = qr[h * kIndexDim + j];
#pragma unroll
          for (int k = 0; k < kKeys; ++k)
            dots[k][q][h] = fmaf(qv, kv[k][j], dots[k][q][h]);
        }
      }
    }
  }
#pragma unroll
  for (int k = 0; k < kKeys; ++k) {
    const int s = s0 + k * kThreads;
#pragma unroll
    for (int q = 0; q < kIndexQueryTile; ++q) {
      const int length = a.position + t0 + q + 1;
      if (q >= tile || length <= a.top_k || s >= length)
        continue;
      const float* w = qrows + q * kIndexQueryFloats + kIndexHeads * kIndexDim;
      float score = 0.0F;
#pragma unroll
      for (int h = 0; h < kIndexHeads; ++h) {
        const float r = dots[k][q][h] > 0.0F ? dots[k][q][h] : 0.0F;
        score = __fadd_rn(score, __fmul_rn(w[h], r));
      }
      a.scores[static_cast<std::size_t>(t0 + q) * a.score_stride + s] = score;
    }
  }
}

/// IndexScoresWmmaKernel: waves per block, key tiles of 16 per wave, and
/// query tiles of 16 per block. 2048 queries at 31.5K keys take 3.4 ms (1
/// query tile: 3.9 ms; FP32 FMA chains: 9.9 ms), at 129K 15.7 ms (16.6;
/// 43.3).
constexpr int kScoreWaves = 4;
constexpr int kScoreWaveTiles = 2;
constexpr int kScoreBlockKeys = kScoreWaves * kScoreWaveTiles * 16;
constexpr int kScoreQueryTiles = 2;

/// Prefill passes' scores (queries in the kQueryHalfScale layout): a block
/// takes 16 * kQueryTiles queries (blockIdx.y) and kScoreBlockKeys keys, a
/// wave those queries x 32 keys. Per head the codes' dot products run on the
/// matrix cores in FP16, exactly for the operands (2^-8 times the e4m3
/// values, E4m3AsHalf) and their products, eight WMMAs over the dimensions
/// in order; the sum times sigma_q * 2^16 and sigma_k (powers of two), then
/// sum_h w_h relu(.) in head order as in IndexScoresKernel. A score depends
/// only on its query and key, not on the tile or the pass.
template <int kQueryTiles>
__global__ __launch_bounds__(kScoreWaves* kWave) void IndexScoresWmmaKernel(
    AttentionArgs a) {
  const int t0 = static_cast<int>(blockIdx.y) * 16 * kQueryTiles;
  // Queries whose keys all fit top_k select without scores.
  const int last_length = a.position + min(t0 + 16 * kQueryTiles, a.tokens);
  if (last_length <= a.top_k)
    return;
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int col = lane % 16;
  const int half = lane / 16;
  const int s_wave = static_cast<int>(blockIdx.x) * kScoreBlockKeys +
                     wave * kScoreWaveTiles * 16;
  if (s_wave >= last_length)
    return;
  // A: the codes of queries t0 + 16 u + col (rows past the pass repeat its
  // last); B: those of keys s_wave + 16 j + col.
  const std::uint16_t* qh[kQueryTiles];
#pragma unroll
  for (int u = 0; u < kQueryTiles; ++u)
    qh[u] = reinterpret_cast<const std::uint16_t*>(
        a.index_query +
        static_cast<std::size_t>(min(t0 + 16 * u + col, a.tokens - 1)) *
            kIndexQueryFloats);
  const std::uint8_t* key[kScoreWaveTiles];
#pragma unroll
  for (int j = 0; j < kScoreWaveTiles; ++j)
    key[j] = a.cache.index +
             static_cast<std::size_t>(min(s_wave + 16 * j + col,
                                          last_length - 1)) *
                 kIndexDim;
  Accumulator dot[kQueryTiles][kIndexHeads][kScoreWaveTiles] = {};
#pragma unroll
  for (int k = 0; k < kIndexDim / 16; ++k) {
    FragmentWords kb[kScoreWaveTiles];
#pragma unroll
    for (int j = 0; j < kScoreWaveTiles; ++j)
      E4m3AsHalf(*reinterpret_cast<const uint4*>(key[j] + 16 * k), kb[j].w);
#pragma unroll
    for (int u = 0; u < kQueryTiles; ++u)
#pragma unroll
      for (int h = 0; h < kIndexHeads; ++h) {
        const Half16 qa = __builtin_bit_cast(
            Half16, Load16(qh[u] + h * kIndexDim + 16 * k));
#pragma unroll
        for (int j = 0; j < kScoreWaveTiles; ++j)
          dot[u][h][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              qa, __builtin_bit_cast(Half16, kb[j].v), dot[u][h][j]);
      }
  }
  // Lane (col, half) holds queries t0 + 16 u + 2i + half, keys s_wave +
  // 16 j + col.
#pragma unroll
  for (int j = 0; j < kScoreWaveTiles; ++j) {
    const int s = s_wave + 16 * j + col;
    if (s >= last_length)
      continue;
    const float sigma_k = a.cache.index_scales[s];
#pragma unroll
    for (int u = 0; u < kQueryTiles; ++u)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int t = t0 + 16 * u + 2 * i + half;
        const int length = a.position + t + 1;
        if (t >= a.tokens || length <= a.top_k || s >= length)
          continue;
        const float* q =
            a.index_query + static_cast<std::size_t>(t) * kIndexQueryFloats;
        float score = 0.0F;
#pragma unroll
        for (int h = 0; h < kIndexHeads; ++h) {
          const float d = __fmul_rn(
              __fmul_rn(dot[u][h][j][i], q[kQueryHalfScale + h]), sigma_k);
          const float r = d > 0.0F ? d : 0.0F;
          score = __fadd_rn(score, __fmul_rn(q[kQueryHalfWeight + h], r));
        }
        a.scores[static_cast<std::size_t>(t) * a.score_stride + s] = score;
      }
  }
}

/// Order-preserving key of a score; both zeros map to the same key.
__device__ __forceinline__ std::uint32_t ScoreKey(float x) {
  if (x == 0.0F)
    x = 0.0F;
  const std::uint32_t u = __float_as_uint(x);
  return (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
}

constexpr int kTopKThreads = 1024;

/// Inclusive prefix sum of v over the block; *total gets the block's sum.
__device__ __forceinline__ int BlockScan(int v, int* scratch, int* total) {
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  int x = v;
#pragma unroll
  for (int offset = 1; offset < kWave; offset <<= 1) {
    const int y = __shfl_up(x, offset, kWave);
    if (lane >= offset)
      x += y;
  }
  __syncthreads();
  if (lane == kWave - 1)
    scratch[wave] = x;
  __syncthreads();
  int before = 0;
  int sum = 0;
  for (int w = 0; w < kTopKThreads / kWave; ++w) {
    if (w < wave)
      before += scratch[w];
    sum += scratch[w];
  }
  *total = sum;
  return x + before;
}

/// LDS of TopKRadixRow.
struct TopKRadixShared {
  int hist[256];
  int scan[kTopKThreads / kWave];
  std::uint32_t prefix;
  int remaining;
  int bucket;
};

/// The top_k positions of row t (length positions) by score, ties to the
/// later position, written in ascending order: four radix passes of 8 bits
/// over the score keys in memory, then one more to write the kept positions.
__device__ void TopKRadixRow(const AttentionArgs& a, int t, int length,
                             TopKRadixShared& sh) {
  int* hist = sh.hist;
  int* scan_scratch = sh.scan;
  const float* scores = a.scores + static_cast<std::size_t>(t) * a.score_stride;
  std::uint32_t prefix = 0;
  std::uint32_t mask = 0;
  int remaining = a.top_k;
  int equal = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += kTopKThreads)
      hist[i] = 0;
    __syncthreads();
    for (int s = threadIdx.x; s < length; s += kTopKThreads) {
      const std::uint32_t key = ScoreKey(scores[s]);
      if ((key & mask) == prefix)
        atomicAdd(&hist[(key >> shift) & 255U], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int cum = 0;
      int digit = 0;
      for (int d = 255; d >= 0; --d) {
        if (cum + hist[d] >= remaining) {
          digit = d;
          break;
        }
        cum += hist[d];
      }
      sh.remaining = remaining - cum;
      sh.bucket = hist[digit];
      sh.prefix = prefix | (static_cast<std::uint32_t>(digit) << shift);
    }
    __syncthreads();
    prefix = sh.prefix;
    remaining = sh.remaining;
    equal = sh.bucket;
    mask |= 255U << shift;
    __syncthreads();
  }
  // Keys above the threshold, then the last `remaining` equal ones.
  const int skip_equal = equal - remaining;
  int eq_before = 0;
  int written = 0;
  std::int32_t* out = a.selection + static_cast<std::size_t>(t) * a.top_k;
  for (int base = 0; base < length; base += kTopKThreads) {
    const int s = base + threadIdx.x;
    std::uint32_t key = 0;
    if (s < length)
      key = ScoreKey(scores[s]);
    const bool valid = s < length;
    const bool is_eq = valid && key == prefix;
    const bool is_gt = valid && key > prefix;
    int eq_total = 0;
    const int eq_incl = BlockScan(is_eq ? 1 : 0, scan_scratch, &eq_total);
    const int eq_index = eq_before + eq_incl - (is_eq ? 1 : 0);
    const bool keep = is_gt || (is_eq && eq_index >= skip_equal);
    int keep_total = 0;
    const int keep_incl = BlockScan(keep ? 1 : 0, scan_scratch, &keep_total);
    if (keep)
      out[written + keep_incl - 1] = s;
    eq_before += eq_total;
    written += keep_total;
  }
}

/// TopKRadixRow for every row whose context exceeds top_k.
__global__ __launch_bounds__(kTopKThreads) void TopKKernel(AttentionArgs a) {
  __shared__ TopKRadixShared sh;
  const int t = blockIdx.x;
  const int length = a.position + t + 1;
  if (length <= a.top_k)
    return;
  TopKRadixRow(a, t, length, sh);
}

/// TopKListKernel: entries of its candidate list in LDS, and the largest
/// top_k it selects (its output is sorted in LDS).
constexpr int kTopKList = 6144;
constexpr int kTopKListMaxK = 2048;

/// Calls f(key, position, valid) for every position of a row of `length`
/// scores, four per float4 load where aligned. Every thread of the block
/// makes the same calls (valid false past the row), so f may use ballots.
template <typename F>
__device__ __forceinline__ void ForRowKeys(const float* row, int length,
                                           F&& f) {
  const int tid = threadIdx.x;
  const auto misalign =
      static_cast<int>((reinterpret_cast<std::uintptr_t>(row) / 4) % 4);
  const int head = min(length, (4 - misalign) % 4);
  if (head > 0)
    f(tid < head ? ScoreKey(row[min(tid, head - 1)]) : 0U, tid, tid < head);
  const int body = (length - head) / 4;
  const auto* v = reinterpret_cast<const float4*>(row + head);
  for (int base = 0; base < body; base += kTopKThreads) {
    const int i = base + tid;
    const bool ok = i < body;
    const float4 x = v[ok ? i : 0];
    const int p = head + 4 * i;
    f(ScoreKey(x.x), p, ok);
    f(ScoreKey(x.y), p + 1, ok);
    f(ScoreKey(x.z), p + 2, ok);
    f(ScoreKey(x.w), p + 3, ok);
  }
  const int tail0 = head + 4 * body;
  if (tail0 < length) {
    const int p = tail0 + tid;
    f(p < length ? ScoreKey(row[min(p, length - 1)]) : 0U, p, p < length);
  }
}

/// Appends `value` at the next free entry of `dst` for every lane where
/// `take` holds (one LDS atomic per wave); called by every lane of the wave.
__device__ __forceinline__ void WaveAppend(bool take, std::int32_t value,
                                           std::int32_t* dst, int* count) {
  const std::uint32_t mask = __builtin_amdgcn_ballot_w32(take);
  if (mask == 0)
    return;
  const int lane = threadIdx.x % kWave;
  const int leader = __builtin_ffs(static_cast<int>(mask)) - 1;
  int base = 0;
  if (lane == leader)
    base = atomicAdd(count, __builtin_popcount(mask));
  base = __shfl(base, leader, kWave);
  if (take)
    dst[base + __builtin_popcount(mask & ((1U << lane) - 1U))] = value;
}

/// Wave 0 of the block: over 256 counts of digits (larger digit, larger
/// key), the digit at which the keys from the top reach `need`; writes it,
/// the keys still needed from its bin and the bin's count to sh.
__device__ __forceinline__ void TopKPickDigit(const int* hist, int need,
                                              TopKRadixShared& sh) {
  const int lane = threadIdx.x % kWave;
  // Lane l takes digits 255 - 8l down to 248 - 8l.
  int c[8];
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    c[i] = hist[255 - 8 * lane - i];
    sum += c[i];
  }
  int incl = sum;
#pragma unroll
  for (int o = 1; o < kWave; o <<= 1) {
    const int y = __shfl_up(incl, o, kWave);
    if (lane >= o)
      incl += y;
  }
  const int above = incl - sum;
  if (above < need && need <= incl) {
    int cum = above;
    int i = 0;
    while (cum + c[i] < need)
      cum += c[i++];
    sh.remaining = need - cum;
    sh.bucket = c[i];
    sh.prefix = static_cast<std::uint32_t>(255 - 8 * lane - i);
  }
}

/// TopKRadixRow's selection, bit for bit, reading the row twice: a
/// histogram of the keys' top 12 bits finds the bin where the top_k end;
/// the second read keeps the positions above that bin and lists the keys
/// in it (with their positions) in LDS. Radix passes over the list find the
/// threshold key, and among the keys equal to it the later positions win,
/// as in TopKRadixRow: the list is ranked by (key, position). The kept
/// positions are sorted in LDS. A bin of more than kTopKList keys (a row of
/// many equal scores) falls back to TopKRadixRow. Needs top_k <=
/// kTopKListMaxK and rows shorter than 2^24 positions. (After the design
/// of the top-k kernel of Gufo's native NemoChonk support.)
__global__ __launch_bounds__(kTopKThreads) void TopKListKernel(
    AttentionArgs a) {
  __shared__ union {
    std::uint32_t hist12[4096];
    struct {
      std::uint32_t key[kTopKList];
      std::int32_t pos[kTopKList];
    } list;
  } u;
  __shared__ std::int32_t kept[kTopKListMaxK];
  __shared__ TopKRadixShared sh;
  __shared__ int count_kept;
  __shared__ int count_list;
  __shared__ int bin_s;
  __shared__ int need_s;
  __shared__ int bin_count_s;
  const int t = blockIdx.x;
  const int length = a.position + t + 1;
  if (length <= a.top_k)
    return;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  const float* row = a.scores + static_cast<std::size_t>(t) * a.score_stride;
  for (int i = tid; i < 4096; i += kTopKThreads)
    u.hist12[i] = 0U;
  if (tid == 0) {
    count_kept = 0;
    count_list = 0;
  }
  __syncthreads();
  ForRowKeys(row, length, [&](std::uint32_t key, int, bool valid) {
    if (valid)
      atomicAdd(&u.hist12[key >> 20], 1U);
  });
  __syncthreads();
  {
    // Thread i sums bins 4095 - 4i down to 4092 - 4i; the block scans
    // those sums from the top.
    const int b0 = 4095 - 4 * tid;
    int v[4];
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = static_cast<int>(u.hist12[b0 - j]);
      sum += v[j];
    }
    int incl = sum;
#pragma unroll
    for (int o = 1; o < kWave; o <<= 1) {
      const int y = __shfl_up(incl, o, kWave);
      if (lane >= o)
        incl += y;
    }
    if (lane == kWave - 1)
      sh.scan[wave] = incl;
    __syncthreads();
    for (int w = 0; w < wave; ++w)
      incl += sh.scan[w];
    const int above = incl - sum;
    const int need = a.top_k;
    if (above < need && need <= incl) {
      int cum = above;
      int j = 0;
      while (cum + v[j] < need)
        cum += v[j++];
      bin_s = b0 - j;
      need_s = need - cum;
      bin_count_s = v[j];
    }
    __syncthreads();
  }
  const int bin = bin_s;
  int remaining = need_s;
  // The keys in the bin; then those matching the prefix found so far.
  const int listed = bin_count_s;
  int equal = listed;
  std::int32_t* out = a.selection + static_cast<std::size_t>(t) * a.top_k;
  if (listed > kTopKList) {
    TopKRadixRow(a, t, length, sh);
    return;
  }
  ForRowKeys(row, length, [&](std::uint32_t key, int p, bool valid) {
    const auto b = static_cast<int>(key >> 20);
    WaveAppend(valid && b > bin, p, kept, &count_kept);
    const std::uint32_t mask = __builtin_amdgcn_ballot_w32(valid && b == bin);
    if (mask == 0)
      return;
    const int leader = __builtin_ffs(static_cast<int>(mask)) - 1;
    int base = 0;
    if (lane == leader)
      base = atomicAdd(&count_list, __builtin_popcount(mask));
    base = __shfl(base, leader, kWave);
    if (valid && b == bin) {
      const int e = base + __builtin_popcount(mask & ((1U << lane) - 1U));
      u.list.key[e] = key;
      u.list.pos[e] = p;
    }
  });
  __syncthreads();
  // The threshold key among the listed ones (their top 12 bits are the
  // bin's): digits of bits 19-12, 11-4 and 3-0.
  std::uint32_t prefix = static_cast<std::uint32_t>(bin) << 20;
  std::uint32_t mask = 0xFFF00000U;
  constexpr int kShifts[3] = {12, 4, 0};
  constexpr std::uint32_t kDigits[3] = {255U, 255U, 15U};
#pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    if (tid < 256)
      sh.hist[tid] = 0;
    __syncthreads();
    for (int e = tid; e < listed; e += kTopKThreads) {
      const std::uint32_t key = u.list.key[e];
      if ((key & mask) == prefix)
        atomicAdd(&sh.hist[(key >> kShifts[pass]) & kDigits[pass]], 1);
    }
    __syncthreads();
    if (wave == 0)
      TopKPickDigit(sh.hist, remaining, sh);
    __syncthreads();
    prefix |= sh.prefix << kShifts[pass];
    mask |= kDigits[pass] << kShifts[pass];
    remaining = sh.remaining;
    equal = sh.bucket;
    __syncthreads();
  }
  // Of the `equal` keys equal to the threshold, the last `remaining`
  // positions: the remaining-th largest position (digits of bits 23-16,
  // 15-8 and 7-0; positions are distinct).
  std::int32_t first_tie = 0;
  if (remaining < equal) {
    std::uint32_t pprefix = 0;
    std::uint32_t pmask = 0;
    int need = remaining;
#pragma unroll
    for (int shift = 16; shift >= 0; shift -= 8) {
      if (tid < 256)
        sh.hist[tid] = 0;
      __syncthreads();
      for (int e = tid; e < listed; e += kTopKThreads) {
        const auto p = static_cast<std::uint32_t>(u.list.pos[e]);
        if (u.list.key[e] == prefix && (p & pmask) == pprefix)
          atomicAdd(&sh.hist[(p >> shift) & 255U], 1);
      }
      __syncthreads();
      if (wave == 0)
        TopKPickDigit(sh.hist, need, sh);
      __syncthreads();
      pprefix |= sh.prefix << shift;
      pmask |= 255U << shift;
      need = sh.remaining;
      __syncthreads();
    }
    first_tie = static_cast<std::int32_t>(pprefix);
  }
  for (int base = 0; base < listed; base += kTopKThreads) {
    const int e = base + tid;
    bool take = false;
    std::int32_t p = 0;
    if (e < listed) {
      const std::uint32_t key = u.list.key[e];
      p = u.list.pos[e];
      take = key > prefix || (key == prefix && p >= first_tie);
    }
    WaveAppend(take, p, kept, &count_kept);
  }
  __syncthreads();
  // count_kept == top_k: pad to kTopKListMaxK, then a bitonic sort.
  for (int i = a.top_k + tid; i < kTopKListMaxK; i += kTopKThreads)
    kept[i] = 0x7FFFFFFF;
  __syncthreads();
  static_assert(kTopKListMaxK == 2 * kTopKThreads);
  for (int k = 2; k <= kTopKListMaxK; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int lo = 2 * (tid & ~(j - 1)) + (tid & (j - 1));
      const int hi = lo + j;
      const std::int32_t x = kept[lo];
      const std::int32_t y = kept[hi];
      if ((x > y) == ((lo & k) == 0)) {
        kept[lo] = y;
        kept[hi] = x;
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < a.top_k; i += kTopKThreads)
    out[i] = kept[i];
}

constexpr int kChunkWaves = kAttnChunkKeys / 16;
static_assert(kChunkWaves * kWave == kThreads && kAttnDim == kThreads &&
              kAttnHeads == 16 && kAttnDim % 128 == 0);
/// LDS row strides (elements): rows 16-byte aligned for fragment reads.
constexpr int kQStride = kAttnDim + 16;
constexpr int kVtStride = kAttnChunkKeys + 16;
constexpr int kPStride = kAttnChunkKeys + 16;

/// The query's heads into LDS rows of kQStride.
__device__ __forceinline__ void LoadQuery(std::uint16_t* qs,
                                          const std::uint16_t* q, int tid) {
  for (int i = tid; i < kAttnHeads * kAttnDim / 8; i += kThreads) {
    const int h = i / (kAttnDim / 8);
    const int d8 = i % (kAttnDim / 8);
    *reinterpret_cast<uint4*>(qs + h * kQStride + d8 * 8) =
        *reinterpret_cast<const uint4*>(q + h * kAttnDim + d8 * 8);
  }
}

/// The values of a chunk's keys transposed into vt [dim][key], in blocks of
/// 4 keys x 4 dims; a wave's lanes take consecutive key blocks, so each LDS
/// store fills one row's 128 bytes.
__device__ __forceinline__ void TransposeValues(std::uint8_t* vt,
                                                const int* keys,
                                                const std::uint8_t* kv,
                                                int tid) {
  for (int i = tid; i < (kAttnChunkKeys / 4) * (kAttnDim / 4); i += kThreads) {
    const int kb = i % (kAttnChunkKeys / 4);
    const int db = i / (kAttnChunkKeys / 4);
    std::uint32_t r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      r[j] = *reinterpret_cast<const std::uint32_t*>(
          kv + static_cast<std::size_t>(keys[4 * kb + j]) * kKvRowBytes +
          kAttnDim + 4 * db);
    const std::uint32_t lo01 = __builtin_amdgcn_perm(r[1], r[0], 0x05010400U);
    const std::uint32_t hi01 = __builtin_amdgcn_perm(r[1], r[0], 0x07030602U);
    const std::uint32_t lo23 = __builtin_amdgcn_perm(r[3], r[2], 0x05010400U);
    const std::uint32_t hi23 = __builtin_amdgcn_perm(r[3], r[2], 0x07030602U);
    std::uint8_t* out = vt + (4 * db) * kVtStride + 4 * kb;
    *reinterpret_cast<std::uint32_t*>(out) =
        __builtin_amdgcn_perm(lo23, lo01, 0x05040100U);
    *reinterpret_cast<std::uint32_t*>(out + kVtStride) =
        __builtin_amdgcn_perm(lo23, lo01, 0x07060302U);
    *reinterpret_cast<std::uint32_t*>(out + 2 * kVtStride) =
        __builtin_amdgcn_perm(hi23, hi01, 0x05040100U);
    *reinterpret_cast<std::uint32_t*>(out + 3 * kVtStride) =
        __builtin_amdgcn_perm(hi23, hi01, 0x07060302U);
  }
}

/// The logits of one key (row krow, scales) for heads 2i + lane / 16 in the
/// lanes of its column `col`: K widens exactly to BF16, one accumulator per
/// scale (dims 0-127 and 128-255); -inf for slots past the chunk's keys.
__device__ __forceinline__ void ChunkLogits(const std::uint16_t* qs,
                                            const std::uint8_t* krow,
                                            const float* scales, bool valid,
                                            int col, float logit[8]) {
  uint4 kc[kAttnDim / 16];
#pragma unroll
  for (int k = 0; k < kAttnDim / 16; ++k)
    kc[k] = *reinterpret_cast<const uint4*>(krow + k * 16);
  Accumulator s0{};
  Accumulator s1{};
#pragma unroll
  for (int k = 0; k < kAttnDim / 16; ++k) {
    const Fragment qa = Load16(qs + col * kQStride + k * 16);
    FragmentWords kb;
    WidenE4m3(kc[k], 127U, kb.w);
    if (k < kAttnDim / 32)
      s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qa, kb.v, s0);
    else
      s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qa, kb.v, s1);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i)
    logit[i] = valid ? __fmul_rn(__fadd_rn(__fmul_rn(s0[i], scales[0]),
                                           __fmul_rn(s1[i], scales[1])),
                                 1.0F / 16.0F)
                     : -INFINITY;
}

/// The maximum and the sum over the 16 lanes of a half wave (one head's
/// values for the wave's 16 keys).
__device__ __forceinline__ float MaxOver16(float v) {
#pragma unroll
  for (int offset = 1; offset < 16; offset <<= 1)
    v = fmaxf(v, __shfl_xor(v, offset, kWave));
  return v;
}

__device__ __forceinline__ float SumOver16(float v) {
#pragma unroll
  for (int offset = 1; offset < 16; offset <<= 1)
    v += __shfl_xor(v, offset, kWave);
  return v;
}

/// The weights of key slot `slot` for heads 2i + half times V's two scales,
/// as BF16 parts into ps [part][half of V's dims][head][key]: the rounded
/// value and the rounded remainder (16 significant bits; the reference keeps
/// FP32 weights).
__device__ __forceinline__ void StoreWeights(std::uint16_t* ps,
                                             const float p[8],
                                             const float* scales, int slot,
                                             int half) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int head = 2 * i + half;
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const float w = __fmul_rn(p[i], scales[2 + d]);
      const std::uint16_t high = F32ToBf16(w);
      ps[(d * kAttnHeads + head) * kPStride + slot] = high;
      ps[((2 + d) * kAttnHeads + head) * kPStride + slot] =
          F32ToBf16(__fsub_rn(w, Bf16ToF32(high)));
    }
  }
}

/// Wave w's output over the chunk, dims 32w..32w+31 (all in one half of V's
/// scales) for heads 2i + lane / 16: the weights' high and low parts each
/// into its own accumulator, o and o_low (zero on entry).
__device__ __forceinline__ void ChunkOutput(const std::uint16_t* ps,
                                            const std::uint8_t* vt, int wave,
                                            int col, Accumulator o[2],
                                            Accumulator o_low[2]) {
  const std::uint16_t* pw =
      ps + (wave / (kChunkWaves / 2)) * kAttnHeads * kPStride;
  const std::uint16_t* pw_low = pw + 2 * kAttnHeads * kPStride;
#pragma unroll
  for (int k = 0; k < kChunkWaves; ++k) {
    const Fragment pa = Load16(pw + col * kPStride + k * 16);
    const Fragment pa_low = Load16(pw_low + col * kPStride + k * 16);
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int dim = wave * 32 + tile * 16 + col;
      FragmentWords vb;
      WidenE4m3(*reinterpret_cast<const uint4*>(vt + dim * kVtStride + k * 16),
                127U, vb.w);
      o[tile] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pa, vb.v, o[tile]);
      o_low[tile] =
          __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pa_low, vb.v, o_low[tile]);
    }
  }
}

/// One block per (token, chunk of kAttnChunkKeys of its keys): the chunk's
/// logits for all heads (they share K and V), their maximum and sum per
/// head and the output weighted by exp(logit - maximum), on the matrix
/// cores. K and V widen exactly to BF16 (power-of-two scales); the weights
/// times V's scale run as two BF16 parts. A token's chunks depend only on
/// its keys, so its numbers do not depend on the pass that carries it.
__global__ __launch_bounds__(kThreads) void AttentionChunkKernel(
    AttentionArgs a) {
  __shared__ __attribute__((aligned(16)))
  std::uint16_t qs[kAttnHeads * kQStride];
  __shared__ __attribute__((aligned(16)))
  std::uint8_t vt[kAttnDim * kVtStride];  // V transposed: [dim][key]
  // [part][half of V's dims][head][key]: the weights' high and low parts.
  __shared__ __attribute__((aligned(16)))
  std::uint16_t ps[4 * kAttnHeads * kPStride];
  __shared__ int keys[kAttnChunkKeys];
  __shared__ float wave_max[kChunkWaves][kAttnHeads];
  __shared__ float wave_sum[kChunkWaves][kAttnHeads];
  const int t = blockIdx.x;
  const int chunk = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  const int length = a.position + t + 1;
  const bool all = length <= a.top_k;
  const int count = all ? length : a.top_k;
  const int first = chunk * kAttnChunkKeys;
  if (first >= count)
    return;
  const int n = min(kAttnChunkKeys, count - first);
  const std::int32_t* sel = a.selection + static_cast<std::size_t>(t) * a.top_k;
  LoadQuery(qs, a.qkv + static_cast<std::size_t>(t) * kAttnQkv, tid);
  // Slots past the chunk's keys repeat its first key; their weights are 0.
  if (tid < kAttnChunkKeys) {
    const int i = tid < n ? tid : 0;
    keys[tid] = all ? first + i : sel[first + i];
  }
  __syncthreads();
  TransposeValues(vt, keys, a.cache.kv, tid);

  // Logits: wave w takes keys 16w..16w+15 (lane % 16), all heads.
  const int col = lane % 16;
  const int half = lane / 16;
  const int slot = wave * 16 + col;
  const bool valid = slot < n;
  const std::size_t s = static_cast<std::size_t>(keys[slot]);
  const float* scales = a.cache.kv_scales + s * kKvRowScales;
  float logit[8];
  ChunkLogits(qs, a.cache.kv + s * kKvRowBytes, scales, valid, col, logit);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float m = MaxOver16(logit[i]);
    if (col == 0)
      wave_max[wave][2 * i + half] = m;
  }
  __syncthreads();
  float p[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = wave_max[0][2 * i + half];
    for (int w = 1; w < kChunkWaves; ++w)
      v = fmaxf(v, wave_max[w][2 * i + half]);
    p[i] = valid ? expf(logit[i] - v) : 0.0F;
    const float sum = SumOver16(p[i]);
    if (col == 0)
      wave_sum[wave][2 * i + half] = sum;
  }
  StoreWeights(ps, p, scales, slot, half);
  __syncthreads();

  Accumulator o[2] = {};
  Accumulator o_low[2] = {};
  ChunkOutput(ps, vt, wave, col, o, o_low);
  float* part =
      a.partials +
      (static_cast<std::size_t>(t) * gridDim.y + chunk) * kAttnPartialFloats;
  if (tid < kAttnHeads) {
    float z = wave_sum[0][tid];
    for (int w = 1; w < kChunkWaves; ++w)
      z = __fadd_rn(z, wave_sum[w][tid]);
    float mx = wave_max[0][tid];
    for (int w = 1; w < kChunkWaves; ++w)
      mx = fmaxf(mx, wave_max[w][tid]);
    part[tid] = mx;
    part[kAttnHeads + tid] = z;
  }
#pragma unroll
  for (int tile = 0; tile < 2; ++tile) {
    const int dim = wave * 32 + tile * 16 + col;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      part[2 * kAttnHeads + (2 * i + half) * kAttnDim + dim] =
          __fadd_rn(o[tile][i], o_low[tile][i]);
  }
}

/// Prefill values: thread (wave w, lane l) loads keys 4l..4l+3 of a chunk,
/// 16 bytes each, at dims 16w.. and 16(w + 8)..; they go to LDS transposed
/// later (StoreValues), so the loads overlap the logits.
__device__ __forceinline__ void LoadValues(const std::uint8_t* kv,
                                           const int key[4], int wave,
                                           uint4 r[2][4]) {
#pragma unroll
  for (int it = 0; it < 2; ++it) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      r[it][j] = *reinterpret_cast<const uint4*>(
          kv + static_cast<std::size_t>(key[j]) * kKvRowBytes + kAttnDim +
          16 * (wave + 8 * it));
  }
}

/// LoadValues' bytes into vt [dim][key] in blocks of 4 keys x 4 dims; a
/// wave's lanes fill consecutive words of each row.
__device__ __forceinline__ void StoreValues(std::uint8_t* vt,
                                            const uint4 r[2][4], int wave,
                                            int lane) {
#pragma unroll
  for (int it = 0; it < 2; ++it) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const auto word = [&](int j) {
        const uint4& v = r[it][j];
        return g == 0 ? v.x : g == 1 ? v.y : g == 2 ? v.z : v.w;
      };
      const std::uint32_t lo01 =
          __builtin_amdgcn_perm(word(1), word(0), 0x05010400U);
      const std::uint32_t hi01 =
          __builtin_amdgcn_perm(word(1), word(0), 0x07030602U);
      const std::uint32_t lo23 =
          __builtin_amdgcn_perm(word(3), word(2), 0x05010400U);
      const std::uint32_t hi23 =
          __builtin_amdgcn_perm(word(3), word(2), 0x07030602U);
      std::uint8_t* out =
          vt + (16 * (wave + 8 * it) + 4 * g) * kVtStride + 4 * lane;
      *reinterpret_cast<std::uint32_t*>(out) =
          __builtin_amdgcn_perm(lo23, lo01, 0x05040100U);
      *reinterpret_cast<std::uint32_t*>(out + kVtStride) =
          __builtin_amdgcn_perm(lo23, lo01, 0x07060302U);
      *reinterpret_cast<std::uint32_t*>(out + 2 * kVtStride) =
          __builtin_amdgcn_perm(hi23, hi01, 0x05040100U);
      *reinterpret_cast<std::uint32_t*>(out + 3 * kVtStride) =
          __builtin_amdgcn_perm(hi23, hi01, 0x07060302U);
    }
  }
}

/// The query of token t as FP16 into qs, times 2^-shift; returns shift: 0
/// unless a magnitude reaches 2^15, then the least that brings every one
/// below it. BF16 values convert exactly from 2^-17 up (8 significant bits);
/// smaller ones round to FP16's subnormal step 2^-24.
__device__ __forceinline__ int LoadQueryHalf(std::uint16_t* qs,
                                             const std::uint16_t* q, int tid,
                                             int lane, int wave,
                                             std::uint32_t* wave_bits) {
  uint4 v[2];
  std::uint32_t mag = 0;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int i = tid + it * kThreads;
    v[it] = *reinterpret_cast<const uint4*>(q + (i / (kAttnDim / 8)) * kAttnDim +
                                            (i % (kAttnDim / 8)) * 8);
    const std::uint32_t words[4] = {v[it].x, v[it].y, v[it].z, v[it].w};
#pragma unroll
    for (int j = 0; j < 4; ++j)
      mag = max(mag, max(words[j] & 0x7FFFU, (words[j] >> 16) & 0x7FFFU));
  }
#pragma unroll
  for (int offset = 1; offset < kWave; offset <<= 1)
    mag = max(mag, static_cast<std::uint32_t>(
                       __shfl_xor(static_cast<int>(mag), offset, kWave)));
  if (lane == 0)
    wave_bits[wave] = mag;
  __syncthreads();
  for (int w = 0; w < kChunkWaves; ++w)
    mag = max(mag, wave_bits[w]);
  const int shift = max(0, static_cast<int>(mag >> 7) - 127 - 14);
  const float down =
      __uint_as_float(static_cast<std::uint32_t>(127 - shift) << 23);
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int i = tid + it * kThreads;
    const std::uint32_t words[4] = {v[it].x, v[it].y, v[it].z, v[it].w};
    std::uint32_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const HalfPair pair = {
          static_cast<_Float16>(__uint_as_float(words[j] << 16) * down),
          static_cast<_Float16>(__uint_as_float(words[j] & 0xFFFF0000U) *
                                down)};
      h[j] = __builtin_bit_cast(std::uint32_t, pair);
    }
    *reinterpret_cast<uint4*>(qs + (i / (kAttnDim / 8)) * kQStride +
                              (i % (kAttnDim / 8)) * 8) =
        uint4{h[0], h[1], h[2], h[3]};
  }
  return shift;
}

/// FP16 logits of one key (its K row kc) for heads 2i + lane / 16 in the
/// lanes of its column `col`: K as 2^-8 times its codes (E4m3AsHalf), one
/// accumulator per scale, the sum times `up` = 2^(4 + shift) (the softmax
/// scale 1/16, K's 2^8 and Q's 2^shift); -inf for slots past the keys.
__device__ __forceinline__ void KeyLogitsHalf(const std::uint16_t* qs,
                                              const uint4 kc[kAttnDim / 16],
                                              const float* scales, float up,
                                              bool valid, int col,
                                              float logit[8]) {
  Accumulator s0{};
  Accumulator s1{};
#pragma unroll
  for (int k = 0; k < kAttnDim / 16; ++k) {
    const Half16 qa =
        __builtin_bit_cast(Half16, Load16(qs + col * kQStride + k * 16));
    FragmentWords kb;
    E4m3AsHalf(kc[k], kb.w);
    if (k < kAttnDim / 32)
      s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          qa, __builtin_bit_cast(Half16, kb.v), s0);
    else
      s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          qa, __builtin_bit_cast(Half16, kb.v), s1);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i)
    logit[i] = valid ? __fmul_rn(__fadd_rn(__fmul_rn(s0[i], scales[0]),
                                           __fmul_rn(s1[i], scales[1])),
                                 up)
                     : -INFINITY;
}

/// Wave w's FP16 output over a chunk, dims 32w..32w+31 (all in one half of
/// V's scales) for heads 2i + lane / 16, V as 2^-8 times its codes.
__device__ __forceinline__ void ChunkOutputHalf(const std::uint16_t* ps,
                                                const std::uint8_t* vt,
                                                int wave, int col,
                                                Accumulator o[2]) {
  const std::uint16_t* pw =
      ps + (wave / (kChunkWaves / 2)) * kAttnHeads * kPStride;
#pragma unroll
  for (int k = 0; k < kChunkWaves; ++k) {
    const Half16 pa =
        __builtin_bit_cast(Half16, Load16(pw + col * kPStride + k * 16));
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int dim = wave * 32 + tile * 16 + col;
      FragmentWords vb;
      E4m3AsHalf(*reinterpret_cast<const uint4*>(vt + dim * kVtStride + k * 16),
                 vb.w);
      o[tile] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          pa, __builtin_bit_cast(Half16, vb.v), o[tile]);
    }
  }
}

/// Rows of a pass of more than kMaxPassTokens tokens (prefill): one block per
/// token over its chunks of kAttnChunkKeys keys in order, with a running
/// maximum m and sum per head (online softmax) in place of partials and a
/// combining pass. The products run in FP16, exactly for K and V (2^-8 times
/// their codes) and Q (scaled by 2^-shift, LoadQueryHalf); a key's weight
/// exp(logit - m) times its V scale over the chunk's largest one, sV / M
/// (a power of two of at most 1), rounds once to FP16: 11 significant bits
/// where the reference rounds p * sV to BF16 (8). The chunk's output times
/// 2^8 M joins the output so far scaled by exp(m_before - m), in FP32. Key
/// and value rows load before the logits (the next chunk's key indices too)
/// and the values go to LDS after them; slots past the token's keys take its
/// last key with weight 0. A token's numbers depend only on its keys, so
/// they do not depend on the pass either (passes of up to kMaxPassTokens
/// tokens, decoding and verification, take the chunk kernel).
__global__ __launch_bounds__(kThreads) void AttentionPrefillKernel(
    AttentionArgs a) {
  __shared__ __attribute__((aligned(16)))
  std::uint16_t qs[kAttnHeads * kQStride];
  __shared__ __attribute__((aligned(16)))
  std::uint8_t vt[kAttnDim * kVtStride];
  // [half of V's dims][head][key]: the weights times sV / M as FP16.
  __shared__ __attribute__((aligned(16)))
  std::uint16_t ps[2 * kAttnHeads * kPStride];
  __shared__ float wave_max[kChunkWaves][kAttnHeads];
  __shared__ float wave_sum[kChunkWaves][kAttnHeads];
  __shared__ float wave_scale[kChunkWaves][2];
  __shared__ std::uint32_t wave_bits[kChunkWaves];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  const int col = lane % 16;
  const int half = lane / 16;
  const int slot = wave * 16 + col;
  const int length = a.position + t + 1;
  const bool all = length <= a.top_k;
  const int count = all ? length : a.top_k;
  const std::int32_t* sel = a.selection + static_cast<std::size_t>(t) * a.top_k;
  const auto key_at = [&](int j) {
    j = min(j, count - 1);
    return all ? j : sel[j];
  };
  // The lane's key for the logits and its 4 value rows, of the chunk at hand.
  int logit_key = key_at(slot);
  int value_key[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    value_key[j] = key_at(4 * lane + j);
  const int shift =
      LoadQueryHalf(qs, a.qkv + static_cast<std::size_t>(t) * kAttnQkv, tid,
                    lane, wave, wave_bits);
  const float up = __uint_as_float(static_cast<std::uint32_t>(131 + shift)
                                   << 23);
  // The lane's heads 2i + half; thread h < kAttnHeads also keeps head h's
  // maximum and sum.
  float run_max[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    run_max[i] = -INFINITY;
  float head_max = -INFINITY;
  float head_corr = 0.0F;
  float head_sum = 0.0F;
  Accumulator acc[2] = {};
  __syncthreads();
  for (int first = 0; first < count; first += kAttnChunkKeys) {
    const int n = min(kAttnChunkKeys, count - first);
    const bool valid = slot < n;
    const std::size_t s = static_cast<std::size_t>(logit_key);
    const std::uint8_t* krow = a.cache.kv + s * kKvRowBytes;
    uint4 kc[kAttnDim / 16];
#pragma unroll
    for (int k = 0; k < kAttnDim / 16; ++k)
      kc[k] = *reinterpret_cast<const uint4*>(krow + k * 16);
    uint4 vr[2][4];
    LoadValues(a.cache.kv, value_key, wave, vr);
    const float4 scale4 =
        *reinterpret_cast<const float4*>(a.cache.kv_scales + s * kKvRowScales);
    const float scales[4] = {scale4.x, scale4.y, scale4.z, scale4.w};
    const int next = first + kAttnChunkKeys;
    if (next < count) {
      logit_key = key_at(next + slot);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        value_key[j] = key_at(next + 4 * lane + j);
    }
    float logit[8];
    KeyLogitsHalf(qs, kc, scales, up, valid, col, logit);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float m = MaxOver16(logit[i]);
      if (col == 0)
        wave_max[wave][2 * i + half] = m;
    }
    // Slots past the keys repeat the last key, whose scales count anyway.
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const float m = MaxOver16(scales[2 + d]);
      if (lane == 0)
        wave_scale[wave][d] = m;
    }
    __syncthreads();
    float largest[2];
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      largest[d] = wave_scale[0][d];
      for (int w = 1; w < kChunkWaves; ++w)
        largest[d] = fmaxf(largest[d], wave_scale[w][d]);
    }
    float corr[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int head = 2 * i + half;
      float v = run_max[i];
      for (int w = 0; w < kChunkWaves; ++w)
        v = fmaxf(v, wave_max[w][head]);
      corr[i] = expf(run_max[i] - v);
      run_max[i] = v;
      const float p = valid ? expf(logit[i] - v) : 0.0F;
      const float sum = SumOver16(p);
      if (col == 0)
        wave_sum[wave][head] = sum;
#pragma unroll
      for (int d = 0; d < 2; ++d)
        ps[(d * kAttnHeads + head) * kPStride + slot] = __builtin_bit_cast(
            std::uint16_t,
            static_cast<_Float16>(
                __fmul_rn(p, __fdiv_rn(scales[2 + d], largest[d]))));
    }
    if (tid < kAttnHeads) {
      float v = head_max;
      for (int w = 0; w < kChunkWaves; ++w)
        v = fmaxf(v, wave_max[w][tid]);
      head_corr = expf(head_max - v);
      head_max = v;
    }
    StoreValues(vt, vr, wave, lane);
    __syncthreads();
    if (tid < kAttnHeads) {
      float z = wave_sum[0][tid];
      for (int w = 1; w < kChunkWaves; ++w)
        z = __fadd_rn(z, wave_sum[w][tid]);
      head_sum = __fadd_rn(__fmul_rn(head_sum, head_corr), z);
    }
    Accumulator o[2] = {};
    ChunkOutputHalf(ps, vt, wave, col, o);
    const float back = __fmul_rn(largest[wave / (kChunkWaves / 2)], 256.0F);
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc[tile][i] = __fadd_rn(__fmul_rn(acc[tile][i], corr[i]),
                                 __fmul_rn(o[tile][i], back));
    }
  }
  if (tid < kAttnHeads)
    wave_sum[0][tid] = head_sum;
  __syncthreads();
  std::uint16_t* out =
      a.out + static_cast<std::size_t>(t) * kAttnHeads * kAttnDim;
#pragma unroll
  for (int tile = 0; tile < 2; ++tile) {
    const int dim = wave * 32 + tile * 16 + col;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int head = 2 * i + half;
      out[head * kAttnDim + dim] =
          F32ToBf16(__fdiv_rn(acc[tile][i], wave_sum[0][head]));
    }
  }
}

/// out[t][h][d] = sum_c o_c exp(m_c - m) / sum_c z_c exp(m_c - m) over the
/// token's chunks in order, thread d per dimension.
__global__ __launch_bounds__(kThreads) void AttentionCombineKernel(
    AttentionArgs a) {
  const int t = blockIdx.x;
  const int d = threadIdx.x;
  const int count = min(a.position + t + 1, a.top_k);
  const int chunks = (count + kAttnChunkKeys - 1) / kAttnChunkKeys;
  const float* base = a.partials + static_cast<std::size_t>(t) *
                                       AttentionChunks(a.top_k) *
                                       kAttnPartialFloats;
  for (int h = 0; h < kAttnHeads; ++h) {
    float m = -INFINITY;
    for (int c = 0; c < chunks; ++c)
      m = fmaxf(m, base[c * kAttnPartialFloats + h]);
    float z = 0.0F;
    float o = 0.0F;
    for (int c = 0; c < chunks; ++c) {
      const float* part = base + c * kAttnPartialFloats;
      const float f = expf(part[h] - m);
      z = __fadd_rn(z, __fmul_rn(part[kAttnHeads + h], f));
      o = __fadd_rn(o, __fmul_rn(part[2 * kAttnHeads + h * kAttnDim + d], f));
    }
    a.out[static_cast<std::size_t>(t) * kAttnHeads * kAttnDim + h * kAttnDim +
          d] = F32ToBf16(__fdiv_rn(o, z));
  }
}

// ----------------------------------------------------------------------- MoE

/// Experts a router row may have: 16 per lane of the row's wave.
constexpr int kRouterPerLane = 16;

/// One wave per row, lane l holding experts l, l + 32, ...: per round the
/// largest key (ties to the lower expert) among the lane's own, then over
/// the wave; lane j keeps round j's expert. The gates divide by the chosen
/// scores' sum in round order.
__global__ __launch_bounds__(kThreads) void RouterTopKKernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int experts, int top_k, float scale, std::int32_t* ids, float* gates,
    int rows) {
  const int lane = threadIdx.x % kWave;
  const int t = blockIdx.x * (kThreads / kWave) + threadIdx.x / kWave;
  if (t >= rows)
    return;
  float p[kRouterPerLane];
  float key[kRouterPerLane];
#pragma unroll
  for (int j = 0; j < kRouterPerLane; ++j) {
    const int e = lane + kWave * j;
    p[j] = 0.0F;
    key[j] = -INFINITY;
    if (e < experts) {
      const float zz = logits[static_cast<std::size_t>(t) * experts + e];
      p[j] = __fdiv_rn(1.0F, __fadd_rn(1.0F, expf(-zz)));
      key[j] = __fadd_rn(p[j], bias[e]);
      if (key[j] != key[j])
        key[j] = INFINITY;
    }
  }
  float chosen_p = 0.0F;
  int chosen = 0;
  for (int round = 0; round < top_k; ++round) {
    float k = -INFINITY;
    int id = 0x7FFFFFFF;
#pragma unroll
    for (int j = 0; j < kRouterPerLane; ++j) {
      if (key[j] > k) {
        k = key[j];
        id = lane + kWave * j;
      }
    }
#pragma unroll
    for (int offset = kWave / 2; offset > 0; offset >>= 1) {
      const float ok = __shfl_xor(k, offset, kWave);
      const int oid = __shfl_xor(id, offset, kWave);
      if (ok > k || (ok == k && oid < id)) {
        k = ok;
        id = oid;
      }
    }
    float mine = 0.0F;
#pragma unroll
    for (int j = 0; j < kRouterPerLane; ++j) {
      if (lane + kWave * j == id) {
        mine = p[j];
        key[j] = -INFINITY;
      }
    }
    const float won = __shfl(mine, id % kWave, kWave);
    if (lane == round) {
      chosen_p = won;
      chosen = id;
    }
  }
  float sum = 0.0F;
  for (int j = 0; j < top_k; ++j)
    sum = __fadd_rn(sum, __shfl(chosen_p, j, kWave));
  if (lane < top_k) {
    ids[static_cast<std::size_t>(t) * top_k + lane] = chosen;
    gates[static_cast<std::size_t>(t) * top_k + lane] =
        __fmul_rn(__fdiv_rn(chosen_p, sum), scale);
  }
}

__global__ __launch_bounds__(kThreads) void SumSlotsKernel(
    const std::uint16_t* __restrict__ parts, int slots, int width,
    std::uint16_t* out) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= width)
    return;
  const std::uint16_t* p = parts + static_cast<std::size_t>(t) * slots * width;
  float sum = 0.0F;
  for (int j = 0; j < slots; ++j)
    sum = __fadd_rn(sum, Bf16ToF32(p[j * width + i]));
  out[static_cast<std::size_t>(t) * width + i] = F32ToBf16(sum);
}

int Blocks(int n, int per) { return (n + per - 1) / per; }

}  // namespace

hipError_t EmbedStreams(const DenseMatrix& table, const std::int32_t* tokens,
                        std::uint16_t* streams, int rows, hipStream_t stream) {
  if (rows <= 0)
    return hipSuccess;
  if (table.format == WeightFormat::kQ8_0)
    EmbedStreamsKernel<true>
        <<<rows, kThreads, 0, stream>>>(table, tokens, streams);
  else if (table.format == WeightFormat::kBf16)
    EmbedStreamsKernel<false>
        <<<rows, kThreads, 0, stream>>>(table, tokens, streams);
  else
    return hipErrorInvalidValue;
  return hipGetLastError();
}

hipError_t ReplaceStreamRows(const std::uint16_t* rows, std::uint16_t* streams,
                             int count, int hidden, hipStream_t stream) {
  if (count <= 0)
    return hipSuccess;
  ReplaceStreamRowsKernel<<<count, kThreads, 0, stream>>>(rows, streams,
                                                          hidden);
  return hipGetLastError();
}

hipError_t ReadNorm(const std::uint16_t* streams, const ConnectionFactors& f,
                    const float* weight, std::uint16_t* out, int rows,
                    int hidden, float eps, hipStream_t stream) {
  if (hidden > kMaxWidth || hidden % 4 != 0)
    return hipErrorInvalidValue;
  ReadNormKernel<<<rows, kThreads, 0, stream>>>(streams, f, weight, out,
                                                hidden, eps);
  return hipGetLastError();
}

hipError_t WriteStreams(std::uint16_t* streams, const std::uint16_t* u1,
                        const std::uint16_t* u2, const ConnectionFactors& f,
                        int rows, int hidden, hipStream_t stream) {
  if (hidden % 4 != 0)
    return hipErrorInvalidValue;
  WriteStreamsKernel<<<dim3(Blocks(hidden, 4 * kThreads), rows), kThreads, 0,
                       stream>>>(streams, u1, u2, f, hidden);
  return hipGetLastError();
}

hipError_t RmsNormB(const std::uint16_t* x, const float* weight,
                    std::uint16_t* out, int rows, int width, float eps,
                    hipStream_t stream) {
  return RmsNormB(x, width, weight, out, width, rows, width, eps, stream);
}

hipError_t RmsNormB(const std::uint16_t* x, int x_stride, const float* weight,
                    std::uint16_t* out, int out_stride, int rows, int width,
                    float eps, hipStream_t stream) {
  if (rows <= 0)
    return hipSuccess;
  RmsNormBKernel<<<rows, kThreads, 0, stream>>>(x, x_stride, weight, out,
                                                out_stride, width, eps);
  return hipGetLastError();
}

hipError_t AddRmsNormB(const std::uint16_t* a, const std::uint16_t* b,
                       const std::uint16_t* residual, const float* weight,
                       std::uint16_t* residual_out, std::uint16_t* out,
                       int rows, int width, float eps, hipStream_t stream) {
  if (width > kMaxWidth)
    return hipErrorInvalidValue;
  if (rows <= 0)
    return hipSuccess;
  AddRmsNormBKernel<<<rows, kThreads, 0, stream>>>(
      a, b, residual, weight, residual_out, out, width, eps);
  return hipGetLastError();
}

hipError_t EmbedRows(const DenseMatrix& table, const std::int32_t* tokens,
                     std::uint16_t* out, int out_stride, int rows,
                     hipStream_t stream) {
  if (rows <= 0)
    return hipSuccess;
  if (table.format == WeightFormat::kQ8_0)
    EmbedRowsKernel<true>
        <<<rows, kThreads, 0, stream>>>(table, tokens, out, out_stride);
  else if (table.format == WeightFormat::kBf16)
    EmbedRowsKernel<false>
        <<<rows, kThreads, 0, stream>>>(table, tokens, out, out_stride);
  else
    return hipErrorInvalidValue;
  return hipGetLastError();
}

hipError_t Argmax(const float* values, int rows, int width, std::int32_t* out,
                  float* prob, hipStream_t stream) {
  if (rows <= 0)
    return hipSuccess;
  ArgmaxKernel<<<rows, kArgmaxThreads, 0, stream>>>(values, width, out, prob);
  return hipGetLastError();
}

hipError_t LayerNorm(const std::uint16_t* x, const float* weight,
                     const float* bias, std::uint16_t* out, int rows, int width,
                     float eps, hipStream_t stream) {
  LayerNormKernel<<<rows, kThreads, 0, stream>>>(x, weight, bias, out, width,
                                                 eps);
  return hipGetLastError();
}

namespace {

/// Whether the captures fit the pass: a prefill pass's, ascending, inside.
bool ValidCaptures(const GdpArgs& args) {
  const GdpCaptures& cap = args.captures;
  if (cap.count == 0)
    return true;
  if (!args.prefill || cap.count < 0 || cap.count > kMaxGdpCaptures)
    return false;
  for (int i = 0; i < cap.count; ++i)
    if (cap.rows[i] <= (i > 0 ? cap.rows[i - 1] : 0) ||
        cap.rows[i] >= args.tokens || cap.conv[i] == nullptr ||
        cap.state[i] == nullptr)
      return false;
  return true;
}

}  // namespace

hipError_t GdpConv(const GdpArgs& args, hipStream_t stream) {
  if (!ValidCaptures(args))
    return hipErrorInvalidValue;
  if (args.captures.count > 0)
    GdpConvCaptureKernel<<<dim3(Blocks(kGdpChannels, kThreads),
                                args.captures.count),
                           kThreads, 0, stream>>>(args.proj, args.conv_state,
                                                  args.captures);
  if (args.tokens >= kGdpConvGroup && args.conv_snapshots == nullptr) {
    GdpConvTokensKernel<<<dim3(Blocks(kGdpChannels, kThreads),
                               Blocks(args.tokens, kGdpConvGroup)),
                          kThreads, 0, stream>>>(
        args.proj, args.conv_weight, args.conv_state, args.conv_out,
        args.tokens);
    GdpConvWindowKernel<<<Blocks(kGdpChannels, kThreads), kThreads, 0,
                          stream>>>(args.proj, args.conv_state, args.tokens);
    return hipGetLastError();
  }
  GdpConvKernel<<<Blocks(kGdpChannels, kThreads), kThreads, 0, stream>>>(
      args.proj, args.conv_weight, args.conv_state, args.conv_out,
      args.conv_snapshots, args.tokens);
  return hipGetLastError();
}

hipError_t GdpRecurrence(const GdpArgs& args, hipStream_t stream) {
  if (args.prep == nullptr && args.tokens > 0)
    return hipErrorInvalidValue;
  if (args.prefill) {
    if (args.state_snapshots != nullptr)
      return hipErrorInvalidValue;
    if (args.tokens <= 0)
      return hipSuccess;
    if (!ValidCaptures(args))
      return hipErrorInvalidValue;
    GdpPrepKernel<<<args.tokens, kThreads, 0, stream>>>(args);
    // The scan in segments that end at the checkpoints: the state between
    // two is what a pass ending there leaves (the same steps, in FP32).
    const GdpCaptures& cap = args.captures;
    int first = 0;
    for (int i = 0; i <= cap.count; ++i) {
      const int end = i < cap.count ? cap.rows[i] : args.tokens;
      const auto f = static_cast<std::size_t>(first);
      GdpScanKernel<<<dim3(kGdpHeads, kGdpValueDim / kScanRows), kWave, 0,
                      stream>>>(args.conv_out + f * kGdpChannels,
                                args.prep + f * kGdpHeads * kGdpPrepFloats,
                                args.state, args.out + f * kGdpOut,
                                end - first);
      if (i < cap.count) {
        const hipError_t e = hipMemcpyAsync(
            cap.state[i], args.state, sizeof(float) * kGdpStateFloats,
            hipMemcpyDeviceToDevice, stream);
        if (e != hipSuccess)
          return e;
      }
      first = end;
    }
    GdpGateNormKernel<<<args.tokens, kThreads, 0, stream>>>(args);
  } else {
    GdpRecurrenceKernel<<<kGdpHeads, kThreads, 0, stream>>>(args);
  }
  return hipGetLastError();
}

hipError_t AttentionAppend(const AttentionArgs& args, hipStream_t stream) {
  AttentionAppendKernel<<<args.tokens, 128, 0, stream>>>(args);
  return hipGetLastError();
}

namespace {

/// The scores of a pass: prefill passes on the matrix cores, decode and
/// verify passes in FP32 FMA chains with a tile for their few queries (a
/// larger one would compute the others' products for nothing).
void IndexScores(const AttentionArgs& args, int longest, hipStream_t stream) {
  if (args.prefill) {
    IndexScoresWmmaKernel<kScoreQueryTiles>
        <<<dim3(Blocks(longest, kScoreBlockKeys),
                Blocks(args.tokens, 16 * kScoreQueryTiles)),
           kScoreWaves * kWave, 0, stream>>>(args);
    return;
  }
  const auto scores = [&]<int kTile, int kKeys>() {
    IndexScoresKernel<kTile, kKeys>
        <<<dim3(Blocks(longest, kThreads * kKeys), Blocks(args.tokens, kTile)),
           kThreads, 0, stream>>>(args);
  };
  if (args.tokens == 1)
    scores.template operator()<1, 1>();
  else if (args.tokens <= 4)
    scores.template operator()<4, 1>();
  else if (args.tokens <= 8)
    scores.template operator()<8, 1>();
  else
    scores.template operator()<8, 2>();
}

}  // namespace

hipError_t AttentionSelect(const AttentionArgs& args, hipStream_t stream) {
  const int longest = args.position + args.tokens;
  if (longest <= args.top_k)
    return hipSuccess;
  if (args.score_stride < longest)
    return hipErrorInvalidValue;
  IndexQueryKernel<<<args.tokens, 128, 0, stream>>>(args);
  IndexScores(args, longest, stream);
  // Radix -> list, 2048 rows: 6.7 -> 1.9 ms at 31.5K positions, 25.7 ->
  // 6.9 ms at 129K; one row at 131K: 0.28 -> 0.035 ms.
  return AttentionTopK(args,
                       args.top_k <= kTopKListMaxK && longest < (1 << 24)
                           ? TopKKind::kList
                           : TopKKind::kRadix,
                       stream);
}

hipError_t AttentionScores(const AttentionArgs& args, hipStream_t stream) {
  const int longest = args.position + args.tokens;
  if (longest <= args.top_k)
    return hipSuccess;
  if (args.score_stride < longest)
    return hipErrorInvalidValue;
  IndexScores(args, longest, stream);
  return hipGetLastError();
}

hipError_t AttentionTopK(const AttentionArgs& args, TopKKind kind,
                         hipStream_t stream) {
  const int longest = args.position + args.tokens;
  if (longest <= args.top_k)
    return hipSuccess;
  if (args.score_stride < longest)
    return hipErrorInvalidValue;
  switch (kind) {
    case TopKKind::kRadix:
      TopKKernel<<<args.tokens, kTopKThreads, 0, stream>>>(args);
      break;
    case TopKKind::kList:
      if (args.top_k > kTopKListMaxK || longest >= (1 << 24))
        return hipErrorInvalidValue;
      TopKListKernel<<<args.tokens, kTopKThreads, 0, stream>>>(args);
      break;
  }
  return hipGetLastError();
}

hipError_t AttentionRows(const AttentionArgs& args, hipStream_t stream) {
  if (args.tokens <= 0 || args.top_k <= 0)
    return hipErrorInvalidValue;
  if (args.prefill) {
    AttentionPrefillKernel<<<args.tokens, kThreads, 0, stream>>>(args);
    return hipGetLastError();
  }
  if (args.partials == nullptr)
    return hipErrorInvalidValue;
  AttentionChunkKernel<<<dim3(args.tokens, AttentionChunks(args.top_k)),
                         kThreads, 0, stream>>>(args);
  AttentionCombineKernel<<<args.tokens, kThreads, 0, stream>>>(args);
  return hipGetLastError();
}

hipError_t RouterTopK(const float* logits, const float* bias, int experts,
                      int top_k, float scale, std::int32_t* ids, float* gates,
                      int rows, hipStream_t stream) {
  if (experts > kRouterPerLane * kWave || top_k > kWave)
    return hipErrorInvalidValue;
  if (rows <= 0)
    return hipSuccess;
  RouterTopKKernel<<<Blocks(rows, kThreads / kWave), kThreads, 0, stream>>>(
      logits, bias, experts, top_k, scale, ids, gates, rows);
  return hipGetLastError();
}

hipError_t SumSlots(const std::uint16_t* parts, int slots, int width,
                    std::uint16_t* out, int rows, hipStream_t stream) {
  SumSlotsKernel<<<dim3(Blocks(width, kThreads), rows), kThreads, 0, stream>>>(
      parts, slots, width, out);
  return hipGetLastError();
}

}  // namespace gufo::models::mistral5::rocm
