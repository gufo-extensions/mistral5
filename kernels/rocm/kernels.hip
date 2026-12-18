#include "kernels/rocm/kernels.hpp"

#include <cstddef>
#include <cstdint>

#include "kernels/rocm/common.hip.hpp"

namespace gufo::models::mistral5::rocm {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxWidth = 4096;  ///< Widest row a norm kernel takes.

// ------------------------------------------------------------ wide residual

__global__ __launch_bounds__(kThreads) void EmbedStreamsKernel(
    const std::uint16_t* __restrict__ table, const std::int32_t* tokens,
    std::uint16_t* streams, int hidden) {
  const int t = blockIdx.x;
  const std::uint16_t* row =
      table + static_cast<std::size_t>(tokens[t]) * hidden;
  std::uint16_t* out = streams + static_cast<std::size_t>(t) * 3 * hidden;
  for (int h = threadIdx.x; h < hidden; h += kThreads) {
    const std::uint16_t v = row[h];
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

__global__ __launch_bounds__(kThreads) void ReadNormKernel(
    const std::uint16_t* __restrict__ streams, ConnectionFactors f,
    const float* __restrict__ weight, std::uint16_t* out, int hidden,
    float eps) {
  __shared__ float x[kMaxWidth];
  __shared__ float scratch[kThreads / kWave];
  const int t = blockIdx.x;
  const std::uint16_t* s = streams + static_cast<std::size_t>(t) * 3 * hidden;
  float ss = 0.0F;
  for (int h = threadIdx.x; h < hidden; h += kThreads) {
    float mix = __fmul_rn(f.read[0], Bf16ToF32(s[h]));
    mix = __fadd_rn(mix, __fmul_rn(f.read[1], Bf16ToF32(s[hidden + h])));
    mix = __fadd_rn(mix, __fmul_rn(f.read[2], Bf16ToF32(s[2 * hidden + h])));
    const float v = RoundBf16(mix);
    x[h] = v;
    ss = fmaf(v, v, ss);
  }
  const float total = BlockSum(ss, scratch, kThreads);
  const float var = __fdiv_rn(total, static_cast<float>(hidden));
  const float inv = __fdiv_rn(1.0F, sqrtf(__fadd_rn(var, eps)));
  std::uint16_t* o = out + static_cast<std::size_t>(t) * hidden;
  for (int h = threadIdx.x; h < hidden; h += kThreads)
    o[h] = F32ToBf16(__fmul_rn(__fmul_rn(x[h], inv), weight[h]));
}

__global__ __launch_bounds__(kThreads) void WriteStreamsKernel(
    std::uint16_t* streams, const std::uint16_t* __restrict__ u1,
    const std::uint16_t* __restrict__ u2, ConnectionFactors f, int hidden) {
  const int t = blockIdx.y;
  const int h = blockIdx.x * kThreads + threadIdx.x;
  if (h >= hidden)
    return;
  const std::size_t row = static_cast<std::size_t>(t) * hidden + h;
  float u = Bf16ToF32(u1[row]);
  if (u2 != nullptr)
    u = __fadd_rn(u, Bf16ToF32(u2[row]));
  std::uint16_t* s = streams + static_cast<std::size_t>(t) * 3 * hidden + h;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const float old = Bf16ToF32(s[k * hidden]);
    s[k * hidden] =
        F32ToBf16(__fadd_rn(__fmul_rn(old, f.rho[k]), __fmul_rn(u, f.omega[k])));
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

__global__ __launch_bounds__(kThreads) void EmbedRowsKernel(
    const std::uint16_t* __restrict__ table, const std::int32_t* tokens,
    std::uint16_t* out, int out_stride, int hidden) {
  const int t = blockIdx.x;
  const std::uint16_t* row =
      table + static_cast<std::size_t>(tokens[t]) * hidden;
  std::uint16_t* o = out + static_cast<std::size_t>(t) * out_stride;
  for (int h = threadIdx.x; h < hidden; h += kThreads)
    o[h] = row[h];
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

/// One block per head, three phases over the tokens of the pass:
///  1. for every token at once, the L2 norms of q and the keys, the betas
///     and the decay (`prep`);
///  2. one token at a time, the delta-product update of the state (thread t
///     owns state row t / 4, columns (t % 4) * 32 .. +32, in registers) and
///     the output row (`out`, BF16-rounded); the next token's inputs load
///     while a token updates the state;
///  3. for every token at once, the gated per-head RMSNorm of the output.
/// Every token takes the same steps in any pass.
__global__ __launch_bounds__(kThreads) void GdpRecurrenceKernel(GdpArgs a) {
  constexpr int kCols = kGdpKeyDim / 4;
  constexpr int kVectors = 1 + kGdpSteps;  // q and the keys
  // Normalized q (vector 0) and keys, the values, betas and decay; two
  // tokens: the one being processed and the next.
  __shared__ float qk[2][kVectors][kGdpKeyDim];
  __shared__ float v[2][kGdpSteps][kGdpValueDim];
  __shared__ float coef[2][kGdpSteps + 1];  // betas, alpha

  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  constexpr int kWaves = kThreads / kWave;
  float* prep = a.prep;

  // Phase 1: wave w takes (token, vector) pairs w, w + kWaves, ...
  for (int task = wave; task < a.tokens * kVectors; task += kWaves) {
    const int t = task / kVectors;
    const int j = task % kVectors;
    const std::uint16_t* y =
        a.conv_out + static_cast<std::size_t>(t) * kGdpChannels +
        (j == 0 ? h * kGdpKeyDim
                : kGdpQ + (h * kGdpSteps + j - 1) * kGdpKeyDim);
    float ss = 0.0F;
    for (int d = lane; d < kGdpKeyDim; d += kWave) {
      const float x = Bf16ToF32(y[d]);
      ss = fmaf(x, x, ss);
    }
    ss = WaveSum(ss);
    if (lane == 0)
      prep[(static_cast<std::size_t>(t) * kGdpHeads + h) * kGdpPrepFloats +
           j] = __fdiv_rn(1.0F, sqrtf(__fadd_rn(ss, 1e-6F)));
  }
  for (int i = tid; i < a.tokens * (kGdpSteps + 1); i += kThreads) {
    const int t = i / (kGdpSteps + 1);
    const int j = i % (kGdpSteps + 1);
    const std::uint16_t* p = a.proj + static_cast<std::size_t>(t) * kGdpProj;
    float value;
    if (j < kGdpSteps) {
      const float b = Bf16ToF32(p[kGdpBeta + h * kGdpSteps + j]);
      value = __fdiv_rn(1.0F, __fadd_rn(1.0F, expf(-b)));
    } else {
      const float xg = __fadd_rn(Bf16ToF32(p[kGdpDecay + h]), a.dt_bias[h]);
      const float sp = xg > 20.0F ? xg : log1pf(expf(xg));
      value = expf(__fmul_rn(-expf(a.a_log[h]), sp));
    }
    prep[(static_cast<std::size_t>(t) * kGdpHeads + h) * kGdpPrepFloats +
         kVectors + j] = value;
  }
  __syncthreads();

  // Phase 2. A token's raw inputs: thread i holds q|k elements 2i, 2i + 1,
  // threads below kGdpSteps * kGdpValueDim / 2 two values, threads below
  // kGdpSteps + 1 a coefficient.
  std::uint32_t raw_qk = 0;
  std::uint32_t raw_v = 0;
  float raw_coef = 0.0F;
  float raw_norm = 0.0F;
  const int vector = (2 * tid) / kGdpKeyDim;
  const auto load = [&](int t) {
    const std::uint16_t* y = a.conv_out + static_cast<std::size_t>(t) *
                                              kGdpChannels;
    const float* pr =
        prep + (static_cast<std::size_t>(t) * kGdpHeads + h) * kGdpPrepFloats;
    const int d = (2 * tid) % kGdpKeyDim;
    raw_qk = *reinterpret_cast<const std::uint32_t*>(
        y + (vector == 0 ? h * kGdpKeyDim
                         : kGdpQ + (h * kGdpSteps + vector - 1) * kGdpKeyDim) +
        d);
    raw_norm = pr[vector];
    if (tid < kGdpSteps * kGdpValueDim / 2)
      raw_v = *reinterpret_cast<const std::uint32_t*>(
          y + kGdpQ + kGdpK + h * kGdpSteps * kGdpValueDim + 2 * tid);
    if (tid <= kGdpSteps)
      raw_coef = pr[kVectors + tid];
  };
  const auto store = [&](int buffer) {
    const int d = (2 * tid) % kGdpKeyDim;
    float x0 = __fmul_rn(Bf16Lo(raw_qk), raw_norm);
    float x1 = __fmul_rn(Bf16Hi(raw_qk), raw_norm);
    if (vector == 0) {
      x0 = __fmul_rn(x0, 0.08838834764831845F);
      x1 = __fmul_rn(x1, 0.08838834764831845F);
    }
    qk[buffer][vector][d] = x0;
    qk[buffer][vector][d + 1] = x1;
    if (tid < kGdpSteps * kGdpValueDim / 2) {
      const int j = (2 * tid) / kGdpValueDim;
      const int e = (2 * tid) % kGdpValueDim;
      v[buffer][j][e] = Bf16Lo(raw_v);
      v[buffer][j][e + 1] = Bf16Hi(raw_v);
    }
    if (tid <= kGdpSteps)
      coef[buffer][tid] = raw_coef;
  };

  const int row = tid / 4;
  const int col0 = (tid % 4) * kCols;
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
  for (int t = 0; t < a.tokens; ++t) {
    const int buffer = t & 1;
    if (t + 1 < a.tokens)
      load(t + 1);
    const float al = coef[buffer][kGdpSteps];
#pragma unroll
    for (int c = 0; c < kCols; ++c)
      s[c] = __fmul_rn(s[c], al);
#pragma unroll
    for (int j = 0; j < kGdpSteps; ++j) {
      const float* k = qk[buffer][1 + j];
      float u = 0.0F;
#pragma unroll
      for (int c = 0; c < kCols; ++c)
        u = fmaf(s[c], k[col0 + c], u);
      u += __shfl_xor(u, 1, kWave);
      u += __shfl_xor(u, 2, kWave);
      const float cf = __fmul_rn(coef[buffer][j], __fsub_rn(v[buffer][j][row], u));
#pragma unroll
      for (int c = 0; c < kCols; ++c)
        s[c] = fmaf(cf, k[col0 + c], s[c]);
    }
    const float* q = qk[buffer][0];
    float out = 0.0F;
#pragma unroll
    for (int c = 0; c < kCols; ++c)
      out = fmaf(s[c], q[col0 + c], out);
    out += __shfl_xor(out, 1, kWave);
    out += __shfl_xor(out, 2, kWave);
    if (tid % 4 == 0)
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
    if (t + 1 < a.tokens)
      store(buffer ^ 1);
    __syncthreads();
  }
#pragma unroll
  for (int c = 0; c < kCols; ++c)
    state_rows[row * kGdpKeyDim + col0 + c] = s[c];

  // Phase 3: wave w takes tokens w, w + kWaves, ...; lane l channels l and
  // l + 32. g = o silu(z), n = bf16(g rsqrt(mean g^2 + eps) w).
  for (int t = wave; t < a.tokens; t += kWaves) {
    std::uint16_t* o = a.out + static_cast<std::size_t>(t) * kGdpOut +
                       h * kGdpValueDim;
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
      o[lane + i * kWave] = F32ToBf16(__fmul_rn(__fmul_rn(g[i], r), a.o_norm[ch]));
    }
  }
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

/// Dequantized indexer query and head weights of the rows that select.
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
    out[h * kIndexDim + i] = __fmul_rn(E4m3ToF32(code), sigma);
    __syncthreads();
  }
  if (i < kIndexHeads) {
    const float w = Bf16ToF32(
        a.index_kw[static_cast<std::size_t>(t) * (kIndexDim + kIndexHeads) +
                   kIndexDim + i]);
    out[kIndexHeads * kIndexDim + i] = __fmul_rn(w, 0.044194173824159216F);
  }
}

/// scores[t][s] = sum_h w_h relu(q_h . k_s) for every s <= position + t.
__global__ __launch_bounds__(kThreads) void IndexScoresKernel(AttentionArgs a) {
  __shared__ float qs[kIndexQueryFloats];
  const int t = blockIdx.y;
  const int length = a.position + t + 1;
  if (length <= a.top_k)
    return;
  const float* qrow =
      a.index_query + static_cast<std::size_t>(t) * kIndexQueryFloats;
  for (int i = threadIdx.x; i < kIndexQueryFloats; i += kThreads)
    qs[i] = qrow[i];
  __syncthreads();
  const int s = blockIdx.x * kThreads + threadIdx.x;
  if (s >= length)
    return;
  const std::uint8_t* key = a.cache.index + static_cast<std::size_t>(s) *
                                                kIndexDim;
  const float sigma = a.cache.index_scales[s];
  float dots[kIndexHeads] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (int d = 0; d < kIndexDim; d += 16) {
    const uint4 c = *reinterpret_cast<const uint4*>(key + d);
    const std::uint32_t words[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float kv =
          __fmul_rn(E4m3ToF32((words[i / 4] >> (8 * (i % 4))) & 0xFFU), sigma);
#pragma unroll
      for (int h = 0; h < kIndexHeads; ++h)
        dots[h] = fmaf(qs[h * kIndexDim + d + i], kv, dots[h]);
    }
  }
  float score = 0.0F;
#pragma unroll
  for (int h = 0; h < kIndexHeads; ++h) {
    const float r = dots[h] > 0.0F ? dots[h] : 0.0F;
    score = __fadd_rn(score, __fmul_rn(qs[kIndexHeads * kIndexDim + h], r));
  }
  a.scores[static_cast<std::size_t>(t) * a.score_stride + s] = score;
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

/// The top_k positions of a row by score, ties to the later position,
/// written in ascending order (radix select on the score keys).
__global__ __launch_bounds__(kTopKThreads) void TopKKernel(AttentionArgs a) {
  __shared__ int hist[256];
  __shared__ int scan_scratch[kTopKThreads / kWave];
  __shared__ std::uint32_t prefix_s;
  __shared__ int remaining_s;
  __shared__ int bucket_s;
  const int t = blockIdx.x;
  const int length = a.position + t + 1;
  if (length <= a.top_k)
    return;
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
      remaining_s = remaining - cum;
      bucket_s = hist[digit];
      prefix_s = prefix | (static_cast<std::uint32_t>(digit) << shift);
    }
    __syncthreads();
    prefix = prefix_s;
    remaining = remaining_s;
    equal = bucket_s;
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

constexpr int kChunkWaves = kAttnChunkKeys / 16;
static_assert(kChunkWaves * kWave == kThreads && kAttnDim == kThreads &&
              kAttnHeads == 16 && kAttnDim % 128 == 0);
/// LDS row strides (elements): rows 16-byte aligned for fragment reads.
constexpr int kQStride = kAttnDim + 16;
constexpr int kVtStride = kAttnChunkKeys + 16;
constexpr int kPStride = kAttnChunkKeys + 16;

/// One block per (token, chunk of kAttnChunkKeys of its keys): the chunk's
/// logits for all heads (they share K and V), their maximum and sum per
/// head and the output weighted by exp(logit - maximum), on the matrix
/// cores. K and V widen exactly to BF16 (power-of-two scales); the weights
/// times V's scale run as two BF16 parts, the rounded value and the rounded
/// remainder (16 significant bits; the reference keeps FP32 weights), each
/// part with its own accumulator. A token's chunks depend only on its keys,
/// so its numbers do not depend on the pass that carries it.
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
  const std::uint16_t* q = a.qkv + static_cast<std::size_t>(t) * kAttnQkv;
  for (int i = tid; i < kAttnHeads * kAttnDim / 8; i += kThreads) {
    const int h = i / (kAttnDim / 8);
    const int d8 = i % (kAttnDim / 8);
    *reinterpret_cast<uint4*>(qs + h * kQStride + d8 * 8) =
        *reinterpret_cast<const uint4*>(q + h * kAttnDim + d8 * 8);
  }
  // Slots past the chunk's keys repeat its first key; their weights are 0.
  if (tid < kAttnChunkKeys) {
    const int i = tid < n ? tid : 0;
    keys[tid] = all ? first + i : sel[first + i];
  }
  __syncthreads();
  // V transposed in blocks of 4 keys x 4 dims; a wave's lanes take
  // consecutive key blocks, so each LDS store fills one row's 128 bytes.
  for (int i = tid; i < (kAttnChunkKeys / 4) * (kAttnDim / 4); i += kThreads) {
    const int kb = i % (kAttnChunkKeys / 4);
    const int db = i / (kAttnChunkKeys / 4);
    std::uint32_t r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      r[j] = *reinterpret_cast<const std::uint32_t*>(
          a.cache.kv + static_cast<std::size_t>(keys[4 * kb + j]) * kKvRowBytes +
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

  // Logits: wave w takes keys 16w..16w+15 (lane % 16), all heads.
  const int col = lane % 16;
  const int half = lane / 16;
  const int slot = wave * 16 + col;
  const bool valid = slot < n;
  const std::size_t s = static_cast<std::size_t>(keys[slot]);
  const std::uint8_t* krow = a.cache.kv + s * kKvRowBytes;
  uint4 kc[kAttnDim / 16];
#pragma unroll
  for (int k = 0; k < kAttnDim / 16; ++k)
    kc[k] = *reinterpret_cast<const uint4*>(krow + k * 16);
  // One accumulator per scale (dims 0-127 and 128-255).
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
  const float* scales = a.cache.kv_scales + s * kKvRowScales;
  float logit[8];
  float m[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    logit[i] = valid ? __fmul_rn(__fadd_rn(__fmul_rn(s0[i], scales[0]),
                                           __fmul_rn(s1[i], scales[1])),
                                 1.0F / 16.0F)
                     : -INFINITY;
    float v = logit[i];
#pragma unroll
    for (int offset = 1; offset < 16; offset <<= 1)
      v = fmaxf(v, __shfl_xor(v, offset, kWave));
    m[i] = v;
  }
  if (col == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      wave_max[wave][2 * i + half] = m[i];
  }
  __syncthreads();
  float p[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = wave_max[0][2 * i + half];
    for (int w = 1; w < kChunkWaves; ++w)
      v = fmaxf(v, wave_max[w][2 * i + half]);
    m[i] = v;
    p[i] = valid ? expf(logit[i] - v) : 0.0F;
    float sum = p[i];
#pragma unroll
    for (int offset = 1; offset < 16; offset <<= 1)
      sum += __shfl_xor(sum, offset, kWave);
    if (col == 0)
      wave_sum[wave][2 * i + half] = sum;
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
  __syncthreads();

  // Output: wave w takes dims 32w..32w+31, all in one half of V's scales.
  const std::uint16_t* pw =
      ps + (wave / (kChunkWaves / 2)) * kAttnHeads * kPStride;
  const std::uint16_t* pw_low = pw + 2 * kAttnHeads * kPStride;
  Accumulator o[2] = {};
  Accumulator o_low[2] = {};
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

__global__ __launch_bounds__(512) void RouterTopKKernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int experts, int top_k, float scale, std::int32_t* ids, float* gates) {
  __shared__ float best_key[512 / kWave];
  __shared__ int best_id[512 / kWave];
  __shared__ float chosen_p[32];
  __shared__ int chosen_id[32];
  const int t = blockIdx.x;
  const int e = threadIdx.x;
  float p = 0.0F;
  float key = -INFINITY;
  if (e < experts) {
    const float zz = logits[static_cast<std::size_t>(t) * experts + e];
    p = __fdiv_rn(1.0F, __fadd_rn(1.0F, expf(-zz)));
    key = __fadd_rn(p, bias[e]);
    if (key != key)
      key = INFINITY;
  }
  const int lane = e % kWave;
  const int wave = e / kWave;
  for (int round = 0; round < top_k; ++round) {
    float k = key;
    int id = e < experts ? e : 0x7FFFFFFF;
#pragma unroll
    for (int offset = kWave / 2; offset > 0; offset >>= 1) {
      const float ok = __shfl_xor(k, offset, kWave);
      const int oid = __shfl_xor(id, offset, kWave);
      if (ok > k || (ok == k && oid < id)) {
        k = ok;
        id = oid;
      }
    }
    if (lane == 0) {
      best_key[wave] = k;
      best_id[wave] = id;
    }
    __syncthreads();
    if (e == 0) {
      float bk = best_key[0];
      int bi = best_id[0];
      for (int w = 1; w < 512 / kWave; ++w) {
        if (best_key[w] > bk || (best_key[w] == bk && best_id[w] < bi)) {
          bk = best_key[w];
          bi = best_id[w];
        }
      }
      chosen_id[round] = bi;
    }
    __syncthreads();
    if (e == chosen_id[round]) {
      chosen_p[round] = p;
      key = -INFINITY;
    }
    __syncthreads();
  }
  if (e == 0) {
    float sum = 0.0F;
    for (int j = 0; j < top_k; ++j)
      sum = __fadd_rn(sum, chosen_p[j]);
    for (int j = 0; j < top_k; ++j) {
      ids[t * top_k + j] = chosen_id[j];
      gates[t * top_k + j] = __fmul_rn(__fdiv_rn(chosen_p[j], sum), scale);
    }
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

hipError_t EmbedStreams(const Bf16Matrix& table, const std::int32_t* tokens,
                        std::uint16_t* streams, int rows, hipStream_t stream) {
  EmbedStreamsKernel<<<rows, kThreads, 0, stream>>>(table.data, tokens,
                                                    streams, table.cols);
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
  if (hidden > kMaxWidth)
    return hipErrorInvalidValue;
  ReadNormKernel<<<rows, kThreads, 0, stream>>>(streams, f, weight, out,
                                                hidden, eps);
  return hipGetLastError();
}

hipError_t WriteStreams(std::uint16_t* streams, const std::uint16_t* u1,
                        const std::uint16_t* u2, const ConnectionFactors& f,
                        int rows, int hidden, hipStream_t stream) {
  WriteStreamsKernel<<<dim3(Blocks(hidden, kThreads), rows), kThreads, 0,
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

hipError_t EmbedRows(const Bf16Matrix& table, const std::int32_t* tokens,
                     std::uint16_t* out, int out_stride, int rows,
                     hipStream_t stream) {
  if (rows <= 0)
    return hipSuccess;
  EmbedRowsKernel<<<rows, kThreads, 0, stream>>>(table.data, tokens, out,
                                                 out_stride, table.cols);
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

hipError_t GdpConv(const GdpArgs& args, hipStream_t stream) {
  GdpConvKernel<<<Blocks(kGdpChannels, kThreads), kThreads, 0, stream>>>(
      args.proj, args.conv_weight, args.conv_state, args.conv_out,
      args.conv_snapshots, args.tokens);
  return hipGetLastError();
}

hipError_t GdpRecurrence(const GdpArgs& args, hipStream_t stream) {
  if (args.prep == nullptr && args.tokens > 0)
    return hipErrorInvalidValue;
  GdpRecurrenceKernel<<<kGdpHeads, kThreads, 0, stream>>>(args);
  return hipGetLastError();
}

hipError_t AttentionAppend(const AttentionArgs& args, hipStream_t stream) {
  AttentionAppendKernel<<<args.tokens, 128, 0, stream>>>(args);
  return hipGetLastError();
}

hipError_t AttentionSelect(const AttentionArgs& args, hipStream_t stream) {
  const int longest = args.position + args.tokens;
  if (longest <= args.top_k)
    return hipSuccess;
  if (args.score_stride < longest)
    return hipErrorInvalidValue;
  IndexQueryKernel<<<args.tokens, 128, 0, stream>>>(args);
  IndexScoresKernel<<<dim3(Blocks(longest, kThreads), args.tokens), kThreads,
                      0, stream>>>(args);
  TopKKernel<<<args.tokens, kTopKThreads, 0, stream>>>(args);
  return hipGetLastError();
}

hipError_t AttentionRows(const AttentionArgs& args, hipStream_t stream) {
  if (args.partials == nullptr || args.tokens <= 0 || args.top_k <= 0)
    return hipErrorInvalidValue;
  AttentionChunkKernel<<<dim3(args.tokens, AttentionChunks(args.top_k)),
                         kThreads, 0, stream>>>(args);
  AttentionCombineKernel<<<args.tokens, kThreads, 0, stream>>>(args);
  return hipGetLastError();
}

hipError_t RouterTopK(const float* logits, const float* bias, int experts,
                      int top_k, float scale, std::int32_t* ids, float* gates,
                      int rows, hipStream_t stream) {
  if (experts > 512 || top_k > 32)
    return hipErrorInvalidValue;
  RouterTopKKernel<<<rows, 512, 0, stream>>>(logits, bias, experts, top_k,
                                             scale, ids, gates);
  return hipGetLastError();
}

hipError_t SumSlots(const std::uint16_t* parts, int slots, int width,
                    std::uint16_t* out, int rows, hipStream_t stream) {
  SumSlotsKernel<<<dim3(Blocks(width, kThreads), rows), kThreads, 0, stream>>>(
      parts, slots, width, out);
  return hipGetLastError();
}

}  // namespace gufo::models::mistral5::rocm
