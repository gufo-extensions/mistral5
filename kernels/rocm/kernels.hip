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

/// Tokens whose inputs the recurrence stages in LDS at a time.
constexpr int kGdpChunk = 8;
/// From this many tokens on, phase 1 of the recurrence runs as its own kernel
/// over all tokens (GdpPrepKernel) instead of in the one block per head.
constexpr int kGdpPrepParallel = 32;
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
    value = expf(__fmul_rn(-expf(a.a_log[h]), sp));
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

/// Adds lanes l and l ^ 1, then l and l ^ 2 (a sum over each quad, the same
/// on all four lanes).
__device__ __forceinline__ float QuadSum(float v) {
  v += __int_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, false));
  v += __int_as_float(
      __builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, false));
  return v;
}

/// One block per head, three phases over the tokens of the pass:
///  1. for every token at once, the L2 norms of q and the keys, the betas
///     and the decay (`prep`); with kGdpPrepParallel tokens or more,
///     GdpPrepKernel did this before (`prepared`);
///  2. one token at a time, the delta-product update of the state (thread t
///     owns state row t / 4, columns (t % 4) * 32 .. +32, in registers) and
///     the output row (`out`, BF16-rounded). The inputs of kGdpChunk tokens
///     (normalized q and keys, values, betas, decay) sit in LDS, one buffer
///     in use while the next chunk's load from memory; a barrier per chunk;
///  3. for every token at once, the gated per-head RMSNorm of the output.
/// Every token takes the same steps in any pass.
template <bool prepared>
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

  if constexpr (!prepared) {
    // Phase 1: wave w takes (token, vector) pairs w, w + kWaves, ...
    for (int task = wave; task < a.tokens * kVectors; task += kWaves)
      GdpPrepNorm(a, task / kVectors, h, task % kVectors, lane);
    for (int i = tid; i < a.tokens * (kGdpSteps + 1); i += kThreads)
      GdpPrepCoef(a, i / (kGdpSteps + 1), h, i % (kGdpSteps + 1));
    __syncthreads();
  }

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

/// Positions per thread TopKCachedKernel holds in registers.
constexpr int kTopKCache = 48;

/// TopKKernel's selection for rows of up to kTopKThreads * kTopKCache
/// positions, read once: thread i keeps positions j * kTopKThreads + i as
/// keys in registers. The four radix passes count from the registers, wave
/// 0 finds each digit. Every wave notes, per chunk of kTopKThreads
/// positions, the masks of its keys above and at the threshold; one block
/// scan of their counts (chunk-major) places every kept position in order.
__global__ __launch_bounds__(kTopKThreads) void TopKCachedKernel(
    AttentionArgs a) {
  constexpr int kWaves = kTopKThreads / kWave;
  __shared__ int hist[256];
  // Per (chunk, wave): the counts above and at the threshold, then their
  // exclusive prefix sums, packed (each below 2^16).
  __shared__ int counts[2][kTopKCache * kWaves];
  __shared__ int scan[kWaves];
  __shared__ std::uint32_t prefix_s;
  __shared__ int remaining_s;
  __shared__ int bucket_s;
  const int t = blockIdx.x;
  const int length = a.position + t + 1;
  if (length <= a.top_k)
    return;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  const int chunks = (length + kTopKThreads - 1) / kTopKThreads;
  const float* scores = a.scores + static_cast<std::size_t>(t) * a.score_stride;
  const auto valid = [&](int j) {
    return j < chunks && j * kTopKThreads + tid < length;
  };
  std::uint32_t keys[kTopKCache];
#pragma unroll
  for (int j = 0; j < kTopKCache; ++j)
    keys[j] = valid(j) ? ScoreKey(scores[j * kTopKThreads + tid]) : 0U;
  std::uint32_t prefix = 0;
  std::uint32_t mask = 0;
  int remaining = a.top_k;
  int equal = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256)
      hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kTopKCache; ++j)
      if (valid(j) && (keys[j] & mask) == prefix)
        atomicAdd(&hist[(keys[j] >> shift) & 255U], 1);
    __syncthreads();
    if (wave == 0) {
      // Lane l takes bins 255 - 8l down to 248 - 8l.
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
      if (above < remaining && remaining <= incl) {
        int cum = above;
        int i = 0;
        while (cum + c[i] < remaining)
          cum += c[i++];
        remaining_s = remaining - cum;
        bucket_s = c[i];
        prefix_s = prefix | (static_cast<std::uint32_t>(255 - 8 * lane - i)
                             << shift);
      }
    }
    __syncthreads();
    prefix = prefix_s;
    remaining = remaining_s;
    equal = bucket_s;
    mask |= 255U << shift;
  }
  std::uint32_t gt_mask[kTopKCache];
  std::uint32_t eq_mask[kTopKCache];
#pragma unroll
  for (int j = 0; j < kTopKCache; ++j) {
    gt_mask[j] = __builtin_amdgcn_ballot_w32(valid(j) && keys[j] > prefix);
    eq_mask[j] = __builtin_amdgcn_ballot_w32(valid(j) && keys[j] == prefix);
    if (lane == 0 && j < chunks)
      counts[0][j * kWaves + wave] = (__builtin_popcount(gt_mask[j]) << 16) |
                                     __builtin_popcount(eq_mask[j]);
  }
  __syncthreads();
  // Exclusive scan of the packed counts: thread i takes `per` consecutive
  // entries.
  const int n = chunks * kWaves;
  const int per = (n + kTopKThreads - 1) / kTopKThreads;
  int local = 0;
  for (int k = 0; k < per; ++k) {
    const int i = tid * per + k;
    if (i < n)
      local += counts[0][i];
  }
  int x = local;
#pragma unroll
  for (int o = 1; o < kWave; o <<= 1) {
    const int y = __shfl_up(x, o, kWave);
    if (lane >= o)
      x += y;
  }
  if (lane == kWave - 1)
    scan[wave] = x;
  __syncthreads();
  if (wave == 0) {
    int v = scan[lane];
    const int own = v;
#pragma unroll
    for (int o = 1; o < kWave; o <<= 1) {
      const int y = __shfl_up(v, o, kWave);
      if (lane >= o)
        v += y;
    }
    scan[lane] = v - own;
  }
  __syncthreads();
  int run = scan[wave] + x - local;
  for (int k = 0; k < per; ++k) {
    const int i = tid * per + k;
    if (i < n) {
      counts[1][i] = run;
      run += counts[0][i];
    }
  }
  __syncthreads();
  // Keys above the threshold, then the last `remaining` equal ones.
  const int skip = equal - remaining;
  const std::uint32_t below = (1U << lane) - 1U;
  std::int32_t* out = a.selection + static_cast<std::size_t>(t) * a.top_k;
#pragma unroll
  for (int j = 0; j < kTopKCache; ++j) {
    if (j < chunks) {
      const int base = counts[1][j * kWaves + wave];
      const int gt_before =
          (base >> 16) + __builtin_popcount(gt_mask[j] & below);
      const int eq_before =
          (base & 0xFFFF) + __builtin_popcount(eq_mask[j] & below);
      const bool is_gt = ((gt_mask[j] >> lane) & 1U) != 0;
      const bool is_eq = ((eq_mask[j] >> lane) & 1U) != 0;
      if (is_gt || (is_eq && eq_before >= skip))
        out[gt_before + max(0, eq_before - skip)] = j * kTopKThreads + tid;
    }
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
  if (args.tokens >= kGdpPrepParallel) {
    GdpPrepKernel<<<args.tokens, kThreads, 0, stream>>>(args);
    GdpRecurrenceKernel<true><<<kGdpHeads, kThreads, 0, stream>>>(args);
  } else {
    GdpRecurrenceKernel<false><<<kGdpHeads, kThreads, 0, stream>>>(args);
  }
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
  // Decode and verify passes score few queries: a larger tile would compute
  // the others' products for nothing.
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
  // Measured at 33K positions: 1 row 0.08 -> 0.03 ms, 128 rows 0.44 ->
  // 0.19 ms, 2048 rows 6.6 -> 3.8 ms.
  if (longest <= kTopKThreads * kTopKCache)
    TopKCachedKernel<<<args.tokens, kTopKThreads, 0, stream>>>(args);
  else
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
