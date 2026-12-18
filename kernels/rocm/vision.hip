#include "kernels/rocm/vision.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "kernels/rocm/common.hip.hpp"

namespace gufo::models::mistral5::rocm {
namespace {

constexpr int kThreads = 256;
constexpr int kPairs = kVisionHeadDim / 2;   ///< RoPE pairs per head
constexpr int kHalfPairs = kPairs / 2;       ///< row pairs, then column pairs

std::size_t Blocks(std::size_t count, int per_block) {
  return (count + per_block - 1) / per_block;
}

// ----------------------------------------------------------- elementwise

__global__ __launch_bounds__(kThreads) void VisionAddKernel(
    std::uint16_t* x, const std::uint16_t* __restrict__ y, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i < count)
    x[i] = F32ToBf16(__fadd_rn(Bf16ToF32(x[i]), Bf16ToF32(y[i])));
}

__global__ __launch_bounds__(kThreads) void VisionSiluMulKernel(
    const std::uint16_t* __restrict__ gu, std::uint16_t* out, int inner) {
  const int r = blockIdx.y;
  const int j = blockIdx.x * kThreads + threadIdx.x;
  if (j >= inner)
    return;
  const std::uint16_t* row = gu + static_cast<std::size_t>(r) * 2 * inner;
  const float g = Bf16ToF32(row[j]);
  const float u = Bf16ToF32(row[inner + j]);
  const float s = RoundBf16(__fdiv_rn(g, __fadd_rn(1.0F, expf(-g))));
  out[static_cast<std::size_t>(r) * inner + j] = F32ToBf16(__fmul_rn(s, u));
}

__global__ __launch_bounds__(kThreads) void VisionGeluTanhKernel(
    std::uint16_t* x, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= count)
    return;
  // The reference's 0.5 * t * (1 + tanh(sqrt(2 / pi) * (t + 0.044715 * t *
  // t * t))), left to right, with the constants as FP32.
  constexpr float kBeta = static_cast<float>(0.7978845608028654);
  const float t = Bf16ToF32(x[i]);
  float a = __fmul_rn(0.044715F, t);
  a = __fmul_rn(a, t);
  a = __fmul_rn(a, t);
  const float inner = __fmul_rn(kBeta, __fadd_rn(t, a));
  const float g = __fmul_rn(__fmul_rn(0.5F, t), __fadd_rn(1.0F, tanhf(inner)));
  x[i] = F32ToBf16(g);
}

__global__ __launch_bounds__(kThreads) void VisionMergeKernel(
    const std::uint16_t* __restrict__ z, std::uint16_t* merged, int patch_cols,
    int width) {
  const int m = blockIdx.x;
  const int half_cols = patch_cols / 2;
  const int big_i = m / half_cols;
  const int big_j = m % half_cols;
  std::uint16_t* out = merged + static_cast<std::size_t>(m) * 4 * width;
  for (int d = threadIdx.x; d < width; d += kThreads) {
#pragma unroll
    for (int di = 0; di < 2; ++di) {
#pragma unroll
      for (int dj = 0; dj < 2; ++dj) {
        const std::size_t src =
            static_cast<std::size_t>((2 * big_i + di) * patch_cols + 2 * big_j +
                                     dj) *
                width +
            d;
        out[d * 4 + di * 2 + dj] = z[src];
      }
    }
  }
}

// ------------------------------------------------------------- attention
//
// VisionRopePackKernel rotates q and k and writes every head's Q and K rows
// and V^T into the scratch, zero-padded to the key pitch, so that the
// attention's tile loads are 16-byte copies.
//
// VisionAttentionKernel is flash attention with transposed scores, S^T =
// K Q^T and O^T = V^T P^T: a lane owns one query (accumulator column) and
// half of each 16-key tile's scores (keys 2i + half; the other parity sits in
// lane ^ 16), so the running max, sum and rescale factor are per-lane
// scalars, a tile's max takes one exchange between the half-waves, and P
// reaches the P V product through register permutes. Block (x, h) takes
// kAttnWaves * 16 queries of head h, wave w queries q0 .. q0 + 15, whose Q
// fragments and output stay in VGPRs. Keys come in tiles of kAttnKeys
// through two LDS buffers: the next tile loads into registers while this
// one's scores are computed and is stored before its P V.
//
// Rounding: each 16 x 16 tile of S^T is one chain of 8 WMMAs from zero, the
// softmax runs in FP32 (exp2 domain), P is rounded to BF16 before P V as
// FlashAttention does, and each 16-dim slice of a tile's P V is summed from
// zero (2 WMMAs) before it is added to the running output in FP32: gfx11's
// WMMA truncates when it adds into a large accumulator, so no chain runs
// across tiles.

constexpr int kAttnKeys = 32;
constexpr int kAttnWaves = 8;
constexpr int kAttnThreads = kAttnWaves * kWave;
constexpr int kAttnQueries = kAttnWaves * 16;
constexpr int kSteps = kVisionHeadDim / 16;
constexpr int kKeyStride = kVisionHeadDim + 8;  ///< + 8: LDS banks
constexpr int kVtStride = kAttnKeys + 8;
/// 16-byte words of a K tile (and of a V^T tile) per thread.
constexpr int kStageWords = kAttnKeys * kVisionHeadDim / 8 / kAttnThreads;

__device__ __forceinline__ Accumulator Wmma(Fragment a, Fragment b,
                                            Accumulator c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

/// The value lane l ^ 16 holds.
__device__ __forceinline__ std::uint32_t SwapHalves(std::uint32_t v) {
  return static_cast<std::uint32_t>(__builtin_amdgcn_permlanex16(
      static_cast<int>(v), static_cast<int>(v), 0x76543210, 0xfedcba98, false,
      false));
}

__device__ __forceinline__ float SwapHalves(float v) {
  return __uint_as_float(SwapHalves(__float_as_uint(v)));
}

/// RoundBf16 for values that are never NaN (softmax weights): without the
/// NaN branch, which splits the softmax into many small blocks.
__device__ __forceinline__ float RoundBf16Finite(float x) {
  const std::uint32_t bits = __float_as_uint(x);
  return __uint_as_float((bits + 0x7FFFU + ((bits >> 16) & 1U)) & 0xFFFF0000U);
}

/// B fragment of P^T for one 16-key slice of an S^T tile: `p` holds exact
/// BF16 values of keys 2i + half (accumulator rows); lanes l and l ^ 16 both
/// need all 16 keys in order.
__device__ __forceinline__ Fragment PFragment(const float (&p)[8], int half) {
  FragmentWords f;
#pragma unroll
  for (int mm = 0; mm < 4; ++mm) {
    const std::uint32_t own = Pack(p[2 * mm], p[2 * mm + 1]);  // 4m+h, 4m+2+h
    const std::uint32_t par = SwapHalves(own);
    const std::uint32_t x = half != 0 ? par : own;  // keys 4m, 4m + 2
    const std::uint32_t y = half != 0 ? own : par;  // keys 4m + 1, 4m + 3
    f.w[2 * mm] = __builtin_amdgcn_perm(y, x, 0x05040100U);
    f.w[2 * mm + 1] = __builtin_amdgcn_perm(y, x, 0x07060302U);
  }
  return f.v;
}

/// Eight values of q or k (pairs d / 2 .. d / 2 + 3 of a head) of the
/// patch at grid position (r, c) rotated (vision.md 4.3): (x0 + i x1)(cos +
/// i sin) as a complex multiply in FP32. Pairs below kHalfPairs take the
/// row's angles, the others the column's.
__device__ __forceinline__ uint4 Rotate(uint4 x, int d, int r, int c,
                                        const float* __restrict__ rope_rows,
                                        const float* __restrict__ rope_cols) {
  const int i0 = d / 2;
  const float* cs = i0 < kHalfPairs
                        ? rope_rows + (r * kHalfPairs + i0) * 2
                        : rope_cols + (c * kHalfPairs + i0 - kHalfPairs) * 2;
  const float4 a = *reinterpret_cast<const float4*>(cs);
  const float4 b = *reinterpret_cast<const float4*>(cs + 4);
  const float cos_sin[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  std::uint32_t w[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float x0 = Bf16Lo(w[e]);
    const float x1 = Bf16Hi(w[e]);
    const float co = cos_sin[2 * e];
    const float si = cos_sin[2 * e + 1];
    const std::uint32_t y0 =
        F32ToBf16(__fsub_rn(__fmul_rn(x0, co), __fmul_rn(x1, si)));
    const std::uint32_t y1 =
        F32ToBf16(__fadd_rn(__fmul_rn(x0, si), __fmul_rn(x1, co)));
    w[e] = y0 | (y1 << 16);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

/// Block (x, h): patches 32x .. 32x + 31 of head h. q and k rotated to the
/// rows of `qh` and `kh`, v transposed (through LDS) to `vt`; zeros beyond
/// `tokens`.
__global__ __launch_bounds__(kAttnThreads) void VisionRopePackKernel(
    const std::uint16_t* __restrict__ qkv, int qkv_stride, int cols,
    int tokens, int pitch, int heads, const float* __restrict__ rope_rows,
    const float* __restrict__ rope_cols, std::uint16_t* qh, std::uint16_t* kh,
    std::uint16_t* vt) {
  __shared__ alignas(16) std::uint16_t s_v[kAttnKeys][kKeyStride];
  const int tid = static_cast<int>(threadIdx.x);
  const int k0 = static_cast<int>(blockIdx.x) * kAttnKeys;
  const int h = static_cast<int>(blockIdx.y);
  const int width = heads * kVisionHeadDim;
#pragma unroll
  for (int j = 0; j < kStageWords; ++j) {
    const int idx = tid + j * kAttnThreads;
    const int key = idx / (kVisionHeadDim / 8);
    const int d = (idx % (kVisionHeadDim / 8)) * 8;
    const int p = k0 + key;
    uint4 q = make_uint4(0U, 0U, 0U, 0U);
    uint4 k = q;
    uint4 v = q;
    if (p < tokens) {
      const std::uint16_t* src = qkv +
                                 static_cast<std::size_t>(p) * qkv_stride +
                                 h * kVisionHeadDim + d;
      q = *reinterpret_cast<const uint4*>(src);
      k = *reinterpret_cast<const uint4*>(src + width);
      v = *reinterpret_cast<const uint4*>(src + 2 * width);
      const int r = p / cols;
      const int c = p % cols;
      q = Rotate(q, d, r, c, rope_rows, rope_cols);
      k = Rotate(k, d, r, c, rope_rows, rope_cols);
    }
    const std::size_t at =
        (static_cast<std::size_t>(h) * pitch + p) * kVisionHeadDim + d;
    *reinterpret_cast<uint4*>(qh + at) = q;
    *reinterpret_cast<uint4*>(kh + at) = k;
    *reinterpret_cast<uint4*>(&s_v[key][d]) = v;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kStageWords; ++j) {
    const int idx = tid + j * kAttnThreads;
    const int d = idx / (kAttnKeys / 8);
    const int kq = (idx % (kAttnKeys / 8)) * 8;
    std::uint32_t w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
      w[e] = static_cast<std::uint32_t>(s_v[kq + 2 * e][d]) |
             (static_cast<std::uint32_t>(s_v[kq + 2 * e + 1][d]) << 16);
    *reinterpret_cast<uint4*>(
        vt + (static_cast<std::size_t>(h) * kVisionHeadDim + d) * pitch + k0 +
        kq) = make_uint4(w[0], w[1], w[2], w[3]);
  }
}

__global__ __launch_bounds__(kAttnThreads) void VisionAttentionKernel(
    const std::uint16_t* __restrict__ qh, const std::uint16_t* __restrict__ kh,
    const std::uint16_t* __restrict__ vt, std::uint16_t* out, int tokens,
    int pitch, int heads, float scale_log2) {
  __shared__ alignas(16) std::uint16_t s_k[2][kAttnKeys][kKeyStride];
  __shared__ alignas(16) std::uint16_t s_vt[2][kVisionHeadDim][kVtStride];
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int col = lane % 16;
  const int half = lane / 16;
  const int h = static_cast<int>(blockIdx.y);
  const int width = heads * kVisionHeadDim;
  const int q0 = static_cast<int>(blockIdx.x) * kAttnQueries + wave * 16;
  const int t = q0 + col;  // this lane's query
  const bool row_ok = t < tokens;
  // Waves without queries only help stage the tiles.
  const bool active = q0 < tokens;

  Fragment qb[kSteps];
  {
    const std::uint16_t* src =
        qh + (static_cast<std::size_t>(h) * pitch + (row_ok ? t : 0)) *
                 kVisionHeadDim;
#pragma unroll
    for (int ks = 0; ks < kSteps; ++ks)
      qb[ks] = Load16(src + 16 * ks);
  }
  Accumulator o[kSteps];
#pragma unroll
  for (int dt = 0; dt < kSteps; ++dt)
    o[dt] = Accumulator{};
  float m = -INFINITY;
  float l = 0.0F;  // this half-wave's keys; both halves are added at the end

  const std::uint16_t* kbase =
      kh + static_cast<std::size_t>(h) * pitch * kVisionHeadDim;
  const std::uint16_t* vbase =
      vt + static_cast<std::size_t>(h) * kVisionHeadDim * pitch;
  // The tile stays in named registers until it is stored: an array here (or
  // one captured by a lambda) lands in scratch, and its stores then wait for
  // the loads right away.
  static_assert(kStageWords == 2);
  uint4 k_lo;
  uint4 k_hi;
  uint4 v_lo;
  uint4 v_hi;
  const int idx_hi = tid + kAttnThreads;
  const std::size_t v_lo_at =
      static_cast<std::size_t>(tid / (kAttnKeys / 8)) * pitch +
      (tid % (kAttnKeys / 8)) * 8;
  const std::size_t v_hi_at =
      static_cast<std::size_t>(idx_hi / (kAttnKeys / 8)) * pitch +
      (idx_hi % (kAttnKeys / 8)) * 8;
#define M5_LOAD_TILE(k0)                                                     \
  do {                                                                       \
    const std::uint16_t* kt =                                                \
        kbase + static_cast<std::size_t>(k0) * kVisionHeadDim;               \
    k_lo = reinterpret_cast<const uint4*>(kt)[tid];                          \
    k_hi = reinterpret_cast<const uint4*>(kt)[idx_hi];                       \
    v_lo = *reinterpret_cast<const uint4*>(vbase + v_lo_at + (k0));          \
    v_hi = *reinterpret_cast<const uint4*>(vbase + v_hi_at + (k0));          \
  } while (false)
#define M5_STORE_TILE(b)                                                     \
  do {                                                                       \
    reinterpret_cast<uint4*>(&s_k[b][0][0])[tid / 16 * (kKeyStride / 8) +    \
                                            tid % 16] = k_lo;                \
    reinterpret_cast<uint4*>(&s_k[b][0][0])[idx_hi / 16 * (kKeyStride / 8) + \
                                            idx_hi % 16] = k_hi;             \
    reinterpret_cast<uint4*>(&s_vt[b][0][0])[tid / 4 * (kVtStride / 8) +     \
                                             tid % 4] = v_lo;                \
    reinterpret_cast<uint4*>(&s_vt[b][0][0])[idx_hi / 4 * (kVtStride / 8) +  \
                                             idx_hi % 4] = v_hi;             \
  } while (false)

  M5_LOAD_TILE(0);
  M5_STORE_TILE(0);
  __syncthreads();
  int buf = 0;
  for (int k0 = 0; k0 < tokens; k0 += kAttnKeys, buf ^= 1) {
    const bool next = k0 + kAttnKeys < tokens;
    if (next)
      M5_LOAD_TILE(k0 + kAttnKeys);

    Accumulator st[2] = {Accumulator{}, Accumulator{}};
    if (active) {
#pragma unroll
      for (int ks = 0; ks < kSteps; ++ks) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
          st[nt] = Wmma(Load16(&s_k[buf][16 * nt + col][16 * ks]), qb[ks],
                        st[nt]);
        if ((ks & 1) != 0)
          asm volatile("" ::: "memory");
      }
    }
    // The other buffer was last read before the previous barrier; storing
    // the next tile here keeps its registers out of the P V phase.
    if (next)
      M5_STORE_TILE(buf ^ 1);

    if (active) {
      const bool full = k0 + kAttnKeys <= tokens;
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float v = __fmul_rn(st[nt][i], scale_log2);
          if (!full && k0 + 16 * nt + 2 * i + half >= tokens)
            v = -INFINITY;
          st[nt][i] = v;
          mx = fmaxf(mx, v);
        }
      }
      // Every tile holds at least one key, so the maximum is finite.
      const float mn = fmaxf(m, fmaxf(mx, SwapHalves(mx)));
      const float corr = __builtin_amdgcn_exp2f(__fsub_rn(m, mn));
      m = mn;
      float ps = 0.0F;
      Fragment pf[2];  // per 16-key slice
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        float pb[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          // v_exp_f32: results below 2^-126 flush to zero (they cannot
          // move a BF16 output).
          const float p = __builtin_amdgcn_exp2f(__fsub_rn(st[nt][i], mn));
          ps = __fadd_rn(ps, p);
          pb[i] = RoundBf16Finite(p);
        }
        pf[nt] = PFragment(pb, half);
      }
      l = __fadd_rn(__fmul_rn(l, corr), ps);
#pragma unroll
      for (int dt = 0; dt < kSteps; ++dt) {
        Accumulator ta{};
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
          ta = Wmma(Load16(&s_vt[buf][16 * dt + col][16 * kk]), pf[kk], ta);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          o[dt][i] = __fadd_rn(__fmul_rn(o[dt][i], corr), ta[i]);
        if ((dt & 1) != 0)
          asm volatile("" ::: "memory");
      }
    }
    __syncthreads();
  }
#undef M5_LOAD_TILE
#undef M5_STORE_TILE
  const float sum = __fadd_rn(l, SwapHalves(l));
  if (!row_ok)
    return;
  const float inv = __fdiv_rn(1.0F, sum);
  std::uint16_t* dst = out + static_cast<std::size_t>(t) * width +
                       h * kVisionHeadDim + half;
#pragma unroll
  for (int dt = 0; dt < kSteps; ++dt) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dst[16 * dt + 2 * i] = F32ToBf16(__fmul_rn(o[dt][i], inv));
  }
}

int KeyPitch(int tokens) {
  int pitch = (tokens + kAttnKeys - 1) / kAttnKeys * kAttnKeys;
  // A V^T row stride of a multiple of 1 KiB would put a tile's 128 rows on
  // few memory channels.
  if (pitch % 512 == 0)
    pitch += kAttnKeys;
  return pitch;
}

}  // namespace

hipError_t VisionAdd(std::uint16_t* x, const std::uint16_t* y,
                     std::size_t count, hipStream_t stream) {
  if (count == 0)
    return hipSuccess;
  VisionAddKernel<<<Blocks(count, kThreads), kThreads, 0, stream>>>(x, y,
                                                                     count);
  return hipGetLastError();
}

hipError_t VisionSiluMul(const std::uint16_t* gu, std::uint16_t* out, int rows,
                         int inner, hipStream_t stream) {
  if (rows <= 0)
    return hipSuccess;
  const dim3 grid(static_cast<unsigned>(Blocks(inner, kThreads)),
                  static_cast<unsigned>(rows));
  VisionSiluMulKernel<<<grid, kThreads, 0, stream>>>(gu, out, inner);
  return hipGetLastError();
}

hipError_t VisionGeluTanh(std::uint16_t* x, std::size_t count,
                          hipStream_t stream) {
  if (count == 0)
    return hipSuccess;
  VisionGeluTanhKernel<<<Blocks(count, kThreads), kThreads, 0, stream>>>(
      x, count);
  return hipGetLastError();
}

hipError_t VisionMerge(const std::uint16_t* z, std::uint16_t* merged,
                       int patch_rows, int patch_cols, int width,
                       hipStream_t stream) {
  if (patch_rows % 2 != 0 || patch_cols % 2 != 0)
    return hipErrorInvalidValue;
  const int rows = patch_rows / 2 * (patch_cols / 2);
  if (rows == 0)
    return hipSuccess;
  VisionMergeKernel<<<rows, kThreads, 0, stream>>>(z, merged, patch_cols,
                                                   width);
  return hipGetLastError();
}

std::size_t VisionAttentionScratch(int tokens, int heads) {
  if (tokens <= 0)
    return 0;
  return 3 * static_cast<std::size_t>(heads) * kVisionHeadDim *
         static_cast<std::size_t>(KeyPitch(tokens));
}

hipError_t VisionAttention(const std::uint16_t* qkv, int qkv_stride, int cols,
                           int tokens, int heads, const float* rope_rows,
                           const float* rope_cols, std::uint16_t* scratch,
                           std::uint16_t* out, hipStream_t stream) {
  if (tokens <= 0)
    return hipSuccess;
  if (cols <= 0 || qkv_stride % 8 != 0)
    return hipErrorInvalidValue;
  const int pitch = KeyPitch(tokens);
  const std::size_t per = static_cast<std::size_t>(heads) * kVisionHeadDim *
                          static_cast<std::size_t>(pitch);
  std::uint16_t* qh = scratch;
  std::uint16_t* kh = scratch + per;
  std::uint16_t* vt = scratch + 2 * per;
  VisionRopePackKernel<<<dim3(static_cast<unsigned>(pitch / kAttnKeys),
                              static_cast<unsigned>(heads)),
                         kAttnThreads, 0, stream>>>(
      qkv, qkv_stride, cols, tokens, pitch, heads, rope_rows, rope_cols, qh,
      kh, vt);
  const float scale_log2 = static_cast<float>(
      1.0 / std::sqrt(static_cast<double>(kVisionHeadDim)) / std::log(2.0));
  const dim3 grid(static_cast<unsigned>(Blocks(tokens, kAttnQueries)),
                  static_cast<unsigned>(heads));
  VisionAttentionKernel<<<grid, kAttnThreads, 0, stream>>>(
      qh, kh, vt, out, tokens, pitch, heads, scale_log2);
  return hipGetLastError();
}

}  // namespace gufo::models::mistral5::rocm
