#include "kernels/rocm/gguf_repack.hpp"

namespace gufo::models::mistral5::rocm {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ std::int64_t ModelRow(std::int64_t stored,
                                                 RowOrder o) {
  if (o.heads == 0)
    return stored;
  const std::int64_t i = stored % o.per_update;
  const std::int64_t t = stored / o.per_update;
  const std::int64_t h = t % o.heads;
  const std::int64_t u = t / o.heads;
  return (h * o.updates + u) * o.per_update + i;
}

// One thread per block of 32 values.
__global__ __launch_bounds__(kThreads) void RepackQ8_0Kernel(
    const std::uint8_t* __restrict__ blocks, std::int64_t first,
    std::int64_t rows, int cols, RowOrder order, std::int64_t row0,
    std::uint8_t* codes, std::size_t pitch, std::uint16_t* scales) {
  const int per_row = cols / 32;
  const std::int64_t index =
      static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (index >= rows * per_row)
    return;
  const std::int64_t r = index / per_row;
  const int b = static_cast<int>(index % per_row);
  // 34-byte blocks are 2-byte aligned: the scale and the codes as halves.
  const auto* src = reinterpret_cast<const std::uint16_t*>(
      blocks + static_cast<std::size_t>(index) * 34);
  std::uint32_t words[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    words[i] = (static_cast<std::uint32_t>(src[1 + 2 * i]) |
                (static_cast<std::uint32_t>(src[2 + 2 * i]) << 16)) ^
               0x80808080U;  // int8 -> biased by 128
  const std::int64_t row = row0 + ModelRow(first + r, order);
  auto* dst = reinterpret_cast<uint4*>(codes + static_cast<std::size_t>(row) *
                                                   pitch + b * 32);
  dst[0] = uint4{words[0], words[1], words[2], words[3]};
  dst[1] = uint4{words[4], words[5], words[6], words[7]};
  scales[static_cast<std::size_t>(row) * per_row + b] = src[0];
}

// One thread per block of 32 values.
/// The 16 bytes of one MXFP4 block in our order (elements 2k, 2k + 1 in
/// byte k) from a GGML block's qs (element j < 16 in the low nibble of q[j],
/// j + 16 in its high nibble).
__device__ __forceinline__ void GgmlPairs(const std::uint8_t* q,
                                          std::uint32_t* words) {
#pragma unroll
  for (int k = 0; k < 4; ++k)
    words[k] = 0;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int e0 = 2 * k;
    const int e1 = 2 * k + 1;
    const std::uint32_t n0 =
        e0 < 16 ? (q[e0] & 15U) : static_cast<std::uint32_t>(q[e0 - 16] >> 4);
    const std::uint32_t n1 =
        e1 < 16 ? (q[e1] & 15U) : static_cast<std::uint32_t>(q[e1 - 16] >> 4);
    words[k / 4] |= (n0 | (n1 << 4)) << (8 * (k % 4));
  }
}

__global__ __launch_bounds__(kThreads) void RepackMxfp4Kernel(
    const std::uint8_t* __restrict__ blocks, std::int64_t rows, int cols,
    std::uint8_t* codes, std::size_t pitch, std::uint8_t* scales) {
  const int per_row = cols / 32;
  const std::int64_t index =
      static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (index >= rows * per_row)
    return;
  const std::int64_t r = index / per_row;
  const int b = static_cast<int>(index % per_row);
  const std::uint8_t* src = blocks + static_cast<std::size_t>(index) * 17;
  std::uint8_t q[16];
#pragma unroll
  for (int j = 0; j < 16; ++j)
    q[j] = src[1 + j];
  std::uint32_t words[4];
  GgmlPairs(q, words);
  auto* dst = reinterpret_cast<uint4*>(codes + static_cast<std::size_t>(r) *
                                                   pitch + b * 16);
  *dst = uint4{words[0], words[1], words[2], words[3]};
  scales[static_cast<std::size_t>(r) * per_row + b] = src[0];
}

// One thread per (block, row), rows fastest: the threads of a block write
// consecutive bytes of each plane.
__global__ __launch_bounds__(kThreads) void RepackPlanesKernel(
    const std::uint8_t* __restrict__ src, bool ggml, std::int64_t first,
    std::int64_t rows, int cols, std::int64_t plane_rows,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales) {
  const int per_row = cols / 32;
  const std::int64_t index =
      static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (index >= rows * per_row)
    return;
  const int b = static_cast<int>(index / rows);
  const std::int64_t r = index % rows;
  const std::int64_t row = first + r;
  std::uint32_t words[4];
  if (ggml) {
    const std::uint8_t* block =
        src + static_cast<std::size_t>(r * per_row + b) * 17;
    std::uint8_t q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
      q[j] = block[1 + j];
    GgmlPairs(q, words);
    scales[(static_cast<std::size_t>(b / 4) * plane_rows + row) * 4 + b % 4] =
        block[0];
  } else {
    const uint4 v = *reinterpret_cast<const uint4*>(
        src + static_cast<std::size_t>(r) * (cols / 2) + b * 16);
    words[0] = v.x;
    words[1] = v.y;
    words[2] = v.z;
    words[3] = v.w;
  }
  std::uint8_t* plane =
      codes + static_cast<std::size_t>(b) * 16 * plane_rows + row;
#pragma unroll
  for (int j = 0; j < 16; ++j)
    plane[static_cast<std::size_t>(j) * plane_rows] =
        static_cast<std::uint8_t>(words[j / 4] >> (8 * (j % 4)));
}

__global__ __launch_bounds__(kThreads) void PlaneScalesKernel(
    const std::uint8_t* __restrict__ src, std::int64_t first,
    std::int64_t rows, int cols, std::int64_t plane_rows,
    std::uint8_t* __restrict__ scales) {
  const int per_row = cols / 32;
  const std::int64_t index =
      static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (index >= rows * per_row)
    return;
  const std::int64_t r = index / per_row;
  const int b = static_cast<int>(index % per_row);
  scales[(static_cast<std::size_t>(b / 4) * plane_rows + first + r) * 4 +
         b % 4] = src[index];
}

__global__ __launch_bounds__(kThreads) void NegExpKernel(float* values,
                                                          int count) {
  const int i = static_cast<int>(blockIdx.x) * kThreads + threadIdx.x;
  if (i < count)
    values[i] = -expf(values[i]);
}

unsigned Grid(std::int64_t threads) {
  return static_cast<unsigned>((threads + kThreads - 1) / kThreads);
}

}  // namespace

hipError_t RepackQ8_0(const std::uint8_t* blocks, std::int64_t first,
                      std::int64_t rows, int cols, RowOrder order,
                      std::int64_t row0, std::uint8_t* codes,
                      std::size_t pitch, std::uint16_t* scales,
                      hipStream_t stream) {
  if (cols % 32 != 0 || pitch % 16 != 0 || rows < 0)
    return hipErrorInvalidValue;
  if (rows == 0)
    return hipSuccess;
  RepackQ8_0Kernel<<<Grid(rows * (cols / 32)), kThreads, 0, stream>>>(
      blocks, first, rows, cols, order, row0, codes, pitch, scales);
  return hipGetLastError();
}

hipError_t RepackMxfp4(const std::uint8_t* blocks, std::int64_t rows,
                       int cols, std::uint8_t* codes, std::size_t pitch,
                       std::uint8_t* scales, hipStream_t stream) {
  if (cols % 32 != 0 || pitch % 16 != 0 || rows < 0)
    return hipErrorInvalidValue;
  if (rows == 0)
    return hipSuccess;
  RepackMxfp4Kernel<<<Grid(rows * (cols / 32)), kThreads, 0, stream>>>(
      blocks, rows, cols, codes, pitch, scales);
  return hipGetLastError();
}

hipError_t RepackMxfp4Planes(const std::uint8_t* src, bool ggml,
                             std::int64_t first, std::int64_t rows, int cols,
                             std::int64_t plane_rows, std::uint8_t* codes,
                             std::uint8_t* scales, hipStream_t stream) {
  if (cols % 128 != 0 || rows < 0 || first < 0 || first + rows > plane_rows ||
      (ggml && scales == nullptr))
    return hipErrorInvalidValue;
  if (rows == 0)
    return hipSuccess;
  RepackPlanesKernel<<<Grid(rows * (cols / 32)), kThreads, 0, stream>>>(
      src, ggml, first, rows, cols, plane_rows, codes, scales);
  return hipGetLastError();
}

hipError_t PlaneScales(const std::uint8_t* src, std::int64_t first,
                       std::int64_t rows, int cols, std::int64_t plane_rows,
                       std::uint8_t* scales, hipStream_t stream) {
  if (cols % 128 != 0 || rows < 0 || first < 0 || first + rows > plane_rows)
    return hipErrorInvalidValue;
  if (rows == 0)
    return hipSuccess;
  PlaneScalesKernel<<<Grid(rows * (cols / 32)), kThreads, 0, stream>>>(
      src, first, rows, cols, plane_rows, scales);
  return hipGetLastError();
}

hipError_t NegExp(float* values, int count, hipStream_t stream) {
  if (count <= 0)
    return hipSuccess;
  NegExpKernel<<<Grid(count), kThreads, 0, stream>>>(values, count);
  return hipGetLastError();
}

}  // namespace gufo::models::mistral5::rocm
