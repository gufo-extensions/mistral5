#ifndef GUFO_MODELS_MISTRAL5_KERNELS_ROCM_VISION_HPP_
#define GUFO_MODELS_MISTRAL5_KERNELS_ROCM_VISION_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

/// Kernels of the vision encoder and projector other than the matrix
/// products (spec vision.md 4, 5), with the rounding points of
/// tools/reference/vision.py. Activations are BF16 rows; every launch is
/// asynchronous on `stream`.
namespace gufo::models::mistral5::rocm {

inline constexpr int kVisionHeadDim = 128;

/// x = bf16(x + y), elementwise.
hipError_t VisionAdd(std::uint16_t* x, const std::uint16_t* y,
                     std::size_t count, hipStream_t stream);

/// out[r][j] = bf16(s * u) with s = bf16(g / (1 + exp(-g))), g = gu[r][j]
/// and u = gu[r][inner + j] (vision.md 4.6).
hipError_t VisionSiluMul(const std::uint16_t* gu, std::uint16_t* out, int rows,
                         int inner, hipStream_t stream);

/// x = bf16(GELU-tanh(x)) in place, in FP32 (vision.md 5).
hipError_t VisionGeluTanh(std::uint16_t* x, std::size_t count,
                          hipStream_t stream);

/// The 2 x 2 patch merger's gather (vision.md 5): merged row I * (cols / 2)
/// + J, column d * 4 + di * 2 + dj = z[(2I + di) * cols + 2J + dj][d].
hipError_t VisionMerge(const std::uint16_t* z, std::uint16_t* merged,
                       int patch_rows, int patch_cols, int width,
                       hipStream_t stream);

/// Elements of BF16 scratch VisionAttention needs for `tokens` patches.
std::size_t VisionAttentionScratch(int tokens, int heads);

/// RoPE and bidirectional attention over one image's `tokens` patches
/// (vision.md 4.3, 4.5). `qkv` [tokens][qkv_stride] holds [q | k | v], each
/// `heads * 128` wide, of the patches in grid order (patch p at patch row
/// p / cols, column p % cols); `rope_rows` and `rope_cols` are DeviceVision's
/// (cos, sin) tables; `scratch` holds VisionAttentionScratch(tokens, heads)
/// elements; `out` [tokens][heads * 128]. Flash attention on the matrix
/// cores in tiles of 32 keys: S in FP32 (chains of 8 WMMAs), an online
/// softmax in FP32, P rounded to BF16 for P V as FlashAttention does, each
/// tile's P V summed from zero and added to the running output in FP32.
hipError_t VisionAttention(const std::uint16_t* qkv, int qkv_stride, int cols,
                           int tokens, int heads, const float* rope_rows,
                           const float* rope_cols, std::uint16_t* scratch,
                           std::uint16_t* out, hipStream_t stream);

}  // namespace gufo::models::mistral5::rocm

#endif  // GUFO_MODELS_MISTRAL5_KERNELS_ROCM_VISION_HPP_
