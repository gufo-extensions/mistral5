#ifndef GUFO_MODELS_MISTRAL5_KERNELS_ROCM_HEAD_SCREEN_HPP_
#define GUFO_MODELS_MISTRAL5_KERNELS_ROCM_HEAD_SCREEN_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels/rocm/device_model.hpp"

/// The screened output head of greedy decoding and verification: the head's
/// largest logit without reading the whole head.
///
/// A Q4 copy w4 of each head row w (16 levels per block of 32 columns,
/// an F16 scale per block; about half the head's bytes) bounds its logit:
/// |w.x - w4.x| <= |w - w4| |x| (Cauchy-Schwarz), and the screen stores
/// bound[r] >= |w_r - w4_r| plus a margin for the FP32 rounding of both dot
/// products. For each activation row, the best screened row of every shard
/// of the vocabulary is computed exactly; the largest of those logits is a
/// logit of the row, so a row whose screened value plus bound * |x| stays
/// below it cannot be the largest. Every other row (the candidates) is
/// computed exactly, in the arithmetic of gemm.hip's GemvKernel, so its
/// logit equals the full head's bit for bit; the rows left out read -inf.
/// The row's argmax (the lowest token id on ties) and every candidate's
/// logit are therefore those of the full head.
namespace gufo::models::mistral5::rocm {

/// Activation rows of one screened head (decode and verification passes).
inline constexpr int kScreenTokens = 8;

/// Whether `head` can have a screen: MXINT8 or Q8_0, columns a multiple of
/// 512 (its shape alone: the upload measures before it allocates).
[[nodiscard]] bool ScreenSupported(const DenseMatrix& head);
/// Device bytes of the screen's codes, scales and bounds of `head`.
[[nodiscard]] std::size_t ScreenCodeBytes(const DenseMatrix& head);
[[nodiscard]] std::size_t ScreenScaleBytes(const DenseMatrix& head);
[[nodiscard]] std::size_t ScreenBoundBytes(const DenseMatrix& head);

/// Writes the screen of `head` (ScreenSupported) into `screen`'s buffers.
hipError_t BuildScreen(const DenseMatrix& head, const ScreenMatrix& screen,
                       hipStream_t stream);

/// Scratch of ScreenedHead for a `rows`-row head.
[[nodiscard]] std::size_t ScreenScratchBytes(int rows);

/// logits[t][0 .. rows) for the `tokens` (1 .. kScreenTokens) BF16 rows of
/// x (x_stride elements apart): every candidate's logit as the full head
/// gives it, -inf for the other rows; argmax[t] (device) the key of row t's
/// largest logit (ArgmaxToken).
hipError_t ScreenedHead(const DenseMatrix& head, const ScreenMatrix& screen,
                        const std::uint16_t* x, int x_stride, int tokens,
                        float* logits, void* scratch, std::uint64_t* argmax,
                        hipStream_t stream);

/// The token of an argmax key (ScreenedHead).
[[nodiscard]] inline std::int32_t ArgmaxToken(std::uint64_t key) {
  return static_cast<std::int32_t>(~static_cast<std::uint32_t>(key));
}

}  // namespace gufo::models::mistral5::rocm

#endif  // GUFO_MODELS_MISTRAL5_KERNELS_ROCM_HEAD_SCREEN_HPP_
