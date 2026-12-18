#ifndef GUFO_MODELS_MISTRAL5_VISION_ENCODER_HPP_
#define GUFO_MODELS_MISTRAL5_VISION_ENCODER_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include "kernels/rocm/device_model.hpp"
#include "kernels/rocm/gemm.hpp"

namespace gufo::models::mistral5 {

/// Runs the vision encoder and projector of DeviceVision on one image at a
/// time (spec vision.md 4, 5), on its own stream and scratch.
class VisionEncoder {
public:
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  /// Scratch for images of up to `max_patches` patches (at most
  /// (image_size / patch_size)^2).
  [[nodiscard]] static std::unique_ptr<VisionEncoder> Create(
      const rocm::DeviceVision& vision, int max_patches,
      std::string* error = nullptr);

  /// Called after each encoder layer with its index, on the calling thread;
  /// the layer's work may still be queued on stream().
  using LayerCallback = std::function<void(int layer)>;

  /// Encodes one image: `patches` are PackPatches' BF16 rows
  /// [patch_rows * patch_cols][kVisionPatchColumns]; `out` (device) gets
  /// (patch_rows / 2) * (patch_cols / 2) rows of model_hidden BF16 values,
  /// row-major over the token grid. Asynchronous on stream() once the
  /// patches are uploaded.
  bool Encode(std::span<const std::uint16_t> patches, int patch_rows,
              int patch_cols, std::uint16_t* out, std::string* error = nullptr,
              const LayerCallback& after_layer = {});

  /// The last Encode's encoder output before the projector, [patches]
  /// [hidden] on the device (valid until the next Encode).
  [[nodiscard]] const std::uint16_t* encoder_rows() const noexcept {
    return x_;
  }
  [[nodiscard]] const VisionConfig& config() const noexcept {
    return vision_.config();
  }
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }
  [[nodiscard]] int max_patches() const noexcept { return max_patches_; }
  [[nodiscard]] std::size_t ScratchBytes() const noexcept { return bytes_; }

private:
  explicit VisionEncoder(const rocm::DeviceVision& vision) : vision_(vision) {}

  const rocm::DeviceVision& vision_;
  int max_patches_{0};
  hipStream_t stream_{nullptr};
  std::uint16_t* patches_{nullptr};  ///< [N][640]
  std::uint16_t* x_{nullptr};        ///< residual stream [N][hidden]
  std::uint16_t* a_{nullptr};        ///< norm out, wo out [N][hidden]
  std::uint16_t* attn_{nullptr};     ///< attention out, w2 out [N][hidden]
  std::uint16_t* big_{nullptr};      ///< qkv, gate|up, merged [N][2 * inner]
  std::uint16_t* m_{
      nullptr};  ///< SwiGLU out, adapter [N][inner]; attention Q, K, V^T
  rocm::ProductScratch scratch_;
  std::size_t bytes_{0};
};

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_VISION_ENCODER_HPP_
