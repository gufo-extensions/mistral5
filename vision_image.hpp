#ifndef GUFO_MODELS_MISTRAL5_VISION_IMAGE_HPP_
#define GUFO_MODELS_MISTRAL5_VISION_IMAGE_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "chat_template.hpp"

/// Image preprocessing for the vision encoder (docs/models/mistral-5-nano/
/// spec/vision.md section 3). From decoded 8-bit RGB pixels on, every float
/// is the one mistral-common's ImageEncoder produces (OpenCV's INTER_AREA on
/// float32 included); this file is built with -ffp-contract=off for that.
namespace gufo::models::mistral5 {

/// Values per patch row as the encoder reads them: 3 * 14 * 14 = 588,
/// zero-padded to whole product steps of 64.
inline constexpr std::size_t kPatchRowPitch = 640;

/// Packed RGB8, row-major.
struct RgbImage {
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::vector<std::uint8_t> rgb;
};

/// PNG, JPEG or WebP bytes as the encoder sees them (spec vision.md 3.1 and
/// 8): transparency composited onto white as Pillow does
/// (round((255 (255 - a) + c a) / 255)), EXIF orientation applied (JPEG
/// APP1, PNG eXIf; a deliberate difference from mistral-common, which
/// encodes the stored grid). Throws std::invalid_argument for undecodable
/// input, as Gufo's decoders do.
[[nodiscard]] RgbImage DecodeModelImage(std::span<const std::uint8_t> bytes);

/// RGBA8 composited onto white, as Pillow's paste onto a white canvas.
[[nodiscard]] RgbImage CompositeOnWhite(std::uint32_t width,
                                        std::uint32_t height,
                                        std::span<const std::uint8_t> rgba);

/// The EXIF orientation (1 to 8) of PNG bytes, from an eXIf chunk; 1 when
/// there is none.
[[nodiscard]] unsigned PngExifOrientation(std::span<const std::uint8_t> bytes);

/// `image` turned as EXIF orientation `orientation` asks (1 leaves it).
[[nodiscard]] RgbImage Orient(RgbImage image, unsigned orientation);

/// `cv2.resize(src, (dst_width, dst_height), interpolation=INTER_AREA)` on
/// a float32 image of `channels` interleaved channels (spec vision.md 3.3).
[[nodiscard]] std::vector<float> ResizeArea(std::span<const float> src,
                                            int src_width, int src_height,
                                            int channels, int dst_width,
                                            int dst_height);

/// An image ready for the encoder: the token grid and the normalized pixels
/// (spec vision.md 3.2 to 3.4), channel-major [3][height][width] with
/// width = 28 columns and height = 28 rows.
struct PreparedImage {
  ImageGrid grid;
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::vector<float> pixels;

  [[nodiscard]] std::uint32_t PatchColumns(std::uint32_t patch) const {
    return width / patch;
  }
  [[nodiscard]] std::uint32_t PatchRows(std::uint32_t patch) const {
    return height / patch;
  }
};

[[nodiscard]] PreparedImage PrepareImage(const RgbImage& image,
                                         const ImageTokenConfig& config = {});

/// The patches as the encoder's first product reads them (spec vision.md
/// 3.5): BF16 rows of 3 * patch * patch values in (channel, row, column)
/// order, row-major over the patch grid, each row `row_pitch` values long
/// with zeros after the patch. `out` holds rows * row_pitch values.
void PackPatches(const PreparedImage& image, std::uint32_t patch,
                 std::size_t row_pitch, std::span<std::uint16_t> out);

/// The 2D RoPE factors of the vision encoder (spec vision.md 4.3), as vLLM
/// builds them in FP32: per patch row r, (cos, sin) of r * freqs[2i], and per
/// patch column q, (cos, sin) of q * freqs[2i + 1], for i < head_dim / 4,
/// with freqs[k] = 1 / theta^(2k / head_dim). `rows` and `cols` get
/// [side][head_dim / 4][2] floats, side = image_size / patch_size.
void VisionRopeTable(std::uint32_t head_dim, std::uint32_t side, float theta,
                     std::vector<float>* rows, std::vector<float>* cols);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_VISION_IMAGE_HPP_
