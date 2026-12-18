#ifndef GUFO_MODELS_MISTRAL5_VISION_PROMPT_HPP_
#define GUFO_MODELS_MISTRAL5_VISION_PROMPT_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "config.hpp"
#include "tekken.hpp"
#include "vision_image.hpp"

/// Images in a chat prompt (spec vision.md 6, tokenizer.md 3.6): where their
/// placeholder tokens sit, what the encoder reads, and the cache identities
/// that stand for their embedding rows.
namespace gufo::models::mistral5 {

/// The token grid parameters of `config`'s vision encoder.
[[nodiscard]] ImageTokenConfig ImageTokensOf(const VisionConfig& config);

/// The longest side `detail: low` resizes an image to fit, as
/// `max_image_size` (spec vision.md 8). mistral-common has no such hint.
inline constexpr std::uint32_t kLowDetailMaxSide = 512;

/// `config` for an image with `detail`.
[[nodiscard]] ImageTokenConfig ImageTokensFor(
    const ImageTokenConfig& config, ext::ChatMessage::ImageDetail detail);

/// Decodes each image of a request once, for every encoding of it (the
/// prompt and the continuations PreparePrompt compares it with): images are
/// told apart by their byte buffers, which copies of the request share, and
/// their detail.
class ImageCatalog {
public:
  ImageCatalog(const Tekken& tokenizer, const ImageTokenConfig& config)
      : tokenizer_(&tokenizer), config_(config) {}

  /// ChatEncodeOptions::images for this catalog, valid while it lives.
  [[nodiscard]] ImageTokenizer Placeholders();

  struct Entry {
    RgbImage image;
    /// The grid parameters for the image's detail.
    ImageTokenConfig config;
    ImageGrid grid;
    std::vector<TokenId> placeholders;
  };
  /// The decoded image behind `part`; null when Placeholders() has not seen
  /// it.
  [[nodiscard]] const Entry* Find(
      const ext::ChatMessage::ImagePart& part) const;
  [[nodiscard]] const ImageTokenConfig& config() const noexcept {
    return config_;
  }

private:
  const Tekken* tokenizer_;
  ImageTokenConfig config_;
  using Key = std::pair<const std::vector<std::uint8_t>*,
                        ext::ChatMessage::ImageDetail>;
  std::map<Key, Entry> entries_;
};

/// One image of an encoded prompt.
struct PromptImage {
  ImageGrid grid;
  /// Position of its first [IMG].
  std::uint32_t offset{0};
  /// Its placeholder tokens: grid.rows * (grid.columns + 1).
  std::uint32_t tokens{0};
  /// PackPatches' BF16 rows (kPatchRowPitch values per patch), row-major
  /// over PatchRows() x PatchColumns() patches; null when the prompt was only
  /// sized.
  std::shared_ptr<const std::vector<std::uint16_t>> patches;
  std::uint32_t patch_rows{0};
  std::uint32_t patch_columns{0};
  /// Digest of what its embedding rows are computed from: the
  /// preprocessing, the encoder, the grid and the decoded pixels. Its cache
  /// identity adds `offset`.
  std::array<std::uint8_t, 32> content{};

  /// Embedding rows: one per [IMG].
  [[nodiscard]] std::uint32_t Rows() const noexcept {
    return grid.rows * grid.columns;
  }
  /// Prompt position of the [IMG] that takes embedding row `k` (row-major
  /// over the grid): each grid row of [IMG] is followed by an [IMG_BREAK],
  /// the last by [IMG_END].
  [[nodiscard]] std::uint32_t RowPosition(std::uint32_t k) const noexcept {
    return offset + k / grid.columns * (grid.columns + 1) + k % grid.columns;
  }
};

struct VisionPrompt {
  std::vector<TokenId> tokens;
  std::vector<PromptImage> images;
  /// Identity of all images (empty without images), and per image the
  /// identity of the images before it (empty for the first). Each image's
  /// part covers the preprocessing, the encoder, its place and grid, and its
  /// decoded pixels.
  std::vector<std::uint8_t> cache_identity;
  std::vector<std::vector<std::uint8_t>> prefix_identities;
};

/// The images of `encoded` (EncodeChat with `catalog`'s placeholders), with
/// their patches when `preprocess`. `encoder_identity` names the encoder
/// whose embeddings the identities stand for. Throws std::invalid_argument
/// when an image is missing from the catalog or its placeholders disagree
/// with its grid.
[[nodiscard]] VisionPrompt ExpandImages(EncodedChat encoded,
                                        const ImageCatalog& catalog,
                                        std::string_view encoder_identity,
                                        bool preprocess);

/// `prompt` for `tokens`, another tokenization of its text that keeps its
/// first `common` tokens and continues with its tokens from `seam` on at
/// `aligned_seam` (TextPromptContext::Realigned): images before `common`
/// stay, images at or after `seam` move by `aligned_seam - seam`, and images
/// inside [common, seam) move, in order, to where `tokens` repeats their
/// placeholders before `aligned_seam`. Null when an image straddles `common`
/// or `seam`, its placeholders are not found, or a moved image does not fit.
[[nodiscard]] std::optional<VisionPrompt> RealignImages(
    const VisionPrompt& prompt, std::span<const std::uint32_t> tokens,
    std::size_t common, std::size_t seam, std::size_t aligned_seam);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_VISION_PROMPT_HPP_
