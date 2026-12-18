#include "vision_prompt.hpp"

#include <algorithm>
#include <exception>
#include <gufo/ext/sha256.hpp>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace gufo::models::mistral5 {
namespace {

/// Names what an image's embedding rows are computed from; changing the
/// preprocessing must change it, so that cached states of other prompts
/// don't match.
constexpr std::string_view kPreprocessing =
    "mistral5-image-v1;exif-oriented;alpha-on-white;cv-inter-area-f32;"
    "mistral-common-normalized;bf16-patches";

void AddU32(crypto::Sha256Hasher& hasher, std::uint32_t value) {
  const std::uint8_t bytes[4] = {static_cast<std::uint8_t>(value),
                                 static_cast<std::uint8_t>(value >> 8),
                                 static_cast<std::uint8_t>(value >> 16),
                                 static_cast<std::uint8_t>(value >> 24)};
  hasher.Update(bytes);
}

void AddText(crypto::Sha256Hasher& hasher, std::string_view text) {
  AddU32(hasher, static_cast<std::uint32_t>(text.size()));
  hasher.Update(std::span(reinterpret_cast<const std::uint8_t*>(text.data()),
                          text.size()));
}

/// The prompt's cache identities from its images' contents and offsets:
/// a running digest over one digest per image.
void SetIdentities(VisionPrompt& prompt) {
  prompt.prefix_identities.clear();
  prompt.cache_identity.clear();
  crypto::Sha256Hasher all;
  for (std::size_t k = 0; k < prompt.images.size(); ++k) {
    if (k == 0) {
      prompt.prefix_identities.emplace_back();
    } else {
      const auto digest = all.Digest();
      prompt.prefix_identities.emplace_back(digest.begin(), digest.end());
    }
    crypto::Sha256Hasher one;
    one.Update(prompt.images[k].content);
    AddU32(one, prompt.images[k].offset);
    all.Update(one.Finish());
  }
  if (!prompt.images.empty()) {
    const auto digest = all.Digest();
    prompt.cache_identity.assign(digest.begin(), digest.end());
  }
}

}  // namespace

ImageTokenConfig ImageTokensOf(const VisionConfig& config) {
  return {.patch_size = config.patch_size,
          .max_image_size = config.image_size,
          .spatial_merge_size = config.spatial_merge_size};
}

ImageTokenConfig ImageTokensFor(const ImageTokenConfig& config,
                                ext::ChatMessage::ImageDetail detail) {
  ImageTokenConfig out = config;
  if (detail == ext::ChatMessage::ImageDetail::kLow)
    out.max_image_size = std::min(out.max_image_size, kLowDetailMaxSide);
  return out;
}

ImageTokenizer ImageCatalog::Placeholders() {
  return [this](const ext::ChatMessage::ImagePart& part,
                std::string* error) -> std::optional<std::vector<TokenId>> {
    const auto fail = [&](std::string message) {
      if (error != nullptr)
        *error = std::move(message);
      return std::nullopt;
    };
    if (!part.bytes)
      return fail("an image has no data");
    const Key key{part.bytes.get(), part.detail};
    auto found = entries_.find(key);
    if (found == entries_.end()) {
      Entry entry;
      entry.config = ImageTokensFor(config_, part.detail);
      try {
        entry.image = DecodeModelImage(*part.bytes);
      } catch (const std::exception& e) {
        return fail(std::string("an image cannot be decoded: ") + e.what());
      }
      entry.grid =
          ImageTokenGrid(entry.image.width, entry.image.height, entry.config);
      std::string placeholder_error;
      auto tokens =
          ImagePlaceholders(*tokenizer_, entry.grid, &placeholder_error);
      if (!tokens)
        return fail(placeholder_error);
      entry.placeholders = std::move(*tokens);
      found = entries_.emplace(key, std::move(entry)).first;
    }
    return found->second.placeholders;
  };
}

const ImageCatalog::Entry* ImageCatalog::Find(
    const ext::ChatMessage::ImagePart& part) const {
  const auto found = entries_.find(Key{part.bytes.get(), part.detail});
  return found == entries_.end() ? nullptr : &found->second;
}

VisionPrompt ExpandImages(EncodedChat encoded, const ImageCatalog& catalog,
                          std::string_view encoder_identity, bool preprocess) {
  VisionPrompt prompt;
  prompt.tokens = std::move(encoded.tokens);
  for (std::size_t k = 0; k < encoded.images.size(); ++k) {
    const EncodedImage& at = encoded.images[k];
    const ImageCatalog::Entry* entry =
        at.part != nullptr ? catalog.Find(*at.part) : nullptr;
    if (entry == nullptr)
      throw std::invalid_argument("image " + std::to_string(k + 1) +
                                  " was not decoded");
    if (at.count != entry->placeholders.size() ||
        at.offset + at.count > prompt.tokens.size())
      throw std::invalid_argument("image " + std::to_string(k + 1) +
                                  " does not match its placeholders");
    // The grid fixes the resized size, so the content digest need not name
    // the detail.
    const ImageTokenConfig& config = entry->config;
    PromptImage image;
    image.grid = entry->grid;
    image.offset = static_cast<std::uint32_t>(at.offset);
    image.tokens = static_cast<std::uint32_t>(at.count);
    image.patch_rows = entry->grid.rows * config.spatial_merge_size;
    image.patch_columns = entry->grid.columns * config.spatial_merge_size;
    if (preprocess) {
      const PreparedImage prepared = PrepareImage(entry->image, config);
      if (prepared.grid.rows != entry->grid.rows ||
          prepared.grid.columns != entry->grid.columns ||
          prepared.PatchRows(config.patch_size) != image.patch_rows ||
          prepared.PatchColumns(config.patch_size) != image.patch_columns)
        throw std::logic_error("image grid and preprocessing disagree");
      auto patches = std::make_shared<std::vector<std::uint16_t>>(
          std::size_t{image.patch_rows} * image.patch_columns * kPatchRowPitch);
      PackPatches(prepared, config.patch_size, kPatchRowPitch, *patches);
      image.patches = std::move(patches);
    }
    crypto::Sha256Hasher content;
    AddText(content, kPreprocessing);
    AddText(content, encoder_identity);
    AddU32(content, image.grid.rows);
    AddU32(content, image.grid.columns);
    AddU32(content, entry->image.width);
    AddU32(content, entry->image.height);
    content.Update(entry->image.rgb);
    image.content = content.Finish();
    prompt.images.push_back(std::move(image));
  }
  SetIdentities(prompt);
  return prompt;
}

std::optional<VisionPrompt> RealignImages(const VisionPrompt& prompt,
                                          std::span<const std::uint32_t> tokens,
                                          std::size_t common, std::size_t seam,
                                          std::size_t aligned_seam) {
  if (common > seam || common > aligned_seam || aligned_seam > tokens.size())
    return std::nullopt;
  VisionPrompt out;
  out.tokens.reserve(tokens.size());
  for (const std::uint32_t t : tokens) {
    if (t > static_cast<std::uint32_t>(std::numeric_limits<TokenId>::max()))
      return std::nullopt;
    out.tokens.push_back(static_cast<TokenId>(t));
  }
  // Where the next image inside [common, seam) may begin.
  std::size_t from = common;
  for (const PromptImage& image : prompt.images) {
    const std::size_t first = image.offset;
    const std::size_t end = first + image.tokens;
    if (end > prompt.tokens.size())
      return std::nullopt;
    std::size_t moved = 0;
    if (end > common && first < seam) {
      if (first < common || end > seam)
        return std::nullopt;
      const auto placeholders =
          std::span(prompt.tokens).subspan(first, image.tokens);
      const auto window = std::span(out.tokens).first(aligned_seam);
      const auto at = std::ranges::search(window.subspan(from), placeholders);
      if (at.empty())
        return std::nullopt;
      moved = static_cast<std::size_t>(at.begin() - window.begin());
      from = moved + image.tokens;
    } else {
      moved = first >= seam ? first - seam + aligned_seam : first;
      if (moved + image.tokens > out.tokens.size() ||
          !std::ranges::equal(
              std::span(out.tokens).subspan(moved, image.tokens),
              std::span(prompt.tokens).subspan(first, image.tokens)))
        return std::nullopt;
    }
    if (moved > std::numeric_limits<std::uint32_t>::max())
      return std::nullopt;
    PromptImage copy = image;
    copy.offset = static_cast<std::uint32_t>(moved);
    out.images.push_back(std::move(copy));
  }
  SetIdentities(out);
  return out;
}

}  // namespace gufo::models::mistral5
