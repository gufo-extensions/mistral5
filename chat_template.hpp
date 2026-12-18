#ifndef GUFO_MODELS_MISTRAL5_CHAT_TEMPLATE_HPP_
#define GUFO_MODELS_MISTRAL5_CHAT_TEMPLATE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/text.hpp>
#include <optional>
#include <string>
#include <vector>

#include "python_json.hpp"
#include "tekken.hpp"

namespace gufo::models::mistral5 {

/// The reasoning efforts the v15 model-settings block accepts.
enum class ReasoningEffort : std::uint8_t { kLow, kHigh, kMax };

/// Placeholder tokens of one image (`[IMG]`, `[IMG_BREAK]`, `[IMG_END]`),
/// or nullopt with `error` set.
using ImageTokenizer = std::function<std::optional<std::vector<TokenId>>(
    const ext::ChatMessage::ImagePart& image, std::string* error)>;

struct ChatEncodeOptions {
  ReasoningEffort effort{ReasoningEffort::kHigh};
  /// The `json_schema` setting (`response_format` json_object or
  /// json_schema), as the client sent it.
  std::optional<PyJson> json_schema;
  /// `continue_final_message`: the last message is an assistant turn the
  /// model continues (no `</s>`, trailing spaces of string content removed).
  bool continue_final{false};
  /// Without one, a request with images is rejected.
  ImageTokenizer images;
};

/// Where an image's placeholder tokens sit in the prompt.
struct EncodedImage {
  std::size_t offset{0};
  std::size_t count{0};
  const ext::ChatMessage::ImagePart* part{nullptr};
};

struct EncodedChat {
  std::vector<TokenId> tokens;
  std::vector<EncodedImage> images;
};

/// The prompt mistral-common 2.0's `InstructTokenizerV15` builds for
/// `request` (`encode_chat_completion` in test validation mode, as vLLM runs
/// it): `<s>`, then every normalised message, with the tools and model
/// settings before the first `[INST]`; nothing is appended for generation.
/// Requests the reference rejects return nullopt with `error` set.
///
/// Input as Gufo's chat decoder delivers it: `thought` is an assistant's
/// reasoning (a closed `[THINK]` block, placed by `parts` when given), a
/// `developer` message is a system message, and `framing_suffix` extends a
/// message's text. Differences that the input cannot express are listed in
/// docs/models/mistral-5-nano/spec/tokenizer.md.
[[nodiscard]] std::optional<EncodedChat> EncodeChat(
    const Tekken& tokenizer, const ext::ChatRequest& request,
    const ChatEncodeOptions& options, std::string* error);

/// `tekken.json`'s "image" section.
struct ImageTokenConfig {
  std::uint32_t patch_size{14};
  std::uint32_t max_image_size{1540};
  std::uint32_t spatial_merge_size{2};
};

/// An image's token grid: `columns` [IMG] per row, `rows` rows; the encoder
/// sees the image resized to columns x rows cells of patch x merge pixels.
struct ImageGrid {
  std::uint32_t columns{0};
  std::uint32_t rows{0};
};

/// `ImageEncoder._image_to_num_tokens`: an image larger than the maximum is
/// scaled to fit (Python rounding, at least one pixel), then each side is
/// covered by whole patch x merge cells.
[[nodiscard]] ImageGrid ImageTokenGrid(std::uint32_t width,
                                       std::uint32_t height,
                                       const ImageTokenConfig& config = {});

/// `([IMG] x columns + [IMG_BREAK]) x rows` with the last token `[IMG_END]`.
[[nodiscard]] std::optional<std::vector<TokenId>> ImagePlaceholders(
    const Tekken& tokenizer, ImageGrid grid, std::string* error);

/// The reasoning effort for a request: `low` for minimal and low effort or
/// disabled reasoning (the model always thinks), `max` for xhigh and max,
/// otherwise `high`, the reference default. `fallback` is the command line's
/// `--reasoning-effort` ("auto" or a level name) for requests without one.
[[nodiscard]] ReasoningEffort SelectReasoningEffort(
    const ReasoningOptions& reasoning, std::string_view fallback);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_CHAT_TEMPLATE_HPP_
