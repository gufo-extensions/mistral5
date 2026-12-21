#ifndef GUFO_MODELS_MISTRAL5_TEKKEN_HPP_
#define GUFO_MODELS_MISTRAL5_TEKKEN_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::mistral5 {

using TokenId = std::int32_t;

/// What Decode does with special tokens (IDs below num_special()).
enum class SpecialPolicy : std::uint8_t {
  kIgnore,  ///< Drop them (mistral-common's default).
  kKeep,    ///< Write their names, such as "[THINK]".
};

/// Mistral's Tekken tokenizer (`tekken.json`): byte-level BPE over tiktoken
/// ranks without a merges list, after the o200k-style split of
/// `config.pattern`. IDs 0..num_special()-1 are special tokens; a regular
/// token's ID is its rank plus num_special(). Text never encodes to special
/// tokens: "[INST]" in user text is plain bytes.
class Tekken {
public:
  /// Reads `tekken.json`; nullopt with `error` set when the file does not
  /// have the layout this class implements (version v15, 1000 specials, the
  /// pattern below).
  [[nodiscard]] static std::shared_ptr<const Tekken> Load(
      std::string_view path, std::string* error = nullptr);
  /// The tokenizer of `pieces` (ID -> special token name below
  /// `num_special`, regular token bytes above, by rank), as a GGUF holds
  /// them; nullopt with `error` when the ranks do not start with the 256
  /// single bytes, a token is empty or two share their bytes.
  [[nodiscard]] static std::shared_ptr<const Tekken> FromPieces(
      std::vector<std::string> pieces, std::int32_t num_special,
      std::string* error = nullptr);

  /// Regular tokens of `text`, no BOS or EOS. Malformed UTF-8 is encoded as
  /// if each maximal ill-formed subsequence were U+FFFD.
  [[nodiscard]] std::vector<TokenId> Encode(std::string_view text) const;

  /// The text of `ids`. Runs of regular tokens are decoded separately, each
  /// with U+FFFD for every maximal ill-formed subsequence, as mistral-common
  /// does. Returns nullopt for an ID outside the vocabulary.
  [[nodiscard]] std::optional<std::string> Decode(
      std::span<const TokenId> ids,
      SpecialPolicy policy = SpecialPolicy::kIgnore) const;

  /// The raw bytes of a regular token, or a special token's name.
  [[nodiscard]] std::string_view Piece(TokenId id) const;
  [[nodiscard]] bool IsSpecial(TokenId id) const noexcept {
    return id >= 0 && id < num_special_;
  }
  /// The ID of a special token by name ("[INST]"), or nullopt.
  [[nodiscard]] std::optional<TokenId> SpecialId(std::string_view name) const;

  [[nodiscard]] std::int32_t vocab_size() const noexcept {
    return static_cast<std::int32_t>(pieces_.size());
  }
  [[nodiscard]] std::int32_t num_special() const noexcept {
    return num_special_;
  }
  [[nodiscard]] TokenId bos() const noexcept { return bos_; }
  [[nodiscard]] TokenId eos() const noexcept { return eos_; }

  Tekken(const Tekken&) = delete;
  Tekken& operator=(const Tekken&) = delete;
  ~Tekken();

private:
  struct Ranks;
  Tekken();

  void EncodePiece(std::string_view bytes, std::vector<TokenId>* out) const;

  std::int32_t num_special_{0};
  TokenId bos_{1};
  TokenId eos_{2};
  /// ID -> bytes (regular) or name (special).
  std::vector<std::string> pieces_;
  std::unique_ptr<Ranks> ranks_;
};

/// The pieces the pre-tokenizer splits `text` into, as byte ranges; `text`
/// must be valid UTF-8. Exposed for tests.
[[nodiscard]] std::vector<std::string_view> SplitPieces(std::string_view text);

/// `bytes` with every maximal ill-formed UTF-8 subsequence replaced by
/// U+FFFD (Unicode's and CPython's "replace" rule).
[[nodiscard]] std::string ReplaceInvalidUtf8(std::string_view bytes);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_TEKKEN_HPP_
