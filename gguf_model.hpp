#ifndef GUFO_MODELS_MISTRAL5_GGUF_MODEL_HPP_
#define GUFO_MODELS_MISTRAL5_GGUF_MODEL_HPP_

#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "checkpoint.hpp"
#include "config.hpp"
#include "tekken.hpp"
#include "weights.hpp"

/// Mistral 5 Nano from the GGUF files of llama.cpp's converter
/// (architecture `nemochonk`; spec gguf.md).
namespace gufo::models::mistral5 {

/// GGML MXFP4, a type Gufo's reader does not size (gguf.md 1): compared
/// before a switch, never a case label.
inline constexpr core::GgmlType kGgmlMxfp4 = core::GgmlType(39);

/// The files of a GGUF model (gguf.md 1).
struct GgufFiles {
  std::filesystem::path trunk;   ///< the trunk's (first) file
  std::filesystem::path mtp;     ///< the MTP block, or empty
  std::filesystem::path mmproj;  ///< the vision encoder, or empty
};

/// Whether `path` names a GGUF file (by its extension).
[[nodiscard]] bool IsGgufPath(const std::filesystem::path& path);

/// `trunk` with the MTP and vision files found beside it: `mtp-*.gguf` and
/// `mmproj-*.gguf` in the trunk's directory or its parent (Unsloth keeps each
/// variant's trunk in a subdirectory), the first by name when several match.
[[nodiscard]] GgufFiles FindGgufSidecars(const std::filesystem::path& trunk);

/// The architecture from a trunk's metadata (gguf.md 2), with the MTP
/// module when `mtp` is given and the vision encoder when `mmproj` is.
/// Nullopt with `error` for anything this runtime does not implement.
[[nodiscard]] std::optional<Config> ConfigFromGguf(
    const core::GgufReader& trunk, const core::GgufReader* mtp,
    const core::GgufReader* mmproj, std::string* error = nullptr);

/// Whether `reader` is a trunk this extension runs.
[[nodiscard]] bool IsNemochonkTrunk(const core::GgufReader& reader);

/// Tekken from the trunk's `tokenizer.ggml.*` (gguf.md 7): control tokens
/// by name, the others' GPT-2 byte-level strings as bytes, IDs as ranks.
[[nodiscard]] std::shared_ptr<const Tekken> TekkenFromGguf(
    const core::GgufReader& trunk, std::string* error = nullptr);

/// The tokenizer of a checkpoint directory (its tekken.json) or of a GGUF
/// trunk (TekkenFromGguf).
[[nodiscard]] std::shared_ptr<const Tekken> LoadTokenizer(
    const std::filesystem::path& model, std::string* error = nullptr);

/// The opened files as one weight source under their GGUF names. Derived
/// tensors: one expert of `blk.b.ffn_{up,down}_exps.weight` as `<name>#e`,
/// and the q, k and v channels of `blk.b.ssm_conv1d.weight` as `<name>#q`,
/// `#k`, `#v`. The update-major rows of GDP k, v and beta carry their
/// UpdateOrder. The MTP file's own embedding and head are not exposed: the
/// module shares the trunk's (model.md 9).
class GgufModel final : public WeightSource {
public:
  ~GgufModel() override;
  [[nodiscard]] static std::unique_ptr<GgufModel> Open(
      const GgufFiles& files, std::string* error = nullptr);

  [[nodiscard]] const GgufFiles& files() const noexcept { return files_; }
  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] const core::GgufReader& trunk() const noexcept {
    return *trunk_;
  }

  /// The trunk and, with an MTP file, the MTP module, checking types and
  /// shapes (as BindCheckpoint).
  [[nodiscard]] std::optional<CheckpointWeights> Bind(
      std::string* error = nullptr) const;
  /// The vision encoder of the mmproj file.
  [[nodiscard]] std::optional<VisionWeights> BindVision(
      std::string* error = nullptr) const;

  const TensorRef* Find(std::string_view name) const override;
  std::vector<const TensorRef*> Tensors() const override;
  void ReleasePages() const noexcept override;
  std::vector<core::GgufMappedRegion> UploadRegions() const override;

private:
  GgufModel() = default;
  bool AddFile(const core::GgufReader& reader, bool mtp_file,
               std::string* error);
  bool Derive(std::string* error);

  GgufFiles files_;
  std::unique_ptr<core::GgufReader> trunk_;
  std::unique_ptr<core::GgufReader> mtp_;
  std::unique_ptr<core::GgufReader> mmproj_;
  Config config_;
  std::unordered_map<std::string, TensorRef> tensors_;
};

/// A durable identity of the files for the disk cache: SHA-256 over each
/// file's name, size and header (metadata and tensor table), without the
/// tensor bytes.
[[nodiscard]] std::string GgufFingerprint(const GgufFiles& files,
                                          std::string* error = nullptr);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_GGUF_MODEL_HPP_
