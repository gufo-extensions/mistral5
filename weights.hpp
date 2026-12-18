#ifndef GUFO_MODELS_MISTRAL5_WEIGHTS_HPP_
#define GUFO_MODELS_MISTRAL5_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/safetensors.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::mistral5 {

using StoredType = gufo::safetensors::Dtype;

/// One stored tensor: its bytes stay valid while the source lives.
struct TensorRef {
  std::string name;
  StoredType dtype{StoredType::kU8};
  std::vector<std::uint64_t> shape;
  const std::byte* data{nullptr};
  std::size_t bytes{0};

  [[nodiscard]] std::uint64_t Elements() const;
};

/// Where the weights come from, by checkpoint name (`layers.5.attention.wq.
/// weight`). The runtime binds names through this interface only, so a GGUF
/// source can stand beside the safetensors checkpoint later.
class WeightSource {
public:
  virtual ~WeightSource() = default;

  /// The tensor `name`, or null.
  [[nodiscard]] virtual const TensorRef* Find(std::string_view name) const = 0;
  /// Every tensor, in no particular order.
  [[nodiscard]] virtual std::vector<const TensorRef*> Tensors() const = 0;
  /// Drops resident pages once the weights live on the device; the bytes
  /// stay readable and fault back in on access.
  virtual void ReleasePages() const noexcept = 0;
  /// The mapped files that hold the tensors, for a device upload that reads
  /// them through their file handles (`hip::WeightUpload::CopyMapped` on a
  /// TensorRef's data).
  [[nodiscard]] virtual std::vector<core::GgufMappedRegion> UploadRegions()
      const = 0;
};

/// Maps Mistral's consolidated checkpoint: every shard that
/// `consolidated.safetensors.index.json` names, read-only. The index and the
/// shard headers must agree (each indexed tensor in its shard, no tensor in
/// two shards, none missing from the index). Null with `error` set otherwise.
[[nodiscard]] std::unique_ptr<WeightSource> OpenConsolidatedCheckpoint(
    const std::filesystem::path& model_root, std::string* error = nullptr);

/// A durable identity of the checkpoint for the disk cache: SHA-256 over
/// params.json, tekken.json and the index (whole files), and over every
/// indexed shard's name, size and safetensors header (tensor names, types,
/// shapes and offsets). The tensor bytes are not read: hashing 63 GB would
/// delay every start. Empty with `error` set when a file cannot be read.
[[nodiscard]] std::string CheckpointFingerprint(
    const std::filesystem::path& model_root, std::string* error = nullptr);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_WEIGHTS_HPP_
