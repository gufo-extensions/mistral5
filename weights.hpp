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

/// GGML blocks a GGUF tensor may hold instead of plain elements (dtype kU8,
/// `shape` in elements; spec gguf.md 4).
enum class GgmlBlocks : std::uint8_t {
  kNone,
  /// 34 bytes per 32 elements: an F16 scale d, then 32 int8 codes q; element
  /// j is q[j] * d.
  kQ8_0,
  /// 17 bytes per 32 elements: an E8M0 scale, then 16 bytes of E2M1 codes,
  /// element j < 16 in the low nibble of byte j, element j + 16 in its high
  /// nibble.
  kMxfp4,
};

/// Rows a GGUF stores update-major (spec gguf.md 3.3): the model's row
/// (h, u, i) sits at stored row (u, h, i). `heads` 0: rows in order.
struct UpdateOrder {
  std::uint32_t heads{0};
  std::uint32_t updates{0};
  std::uint32_t per_update{0};  ///< rows per head and update

  [[nodiscard]] bool identity() const noexcept { return heads == 0; }
  /// The stored row of the model's row `row`.
  [[nodiscard]] std::uint64_t StoredRow(std::uint64_t row) const noexcept {
    if (heads == 0)
      return row;
    const std::uint64_t i = row % per_update;
    const std::uint64_t u = row / per_update % updates;
    const std::uint64_t h = row / per_update / updates;
    return (u * heads + h) * per_update + i;
  }
};

/// One stored tensor: its bytes stay valid while the source lives. A matrix
/// has shape [rows, columns] (the GGUF's dimensions reversed).
struct TensorRef {
  std::string name;
  StoredType dtype{StoredType::kU8};
  std::vector<std::uint64_t> shape;
  const std::byte* data{nullptr};
  std::size_t bytes{0};
  GgmlBlocks blocks{GgmlBlocks::kNone};
  UpdateOrder order{};

  [[nodiscard]] std::uint64_t Elements() const;
};

/// Where the weights come from, by name: the consolidated checkpoint's
/// (`layers.5.attention.wq.weight`) or a GGUF's (`blk.3.attn_q.weight`).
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
