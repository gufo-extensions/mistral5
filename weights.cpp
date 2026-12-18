#include "weights.hpp"

#include <array>
#include <exception>
#include <fstream>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace gufo::models::mistral5 {
namespace {

namespace json = gufo::json;

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

class ConsolidatedCheckpoint final : public WeightSource {
public:
  bool Open(const std::filesystem::path& root, std::string* error) {
    const auto index_path = root / "consolidated.safetensors.index.json";
    std::ifstream input(index_path, std::ios::binary);
    if (!input) {
      SetError(error, "cannot read " + index_path.string());
      return false;
    }
    std::ostringstream text;
    text << input.rdbuf();
    json::Value index;
    try {
      index = json::parse(text.str());
    } catch (const std::exception& failure) {
      SetError(error, index_path.filename().string() + ": " + failure.what());
      return false;
    }
    const json::Value* map = index.find("weight_map");
    if (map == nullptr || !map->is_object() || map->members().empty()) {
      SetError(error, index_path.filename().string() + " has no weight_map");
      return false;
    }
    std::map<std::string, std::vector<std::string>> by_shard;
    for (const auto& [name, shard] : map->members()) {
      const std::string& file = shard.str();
      if (file.empty() || file.find('/') != std::string::npos ||
          file.find('\\') != std::string::npos || file.front() == '.') {
        SetError(error, "weight_map names an invalid shard for " + name);
        return false;
      }
      by_shard[file].push_back(name);
    }
    tensors_.reserve(map->members().size());
    for (const auto& [file, names] : by_shard) {
      if (!OpenShard(root / file, names, error))
        return false;
    }
    if (tensors_.size() != map->members().size()) {
      SetError(error, "the shards hold " + std::to_string(tensors_.size()) +
                          " tensors, the index names " +
                          std::to_string(map->members().size()));
      return false;
    }
    return true;
  }

  const TensorRef* Find(std::string_view name) const override {
    const auto found = tensors_.find(std::string(name));
    return found == tensors_.end() ? nullptr : &found->second;
  }

  std::vector<const TensorRef*> Tensors() const override {
    std::vector<const TensorRef*> out;
    out.reserve(tensors_.size());
    for (const auto& [name, tensor] : tensors_)
      out.push_back(&tensor);
    return out;
  }

  std::vector<core::GgufMappedRegion> UploadRegions() const override {
    std::vector<core::GgufMappedRegion> regions;
    regions.reserve(mappings_.size());
    for (const auto& mapping : mappings_)
      regions.push_back({.data = mapping.data(),
                         .size = mapping.size(),
                         .file_descriptor = mapping.PlatformHandle()});
    return regions;
  }

  void ReleasePages() const noexcept override {
    for (const auto& mapping : mappings_)
      platform::ReleaseMappedPages(mapping.data(), mapping.size());
  }

private:
  bool OpenShard(const std::filesystem::path& path,
                 const std::vector<std::string>& indexed, std::string* error) {
    std::string open_error;
    auto mapping = platform::ReadOnlyMappedFile::Open(path, &open_error);
    if (!mapping.valid()) {
      SetError(error,
               "cannot map " + path.filename().string() + ": " + open_error);
      return false;
    }
    const auto* bytes = reinterpret_cast<const std::byte*>(mapping.data());
    safetensors::Header header;
    try {
      header = safetensors::Parse({bytes, mapping.size()});
    } catch (const std::exception& failure) {
      SetError(error, path.filename().string() + ": " + failure.what());
      return false;
    }
    std::unordered_map<std::string_view, bool> expected;
    for (const auto& name : indexed)
      expected.emplace(name, false);
    for (auto& tensor : header.tensors) {
      const auto found = expected.find(tensor.name);
      if (found == expected.end()) {
        SetError(error, path.filename().string() + " holds " + tensor.name +
                            ", which the index places elsewhere or omits");
        return false;
      }
      found->second = true;
      TensorRef ref;
      ref.name = tensor.name;
      ref.dtype = tensor.dtype;
      ref.shape = std::move(tensor.shape);
      ref.data = bytes + header.payload_offset + tensor.begin;
      ref.bytes = static_cast<std::size_t>(tensor.end - tensor.begin);
      if (!tensors_.emplace(tensor.name, std::move(ref)).second) {
        SetError(error, tensor.name + " is stored twice");
        return false;
      }
    }
    for (const auto& [name, seen] : expected) {
      if (!seen) {
        SetError(error,
                 path.filename().string() + " lacks " + std::string(name));
        return false;
      }
    }
    mappings_.push_back(std::move(mapping));
    return true;
  }

  std::vector<platform::ReadOnlyMappedFile> mappings_;
  std::unordered_map<std::string, TensorRef> tensors_;
};

}  // namespace

std::uint64_t TensorRef::Elements() const {
  std::uint64_t elements = 1;
  for (const auto dimension : shape)
    elements *= dimension;
  return elements;
}

std::unique_ptr<WeightSource> OpenConsolidatedCheckpoint(
    const std::filesystem::path& model_root, std::string* error) {
  auto checkpoint = std::make_unique<ConsolidatedCheckpoint>();
  if (!checkpoint->Open(model_root, error))
    return nullptr;
  return checkpoint;
}

std::string CheckpointFingerprint(const std::filesystem::path& model_root,
                                  std::string* error) {
  crypto::Sha256Hasher hasher;
  const auto update = [&](std::string_view bytes) {
    hasher.Update(std::span(reinterpret_cast<const std::uint8_t*>(bytes.data()),
                            bytes.size()));
  };
  // Each part as its length, then its bytes.
  const auto part = [&](std::string_view bytes) {
    update(std::to_string(bytes.size()) + ':');
    update(bytes);
  };
  part("mistral5-checkpoint-v1");
  const auto read = [&](const std::filesystem::path& path, std::string* text) {
    std::ifstream input(path, std::ios::binary);
    std::stringstream buffer;
    buffer << input.rdbuf();
    if (!input) {
      SetError(error, "cannot read " + path.string());
      return false;
    }
    *text = buffer.str();
    return true;
  };
  const char* const files[] = {"params.json", "tekken.json",
                               "consolidated.safetensors.index.json"};
  std::string index_text;
  for (const char* name : files) {
    std::string text;
    if (!read(model_root / name, &text))
      return {};
    part(name);
    part(text);
    if (std::string_view(name) == files[2])
      index_text = std::move(text);
  }
  std::set<std::string> shards;
  try {
    const json::Value index = json::parse(index_text);
    const json::Value* map = index.find("weight_map");
    if (map == nullptr || !map->is_object())
      throw std::runtime_error("no weight_map");
    for (const auto& [tensor, file] : map->members())
      shards.insert(file.str());
  } catch (const std::exception& failure) {
    SetError(error, std::string("consolidated.safetensors.index.json: ") +
                        failure.what());
    return {};
  }
  for (const auto& shard : shards) {
    const auto path = model_root / shard;
    std::ifstream input(path, std::ios::binary);
    std::array<unsigned char, 8> length_bytes{};
    input.read(reinterpret_cast<char*>(length_bytes.data()), 8);
    std::uint64_t length = 0;
    for (int i = 7; i >= 0; --i)
      length = (length << 8) | length_bytes[static_cast<std::size_t>(i)];
    std::error_code size_error;
    const auto size = std::filesystem::file_size(path, size_error);
    if (!input || size_error || length > size - 8) {
      SetError(error, "cannot read the safetensors header of " + path.string());
      return {};
    }
    std::string header(static_cast<std::size_t>(length), '\0');
    input.read(header.data(), static_cast<std::streamsize>(length));
    if (!input) {
      SetError(error, "cannot read the safetensors header of " + path.string());
      return {};
    }
    part(shard);
    part(std::to_string(size));
    part(header);
  }
  return hasher.FinishHex();
}

}  // namespace gufo::models::mistral5
