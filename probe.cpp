#include "probe.hpp"

#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <set>
#include <string>
#include <system_error>

#include "config.hpp"
#include "gguf_model.hpp"

namespace gufo::models::mistral5 {

namespace {

constexpr const char* kParams = "params.json";
constexpr const char* kTokenizer = "tekken.json";
constexpr const char* kIndex = "consolidated.safetensors.index.json";

bool IsFile(const std::filesystem::path& path) {
  std::error_code code;
  return std::filesystem::is_regular_file(path, code);
}

bool Fail(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
  return false;
}

/// The checkpoint's model and its files, without reading the shards.
bool CheckLayout(const std::filesystem::path& root, std::string* error) {
  std::error_code code;
  if (!std::filesystem::is_directory(root, code))
    return Fail(error, root.string() + " is not a directory");
  for (const char* file : {kParams, kTokenizer, kIndex})
    if (!IsFile(root / file))
      return Fail(error, "Mistral 5 checkpoint lacks " + std::string(file));
  std::string config_error;
  if (!LoadConfig(root.string(), &config_error).has_value())
    return Fail(error, config_error);
  return true;
}

}  // namespace

bool ProbeMistral5(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    if (IsGgufPath(path)) {
      if (!IsFile(path))
        return false;
      std::string error;
      const auto reader = core::GgufReader::OpenFile(
          path.string(), &error, {.allow_unsized_tensors = true});
      return reader && ProbeMistral5Gguf(*reader);
    }
    return CheckLayout(path, nullptr);
  } catch (...) {
    return false;
  }
}

bool ProbeMistral5Gguf(const core::GgufReader& reader) {
  try {
    return IsNemochonkTrunk(reader);
  } catch (...) {
    return false;
  }
}

bool ResolveMistral5Artifacts(std::string_view model_root, std::string* error) {
  try {
    const std::filesystem::path root(model_root);
    if (!CheckLayout(root, error))
      return false;
    std::ifstream file(root / kIndex, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    const json::Value index = json::parse(text);
    const json::Value* map = index.find("weight_map");
    if (map == nullptr || !map->is_object() || map->members().empty())
      return Fail(error, std::string(kIndex) + " has no weight_map");
    std::set<std::string> shards;
    for (const auto& [name, shard] : map->members()) {
      if (!shard.is_string())
        return Fail(error,
                    std::string(kIndex) + ": " + name + " names no shard file");
      shards.insert(shard.str());
    }
    for (const std::string& shard : shards) {
      if (shard.find('/') != std::string::npos || shard.starts_with('.'))
        return Fail(error, std::string(kIndex) + " names shard " + shard +
                               " outside the checkpoint");
      if (!IsFile(root / shard))
        return Fail(error, "Mistral 5 checkpoint lacks " + shard);
    }
    return true;
  } catch (const std::exception& failure) {
    return Fail(error, failure.what());
  }
}

}  // namespace gufo::models::mistral5
