#ifndef GUFO_MODELS_MISTRAL5_PROBE_HPP_
#define GUFO_MODELS_MISTRAL5_PROBE_HPP_

#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <string_view>

namespace gufo::models::mistral5 {

/// `model_root` is a Mistral-format checkpoint directory of Mistral 5 Nano:
/// a `params.json` that Config accepts, beside `tekken.json` and
/// `consolidated.safetensors.index.json`; or the trunk's (first) GGUF file
/// (spec gguf.md 1).
[[nodiscard]] bool ProbeMistral5(std::string_view model_root);

/// `reader` is a Mistral 5 Nano trunk (architecture `nemochonk`).
[[nodiscard]] bool ProbeMistral5Gguf(const core::GgufReader& reader);

/// Like ProbeMistral5, and checks that every shard the index names exists.
/// `error` says what is missing.
[[nodiscard]] bool ResolveMistral5Artifacts(std::string_view model_root,
                                            std::string* error = nullptr);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_PROBE_HPP_
