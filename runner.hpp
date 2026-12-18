#ifndef GUFO_MODELS_MISTRAL5_RUNNER_HPP_
#define GUFO_MODELS_MISTRAL5_RUNNER_HPP_

#include <gufo/ext/sampling.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace gufo::models::mistral5 {

/// Mistral's recommendation (model card): temperature 1.0, top-p 1.0,
/// min-p 0.005, for every reasoning effort.
[[nodiscard]] sampling::TextSamplingDefaults SamplingDefaults();

/// The provider's factory: loads the checkpoint directory and its Tekken
/// tokenizer. The context is the command's `--max-context`, or 131,072
/// tokens (the model's 1M would allocate about 5 GB of attention rows per
/// session).
[[nodiscard]] std::shared_ptr<ext::TextModelRunner> CreateMistral5TextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_RUNNER_HPP_
