#include <gufo/ext/generated/mistral5_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "runner.hpp"
#include "tool_calls.hpp"

// The runner serves the checkpoint directory; `gufo prompt`, `chat` and
// `bench` use Gufo's runner-based drivers.
void mistral5_provider_register(gufo::ext::Registry& registry) {
  namespace mistral5 = gufo::models::mistral5;
  registry.AddProvider(
      gufo::ext::generated::extension_mistral5::kProvider_mistral5_nano);
  gufo::ext::RegisterToolDialect(mistral5::MistralToolDialect());
  registry.AddTextProvider({
      .id = "mistral5-nano",
      .probe = &mistral5::ProbeMistral5,
      .probe_gguf = nullptr,
      .create = &mistral5::CreateMistral5TextRunner,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
  });
}
