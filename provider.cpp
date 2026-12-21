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
      .probe_gguf = &mistral5::ProbeMistral5Gguf,
      .create = &mistral5::CreateMistral5TextRunner,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      // GGUF trunks hold MXFP4 experts, a type Gufo's reader does not size.
      .accepts_unsized_tensors = true,
      // The MTP module was trained for three drafts (params.json mtp.depth);
      // --mtp-drafts overrides it.
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 3,
                                .min_draft_tokens = 1,
                                .draft_policy = {},
                                .draft_policies = {}}},
  });
}
