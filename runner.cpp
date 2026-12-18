#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/host_budget.hpp>
#include <initializer_list>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "continuation_adapter.hpp"
#include "engine.hpp"
#include "tekken.hpp"
#include "tool_calls.hpp"

namespace gufo::models::mistral5 {

sampling::TextSamplingDefaults SamplingDefaults() {
  sampling::TextSamplingValues values;
  values.temperature = 1.0F;
  values.top_p = 1.0F;
  values.min_p = 0.005F;
  return {values, values, values};
}

namespace {
using namespace gufo::ext;

constexpr std::string_view kStateAbi =
    "mistral5/state/v1;kv=e4m3;conv=bf16;gdp=f32";
constexpr std::uint32_t kDefaultContext = 131072;

// Beside decoders, a prompt keeps its 2,048-token pass and splits it into
// groups of blocks: one pass takes about 1.4 s, a decode step 45 ms. Gufo
// asks for a group per 250 ms, at most one per 512 tokens (four per full
// pass); a short remainder deep in a long context may take more.
constexpr std::size_t kMaxPrefillLayerGroups = 8;

/// One cache slot's session and the host copy of its frontier's logits.
class State final : public TextRunnerState {
public:
  State(Session& session, cache::Adapter& adapter, cache::Slot& slot,
        std::size_t vocabulary)
      : session(&session),
        logits(vocabulary),
        adapter_(&adapter),
        slot_(&slot) {}
  Session* session;
  std::vector<float> logits;
  /// The host copy matches the session's frontier.
  bool logits_ready{false};

  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    logits_ready = false;
  }

private:
  cache::Adapter* adapter_;
  cache::Slot* slot_;
};

State& Get(TextRunnerState& state) {
  return dynamic_cast<State&>(state);
}
const State& Get(const TextRunnerState& state) {
  return dynamic_cast<const State&>(state);
}

TokenId Special(const Tekken& tokenizer, std::string_view name) {
  const auto id = tokenizer.SpecialId(name);
  if (!id)
    throw std::invalid_argument("tekken.json has no " + std::string(name));
  return *id;
}

class Runner final : public HipTextModelRunner {
public:
  Runner(std::shared_ptr<Model> model, std::shared_ptr<const Tekken> tokenizer,
         std::uint32_t context, std::string artifact_fingerprint)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        context_(context),
        vocabulary_(model_->config().vocab_size),
        bos_(tokenizer_->bos()),
        eos_(tokenizer_->eos()),
        tool_calls_(Special(*tokenizer_, "[TOOL_CALLS]")),
        grammar_stop_(Special(*tokenizer_, kGrammarStopToken)) {
    if (static_cast<std::size_t>(tokenizer_->vocab_size()) != vocabulary_)
      throw std::invalid_argument(
          "tekken.json and params.json disagree on the vocabulary");
    std::string identity;
    if (!artifact_fingerprint.empty()) {
      identity =
          "schema=gufo-text-continuation-v2\nmodel_kind=mistral5\n"
          "artifact_id=" +
          artifact_fingerprint + "\nstate_abi=" + std::string(kStateAbi) +
          "\ntokenizer=tekken-v15\nchat_template=mistral-v15\n"
          "context_tokens=" +
          std::to_string(context_) + '\n';
    } else {
      // Without a fingerprint the loaded model is the identity; durable
      // caches need the artifact's.
      std::ostringstream process;
      process << "schema=gufo-process-text-continuation-v1\nmodel_instance="
              << model_.get() << "\ncontext_tokens=" << context_ << '\n';
      identity = process.str();
    }
    component_identity_.assign(identity.begin(), identity.end());
  }

  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t) const override {
    return hip::CreateHipComponentCacheResources(
        std::make_unique<ContinuationAdapter>(model_, context_,
                                              component_identity_),
        ledger,
        {[] { return HostSnapshotCeilingBytes(); }, [](std::string_view) {},
         [](std::string_view) {}});
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& mistral = dynamic_cast<ContinuationAdapter&>(adapter);
    return std::make_unique<State>(mistral.GetSession(slot), adapter, slot,
                                   vocabulary_);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t) const override {
    // The frontier changed under this state; read its logits on demand.
    Get(state).logits_ready = false;
  }
  bool HasDecodeFrontier(const TextRunnerState& state) const override {
    return Get(state).session->Position() > 0;
  }

  TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "mistral-5-nano",
        .state_abi = std::string(kStateAbi),
        .max_context = context_,
        .capabilities =
            {
                .incremental_prefill = true,
                .final_token_advance_required = true,
                .incremental_text_is_exact = true,
                .prefix_reuse = true,
                .partial_prefill_retention = true,
            },
        .sampling_defaults = SamplingDefaults(),
        .scheduling =
            TextSchedulingProfile{.pass_tokens = kPrefillChunk,
                                  .max_layer_groups = kMaxPrefillLayerGroups,
                                  .max_yield_decode_width = 1},
    };
  }

  TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      capacity = free_bytes;
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = model_->SessionBytes(context_),
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
        // Every session allocates its attention rows for the whole context
        // up front, so a prompt commits no memory of its own.
        .prompt_state_bytes_per_token = std::nullopt,
        .prompt_admission_budget_bytes = std::nullopt,
        .prompt_admission_available_bytes = {},
        .demand_mapped_state_bytes = std::nullopt,
        .expert_cache = {},
    };
  }

  std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    // Grammars see special tokens by their names (ReasoningDelimiters),
    // except the two that end a call (tool_calls.hpp: kGrammarToolCalls,
    // kGrammarEnd); the grammar stop token is the only stop.
    const Tekken& tokenizer = *tokenizer_;
    const TokenId eos = eos_;
    const TokenId tool_calls = tool_calls_;
    const TokenId grammar_stop = grammar_stop_;
    return std::make_shared<const sampling::ConstraintVocabulary>(
        static_cast<std::uint32_t>(vocabulary_),
        [&tokenizer, eos, tool_calls, grammar_stop](std::uint32_t id) {
          const auto token = static_cast<TokenId>(id);
          using Piece = sampling::ConstraintVocabulary::Piece;
          if (token == eos)
            return Piece{std::string(kGrammarEnd), false};
          if (token == tool_calls)
            return Piece{std::string(kGrammarToolCalls), false};
          if (token == grammar_stop)
            return Piece{std::string(), true};
          return Piece{std::string(tokenizer.Piece(token)), false};
        });
  }
  std::string ToolDialectId() const override {
    return std::string(kToolDialectId);
  }
  std::optional<sampling::JsonConstraint::ToolSyntax> ToolGrammarSyntax(
      const ChatRequest&) const override {
    return NativeToolSyntax();
  }
  ReasoningTags ReasoningBudgetTags() const override {
    return {"[THINK]", "[/THINK]", {"[/THINK]"}};
  }
  ReasoningMarkup ReasoningDelimiters() const override {
    return {"[THINK]", "[/THINK]"};
  }
  std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(vocabulary_);
  }

  // Raw prompts start with <s> unless they spell it, and special-token names
  // in them are the special tokens (as llama.cpp's /completion parses them).
  std::vector<TextRunnerToken> Tokenize(std::string_view text) const override {
    std::vector<TextRunnerToken> tokens;
    if (!text.starts_with(tokenizer_->Piece(bos_)))
      tokens.push_back(static_cast<TextRunnerToken>(bos_));
    AppendWithSpecials(text, &tokens);
    return tokens;
  }
  std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    std::vector<TextRunnerToken> tokens;
    AppendWithSpecials(text, &tokens);
    return tokens;
  }
  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    const auto ids = Encode(request);
    return std::vector<TextRunnerToken>(ids.begin(), ids.end());
  }
  std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return tokenizer_->Decode(Encode(request), SpecialPolicy::kKeep);
  }
  std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    auto prepared = TextModelRunner::PreparePrompt(request);
    if (!prepared)
      return prepared;
    // The stable cache boundary is where the prompt agrees with every way
    // the conversation goes on: the reply and the next user turn, or another
    // user turn without a reply (a client that dropped a cancelled reply).
    // v15 merges consecutive user messages into one [INST] block, joined by
    // "\n\n", which can change the last tokens of the user text; otherwise
    // the whole prompt agrees, since v15 appends nothing for generation and
    // places tools and settings before the first turn.
    const auto& tokens = prepared->tokens;
    std::size_t common = tokens.size();
    bool agreed = false;
    const auto agree =
        [&](std::initializer_list<std::pair<ext::ChatRole, std::string_view>>
                turns) {
          auto continuation = request;
          for (const auto& [role, text] : turns)
            continuation.messages.emplace_back(role, std::string(text));
          try {
            const auto continued = Encode(continuation);
            common = std::min(
                common, static_cast<std::size_t>(
                            std::mismatch(tokens.begin(), tokens.end(),
                                          continued.begin(), continued.end())
                                .first -
                            tokens.begin()));
            agreed = true;
          } catch (const std::invalid_argument&) {
            // Not a valid continuation of this conversation.
          }
        };
    agree({{ext::ChatRole::kAssistant, "a"}, {ext::ChatRole::kUser, "a"}});
    agree({{ext::ChatRole::kUser, "a"}});
    agree({{ext::ChatRole::kUser, "."}});
    if (!agreed)
      common = 0;
    // Zero keeps the complete prompt as the stable checkpoint.
    prepared->cache_prefix_tokens = common == tokens.size() ? 0 : common;
    return prepared;
  }
  std::string Decode(std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const TextRunnerToken token : tokens)
      text += Piece(token);
    return text;
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    if (Get(state).session->Position() != prefix.size())
      throw std::logic_error(
          "Mistral 5 reused prefix does not match its state");
  }

  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t max_input_tokens) const override {
    auto& s = Get(state);
    if (offset != s.session->Position())
      throw std::logic_error("Mistral 5 prefill offset does not match state");
    if (offset >= prompt.size())
      throw std::logic_error("Mistral 5 prefill has no remaining input");
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, kPrefillChunk});
    if (consumed == 0)
      throw std::invalid_argument("Mistral 5 prefill budget must be positive");
    const bool decode_ready = offset + consumed == prompt.size();
    const std::vector<std::int32_t> tokens(
        prompt.begin() + static_cast<std::ptrdiff_t>(offset),
        prompt.begin() + static_cast<std::ptrdiff_t>(offset + consumed));
    s.logits_ready = false;
    // Beside decoding sessions the host asks for layer groups: the pass lets
    // the others decode in between.
    std::function<void()> yield;
    if (state.prefill_yield_groups() > 1)
      yield = [&state] { state.YieldPrefill(); };
    s.session->SetPrefillYield(state.prefill_yield_groups(), yield);
    struct ClearYield {
      Session& session;
      ~ClearYield() { session.SetPrefillYield(1, {}); }
    } clear_yield{*s.session};
    std::string error;
    if (!s.session->Append(
            tokens,
            decode_ready ? std::span<float>(s.logits) : std::span<float>(),
            &error))
      throw std::runtime_error("Mistral 5 prefill failed: " + error);
    s.logits_ready = decode_ready;
    return {.consumed_tokens = consumed, .decode_ready = decode_ready};
  }

  TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& s = Get(state);
    if (s.session->Position() >= context_) {
      TextDecodeSelection full;
      full.stop = true;
      return full;
    }
    if (s.session->Position() == 0)
      throw std::logic_error("Mistral 5 selection before its frontier");
    ReadFrontier(s);
    const auto token = sampler.Sample(s.logits);
    // A grammar stops with grammar_stop_ (tool_calls.hpp).
    const bool stop =
        s.stop_at_eos() && (static_cast<TokenId>(token) == eos_ ||
                            static_cast<TokenId>(token) == grammar_stop_);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : Piece(token),
            .logprobs = sampling::CollectLogprobs(s.logits, token,
                                                  sampler.config().logprobs)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = Get(state);
    if (token >= vocabulary_)
      throw std::invalid_argument("Mistral 5 token ID exceeds the vocabulary");
    const std::int32_t one[] = {static_cast<std::int32_t>(token)};
    std::string error;
    s.logits_ready = false;
    if (!s.session->Append(one, s.logits, &error))
      throw std::runtime_error("Mistral 5 decode failed: " + error);
    s.logits_ready = true;
  }

  std::size_t CheckpointPosition(const TextRunnerState& state) const override {
    return Get(state).session->Position();
  }

private:
  /// Special tokens publish their names, except [TOOL_CALLS], whose name
  /// Gufo's call parsers could not find (kToolCallsMarker).
  std::string Piece(TextRunnerToken token) const {
    if (token >= vocabulary_)
      throw std::invalid_argument("Mistral 5 token ID exceeds the vocabulary");
    const auto id = static_cast<TokenId>(token);
    if (id == tool_calls_)
      return std::string(kToolCallsMarker);
    return std::string(tokenizer_->Piece(id));
  }

  /// `text` with the special tokens its spells by name ("[INST]", "</s>").
  void AppendWithSpecials(std::string_view text,
                          std::vector<TextRunnerToken>* tokens) const {
    std::size_t plain = 0;
    const auto flush = [&](std::size_t end) {
      if (end <= plain)
        return;
      for (const TokenId id :
           tokenizer_->Encode(text.substr(plain, end - plain)))
        tokens->push_back(static_cast<TextRunnerToken>(id));
    };
    for (std::size_t i = 0; i < text.size(); ++i) {
      const char open = text[i];
      if (open != '[' && open != '<')
        continue;
      const std::size_t close = text.find(open == '[' ? ']' : '>', i + 1);
      if (close == std::string_view::npos || close - i > 32)
        continue;
      const auto id = tokenizer_->SpecialId(text.substr(i, close - i + 1));
      if (!id)
        continue;
      flush(i);
      tokens->push_back(static_cast<TextRunnerToken>(*id));
      plain = close + 1;
      i = close;
    }
    flush(text.size());
  }

  std::vector<TokenId> Encode(const ChatRequest& request) const {
    ChatEncodeOptions options;
    options.effort = SelectReasoningEffort(request.reasoning, "auto");
    std::string error;
    auto encoded = EncodeChat(*tokenizer_, request, options, &error);
    if (!encoded)
      throw std::invalid_argument(error);
    return std::move(encoded->tokens);
  }

  /// After a restore or a failure the host copy of the frontier is stale.
  void ReadFrontier(State& s) const {
    if (s.logits_ready)
      return;
    std::string error;
    if (!s.session->ReadLogits(s.logits, &error))
      throw std::runtime_error("Mistral 5 frontier read failed: " + error);
    s.logits_ready = true;
  }

  std::shared_ptr<Model> model_;
  std::shared_ptr<const Tekken> tokenizer_;
  std::uint32_t context_;
  std::size_t vocabulary_;
  TokenId bos_;
  TokenId eos_;
  TokenId tool_calls_;
  TokenId grammar_stop_;
  cache::Identity component_identity_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateMistral5TextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return std::shared_ptr<ext::TextModelRunner>{};
  };
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled)
    return fail("Mistral 5 Nano has no speculative decoding yet");
  if (!options.vision_model_path.empty())
    return fail("Mistral 5 Nano takes no images yet");
  std::string config_error;
  const auto config = LoadConfig(options.model_path, &config_error);
  if (!config)
    return fail(config_error);
  std::uint32_t context =
      options.max_context != 0 ? options.max_context : kDefaultContext;
  context = std::min(context, config->max_positions);
  if (context < 2)
    return fail("Mistral 5 needs a context of at least two tokens");
  const auto tokenizer = Tekken::Load(
      (std::filesystem::path(options.model_path) / "tekken.json").string(),
      error);
  if (!tokenizer)
    return nullptr;
  ModelOptions model_options;
  model_options.max_context = context;
  auto model = Model::Load(options.model_path, model_options, error);
  if (!model)
    return nullptr;
  // A disk cache needs an identity that survives the process; `gufo serve`
  // leaves it to the runner.
  std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
  if (!options.disk_cache.directory.empty() && fingerprint.empty()) {
    fingerprint = CheckpointFingerprint(options.model_path, error);
    if (fingerprint.empty())
      return nullptr;
  }
  try {
    return std::make_shared<Runner>(std::move(model), tokenizer, context,
                                    std::move(fingerprint));
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

}  // namespace gufo::models::mistral5
