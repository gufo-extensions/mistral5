#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/prompt_lookup.hpp>
#include <initializer_list>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "continuation_adapter.hpp"
#include "engine.hpp"
#include "gguf_model.hpp"
#include "kernels/rocm/device_model.hpp"
#include "tekken.hpp"
#include "tool_calls.hpp"
#include "vision_encoder.hpp"
#include "vision_prompt.hpp"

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
/// With the MTP module the state has its rows and hidden too.
constexpr std::string_view kMtpStateAbi = ";mtp=e4m3+bf16-hidden";
/// MTP drafts per step without --mtp-drafts: the module's training depth.
constexpr std::uint32_t kDefaultMtpDrafts = 3;
/// A round drafts on while the product of its drafts' MTP probabilities
/// stays at least this (Session::Draft); measured with mistral5_mtp_bench.
constexpr float kMtpMinConfidence = 0.7F;
/// Copy proposals per step (prompt lookup, Runner::ProposeCopy): as many as
/// the MTP drafts, up to a whole verify pass while copies keep every token.
constexpr std::size_t kCopyNarrow = 3;
constexpr std::size_t kCopyWide = kMaxPassTokens - 1;
constexpr std::uint32_t kDefaultContext = 131072;

// Beside decoders, a prompt keeps its pass of up to 2,048 tokens and splits
// it into groups of blocks: a full pass takes about 1 s, a decode step
// 25 ms. Gufo asks for a group per 250 ms, at most one per 512 tokens (4 per
// full pass, about 250 ms each); a short remainder deep in a long context
// may take more.
constexpr std::size_t kMaxPrefillLayerGroups = 32;

/// Names the GPU encoder whose embeddings image identities stand for; a
/// change of its arithmetic must change it (spec vision.md 10).
constexpr std::string_view kEncoderIdentity =
    "mistral5-vision-gpu-v1;products=bf16-seg256;attention=flash-st-bf16p";

/// Beside decoding sessions an image's encoding lets them decode about this
/// often (Gufo asks prompts for a layer group per 250 ms).
constexpr auto kEncoderYieldInterval = std::chrono::milliseconds(250);

/// One image's embedding rows on the device, BF16 [rows][hidden].
class DeviceRows {
public:
  explicit DeviceRows(std::size_t values) {
    if (hipMalloc(reinterpret_cast<void**>(&data_), values * 2) != hipSuccess)
      data_ = nullptr;
  }
  ~DeviceRows() {
    if (data_ != nullptr)
      static_cast<void>(hipFree(data_));
  }
  DeviceRows(const DeviceRows&) = delete;
  DeviceRows& operator=(const DeviceRows&) = delete;
  [[nodiscard]] std::uint16_t* data() const noexcept { return data_; }

private:
  std::uint16_t* data_{nullptr};
};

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
  /// The host copy holds a screened head's logits (only the candidates
  /// that can be the largest are finite).
  bool logits_screened{false};
  /// The step's sampling lets the next pass screen the head
  /// (Runner::Screens), as SelectNext found it.
  bool screen_next{false};
  /// The current prompt's images, and the embeddings of those that prefill
  /// has reached but not yet passed, by image index.
  std::shared_ptr<const VisionPrompt> vision;
  std::map<std::size_t, std::shared_ptr<const DeviceRows>> embeddings;
  /// The session's tokens for copy proposals; they no longer match it
  /// (history.size() != Position()) after a restore until the next prefill.
  std::vector<std::int32_t> history;
  /// Copy proposals from `history` (Runner::ProposeCopy).
  speculative::PromptLookup<std::int32_t> lookup;
  /// The last copy kept all its tokens: the next may be kCopyWide long.
  bool copy_run{false};

  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    logits_ready = false;
    screen_next = false;
    embeddings.clear();
    history.clear();
    lookup.Clear();
    copy_run = false;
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

/// The images of a prompt with images, travelling with its request. A
/// prefix ending at or before an image holds only the images before it.
struct VisionContext final : TextPromptContext {
  explicit VisionContext(std::shared_ptr<const VisionPrompt> images)
      : prompt(std::move(images)) {
    cache_identity = prompt->cache_identity;
    for (std::size_t i = 0; i < prompt->images.size(); ++i)
      cache_prefixes.push_back(
          {prompt->images[i].offset, prompt->prefix_identities[i]});
  }

  // The trunk is causal: prefill may stop anywhere, also inside an image,
  // so the default PrefillStop applies.
  [[nodiscard]] std::shared_ptr<const TextPromptContext> Realigned(
      std::span<const TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    auto moved = RealignImages(*prompt, tokens, common, seam, aligned_seam);
    if (!moved)
      return nullptr;
    return std::make_shared<VisionContext>(
        std::make_shared<const VisionPrompt>(std::move(*moved)));
  }

  std::shared_ptr<const VisionPrompt> prompt;
};

bool HasImages(const ChatRequest& request) {
  return std::ranges::any_of(request.messages,
                             [](const auto& m) { return !m.images.empty(); });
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
         std::uint32_t context, std::string artifact_fingerprint,
         std::unique_ptr<VisionEncoder> encoder)
      : model_(std::move(model)),
        encoder_(std::move(encoder)),
        tokenizer_(std::move(tokenizer)),
        context_(context),
        drafts_(model_->MtpDrafts()),
        screen_(model_->HeadScreened()),
        state_abi_(std::string(kStateAbi) +
                   std::string(drafts_ > 0 ? kMtpStateAbi : "")),
        vocabulary_(model_->config().vocab_size),
        bos_(tokenizer_->bos()),
        eos_(tokenizer_->eos()),
        tool_calls_(Special(*tokenizer_, "[TOOL_CALLS]")),
        grammar_stop_(Special(*tokenizer_, kGrammarStopToken)) {
    if (static_cast<std::size_t>(tokenizer_->vocab_size()) != vocabulary_)
      throw std::invalid_argument(
          "the tokenizer and the config disagree on the vocabulary");
    std::string identity;
    if (!artifact_fingerprint.empty()) {
      identity =
          "schema=gufo-text-continuation-v2\nmodel_kind=mistral5\n"
          "artifact_id=" +
          artifact_fingerprint +
          "\nweights=" + (model_->Bf16Weights() ? "bf16" : "mxint8") +
          "\nstate_abi=" + state_abi_ +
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
    if (encoder_) {
      image_tokens_ = ImageTokensOf(encoder_->config());
      // A prefill step holds the rows of the images it reaches: at most its
      // tokens' worth, plus the rest of an image cut at either end.
      const std::size_t image_rows =
          static_cast<std::size_t>(encoder_->max_patches()) /
          (image_tokens_.spatial_merge_size * image_tokens_.spatial_merge_size);
      image_rows_bytes_ =
          (kPrefillChunk + 2 * image_rows) * model_->config().hidden_size * 2;
    }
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
        .state_abi = state_abi_,
        .max_context = context_,
        .capabilities =
            {
                .supports_vision = encoder_ != nullptr,
                .incremental_prefill = true,
                .final_token_advance_required = true,
                .incremental_text_is_exact = true,
                // Drafts with --speculative mtp (DecodeStep).
                .multi_token_decode = drafts_ > 0,
                .prefix_reuse = true,
                // Checkpoints inside a prefill pass (Session::AppendThrough).
                .in_pass_checkpoint = true,
                .partial_prefill_retention = true,
                .max_in_pass_checkpoints = kMaxPassCheckpoints,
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
        // The encoder's scratch is allocated with the weights.
        .resident_weights_bytes =
            model_->ResidentBytes() + (encoder_ ? encoder_->ScratchBytes() : 0),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = model_->SessionBytes(context_),
        // Image embedding rows between their encoding and their prefill.
        .temporary_scratch_bytes =
            encoder_ ? std::optional(image_rows_bytes_) : std::nullopt,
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
    if (HasImages(request))
      return PrepareImagePrompt(request);
    auto prepared = TextModelRunner::PreparePrompt(request);
    if (!prepared)
      return prepared;
    const std::vector<TokenId> tokens(prepared->tokens.begin(),
                                      prepared->tokens.end());
    prepared->cache_prefix_tokens = StableBoundary(request, tokens, nullptr);
    return prepared;
  }
  std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    if (!HasImages(request))
      return TextModelRunner::CountPromptTokens(request);
    // Sized as generation prepares it, without resizing the pixels.
    return Encode(request).size();
  }
  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    std::shared_ptr<const VisionPrompt> prompt;
    if (context) {
      const auto* images = dynamic_cast<const VisionContext*>(context.get());
      if (images == nullptr)
        throw std::invalid_argument("invalid Mistral 5 prompt context");
      prompt = images->prompt;
    }
    auto& s = Get(state);
    if (prompt != s.vision) {
      s.vision = std::move(prompt);
      s.embeddings.clear();
    }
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
    auto& s = Get(state);
    if (s.session->Position() != prefix.size())
      throw std::logic_error(
          "Mistral 5 reused prefix does not match its state");
    // A whole prompt from the cache prefills nothing.
    SyncHistory(s, prefix);
  }

  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t max_input_tokens) const override {
    return RunPrefill(state, prompt, offset, max_input_tokens, {}, nullptr);
  }

  /// A checkpoint the step's single prefill pass can take in place
  /// (Session::AppendThrough): inside a step of more than kMaxPassTokens
  /// tokens. Its private state lives in the model's preallocated
  /// checkpoint buffers.
  std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::size_t boundary) const override {
    const auto& s = Get(state);
    if (offset != s.session->Position() || offset >= prompt.size())
      return std::nullopt;
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, kPrefillChunk});
    if (consumed <= kMaxPassTokens || boundary <= offset ||
        boundary >= offset + consumed)
      return std::nullopt;
    return model_->CheckpointBytes();
  }

  TextPrefillStep PrefillThrough(TextRunnerState& state,
                                 std::span<const TextRunnerToken> prompt,
                                 std::size_t offset,
                                 std::size_t max_input_tokens,
                                 std::span<const std::size_t> boundaries,
                                 const InPassConsumer& consume) const override {
    if (boundaries.empty() || !consume)
      throw std::logic_error("invalid Mistral 5 in-pass checkpoint request");
    return RunPrefill(state, prompt, offset, max_input_tokens, boundaries,
                      &consume);
  }

  /// Prefill's step; with `consume`, taking the checkpoints at `boundaries`
  /// inside its pass.
  TextPrefillStep RunPrefill(TextRunnerState& state,
                             std::span<const TextRunnerToken> prompt,
                             std::size_t offset, std::size_t max_input_tokens,
                             std::span<const std::size_t> boundaries,
                             const InPassConsumer* consume) const {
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
    // The embeddings of the images this step reaches, encoded on first use.
    // The trunk is causal, so a step may end inside an image.
    std::vector<InputRows> rows;
    if (s.vision) {
      for (std::size_t i = 0; i < s.vision->images.size(); ++i) {
        const PromptImage& image = s.vision->images[i];
        if (std::size_t{image.offset} + image.tokens <= offset ||
            image.offset >= offset + consumed)
          continue;
        auto& embedding = s.embeddings[i];
        if (!embedding)
          embedding = EncodeImage(image, yield);
        const std::size_t hidden = model_->config().hidden_size;
        for (std::uint32_t r = 0; r < image.grid.rows; ++r)
          rows.push_back(
              {.position = image.RowPosition(r * image.grid.columns),
               .count = image.grid.columns,
               .rows = embedding->data() +
                       std::size_t{r} * image.grid.columns * hidden});
      }
    }
    std::string error;
    s.logits_screened = false;
    s.screen_next = false;
    bool appended = false;
    if (consume == nullptr) {
      // In the prefill arithmetic however short the step: a prompt's state
      // must not depend on where the host cuts it into steps.
      appended = s.session->Prefill(
          tokens,
          decode_ready ? std::span<float>(s.logits) : std::span<float>(), rows,
          &error);
    } else {
      // The adapter captures each checkpoint while the session exposes it.
      appended = s.session->AppendThrough(tokens, rows, boundaries, *consume,
                                          &error) &&
                 (!decode_ready || s.session->ReadLogits(s.logits, &error));
    }
    // Images this step finished are not read again unless a restore returns
    // before them, which encodes them anew.
    if (s.vision)
      std::erase_if(s.embeddings, [&](const auto& entry) {
        const PromptImage& image = s.vision->images[entry.first];
        return std::size_t{image.offset} + image.tokens <= offset + consumed;
      });
    if (!appended)
      throw std::runtime_error("Mistral 5 prefill failed: " + error);
    s.logits_ready = decode_ready;
    SyncHistory(s, prompt.first(offset));
    s.history.insert(s.history.end(), tokens.begin(), tokens.end());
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
    const bool screens = Screens(sampler.config());
    s.screen_next = screens;
    // A screened pass's argmax on the device, where the sampler takes it
    // as it is (greedy, and allowed by a grammar or forced token).
    if (!s.logits_ready && !sampler.config().logprobs) {
      if (const auto top = s.session->FrontierArgmax();
          top &&
          sampler.CanSelectArgmax(static_cast<sampling::TokenId>(*top))) {
        const auto token = static_cast<TextRunnerToken>(*top);
        const bool stop =
            s.stop_at_eos() && (static_cast<TokenId>(token) == eos_ ||
                                static_cast<TokenId>(token) == grammar_stop_);
        return {.stop = stop,
                .token = token,
                .piece = stop ? std::string{} : Piece(token),
                .logprobs = std::nullopt};
      }
    }
    ReadFrontier(s, screens);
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
    const bool tracked = s.history.size() == s.session->Position();
    s.logits_ready = false;
    s.logits_screened = false;
    // Greedy steps screen the head and leave the logits on the device
    // (SelectNext takes the argmax); others copy them.
    const bool appended = s.screen_next
                              ? s.session->AppendGreedy(one, &error)
                              : s.session->Append(one, s.logits, &error);
    if (!appended)
      throw std::runtime_error("Mistral 5 decode failed: " + error);
    s.logits_ready = !s.screen_next;
    if (tracked)
      s.history.push_back(one[0]);
  }

  /// With the MTP module: the token sampled from the frontier (the anchor),
  /// the MTP's drafts after it, one decode pass over both, and every draft
  /// the sampler draws again from the pass's logits, up to the first it
  /// draws differently (whose draw becomes the next step's token). The
  /// result has the distribution of one-token steps.
  TextDecodeStep DecodeStep(TextRunnerState& state, std::size_t max_tokens,
                            sampling::SamplerState& sampler) const override {
    if (drafts_ == 0)
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    auto& s = Get(state);
    TextDecodeStep step;
    if (max_tokens == 0)
      return step;
    sampling::SamplerState work = sampler;
    TextDecodeSelection anchor = SelectNext(state, work);
    if (anchor.stop) {
      step.stop = true;
      step.terminal_logprobs = std::move(anchor.logprobs);
      sampler.CopyDrawStateFrom(work);
      return step;
    }
    const std::size_t position = s.session->Position();
    // Proposals after the anchor: copies up to kCopyWide, MTP drafts up to
    // drafts_.
    const std::size_t room = std::min<std::size_t>(
        {max_tokens - 1, kCopyWide, context_ - position - 1});
    const auto first = static_cast<std::int32_t>(anchor.token);
    std::string error;
    if (room == 0) {
      step.selections.push_back(std::move(anchor));
      Advance(state, static_cast<TextRunnerToken>(first));
      sampler.CopyDrawStateFrom(work);
      return step;
    }
    std::vector<std::int32_t> tokens(1 + room);
    tokens[0] = first;
    // Copies of earlier context where it repeats, else the MTP's drafts.
    std::size_t copy_start = 0;
    const std::size_t copied =
        ProposeCopy(s, first, work.config().temperature > 0.0F,
                    std::span(tokens).subspan(1), &copy_start);
    std::size_t drafted = copied;
    if (copied == 0 &&
        !s.session->Draft(
            first,
            std::span(tokens).subspan(1, std::min<std::size_t>(room, drafts_)),
            kMtpMinConfidence, &drafted, &error))
      throw std::runtime_error("Mistral 5 MTP draft failed: " + error);
    tokens.resize(1 + drafted);
    work.Accept(anchor.token);
    step.selections.push_back(std::move(anchor));
    s.logits_ready = false;
    const bool screen = Screens(work.config());
    if (!s.session->Verify(tokens, &error, screen))
      throw std::runtime_error("Mistral 5 verify failed: " + error);
    std::size_t kept = 1;
    // s.logits holds the last row judged (the frontier's after a miss).
    bool row_read = false;
    try {
      for (std::size_t i = 1; i < tokens.size(); ++i) {
        // Row i - 1: the logits after token i - 1. A screened row's argmax
        // stands for the sampler's draw where it takes it as it is; the
        // next step then draws the same token again, so a miss defers none.
        const auto top = s.session->VerifyArgmax(i - 1);
        const bool argmax =
            top && work.CanSelectArgmax(static_cast<sampling::TokenId>(*top));
        TextRunnerToken token = 0;
        if (argmax) {
          token = static_cast<TextRunnerToken>(*top);
          row_read = false;
        } else {
          if (!s.session->ReadVerifyLogits(i - 1, s.logits, &error))
            throw std::runtime_error("Mistral 5 verify read failed: " + error);
          row_read = true;
          s.logits_screened = screen;
          token = work.Sample(s.logits);
        }
        if (static_cast<std::int32_t>(token) != tokens[i]) {
          if (!argmax)
            work.DeferSample(token);
          break;
        }
        auto logprobs = argmax
                            ? std::nullopt
                            : sampling::CollectLogprobs(
                                  s.logits, token, sampler.config().logprobs);
        if (s.stop_at_eos() && (static_cast<TokenId>(token) == eos_ ||
                                static_cast<TokenId>(token) == grammar_stop_)) {
          step.stop = true;
          step.terminal_logprobs = std::move(logprobs);
          break;
        }
        work.Accept(token);
        step.selections.push_back({.stop = false,
                                   .token = token,
                                   .piece = Piece(token),
                                   .logprobs = std::move(logprobs)});
        ++kept;
      }
    } catch (...) {
      // The pass stays whole: the state holds every token of it.
      static_cast<void>(s.session->Keep(tokens.size()));
      throw;
    }
    if (!s.session->Keep(kept, &error))
      throw std::runtime_error("Mistral 5 keep failed: " + error);
    if (s.history.size() + kept == s.session->Position())
      s.history.insert(s.history.end(), tokens.begin(),
                       tokens.begin() + static_cast<std::ptrdiff_t>(kept));
    if (copied > 0) {
      s.lookup.Observe(copy_start, copied, kept - 1);
      s.copy_run = kept == tokens.size() && !step.stop;
      step.lookup_tokens = copied;
      step.lookup_accepted_tokens = kept - 1;
    }
    // s.logits holds the frontier's if it was read and not every draft was
    // kept.
    s.logits_ready = row_read && kept < tokens.size();
    sampler.CopyDrawStateFrom(work);
    step.draft_rounds = 1;
    step.draft_tokens = drafted;
    step.draft_accepted_tokens = kept - 1;
    return step;
  }

  std::size_t CheckpointPosition(const TextRunnerState& state) const override {
    return Get(state).session->Position();
  }

private:
  /// Makes `prefix` (the session's tokens) the history copies come from,
  /// keeping the lookup's index where it extends the old one, and starts a
  /// request: no copy to resume.
  static void SyncHistory(State& s, std::span<const TextRunnerToken> prefix) {
    const auto same = [](std::int32_t a, TextRunnerToken b) {
      return a == static_cast<std::int32_t>(b);
    };
    const std::size_t keep = std::min(s.history.size(), prefix.size());
    if (!std::equal(s.history.begin(),
                    s.history.begin() + static_cast<std::ptrdiff_t>(keep),
                    prefix.begin(), same)) {
      s.history.clear();
      s.lookup.Clear();
    } else if (s.history.size() > prefix.size()) {
      // A shorter prefix: the lookup re-indexes it (PromptLookup::Extend).
      s.history.resize(prefix.size());
    }
    for (std::size_t i = s.history.size(); i < prefix.size(); ++i)
      s.history.push_back(static_cast<std::int32_t>(prefix[i]));
    s.lookup.BeginRequest();
    s.copy_run = false;
  }

  /// Copy proposals after `anchor` (prompt lookup with
  /// speculative::PromptLookup's rules: the context's last 12 tokens, 24
  /// for sampled requests, which copy from their prompt only, or 5 where
  /// the last copy that kept most of its tokens left off, repeat an earlier
  /// stretch; a request's first step copies nothing): the tokens that
  /// followed that stretch, up to kCopyNarrow, or kCopyWide after a copy
  /// that kept all of them, and never a stop token. Writes them to `out`
  /// and their source's index to `start`; returns their number. The
  /// sampler draws every verify row anyway, so copies change only the speed.
  std::size_t ProposeCopy(State& s, std::int32_t anchor, bool sampled,
                          std::span<std::int32_t> out,
                          std::size_t* start) const {
    using Lookup = speculative::PromptLookup<std::int32_t>;
    const std::size_t position = s.session->Position();
    if (out.empty() || s.history.size() != position || !s.lookup.Step(position))
      return 0;
    s.lookup.Extend(s.history, sampled);
    const std::int32_t tail[] = {anchor};
    const auto m =
        s.lookup.Find(s.history, tail,
                      sampled ? Lookup::kSampledMinMatch : Lookup::kMinMatch);
    if (m.length == 0)
      return 0;
    // A source that ends where the context does repeats it: past the
    // history the copy continues with the anchor and its own proposals.
    // Sampled copies stay within the indexed prompt.
    const std::size_t history = s.history.size();
    const std::size_t indexed = s.lookup.IndexedTokens();
    const std::size_t limit =
        std::min(out.size(), s.copy_run ? kCopyWide : kCopyNarrow);
    const std::size_t have =
        indexed < history ? std::min(limit, indexed - m.start) : limit;
    std::size_t n = 0;
    for (; n < have; ++n) {
      const std::size_t i = m.start + n;
      const std::int32_t t = i < history    ? s.history[i]
                             : i == history ? anchor
                                            : out[i - history - 1];
      if (t == static_cast<std::int32_t>(eos_) ||
          t == static_cast<std::int32_t>(grammar_stop_))
        break;
      out[n] = t;
    }
    *start = m.start;
    return n;
  }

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

  /// The prompt of `request`; its images' placeholders come from `catalog`
  /// (a new one when null).
  EncodedChat EncodeFull(const ChatRequest& request,
                         ImageCatalog* catalog) const {
    ChatEncodeOptions options;
    options.effort = SelectReasoningEffort(request.reasoning, "auto");
    std::optional<ImageCatalog> local;
    if (HasImages(request)) {
      if (!encoder_)
        throw std::invalid_argument(
            "Mistral 5 Nano was started without its vision encoder "
            "(--no-vision)");
      if (catalog == nullptr)
        catalog = &local.emplace(*tokenizer_, image_tokens_);
      options.images = catalog->Placeholders();
    }
    std::string error;
    auto encoded = EncodeChat(*tokenizer_, request, options, &error);
    if (!encoded)
      throw std::invalid_argument(error);
    return std::move(*encoded);
  }
  std::vector<TokenId> Encode(const ChatRequest& request) const {
    return EncodeFull(request, nullptr).tokens;
  }

  /// The stable cache boundary of `request`'s prompt `tokens` (0: the whole
  /// prompt): where it agrees with every way the conversation goes on, the
  /// reply and the next user turn, or another user turn without a reply (a
  /// client that dropped a cancelled reply). v15 merges consecutive user
  /// messages into one [INST] block, joined by "\n\n", which can change the
  /// last tokens of the user text; otherwise the whole prompt agrees, since
  /// v15 appends nothing for generation and places tools and settings before
  /// the first turn.
  std::size_t StableBoundary(const ChatRequest& request,
                             const std::vector<TokenId>& tokens,
                             ImageCatalog* catalog) const {
    std::size_t common = tokens.size();
    bool agreed = false;
    const auto agree =
        [&](std::initializer_list<std::pair<ext::ChatRole, std::string_view>>
                turns) {
          auto continuation = request;
          for (const auto& [role, text] : turns)
            continuation.messages.emplace_back(role, std::string(text));
          try {
            const auto continued = EncodeFull(continuation, catalog).tokens;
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
    return common == tokens.size() ? 0 : common;
  }

  /// A prompt with images: its tokens, and a context holding the images'
  /// patches and cache identities.
  std::optional<TextPreparedPrompt> PrepareImagePrompt(
      const ChatRequest& request) const {
    ImageCatalog catalog(*tokenizer_, image_tokens_);
    auto encoded = EncodeFull(request, &catalog);
    const std::size_t boundary =
        StableBoundary(request, encoded.tokens, &catalog);
    auto prompt = std::make_shared<const VisionPrompt>(
        ExpandImages(std::move(encoded), catalog, kEncoderIdentity, true));
    auto context = std::make_shared<VisionContext>(prompt);
    TextPreparedPrompt prepared;
    prepared.tokens.assign(prompt->tokens.begin(), prompt->tokens.end());
    prepared.context = std::move(context);
    prepared.cache_prefix_tokens = boundary;
    return prepared;
  }

  /// `image`'s embedding rows, encoded now. Beside decoding sessions
  /// (`yield`), the encoding lets them decode between its layers about every
  /// kEncoderYieldInterval and after its last layer.
  std::shared_ptr<const DeviceRows> EncodeImage(
      const PromptImage& image, const std::function<void()>& yield) const {
    if (!encoder_ || !image.patches)
      throw std::logic_error("Mistral 5 image prompt without its patches");
    auto rows = std::make_shared<DeviceRows>(std::size_t{image.Rows()} *
                                             model_->config().hidden_size);
    if (rows->data() == nullptr)
      throw std::runtime_error("Mistral 5 could not allocate image rows");
    VisionEncoder::LayerCallback after_layer;
    auto last = std::chrono::steady_clock::now();
    const int layers = static_cast<int>(encoder_->config().num_layers);
    if (yield)
      after_layer = [&](int layer) {
        // The layer's work is queued: wait for it, so that the interval is
        // the device's.
        if (hipStreamSynchronize(encoder_->stream()) != hipSuccess)
          return;
        const auto now = std::chrono::steady_clock::now();
        if (layer + 1 == layers || now - last >= kEncoderYieldInterval) {
          yield();
          last = std::chrono::steady_clock::now();
        }
      };
    std::string error;
    if (!encoder_->Encode(*image.patches, static_cast<int>(image.patch_rows),
                          static_cast<int>(image.patch_columns), rows->data(),
                          &error, after_layer) ||
        hipStreamSynchronize(encoder_->stream()) != hipSuccess)
      throw std::runtime_error(
          "Mistral 5 image encoding failed: " +
          (error.empty() ? std::string("HIP error") : error));
    return rows;
  }

  /// After a restore or a failure the host copy of the frontier is stale.
  /// `screened`: screened logits serve (Screens).
  void ReadFrontier(State& s, bool screened) const {
    if (s.logits_ready && (screened || !s.logits_screened))
      return;
    std::string error;
    if (!s.session->ReadLogits(s.logits, &error, screened))
      throw std::runtime_error("Mistral 5 frontier read failed: " + error);
    s.logits_screened = s.session->FrontierArgmax().has_value();
    s.logits_ready = true;
  }

  /// Whether a step with `config` may screen the head: greedy without
  /// penalties, grammar or log probabilities, which a screened row (its
  /// argmax and the candidates' logits exact, -inf elsewhere) serves like
  /// the whole row. A forced or deferred token ignores the logits.
  bool Screens(const sampling::SamplingConfig& config) const {
    return screen_ && config.temperature == 0.0F &&
           !config.penalties_enabled() && !config.constraint &&
           !config.logprobs;
  }

  std::shared_ptr<Model> model_;
  /// Null without the vision encoder (--no-vision); declared after model_,
  /// whose DeviceVision it reads, so that it is destroyed first.
  std::unique_ptr<VisionEncoder> encoder_;
  ImageTokenConfig image_tokens_;
  std::size_t image_rows_bytes_{0};
  std::shared_ptr<const Tekken> tokenizer_;
  std::uint32_t context_;
  /// MTP drafts per step; 0 without --speculative mtp.
  std::uint32_t drafts_;
  /// The model's head has a screen (Model::HeadScreened).
  bool screen_;
  std::string state_abi_;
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
  // Drafts come from the checkpoint's MTP module (--speculative mtp).
  const bool mtp =
      options.speculative.backend == ext::TextSpeculativeBackend::kMtp;
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
      !mtp)
    return fail(
        "Mistral 5 Nano drafts with its own MTP module: use --speculative mtp");
  if (mtp && !options.speculative.draft_model_path.empty())
    return fail(
        "Mistral 5 Nano's MTP module is part of its checkpoint; "
        "--speculative mtp takes no draft model");
  std::uint32_t drafts = 0;
  if (mtp) {
    std::int64_t wanted = options.speculative.max_draft_tokens > 0
                              ? options.speculative.max_draft_tokens
                              : kDefaultMtpDrafts;
    if (const auto* given = ext::FindOption<std::int64_t>(
            options.provider_options, "--mtp-drafts"))
      wanted = *given;
    if (wanted < 1 || wanted >= static_cast<std::int64_t>(kMaxPassTokens))
      return fail("--mtp-drafts must be 1 to " +
                  std::to_string(kMaxPassTokens - 1));
    drafts = static_cast<std::uint32_t>(wanted);
  } else if (ext::FindOption<std::int64_t>(options.provider_options,
                                           "--mtp-drafts") != nullptr) {
    return fail("--mtp-drafts needs --speculative mtp");
  }
  // A GGUF trunk (spec gguf.md 1): its MTP and vision files lie beside it,
  // and --mmproj may name another vision file.
  const bool gguf = IsGgufPath(options.model_path);
  // The vision encoder is part of the checkpoint: --mmproj may name only
  // the model itself (or a file of it), as clients that ask for vision by
  // that option do.
  if (!gguf && !options.vision_model_path.empty()) {
    std::error_code ignored;
    const auto model =
        std::filesystem::weakly_canonical(options.model_path, ignored);
    const auto mmproj =
        std::filesystem::weakly_canonical(options.vision_model_path, ignored);
    if (mmproj != model && mmproj.parent_path() != model)
      return fail(
          "Mistral 5 Nano's vision encoder is part of its checkpoint; "
          "--mmproj may only name the model");
  }
  std::string config_error;
  std::optional<Config> config;
  std::shared_ptr<const Tekken> tokenizer;
  GgufFiles gguf_files;
  bool has_vision = false;
  if (gguf) {
    gguf_files = FindGgufSidecars(options.model_path);
    if (!options.vision_model_path.empty())
      gguf_files.mmproj = options.vision_model_path;
    has_vision = !gguf_files.mmproj.empty();
    const auto trunk = core::GgufReader::OpenFile(
        options.model_path, &config_error, {.allow_unsized_tensors = true});
    if (!trunk)
      return fail(config_error);
    config = ConfigFromGguf(*trunk, nullptr, nullptr, &config_error);
    if (!config)
      return fail(config_error);
    tokenizer = TekkenFromGguf(*trunk, error);
  } else {
    config = LoadConfig(options.model_path, &config_error);
    if (!config)
      return fail(config_error);
    has_vision = config->vision.has_value();
    tokenizer = Tekken::Load(
        (std::filesystem::path(options.model_path) / "tekken.json").string(),
        error);
  }
  if (!tokenizer)
    return nullptr;
  std::uint32_t context =
      options.max_context != 0 ? options.max_context : kDefaultContext;
  context = std::min(context, config->max_positions);
  if (context < 2)
    return fail("Mistral 5 needs a context of at least two tokens");
  // The vision encoder loads unless --no-vision (3.2 GiB of weights and
  // 0.6 GiB of scratch).
  const bool* no_vision =
      ext::FindOption<bool>(options.provider_options, "--no-vision");
  if (!options.vision_model_path.empty() && !has_vision)
    return fail("this checkpoint has no vision encoder");
  if (no_vision != nullptr && *no_vision && !options.vision_model_path.empty())
    return fail("--no-vision and --mmproj contradict each other");
  if (gguf && mtp && gguf_files.mtp.empty())
    return fail("--speculative mtp needs the MTP file (mtp-*.gguf) beside " +
                std::filesystem::path(options.model_path).filename().string());
  ModelOptions model_options;
  model_options.max_context = context;
  model_options.vision = has_vision && !(no_vision != nullptr && *no_vision);
  model_options.mmproj = gguf_files.mmproj.string();
  model_options.mtp_drafts = drafts;
  const bool* bf16_weights =
      ext::FindOption<bool>(options.provider_options, "--bf16-weights");
  model_options.bf16_weights = bf16_weights != nullptr && *bf16_weights;
  auto model = Model::Load(options.model_path, model_options, error);
  if (!model)
    return nullptr;
  std::unique_ptr<VisionEncoder> encoder;
  if (model->vision() != nullptr) {
    const VisionConfig& vision = *model->config().vision;
    const int side = static_cast<int>(vision.image_size / vision.patch_size);
    encoder = VisionEncoder::Create(*model->vision(), side * side, error);
    if (!encoder)
      return nullptr;
  }
  // A disk cache needs an identity that survives the process; `gufo serve`
  // leaves it to the runner.
  std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
  if (!options.disk_cache.directory.empty() && fingerprint.empty()) {
    if (gguf) {
      // The files this model reads.
      GgufFiles used = gguf_files;
      if (!model_options.vision)
        used.mmproj.clear();
      if (drafts == 0)
        used.mtp.clear();
      fingerprint = GgufFingerprint(used, error);
    } else {
      fingerprint = CheckpointFingerprint(options.model_path, error);
    }
    if (fingerprint.empty())
      return nullptr;
  }
  try {
    return std::make_shared<Runner>(std::move(model), tokenizer, context,
                                    std::move(fingerprint), std::move(encoder));
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

}  // namespace gufo::models::mistral5
