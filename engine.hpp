#ifndef GUFO_MODELS_MISTRAL5_ENGINE_HPP_
#define GUFO_MODELS_MISTRAL5_ENGINE_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "config.hpp"
#include "weights.hpp"

namespace gufo::models::mistral5 {

namespace rocm {
class DeviceModel;
class DeviceVision;
}  // namespace rocm

class ContinuationHooks;

/// A session's state as the continuation cache copies it. Device tensors;
/// `layer` counts the blocks of the tensor's kind (GDP or attention).
enum class ContinuationTensor : std::uint8_t {
  kLogits,       ///< F32 [vocab]: the frontier's next-token logits
  kConv,         ///< BF16 [conv - 1][channels]: a GDP block's conv window
  kGdpState,     ///< F32 [heads][v_dim][qk_dim]: a GDP block's state
  kKv,           ///< E4M3 rows [context][kKvRowBytes]: attention K and V
  kKvScales,     ///< F32 rows [context][kKvRowScales]
  kIndex,        ///< E4M3 rows [context][index dim]: indexer keys
  kIndexScales,  ///< F32 rows [context]
  /// The MTP module's attention caches (layer 0), as kKv .. kIndexScales.
  /// Row i holds the input (h_i, t_{i+1}), so they have one row less than
  /// the trunk's (Session::MtpRows()).
  kMtpKv,
  kMtpKvScales,
  kMtpIndex,
  kMtpIndexScales,
  /// BF16 [hidden]: the trunk's final-normed hidden of the frontier's last
  /// token, the MTP's input for the next row.
  kMtpHidden,
};

/// Tokens of a decode pass (vector products, bit-identical for 1 to 8
/// tokens). Append runs up to this many tokens as one such pass.
inline constexpr std::size_t kMaxPassTokens = 8;
/// Tokens of a prefill pass (matrix products on the matrix cores): Append
/// runs longer inputs in passes of up to this many tokens. Wide passes read
/// the routed experts' weights once for more tokens (a 32K prompt prefills
/// 13 % slower in passes of 2048 tokens than of 16384), but Gufo admits a
/// new request only between two passes, and the pass buffers grow with the
/// width. Passes of more than kMaxPassTokens tokens borrow the model's pass
/// buffers (Model::ResidentBytes), one pass at a time.
inline constexpr std::size_t kMaxPrefillPassTokens = 2048;
/// Queries of a pass whose sparse attention runs at once, per query the
/// indexer's scores over the context and the attention's partial sums:
/// as many as fit kAttentionScratchBytes, a multiple of 32 from 32 to 256.
/// More at once keep the GPU busier in the selection (one block per query).
inline constexpr std::size_t kAttentionScratchBytes = std::size_t{64} << 20;
[[nodiscard]] std::size_t AttentionQueryChunk(std::uint32_t max_context,
                                              std::uint32_t top_k);
/// Tokens the runner appends per prefill step: a step leaves the frontier's
/// logits; the cache takes its checkpoints at step ends or, through
/// Session::AppendThrough, inside a step's pass.
inline constexpr std::size_t kPrefillChunk = kMaxPrefillPassTokens;
/// Most checkpoints one Session::AppendThrough takes inside its pass
/// (rocm::kMaxGdpCaptures); each holds Model::CheckpointBytes() on the
/// device, allocated with the pass buffers.
inline constexpr std::size_t kMaxPassCheckpoints = 6;

struct ModelOptions {
  /// Longest session the model accepts; each session allocates its caches
  /// for its own context.
  std::uint32_t max_context = 32768;
  /// Keys the indexer selects per query; 0 keeps the model's 2048. Tests
  /// lower it so that short prompts exercise the selection (the model is
  /// not trained for other values).
  std::uint32_t index_top_k = 0;
  /// Uploads the vision encoder and projector too (Model::vision()).
  bool vision = false;
  /// GGUF only: the vision file; empty: the `mmproj-*.gguf` beside the
  /// trunk (spec gguf.md 1).
  std::string mmproj{};
  /// Most tokens Session::Draft proposes per round; 0 leaves the MTP module
  /// out. At most kMaxPassTokens - 1 (a verify pass is one decode pass).
  std::uint32_t mtp_drafts = 0;
  /// Keeps the BF16 matrices of the checkpoint (GDP projections, output
  /// head, routed latent projections, indexer keys) as stored instead of as
  /// MXINT8 copies (rocm::DenseMatrix): the reference's arithmetic, at 2.6
  /// GiB more weights, all of them read for every decoded token (2.8 GB).
  bool bf16_weights = false;
};

/// Device rows that replace the token embeddings of the `count` positions
/// from `position` on: BF16 [count][hidden], contiguous (image embeddings,
/// spec vision.md 6). They enter all three residual streams, as a token's
/// embedding does.
struct InputRows {
  std::uint32_t position{0};
  std::uint32_t count{0};
  const std::uint16_t* rows{nullptr};
};

class Session;

/// The trunk resident on the GPU; any number of sessions with their own
/// GDP states and attention caches.
class Model final : public std::enable_shared_from_this<Model> {
public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  /// Loads the consolidated checkpoint in the directory `model_path`, or
  /// the GGUF files whose trunk (first) file it names (spec gguf.md 1).
  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options,
      std::string* error = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      std::uint32_t max_context, std::string* error = nullptr);

  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return options_.max_context;
  }
  /// ModelOptions::mtp_drafts: 0 without the MTP module.
  [[nodiscard]] std::uint32_t MtpDrafts() const noexcept {
    return options_.mtp_drafts;
  }
  [[nodiscard]] bool Bf16Weights() const noexcept {
    return options_.bf16_weights;
  }
  /// Whether the output head has a screen (kernels/rocm/head_screen.hpp):
  /// greedy passes (Session::AppendGreedy, Verify) may then compute only the
  /// logits that can be the largest.
  [[nodiscard]] bool HeadScreened() const noexcept;
  /// The vision encoder and projector; null unless ModelOptions::vision.
  [[nodiscard]] const rocm::DeviceVision* vision() const noexcept {
    return vision_.get();
  }
  /// Device bytes of the weights, the vision tower's included, and of the
  /// prefill passes' buffers (in-pass checkpoints included).
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// Device bytes of one in-pass checkpoint (Session::AppendThrough): the
  /// private state a session exposes for it.
  [[nodiscard]] std::size_t CheckpointBytes() const noexcept;
  /// Device bytes a session of `max_context` tokens allocates.
  [[nodiscard]] std::size_t SessionBytes(std::uint32_t max_context) const;

private:
  friend class Session;
  struct PassScratch;
  Model() = default;

  ModelOptions options_;
  Config config_;
  std::unique_ptr<WeightSource> source_;
  std::unique_ptr<rocm::DeviceModel> device_;
  std::unique_ptr<rocm::DeviceVision> vision_;
  /// The buffers of passes of more than kMaxPassTokens tokens.
  std::unique_ptr<PassScratch> pass_scratch_;
};

/// One sequence: its position, GDP conv and recurrent states, attention
/// caches and scratch.
class Session final {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Appends `tokens` at the current position in passes of up to
  /// kMaxPassTokens. The next-token logits after the last token stay on the
  /// device (ContinuationTensor::kLogits); `logits` (empty, or one
  /// vocabulary row) also receives them.
  [[nodiscard]] bool Append(std::span<const std::int32_t> tokens,
                            std::span<float> logits,
                            std::string* error = nullptr) {
    return Append(tokens, logits, {}, error);
  }
  /// As above; positions of `inputs` (absolute, any order, possibly outside
  /// the appended range) take their rows instead of the token embeddings.
  [[nodiscard]] bool Append(std::span<const std::int32_t> tokens,
                            std::span<float> logits,
                            std::span<const InputRows> inputs,
                            std::string* error = nullptr);
  /// As Append, for a prompt: every pass runs the prefill arithmetic, also
  /// one of up to kMaxPassTokens tokens, so that a prompt's numbers do not
  /// depend on where it is cut into passes (Gufo ends prefill steps at its
  /// cache boundaries). They agree with decode passes' to rounding.
  [[nodiscard]] bool Prefill(std::span<const std::int32_t> tokens,
                             std::span<float> logits,
                             std::span<const InputRows> inputs,
                             std::string* error = nullptr);
  /// As Prefill for one pass (more than kMaxPassTokens tokens, up to
  /// kMaxPrefillPassTokens) that also takes checkpoints inside it: for each
  /// of `boundaries` (absolute positions, ascending, at most
  /// kMaxPassCheckpoints, each after the current position and before the
  /// pass's end), the state a Prefill pass ending there would leave, bit for
  /// bit. After the pass, `consume(i)` runs for each in
  /// turn while the session exposes boundary i to the continuation adapter
  /// (CapturePosition(), ContinuationData()); it must finish its copies
  /// before it returns. The frontier's logits stay on the device, as
  /// Append's.
  [[nodiscard]] bool AppendThrough(
      std::span<const std::int32_t> tokens, std::span<const InputRows> inputs,
      std::span<const std::size_t> boundaries,
      const std::function<void(std::size_t)>& consume,
      std::string* error = nullptr);
  /// As Append without inputs or a host copy, for greedy decoding: with
  /// Model::HeadScreened() the last pass (up to rocm::kScreenTokens tokens)
  /// takes the screened head, so the frontier's logits hold the whole
  /// head's value of every row that can be the largest and -inf elsewhere,
  /// and FrontierArgmax() gives their largest (the lowest token id on ties).
  [[nodiscard]] bool AppendGreedy(std::span<const std::int32_t> tokens,
                                  std::string* error = nullptr);
  /// The frontier's logits, as the last Append (or a restore) left them.
  /// Screened logits (FrontierArgmax()) are completed with the whole head
  /// first, unless `screened` accepts them as they are.
  [[nodiscard]] bool ReadLogits(std::span<float> logits,
                                std::string* error = nullptr,
                                bool screened = false);
  /// The argmax of the frontier's logits when the pass that left them
  /// screened the head; none otherwise.
  [[nodiscard]] std::optional<std::int32_t> FrontierArgmax() const noexcept {
    if (!frontier_screened_)
      return std::nullopt;
    return frontier_argmax_;
  }
  /// Replaces screened frontier logits with the whole head's (the
  /// continuation adapter, before it captures them); nothing otherwise.
  [[nodiscard]] bool CompleteLogits(std::string* error = nullptr);

  // Speculative decoding with the MTP module (Model::MtpDrafts() > 0). With
  // it every Append also writes the MTP's cache rows of the appended tokens
  // (spec model.md 9; their keys and values only) and keeps the frontier's
  // hidden: the MTP rows cover every token but the last.

  /// Proposes up to drafts.size() tokens after the frontier, which `anchor`
  /// (the token sampled from the frontier's logits) is about to extend: the
  /// MTP chain from the trunk's hidden of the frontier's last token, each
  /// draft the largest logit of its row's shortlist (the draft head's sign
  /// copy ranks the vocabulary, the head itself rescores the best
  /// rocm::ShortlistRows rows; the whole MXINT8 or Q8_0 head without a sign
  /// copy). With `min_confidence` > 0 the chain stops after the draft that
  /// brings the product of the drafts' probabilities (softmax over each
  /// row's shortlist) below it. `*drafted` receives the number proposed, at
  /// least one. Writes MTP rows from the frontier's last position on; only
  /// the anchor's stays. `logits` (tests) receives every row's logits from
  /// the whole head, [drafts][vocab]; the drafts stay the shortlist's.
  [[nodiscard]] bool Draft(std::int32_t anchor, std::span<std::int32_t> drafts,
                           float min_confidence, std::size_t* drafted,
                           std::string* error = nullptr,
                           std::vector<float>* logits = nullptr);
  /// Appends `tokens` (the anchor and its proposals: MTP drafts or copies,
  /// at most kMaxPassTokens in all) as one decode pass that keeps every
  /// position's logits and each token's GDP state; Keep must follow before
  /// any other work. With `screen` (and
  /// Model::HeadScreened()) every row's logits are screened as
  /// AppendGreedy's, and VerifyArgmax gives their argmax.
  [[nodiscard]] bool Verify(std::span<const std::int32_t> tokens,
                            std::string* error = nullptr, bool screen = false);
  /// The logits after token `row` of the last Verify.
  [[nodiscard]] bool ReadVerifyLogits(std::size_t row, std::span<float> logits,
                                      std::string* error = nullptr) const;
  /// The argmax of row `row`'s logits when the last Verify screened them;
  /// none otherwise.
  [[nodiscard]] std::optional<std::int32_t> VerifyArgmax(
      std::size_t row) const noexcept {
    if (!verify_screened_ || row >= verify_tokens_)
      return std::nullopt;
    return verify_argmax_[row];
  }
  /// Keeps the first `kept` (>= 1) tokens of the last Verify and drops the
  /// rest: the frontier, its logits, GDP states and hidden as if only those
  /// had been appended.
  [[nodiscard]] bool Keep(std::size_t kept, std::string* error = nullptr);
  /// Rows of the MTP's caches (one less than the trunk's positions).
  [[nodiscard]] std::uint32_t MtpRows() const noexcept {
    return position_ > 0 ? position_ - 1 : 0;
  }
  /// Back to position zero with empty caches and zero states.
  [[nodiscard]] bool Reset(std::string* error = nullptr);

  /// Splits the passes of the following Appends into about `groups` groups
  /// of blocks with similar duration and calls `yield` between two groups,
  /// once the device has finished the first; one group, or an empty `yield`,
  /// runs passes whole. `yield` may run other sessions of the model, never
  /// this one. Every block keeps the arithmetic of a whole pass. If `yield`
  /// throws, the session is left incoherent and the exception propagates.
  void SetPrefillYield(std::size_t groups, std::function<void()> yield);

  /// Installed by the continuation adapter that owns the session; called
  /// before the session writes rows or resets (see ContinuationHooks).
  void SetContinuationHooks(ContinuationHooks* hooks) noexcept {
    hooks_ = hooks;
  }
  /// The private tensors (kLogits, kConv, kGdpState, kMtpHidden) of the
  /// checkpoint AppendThrough exposes, the session's own otherwise.
  [[nodiscard]] void* ContinuationData(ContinuationTensor tensor,
                                       std::uint32_t layer = 0) const;
  /// The position the continuation adapter captures: the boundary
  /// AppendThrough exposes, the session's position otherwise.
  [[nodiscard]] std::uint32_t CapturePosition() const noexcept {
    return capture_ >= 0 ? capture_position_ : position_;
  }
  /// Between these the adapter writes every tensor through ContinuationData;
  /// the session refuses work until FinishRestore sets its position.
  void BeginRestore() noexcept {
    coherent_ = false;
    verify_tokens_ = 0;
    frontier_screened_ = false;
  }
  void FinishRestore(std::uint32_t position) noexcept {
    position_ = position;
    coherent_ = true;
  }
  [[nodiscard]] bool IsCoherent() const noexcept { return coherent_; }

  /// While on, keeps the wide-residual streams after every block for every
  /// token appended (for comparisons with the reference); switching it on
  /// drops what an earlier trace kept.
  void SetTrace(bool on) {
    if (on && !trace_)
      trace_rows_.clear();
    trace_ = on;
  }
  /// The traced streams, [tokens][blocks][3][hidden] FP32.
  [[nodiscard]] std::vector<float> ReadTrace() const;

  [[nodiscard]] std::uint32_t Position() const noexcept { return position_; }
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return max_context_;
  }

  struct State;

private:
  friend class Model;
  Session() = default;
  /// `all_logits`: every token's logits (Verify); `snapshots`: every
  /// token's GDP state (Verify); `screen`: the screened head where the
  /// model has one (AppendGreedy, Verify); `prompt`: the prefill arithmetic
  /// whatever the pass's width (Prefill), which passes of more than
  /// kMaxPassTokens tokens always run.
  /// `captures`: AppendThrough's boundaries as token counts of the pass.
  bool RunPass(std::span<const std::int32_t> tokens,
               std::span<const InputRows> inputs, bool want_logits,
               bool all_logits, bool snapshots, bool screen, bool prompt,
               std::string* error, std::span<const int> captures = {});
  /// Append's passes; `screen` and `prompt` as RunPass's, `screen` for the
  /// last. With `consume` (AppendThrough), one pass with `captures`,
  /// consumed after it.
  bool AppendPasses(std::span<const std::int32_t> tokens,
                    std::span<float> logits, std::span<const InputRows> inputs,
                    bool screen, bool prompt, std::string* error,
                    std::span<const int> captures = {},
                    std::span<const std::size_t> boundaries = {},
                    const std::function<void(std::size_t)>* consume = nullptr);
  /// MTP rows `row` .. `row + count` from `tokens` (device) and `hiddens`
  /// (device BF16 [count][hidden]); inputs as RunPass's, relative to these
  /// rows. Only keys and values, unless `argmax` is given: then the whole
  /// block for the last row, its normed output and the draft into
  /// `*argmax` and its probability into `*prob` (device): the best of the
  /// draft head's shortlist (rocm::ShortlistDraft), or of the whole head
  /// when it has no sign copy. `full_logits` also writes the whole head's
  /// logits to the state's mtp_logits. `prefill`: the rows' products on the
  /// matrix cores whatever their number (a prefill pass's rows).
  hipError_t MtpRows(const std::int32_t* tokens, const std::uint16_t* hiddens,
                     int count, int row, std::span<const InputRows> inputs,
                     std::int32_t* argmax, float* prob,
                     bool full_logits = false, bool prefill = false);
  /// The continuation hooks for trunk rows [first, end) and the MTP rows
  /// a pass over them writes.
  void WriteHooks(std::uint32_t first, std::uint32_t end);
  /// Per block: whether a pass of `tokens` from the current position yields
  /// after it (SetPrefillYield); empty when it runs whole.
  [[nodiscard]] std::vector<bool> YieldPoints(std::size_t tokens) const;

  std::shared_ptr<const Model> model_;
  std::unique_ptr<State> state_;
  std::uint32_t position_{0};
  std::uint32_t max_context_{0};
  ContinuationHooks* hooks_{nullptr};
  std::size_t yield_groups_{1};
  std::function<void()> yield_;
  bool coherent_{true};
  bool trace_{false};
  /// The in-pass checkpoint AppendThrough exposes; -1 for none.
  int capture_{-1};
  std::uint32_t capture_position_{0};
  std::uint32_t verify_start_{0};
  std::uint32_t verify_tokens_{0};  ///< 0: no Verify awaits its Keep
  /// The frontier's logits came from the screened head.
  bool frontier_screened_{false};
  std::int32_t frontier_argmax_{0};
  /// The last Verify's rows came from the screened head.
  bool verify_screened_{false};
  std::int32_t verify_argmax_[kMaxPassTokens]{};
  std::vector<std::uint16_t> trace_rows_;  ///< BF16, as ReadTrace orders it
};

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_ENGINE_HPP_
