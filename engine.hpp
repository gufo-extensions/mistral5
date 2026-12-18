#ifndef GUFO_MODELS_MISTRAL5_ENGINE_HPP_
#define GUFO_MODELS_MISTRAL5_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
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
};

/// Tokens of a decode pass (vector products, bit-identical for 1 to 8
/// tokens). Append runs up to this many tokens as one such pass.
inline constexpr std::size_t kMaxPassTokens = 8;
/// Tokens of a prefill pass (matrix products on the matrix cores): Append
/// runs longer inputs in passes of up to this many tokens.
inline constexpr std::size_t kMaxPrefillPassTokens = 2048;
/// Queries of a pass whose sparse attention runs at once (the indexer's
/// scores take [queries][context] floats).
inline constexpr std::size_t kAttentionQueryChunk = 32;
/// Tokens the runner appends per prefill step: a step leaves the frontier's
/// logits and is where the cache can take a checkpoint.
inline constexpr std::size_t kPrefillChunk = kMaxPrefillPassTokens;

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

  /// Loads the consolidated checkpoint in `model_root`.
  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_root, const ModelOptions& options,
      std::string* error = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      std::uint32_t max_context, std::string* error = nullptr);

  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return options_.max_context;
  }
  /// The vision encoder and projector; null unless ModelOptions::vision.
  [[nodiscard]] const rocm::DeviceVision* vision() const noexcept {
    return vision_.get();
  }
  /// Device bytes of the weights, the vision tower's included.
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// Device bytes a session of `max_context` tokens allocates.
  [[nodiscard]] std::size_t SessionBytes(std::uint32_t max_context) const;

private:
  friend class Session;
  Model() = default;

  ModelOptions options_;
  Config config_;
  std::unique_ptr<WeightSource> source_;
  std::unique_ptr<rocm::DeviceModel> device_;
  std::unique_ptr<rocm::DeviceVision> vision_;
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
  /// The frontier's logits, as the last Append (or a restore) left them.
  [[nodiscard]] bool ReadLogits(std::span<float> logits,
                                std::string* error = nullptr) const;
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
  [[nodiscard]] void* ContinuationData(ContinuationTensor tensor,
                                       std::uint32_t layer = 0) const;
  /// Between these the adapter writes every tensor through ContinuationData;
  /// the session refuses work until FinishRestore sets its position.
  void BeginRestore() noexcept { coherent_ = false; }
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
  bool RunPass(std::span<const std::int32_t> tokens,
               std::span<const InputRows> inputs, bool want_logits,
               std::string* error);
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
  std::vector<std::uint16_t> trace_rows_;  ///< BF16, as ReadTrace orders it
};

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_ENGINE_HPP_
