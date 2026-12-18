#ifndef GUFO_MODELS_MISTRAL5_CONFIG_HPP_
#define GUFO_MODELS_MISTRAL5_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::mistral5 {

/// Token mixer of a block: 'M' or '*' in `hybrid_layer_pattern`.
enum class MixerKind : std::uint8_t {
  kGdp,        ///< 'M': gated DeltaProduct linear attention.
  kAttention,  ///< '*': MQA without positions, DSA sparse key selection.
};

/// What follows the mixer in its block.
enum class FfnKind : std::uint8_t {
  kNone,
  kMoe,    ///< 'E': shortcut MoE (routed experts read the block input).
  kDense,  ///< '-': dense squared-ReLU FFN.
};

/// One block of the trunk: a mixer and the FFN that follows it, if any.
/// Checkpoint layers are named by pattern position (`layers.<position>.`).
struct Block {
  MixerKind mixer{MixerKind::kGdp};
  FfnKind ffn{FfnKind::kNone};
  /// Pattern position of the mixer: `layers.<mixer_layer>.attention...`.
  std::uint32_t mixer_layer{0};
  /// Checkpoint layer of the FFN's tensors: the mixer's own layer for an MoE
  /// (`layers.<mixer_layer>.experts...`), the next position for a dense FFN
  /// (`layers.<mixer_layer + 1>.ffn...`).
  std::uint32_t ffn_layer{0};
};

struct DsaConfig {
  std::uint32_t top_k{0};      ///< 2048
  std::uint32_t num_heads{0};  ///< 4
  std::uint32_t head_dim{0};   ///< 128
  float norm_eps{1e-6F};
  bool fp8_indexer{false};
  bool fp8_kv_cache{false};
};

struct MoeConfig {
  std::uint32_t num_experts{0};         ///< 512
  std::uint32_t experts_per_token{0};   ///< 10
  std::uint32_t expert_hidden{0};       ///< 4096
  std::uint32_t latent_size{0};         ///< 768
  std::uint32_t num_shared_experts{0};  ///< 1
  float routed_scale{1.0F};             ///< 3.16
  bool latent_rms_norm{false};
};

struct GdpConfig {
  std::uint32_t num_qk_heads{0};     ///< 24
  std::uint32_t num_v_heads{0};      ///< 24
  std::uint32_t qk_head_dim{0};      ///< 128
  std::uint32_t v_head_dim{0};       ///< 64
  std::uint32_t conv_kernel{0};      ///< 4
  std::uint32_t num_householder{0};  ///< 3
};

struct WideResidualConfig {
  std::uint32_t num_residuals{0};  ///< 3
  float write_init_scale{0.0F};
  float retention_init{0.0F};
  float max_forget{0.0F};
};

struct MtpConfig {
  std::uint32_t num_layers{0};  ///< 1
  std::uint32_t depth{0};       ///< 3 draft tokens per round.
  DsaConfig dsa;
};

struct VisionConfig {
  std::uint32_t hidden_size{0};
  std::uint32_t intermediate_size{0};
  std::uint32_t num_layers{0};
  std::uint32_t num_heads{0};
  std::uint32_t patch_size{0};
  std::uint32_t image_size{0};
  std::uint32_t spatial_merge_size{0};
  float rope_theta{0.0F};
  std::uint32_t image_token_id{0};
  std::uint32_t image_break_token_id{0};
  std::uint32_t image_end_token_id{0};
};

/// The architecture in a Mistral-format `params.json`. Parse() accepts only
/// what this runtime implements: options that change the computation and
/// are absent from Mistral 5 Nano must be null or false.
struct Config {
  std::uint32_t hidden_size{0};       ///< dim, 3072
  std::uint32_t num_sublayers{0};     ///< n_layers, 72 (pattern length)
  std::uint32_t num_heads{0};         ///< 16
  std::uint32_t num_kv_heads{0};      ///< 1
  std::uint32_t head_dim{0};          ///< 256
  std::uint32_t dense_ffn_hidden{0};  ///< hidden_dim, 12288
  std::uint32_t vocab_size{0};        ///< 262144
  std::uint32_t max_positions{0};     ///< 1048576
  float norm_eps{1e-5F};
  float squared_relu_clamp{0.0F};  ///< squared_relu_tanh_clamp_scale, 16
  bool logits_in_fp32{false};

  /// FP8 E4M3 weights in blocks of `quant_block` inputs with power-of-two
  /// (UE8M0) scales; the checkpoint stores them as BF16 plus F32 scales.
  std::uint32_t quant_block{0};  ///< 32

  std::string hybrid_pattern;
  std::vector<Block> blocks;  ///< 40 for Nano.

  DsaConfig dsa;
  MoeConfig moe;
  GdpConfig gdp;
  WideResidualConfig wide_residual;
  MtpConfig mtp;
  std::optional<VisionConfig> vision;

  [[nodiscard]] std::uint32_t Count(MixerKind mixer) const noexcept;
  [[nodiscard]] std::uint32_t Count(FfnKind ffn) const noexcept;
};

/// Parses `params.json` text; `error` names the field on failure.
[[nodiscard]] std::optional<Config> ParseConfig(std::string_view params_json,
                                                std::string* error = nullptr);
/// Reads and parses `<model_root>/params.json`.
[[nodiscard]] std::optional<Config> LoadConfig(std::string_view model_root,
                                               std::string* error = nullptr);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_CONFIG_HPP_
