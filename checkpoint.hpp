#ifndef GUFO_MODELS_MISTRAL5_CHECKPOINT_HPP_
#define GUFO_MODELS_MISTRAL5_CHECKPOINT_HPP_

#include <optional>
#include <string>
#include <vector>

#include "config.hpp"
#include "weights.hpp"

namespace gufo::models::mistral5 {

/// A trunk linear stored as BF16 weights `[out, in]` with F32 power-of-two
/// scales `[out, in / 32]` (`qscale_weight`): the model's weight is the
/// e4m3 rounding of weight / scale, times scale (QuantizeMxfp8Rows). From a
/// GGUF, `weight` is the requantized matrix (Q8_0 or BF16) and `scale` null.
struct Mxfp8Linear {
  const TensorRef* weight{nullptr};
  const TensorRef* scale{nullptr};
};

/// MXFP4 codes `[out, in / 2]` (two E2M1 per byte, even element in the low
/// nibble) with E8M0 scales `[out, in / 32]`. From a GGUF, `codes` is one
/// expert's GGML MXFP4 blocks `[out, in]` and `scales` null.
struct Mxfp4Linear {
  const TensorRef* codes{nullptr};
  const TensorRef* scales{nullptr};
};

/// Wide-residual logits `[num_residuals]`: the read always, write and
/// retention for a sublayer that writes its own output. With `factors` (a
/// GGUF), the tensors hold the factors themselves: read and write
/// `[residuals]`, retention the diagonal matrix `[residuals, residuals]`
/// (spec gguf.md 3.2).
struct Connection {
  const TensorRef* read{nullptr};
  const TensorRef* write{nullptr};
  const TensorRef* retention{nullptr};
  bool factors{false};
};

struct GdpWeights {
  const TensorRef* wq{nullptr};      ///< [heads * qk_dim, hidden]
  const TensorRef* wk{nullptr};      ///< [heads * householder * qk_dim, hidden]
  const TensorRef* wv{nullptr};      ///< [heads * householder * v_dim, hidden]
  const TensorRef* q_conv{nullptr};  ///< [heads * qk_dim, conv]
  const TensorRef* k_conv{nullptr};  ///< [heads * householder * qk_dim, conv]
  const TensorRef* v_conv{nullptr};  ///< [heads * householder * v_dim, conv]
  const TensorRef* w_beta{nullptr};  ///< [heads * householder, hidden]
  const TensorRef* w_decay{nullptr};  ///< [heads, hidden]
  const TensorRef* a_log{nullptr};    ///< [heads]
  /// GGUF: the decay rate -exp(A_log) itself [heads], in place of a_log.
  const TensorRef* a{nullptr};
  const TensorRef* dt_bias{nullptr};  ///< [heads]
  const TensorRef* wo_gate{nullptr};  ///< [heads * v_dim, hidden]
  const TensorRef* o_norm{nullptr};   ///< [heads * v_dim]
  const TensorRef* wo{nullptr};       ///< [hidden, heads * v_dim]
};

struct IndexerWeights {
  const TensorRef* q_norm_weight{nullptr};  ///< LayerNorm [hidden]
  const TensorRef* q_norm_bias{nullptr};
  Mxfp8Linear wq_b;                         ///< [heads * dim, hidden]
  const TensorRef* wk{nullptr};             ///< [dim, hidden]
  const TensorRef* weights_proj{nullptr};   ///< [heads, hidden]
  const TensorRef* k_norm_weight{nullptr};  ///< LayerNorm [dim]
  const TensorRef* k_norm_bias{nullptr};
};

struct AttentionWeights {
  Mxfp8Linear wq;  ///< [heads * head_dim, hidden]
  Mxfp8Linear wk;  ///< [kv_heads * head_dim, hidden]
  Mxfp8Linear wv;
  Mxfp8Linear wo;  ///< [hidden, heads * head_dim]
  IndexerWeights indexer;
};

struct ExpertWeights {
  Mxfp4Linear w1;  ///< [expert_hidden, latent]
  Mxfp4Linear w2;  ///< [latent, expert_hidden]
};

struct MoeWeights {
  const TensorRef* pre_norm{nullptr};       ///< shortcut_moe_pre_norm [hidden]
  const TensorRef* gate{nullptr};           ///< [experts, hidden]
  const TensorRef* router_biases{nullptr};  ///< F32 [experts]
  const TensorRef* down_proj{nullptr};      ///< [latent, hidden]
  const TensorRef* latent_norm{nullptr};    ///< [latent]
  const TensorRef* up_proj{nullptr};        ///< [hidden, latent]
  Mxfp8Linear shared_w1;                    ///< [expert_hidden, hidden]
  Mxfp8Linear shared_w2;                    ///< [hidden, expert_hidden]
  std::vector<ExpertWeights> experts;
};

struct DenseFfnWeights {
  Mxfp8Linear w1;  ///< [dense_ffn_hidden, hidden]
  Mxfp8Linear w2;  ///< [hidden, dense_ffn_hidden]
};

struct BlockWeights {
  Block block;
  const TensorRef* mixer_norm{nullptr};  ///< attention_norm [hidden]
  Connection mixer_connection;
  std::optional<GdpWeights> gdp;
  std::optional<AttentionWeights> attention;
  /// ffn_norm and ffn_connection: the dense FFN's, or the shared expert's
  /// (an MoE's routed path reads through `moe_reader`).
  const TensorRef* ffn_norm{nullptr};
  Connection ffn_connection;
  const TensorRef* moe_reader{nullptr};  ///< shortcut_moe_reader [residuals]
  std::optional<MoeWeights> moe;
  std::optional<DenseFfnWeights> dense;
};

/// The multi-token prediction module (`mtp_*`, `mtp_layers.0.*`): one
/// attention + MoE block without a wide residual.
struct MtpWeights {
  Mxfp8Linear linear;                ///< [hidden, 2 * hidden]
  const TensorRef* norm_e{nullptr};  ///< embedding norm
  const TensorRef* norm_h{nullptr};  ///< hidden-state norm
  const TensorRef* norm{nullptr};    ///< before the shared head
  const TensorRef* mixer_norm{nullptr};
  AttentionWeights attention;
  const TensorRef* ffn_norm{nullptr};
  MoeWeights moe;
};

struct CheckpointWeights {
  const TensorRef* embeddings{nullptr};  ///< [vocab, hidden]
  const TensorRef* final_norm{nullptr};  ///< [hidden]
  const TensorRef* output{nullptr};      ///< [vocab, hidden]
  const TensorRef* readout{nullptr};     ///< wide_residual_readout [residuals]
  /// The readout and the MoE readers hold their factors as values (GGUF),
  /// not logits (the connections say so in Connection::factors).
  bool factors{false};
  std::vector<BlockWeights> blocks;
  std::optional<MtpWeights> mtp;
};

struct VisionLayerWeights {
  const TensorRef* attention_norm{nullptr};  ///< [hidden]
  const TensorRef* wq{nullptr};              ///< [hidden, hidden]
  const TensorRef* wk{nullptr};
  const TensorRef* wv{nullptr};
  const TensorRef* wo{nullptr};
  const TensorRef* ffn_norm{nullptr};  ///< [hidden]
  const TensorRef* w1{nullptr};        ///< gate [intermediate, hidden]
  const TensorRef* w3{nullptr};        ///< up [intermediate, hidden]
  const TensorRef* w2{nullptr};        ///< [hidden, intermediate]
};

/// The Pixtral vision encoder and its projector (spec vision.md 2), all
/// BF16.
struct VisionWeights {
  const TensorRef* patch_conv{nullptr};  ///< [hidden, 3, patch, patch]
  const TensorRef* ln_pre{nullptr};      ///< [hidden]
  std::vector<VisionLayerWeights> layers;
  const TensorRef* pre_mm_norm{nullptr};    ///< [hidden]
  const TensorRef* merging_layer{nullptr};  ///< [hidden, hidden * merge^2]
  const TensorRef* w_in{nullptr};           ///< [model hidden, hidden]
  const TensorRef* w_out{nullptr};          ///< [model hidden, model hidden]
};

/// Finds every trunk and MTP tensor `config` needs in `source`, checking
/// type and shape. Vision tensors are not bound. Nullopt with `error`
/// naming the first missing or mismatched tensor.
[[nodiscard]] std::optional<CheckpointWeights> BindCheckpoint(
    const WeightSource& source, const Config& config,
    std::string* error = nullptr);

/// Finds the vision tensors of `config.vision`, checking type and shape.
/// Nullopt with `error` when the config has no vision encoder or a tensor
/// is missing or mismatched.
[[nodiscard]] std::optional<VisionWeights> BindVision(
    const WeightSource& source, const Config& config,
    std::string* error = nullptr);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_CHECKPOINT_HPP_
