#include "config.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace m5 = gufo::models::mistral5;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::string Sharing(const std::string& pattern) {
  std::string out;
  for (std::size_t i = 0; i < pattern.size(); ++i)
    out +=
        std::string(i == 0 ? "" : ",") + (pattern[i] == '*' ? "full" : "off");
  return out;
}

const std::string kPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

/// Mistral 5 Nano's architecture as params.json gives it; `pattern`,
/// `sharing` and `extra` vary it for the rejection cases.
std::string Params(const std::string& pattern, const std::string& sharing,
                   const std::string& extra = "") {
  return R"({
  "dim": 3072, "n_layers": )" +
         std::to_string(pattern.size()) + R"(,
  "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1,
  "rope_theta": 10000.0, "norm_eps": 1e-05, "vocab_size": 262144,
  "tied_embeddings": false, "max_position_embeddings": 1048576,
  "ragged_attention": null, "nope": "nope", "softmax_tanh_gating": null,
  "llama_4_scaling": null, "q_lora_rank": null, "qk_rope_head_dim": null,
  "qk_nope_head_dim": null, "kv_lora_rank": null, "v_head_dim": null,
  "ssmax_scaling": false, "lerope": false,
  "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0,
          "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-06,
          "sharing": ")" +
         sharing + R"(", "fp8_indexer": true,
          "fp8_kv_cache": true},
  "yarn": null, "kv_sharing": null,
  "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1,
          "first_k_dense_replace": 0, "num_experts": 512,
          "num_experts_per_tok": 10, "num_expert_groups": 1,
          "num_expert_groups_per_tok": 1, "routed_scale": 3.16,
          "expert_hidden_dim": 4096, "num_shared_experts": 1,
          "expert_latent_dim": 768, "expert_latent_rms_norm": true,
          "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4",
          "renorm_strategy": "NORMALIZED_SIGMOID",
          "use_load_balancing_bias": true, "router_bias_space": "score"},
  "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12,
          "image_end_token_id": 13, "intermediate_size": 6144,
          "num_hidden_layers": 30, "num_attention_heads": 16,
          "mm_projector_id": "patch_merge", "spatial_merge_size": 2,
          "hidden_size": 2048, "num_channels": 3, "image_size": 1540,
          "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0,
          "add_pre_mm_projector_layer_norm": true, "adapter_bias": false,
          "projector_gelu_tanh_approximate": true},
  "mtp": {"n_layers": 1, "depth": 3, "ragged_attention": null,
          "target_activation_layers": "-1", "norm_strategy": "megatron",
          "dspark": null, "is_moe": true, "nope": "nope", "shortcut_moe": true,
          "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128,
                  "rope_head_dim": 0, "match_nope": true,
                  "ssmax_scaling": false, "norm_eps": 1e-06, "sharing": null,
                  "fp8_indexer": true, "fp8_kv_cache": false}},
  "hybrid_layer_pattern": ")" +
         pattern + R"(",
  "layer_naming_convention": "megatron",
  "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128,
          "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2",
          "decay": {"activation": "softplus", "lower_bound": null},
          "num_householder": 3},
  "residual": {"residual_discount": null,
               "wide_residual": {"num_residuals": 3, "wide_embedding": false,
                                 "write_init_scale": 0.01,
                                 "retention": {"init": 0.999,
                                               "max_forget": 0.1}}},
  "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3",
                   "qdynamic_act": true, "qscheme_weight": "BLOCK",
                   "use_ue8m0_for_qscales": true, "block_size_out": 1,
                   "block_size_in": 32, "quantize_kv_a": false,
                   "qformat_act": "fp8_e4m3", "quantize_attn_projections": true,
                   "quantize_indexer_q_projection": true},
  "converted": {"PackMxfp4RoutedExperts": true})" +
         extra + "\n}";
}

void TestNano() {
  std::string error;
  const auto config =
      m5::ParseConfig(Params(kPattern, Sharing(kPattern)), &error);
  Require(config.has_value(), "Nano params rejected: " + error);
  Require(config->hidden_size == 3072 && config->num_sublayers == 72, "dims");
  Require(config->blocks.size() == 40, "40 blocks");
  Require(config->Count(m5::MixerKind::kGdp) == 32, "32 GDP mixers");
  Require(config->Count(m5::MixerKind::kAttention) == 8, "8 attention mixers");
  Require(config->Count(m5::FfnKind::kMoe) == 28, "28 MoE");
  Require(config->Count(m5::FfnKind::kDense) == 4, "4 dense FFNs");
  Require(config->Count(m5::FfnKind::kNone) == 8, "8 mixers without FFN");
  std::vector<std::uint32_t> attention, dense_blocks, dense_layers;
  for (std::size_t b = 0; b < config->blocks.size(); ++b) {
    const m5::Block& block = config->blocks[b];
    if (block.mixer == m5::MixerKind::kAttention) {
      attention.push_back(block.mixer_layer);
      Require(block.ffn == m5::FfnKind::kMoe &&
                  block.ffn_layer == block.mixer_layer,
              "every attention mixer carries an MoE in its own layer");
    }
    if (block.ffn == m5::FfnKind::kDense) {
      dense_blocks.push_back(static_cast<std::uint32_t>(b));
      dense_layers.push_back(block.ffn_layer);
    }
    if (block.ffn == m5::FfnKind::kNone && b + 1 < config->blocks.size())
      Require(config->blocks[b + 1].mixer == m5::MixerKind::kAttention,
              "mixers without FFN precede an attention block");
  }
  Require(
      attention == std::vector<std::uint32_t>{5, 12, 21, 30, 39, 48, 57, 64},
      "attention layers");
  Require(dense_blocks == std::vector<std::uint32_t>{0, 1, 38, 39},
          "dense blocks");
  Require(dense_layers == std::vector<std::uint32_t>{1, 3, 69, 71},
          "dense layers");
  Require(config->moe.latent_size == 768 && config->moe.experts_per_token == 10,
          "moe");
  Require(config->gdp.num_householder == 3 && config->gdp.v_head_dim == 64,
          "gdp");
  Require(config->dsa.top_k == 2048 && config->dsa.fp8_kv_cache &&
              !config->mtp.dsa.fp8_kv_cache,
          "dsa");
  Require(config->mtp.depth == 3, "mtp");
  Require(config->quant_block == 32, "quant block");
  Require(config->vision.has_value() && config->vision->patch_size == 14,
          "vision");
}

std::string Replace(std::string text, const std::string& from,
                    const std::string& to) {
  const std::size_t at = text.find(from);
  Require(at != std::string::npos, "fixture lacks " + from);
  return text.replace(at, from.size(), to);
}

void ExpectRejected(const std::string& name, const std::string& params,
                    const std::string& needle) {
  std::string error;
  Require(!m5::ParseConfig(params, &error).has_value(), name + ": accepted");
  Require(error.find(needle) != std::string::npos,
          name + ": error \"" + error + "\" lacks \"" + needle + "\"");
}

void TestRejections() {
  std::string pattern = kPattern;
  pattern[6] = 'X';
  ExpectRejected("unknown block", Params(pattern, Sharing(kPattern)),
                 "unknown block");
  ExpectRejected("moe after dense", Params("M-E", "off,off,off"),
                 "does not follow a mixer");
  ExpectRejected("leading ffn", Params("EM", "off,off"),
                 "does not follow a mixer");
  std::string sharing = Sharing(kPattern);
  sharing.replace(sharing.find("full"), 4, "off");
  ExpectRejected("sharing", Params(kPattern, sharing), "sharing[5]");
  const std::string nano = Params(kPattern, Sharing(kPattern));
  ExpectRejected("yarn", Replace(nano, "\"yarn\": null", "\"yarn\": {}"),
                 "yarn");
  ExpectRejected("short pattern",
                 Replace(nano, "\"n_layers\": 72", "\"n_layers\": 70"),
                 "hybrid_layer_pattern");
}

}  // namespace

int main() {
  try {
    TestNano();
    TestRejections();
  } catch (const std::exception& failure) {
    std::cerr << "FAIL: " << failure.what() << "\n";
    return 1;
  }
  std::cout << "mistral5 config: ok\n";
  return 0;
}
