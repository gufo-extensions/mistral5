#include "config.hpp"

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gufo::models::mistral5 {

namespace {

namespace json = gufo::json;

class ConfigError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw ConfigError(message);
}

/// Typed access to one JSON object; failures name the path of the key.
class Fields {
public:
  Fields(const json::Value& object, std::string where)
      : object_(object), where_(std::move(where)) {
    Require(object_.is_object(), where_ + " is not a JSON object");
  }

  [[nodiscard]] const json::Value& Get(const std::string& key) const {
    const json::Value* value = object_.find(key);
    Require(value != nullptr, where_ + " lacks \"" + key + "\"");
    return *value;
  }

  [[nodiscard]] bool Has(const std::string& key) const {
    const json::Value* value = object_.find(key);
    return value != nullptr && !value->is_null();
  }

  [[nodiscard]] std::uint32_t Size(const std::string& key) const {
    const json::Value& value = Get(key);
    const double number = value.is_number() ? value.as_double() : -1.0;
    Require(
        number >= 1.0 && number <= 4294967295.0 && std::floor(number) == number,
        where_ + "." + key + " is not a positive integer");
    return static_cast<std::uint32_t>(number);
  }

  [[nodiscard]] float Number(const std::string& key) const {
    const json::Value& value = Get(key);
    Require(value.is_number() && std::isfinite(value.as_double()),
            where_ + "." + key + " is not a number");
    return static_cast<float>(value.as_double());
  }

  [[nodiscard]] std::string String(const std::string& key) const {
    const json::Value& value = Get(key);
    Require(value.is_string(), where_ + "." + key + " is not a string");
    return value.str();
  }

  [[nodiscard]] bool Bool(const std::string& key) const {
    const json::Value& value = Get(key);
    Require(value.is_bool(), where_ + "." + key + " is not a boolean");
    return value.as_bool();
  }

  [[nodiscard]] Fields Object(const std::string& key) const {
    return Fields(Get(key), where_ + "." + key);
  }

  void Expect(const std::string& key, std::string_view expected) const {
    const std::string actual = String(key);
    Require(actual == expected, where_ + "." + key + " is \"" + actual +
                                    "\", expected \"" + std::string(expected) +
                                    "\"");
  }

  void ExpectSize(const std::string& key, std::uint32_t expected) const {
    Require(Size(key) == expected,
            where_ + "." + key + " must be " + std::to_string(expected));
  }

  void ExpectBool(const std::string& key, bool expected) const {
    Require(Bool(key) == expected,
            where_ + "." + key + " must be " + (expected ? "true" : "false"));
  }

  /// Options this runtime does not implement must be absent or null.
  void ExpectNull(const std::string& key) const {
    Require(!Has(key), where_ + "." + key +
                           " is set; this runtime supports "
                           "only null");
  }

  /// Absent, null or false.
  void ExpectOff(const std::string& key) const {
    const json::Value* value = object_.find(key);
    Require(value == nullptr || value->is_null() ||
                (value->is_bool() && !value->as_bool()),
            where_ + "." + key + " is set; this runtime supports only false");
  }

  [[nodiscard]] const std::string& where() const noexcept { return where_; }

private:
  const json::Value& object_;
  std::string where_;
};

DsaConfig ParseDsa(const Fields& dsa) {
  DsaConfig config;
  config.top_k = dsa.Size("topk");
  config.num_heads = dsa.Size("n_heads");
  config.head_dim = dsa.Size("head_dim");
  config.norm_eps = dsa.Number("norm_eps");
  config.fp8_indexer = dsa.Bool("fp8_indexer");
  config.fp8_kv_cache = dsa.Bool("fp8_kv_cache");
  Require(dsa.Get("rope_head_dim").as_size(1) == 0,
          dsa.where() + ".rope_head_dim must be 0 (keys without positions)");
  dsa.ExpectBool("match_nope", true);
  dsa.ExpectOff("ssmax_scaling");
  return config;
}

/// `dsa.sharing`: one entry per pattern position, "full" at every attention
/// layer and "off" elsewhere.
void CheckDsaSharing(const Fields& dsa, const std::string& pattern) {
  const std::string sharing = dsa.String("sharing");
  std::vector<std::string> entries;
  std::size_t start = 0;
  while (start <= sharing.size()) {
    const std::size_t comma = sharing.find(',', start);
    const std::size_t end = comma == std::string::npos ? sharing.size() : comma;
    entries.push_back(sharing.substr(start, end - start));
    if (comma == std::string::npos)
      break;
    start = comma + 1;
  }
  Require(entries.size() == pattern.size(),
          dsa.where() + ".sharing has " + std::to_string(entries.size()) +
              " entries for a pattern of " + std::to_string(pattern.size()));
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    const char* expected = pattern[i] == '*' ? "full" : "off";
    Require(entries[i] == expected,
            dsa.where() + ".sharing[" + std::to_string(i) + "] is \"" +
                entries[i] + "\", expected \"" + expected + "\"");
  }
}

/// Groups the pattern into blocks: a mixer ('M' or '*'), optionally followed
/// by its FFN ('E' or '-').
std::vector<Block> ParseBlocks(const std::string& pattern) {
  std::vector<Block> blocks;
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    const char c = pattern[i];
    const std::string at = " at " + std::to_string(i);
    if (c == 'M' || c == '*') {
      Block block;
      block.mixer = c == 'M' ? MixerKind::kGdp : MixerKind::kAttention;
      block.mixer_layer = static_cast<std::uint32_t>(i);
      blocks.push_back(block);
      continue;
    }
    Require(c == 'E' || c == '-', "hybrid_layer_pattern: unknown block '" +
                                      std::string(1, c) + "'" + at);
    Require(!blocks.empty() && blocks.back().ffn == FfnKind::kNone &&
                blocks.back().mixer_layer + 1 == i,
            "hybrid_layer_pattern: '" + std::string(1, c) + "'" + at +
                " does not follow a mixer");
    Block& block = blocks.back();
    if (c == 'E') {
      // Shortcut MoE: stored in the mixer's layer.
      block.ffn = FfnKind::kMoe;
      block.ffn_layer = block.mixer_layer;
    } else {
      block.ffn = FfnKind::kDense;
      block.ffn_layer = static_cast<std::uint32_t>(i);
    }
  }
  return blocks;
}

Config Parse(const json::Value& root) {
  const Fields params(root, "params.json");
  Config config;
  config.hidden_size = params.Size("dim");
  config.num_sublayers = params.Size("n_layers");
  config.num_heads = params.Size("n_heads");
  config.num_kv_heads = params.Size("n_kv_heads");
  config.head_dim = params.Size("head_dim");
  config.dense_ffn_hidden = params.Size("hidden_dim");
  config.vocab_size = params.Size("vocab_size");
  config.max_positions = params.Size("max_position_embeddings");
  config.norm_eps = params.Number("norm_eps");
  params.ExpectBool("tied_embeddings", false);
  params.Expect("nope", "nope");
  params.Expect("ffn_type", "squared_relu");
  config.squared_relu_clamp = params.Number("squared_relu_tanh_clamp_scale");
  config.logits_in_fp32 = params.Bool("unemb_logits_in_fp32");
  params.Expect("layer_naming_convention", "megatron");

  // Variants the checkpoint family knows but Nano does not use.
  for (const char* key :
       {"ragged_attention", "softmax_tanh_gating", "llama_4_scaling",
        "q_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "kv_lora_rank",
        "v_head_dim", "yarn", "kv_sharing"})
    params.ExpectNull(key);
  params.ExpectOff("ssmax_scaling");
  params.ExpectOff("lerope");

  config.hybrid_pattern = params.String("hybrid_layer_pattern");
  Require(config.hybrid_pattern.size() == config.num_sublayers,
          "params.json.hybrid_layer_pattern has " +
              std::to_string(config.hybrid_pattern.size()) +
              " entries, n_layers is " + std::to_string(config.num_sublayers));
  config.blocks = ParseBlocks(config.hybrid_pattern);

  const Fields dsa = params.Object("dsa");
  config.dsa = ParseDsa(dsa);
  CheckDsaSharing(dsa, config.hybrid_pattern);

  const Fields moe = params.Object("moe");
  config.moe.num_experts = moe.Size("num_experts");
  config.moe.experts_per_token = moe.Size("num_experts_per_tok");
  config.moe.expert_hidden = moe.Size("expert_hidden_dim");
  config.moe.latent_size = moe.Size("expert_latent_dim");
  config.moe.num_shared_experts = moe.Size("num_shared_experts");
  config.moe.routed_scale = moe.Number("routed_scale");
  config.moe.latent_rms_norm = moe.Bool("expert_latent_rms_norm");
  moe.ExpectSize("route_every_n", 1);
  moe.ExpectSize("num_expert_groups", 1);
  moe.ExpectSize("num_expert_groups_per_tok", 1);
  moe.ExpectBool("shortcut_moe_pos1", true);
  moe.Expect("experts_fake_quant", "mxfp4");
  moe.Expect("renorm_strategy", "NORMALIZED_SIGMOID");
  moe.ExpectBool("use_load_balancing_bias", true);
  moe.Expect("router_bias_space", "score");
  Require(moe.Get("first_k_dense_replace").as_size(1) == 0,
          "params.json.moe.first_k_dense_replace must be 0");
  Require(config.moe.experts_per_token <= config.moe.num_experts,
          "params.json.moe: more experts per token than experts");

  const Fields gdp = params.Object("gdp");
  config.gdp.num_qk_heads = gdp.Size("n_qk_heads");
  config.gdp.num_v_heads = gdp.Size("n_v_heads");
  config.gdp.qk_head_dim = gdp.Size("qk_head_dim");
  config.gdp.v_head_dim = gdp.Size("v_head_dim");
  config.gdp.conv_kernel = gdp.Size("conv_kernel_size");
  config.gdp.num_householder = gdp.Size("num_householder");
  gdp.Expect("output_gate", "mamba2");
  const Fields decay = gdp.Object("decay");
  decay.Expect("activation", "softplus");
  decay.ExpectNull("lower_bound");

  const Fields residual = params.Object("residual");
  residual.ExpectNull("residual_discount");
  const Fields wide = residual.Object("wide_residual");
  config.wide_residual.num_residuals = wide.Size("num_residuals");
  wide.ExpectBool("wide_embedding", false);
  config.wide_residual.write_init_scale = wide.Number("write_init_scale");
  const Fields retention = wide.Object("retention");
  config.wide_residual.retention_init = retention.Number("init");
  config.wide_residual.max_forget = retention.Number("max_forget");

  const Fields quant = params.Object("quantization");
  quant.Expect("qformat_weight", "fp8_e4m3");
  quant.Expect("qscheme_weight", "BLOCK");
  quant.ExpectSize("block_size_out", 1);
  config.quant_block = quant.Size("block_size_in");
  quant.ExpectBool("use_ue8m0_for_qscales", true);
  Require(config.hidden_size % config.quant_block == 0,
          "params.json.quantization.block_size_in does not divide dim");

  const Fields mtp = params.Object("mtp");
  config.mtp.num_layers = mtp.Size("n_layers");
  config.mtp.depth = mtp.Size("depth");
  mtp.ExpectBool("is_moe", true);
  mtp.ExpectBool("shortcut_moe", true);
  mtp.Expect("nope", "nope");
  mtp.Expect("norm_strategy", "megatron");
  mtp.Expect("target_activation_layers", "-1");
  mtp.ExpectNull("ragged_attention");
  mtp.ExpectNull("dspark");
  const Fields mtp_dsa = mtp.Object("dsa");
  config.mtp.dsa = ParseDsa(mtp_dsa);
  mtp_dsa.ExpectNull("sharing");

  if (params.Has("vision_encoder")) {
    const Fields vision = params.Object("vision_encoder");
    VisionConfig v;
    v.hidden_size = vision.Size("hidden_size");
    v.intermediate_size = vision.Size("intermediate_size");
    v.num_layers = vision.Size("num_hidden_layers");
    v.num_heads = vision.Size("num_attention_heads");
    v.patch_size = vision.Size("patch_size");
    v.image_size = vision.Size("image_size");
    v.spatial_merge_size = vision.Size("spatial_merge_size");
    v.rope_theta = vision.Number("rope_theta");
    v.image_token_id = vision.Size("image_token_id");
    v.image_break_token_id = vision.Size("image_break_token_id");
    v.image_end_token_id = vision.Size("image_end_token_id");
    vision.Expect("mm_projector_id", "patch_merge");
    vision.ExpectSize("num_channels", 3);
    vision.ExpectBool("add_pre_mm_projector_layer_norm", true);
    vision.ExpectBool("adapter_bias", false);
    vision.ExpectBool("projector_gelu_tanh_approximate", true);
    vision.ExpectSize("max_image_size", v.image_size);
    config.vision = v;
  }
  return config;
}

}  // namespace

std::uint32_t Config::Count(MixerKind mixer) const noexcept {
  std::uint32_t count = 0;
  for (const Block& block : blocks)
    count += block.mixer == mixer ? 1U : 0U;
  return count;
}

std::uint32_t Config::Count(FfnKind ffn) const noexcept {
  std::uint32_t count = 0;
  for (const Block& block : blocks)
    count += block.ffn == ffn ? 1U : 0U;
  return count;
}

std::optional<Config> ParseConfig(std::string_view params_json,
                                  std::string* error) {
  try {
    return Parse(json::parse(params_json));
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = failure.what();
    return std::nullopt;
  }
}

std::optional<Config> LoadConfig(std::string_view model_root,
                                 std::string* error) {
  const std::filesystem::path path =
      std::filesystem::path(model_root) / "params.json";
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    if (error != nullptr)
      *error = "cannot read " + path.string();
    return std::nullopt;
  }
  const std::string text((std::istreambuf_iterator<char>(file)),
                         std::istreambuf_iterator<char>());
  return ParseConfig(text, error);
}

}  // namespace gufo::models::mistral5
