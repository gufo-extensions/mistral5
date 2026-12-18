#include "checkpoint.hpp"

#include <cstdint>
#include <utility>

namespace gufo::models::mistral5 {
namespace {

using Shape = std::vector<std::uint64_t>;

std::string ShapeText(const Shape& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i)
    text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
  return text + "]";
}

// Looks tensors up and checks them; keeps the first failure.
class Binder {
public:
  Binder(const WeightSource& source, std::uint32_t quant_block)
      : source_(source), block_(quant_block) {}

  const TensorRef* Get(const std::string& name, StoredType dtype,
                       const Shape& shape) {
    if (!error_.empty())
      return nullptr;
    const TensorRef* tensor = source_.Find(name);
    if (tensor == nullptr) {
      error_ = "checkpoint lacks " + name;
      return nullptr;
    }
    if (tensor->dtype != dtype || tensor->shape != shape) {
      error_ = name + " is " + std::string(safetensors::Name(tensor->dtype)) +
               " " + ShapeText(tensor->shape) + ", expected " +
               std::string(safetensors::Name(dtype)) + " " + ShapeText(shape);
      return nullptr;
    }
    return tensor;
  }

  const TensorRef* Bf16(const std::string& name, const Shape& shape) {
    return Get(name, StoredType::kBF16, shape);
  }

  Mxfp8Linear Mxfp8(const std::string& prefix, std::uint64_t out,
                    std::uint64_t in) {
    if (in % block_ != 0 && error_.empty())
      error_ = prefix + ": input size not a multiple of the block";
    return {.weight = Bf16(prefix + ".weight", {out, in}),
            .scale = Get(prefix + ".qscale_weight", StoredType::kF32,
                         {out, in / block_})};
  }

  Mxfp4Linear Mxfp4(const std::string& prefix, std::uint64_t out,
                    std::uint64_t in) {
    return {.codes = Get(prefix + ".weight", StoredType::kU8, {out, in / 2}),
            .scales =
                Get(prefix + ".weight_scale", StoredType::kU8, {out, in / 32})};
  }

  Connection Link(const std::string& prefix, std::uint64_t residuals,
                  bool writes) {
    Connection out;
    out.read = Bf16(prefix + ".reader.read_logit", {residuals});
    if (writes) {
      out.write = Bf16(prefix + ".writer.write_logit", {residuals});
      out.retention =
          Bf16(prefix + ".writer.discount.retention_logit", {residuals});
    }
    return out;
  }

  [[nodiscard]] bool ok() const { return error_.empty(); }
  [[nodiscard]] const std::string& error() const { return error_; }

private:
  const WeightSource& source_;
  std::uint64_t block_;
  std::string error_;
};

std::string Layer(std::uint32_t index) {
  return "layers." + std::to_string(index) + ".";
}

GdpWeights BindGdp(Binder& bind, const Config& config, const std::string& at) {
  const auto& gdp = config.gdp;
  const std::uint64_t hidden = config.hidden_size;
  const std::uint64_t heads = gdp.num_qk_heads;
  const std::uint64_t q = heads * gdp.qk_head_dim;
  const std::uint64_t k = heads * gdp.num_householder * gdp.qk_head_dim;
  const std::uint64_t v =
      gdp.num_v_heads * gdp.num_householder * gdp.v_head_dim;
  const std::uint64_t o = gdp.num_v_heads * gdp.v_head_dim;
  const std::uint64_t conv = gdp.conv_kernel;
  const std::string p = at + "attention.";
  return {
      .wq = bind.Bf16(p + "wq.weight", {q, hidden}),
      .wk = bind.Bf16(p + "wk.weight", {k, hidden}),
      .wv = bind.Bf16(p + "wv.weight", {v, hidden}),
      .q_conv = bind.Bf16(p + "q_conv1d.weight", {q, conv}),
      .k_conv = bind.Bf16(p + "k_conv1d.weight", {k, conv}),
      .v_conv = bind.Bf16(p + "v_conv1d.weight", {v, conv}),
      .w_beta =
          bind.Bf16(p + "w_beta.weight", {heads * gdp.num_householder, hidden}),
      .w_decay = bind.Bf16(p + "w_decay.weight", {heads, hidden}),
      .a_log = bind.Bf16(p + "decay.A_log", {heads}),
      .dt_bias = bind.Bf16(p + "decay.dt_bias", {heads}),
      .wo_gate = bind.Bf16(p + "wo_gate.weight", {o, hidden}),
      .o_norm = bind.Bf16(p + "o_norm.weight", {o}),
      .wo = bind.Bf16(p + "wo.weight", {hidden, o}),
  };
}

AttentionWeights BindAttention(Binder& bind, const Config& config,
                               const DsaConfig& dsa, const std::string& at) {
  const std::uint64_t hidden = config.hidden_size;
  const std::uint64_t q = std::uint64_t{config.num_heads} * config.head_dim;
  const std::uint64_t kv = std::uint64_t{config.num_kv_heads} * config.head_dim;
  const std::uint64_t index_q = std::uint64_t{dsa.num_heads} * dsa.head_dim;
  const std::string p = at + "attention.";
  const std::string ix = p + "indexer.";
  AttentionWeights out;
  out.wq = bind.Mxfp8(p + "wq", q, hidden);
  out.wk = bind.Mxfp8(p + "wk", kv, hidden);
  out.wv = bind.Mxfp8(p + "wv", kv, hidden);
  out.wo = bind.Mxfp8(p + "wo", hidden, q);
  out.indexer = {
      .q_norm_weight = bind.Bf16(ix + "q_input_norm.weight", {hidden}),
      .q_norm_bias = bind.Bf16(ix + "q_input_norm.bias", {hidden}),
      .wq_b = bind.Mxfp8(ix + "wq_b", index_q, hidden),
      .wk = bind.Bf16(ix + "wk.weight", {dsa.head_dim, hidden}),
      .weights_proj =
          bind.Bf16(ix + "weights_proj.weight", {dsa.num_heads, hidden}),
      .k_norm_weight = bind.Bf16(ix + "k_norm.weight", {dsa.head_dim}),
      .k_norm_bias = bind.Bf16(ix + "k_norm.bias", {dsa.head_dim}),
  };
  return out;
}

MoeWeights BindMoe(Binder& bind, const Config& config, const std::string& at) {
  const auto& moe = config.moe;
  const std::uint64_t hidden = config.hidden_size;
  const std::uint64_t experts = moe.num_experts;
  const std::uint64_t latent = moe.latent_size;
  const std::uint64_t inner = moe.expert_hidden;
  const std::uint64_t shared = inner * moe.num_shared_experts;
  MoeWeights out;
  out.pre_norm = bind.Bf16(at + "shortcut_moe_pre_norm.weight", {hidden});
  out.gate = bind.Bf16(at + "gate.weight", {experts, hidden});
  out.router_biases =
      bind.Get(at + "router_biases", StoredType::kF32, {experts});
  out.down_proj =
      bind.Bf16(at + "routed_expert_down_proj.weight", {latent, hidden});
  out.latent_norm = bind.Bf16(at + "routed_expert_norm.weight", {latent});
  out.up_proj =
      bind.Bf16(at + "routed_expert_up_proj.weight", {hidden, latent});
  out.shared_w1 = bind.Mxfp8(at + "shared_experts.w1", shared, hidden);
  out.shared_w2 = bind.Mxfp8(at + "shared_experts.w2", hidden, shared);
  out.experts.reserve(moe.num_experts);
  for (std::uint32_t e = 0; e < moe.num_experts && bind.ok(); ++e) {
    const std::string expert = at + "experts." + std::to_string(e) + ".";
    out.experts.push_back({.w1 = bind.Mxfp4(expert + "w1", inner, latent),
                           .w2 = bind.Mxfp4(expert + "w2", latent, inner)});
  }
  return out;
}

}  // namespace

std::optional<CheckpointWeights> BindCheckpoint(const WeightSource& source,
                                                const Config& config,
                                                std::string* error) {
  Binder bind(source, config.quant_block);
  const std::uint64_t hidden = config.hidden_size;
  const std::uint64_t residuals = config.wide_residual.num_residuals;
  CheckpointWeights out;
  out.embeddings =
      bind.Bf16("tok_embeddings.weight", {config.vocab_size, hidden});
  out.final_norm = bind.Bf16("norm.weight", {hidden});
  out.output = bind.Bf16("output.weight", {config.vocab_size, hidden});
  out.readout = bind.Bf16("wide_residual_readout.read_logit", {residuals});
  for (const Block& block : config.blocks) {
    if (!bind.ok())
      break;
    BlockWeights weights;
    weights.block = block;
    const std::string mixer = Layer(block.mixer_layer);
    weights.mixer_norm = bind.Bf16(mixer + "attention_norm.weight", {hidden});
    weights.mixer_connection =
        bind.Link(mixer + "attention_connection", residuals, true);
    if (block.mixer == MixerKind::kGdp)
      weights.gdp = BindGdp(bind, config, mixer);
    else
      weights.attention = BindAttention(bind, config, config.dsa, mixer);
    if (block.ffn != FfnKind::kNone) {
      const std::string ffn = Layer(block.ffn_layer);
      weights.ffn_norm = bind.Bf16(ffn + "ffn_norm.weight", {hidden});
      weights.ffn_connection =
          bind.Link(ffn + "ffn_connection", residuals, true);
      if (block.ffn == FfnKind::kMoe) {
        weights.moe_reader =
            bind.Bf16(ffn + "shortcut_moe_reader.read_logit", {residuals});
        weights.moe = BindMoe(bind, config, ffn);
      } else {
        weights.dense = DenseFfnWeights{
            .w1 =
                bind.Mxfp8(ffn + "ffn.ffn.w1", config.dense_ffn_hidden, hidden),
            .w2 =
                bind.Mxfp8(ffn + "ffn.ffn.w2", hidden, config.dense_ffn_hidden),
        };
      }
    }
    out.blocks.push_back(std::move(weights));
  }
  if (bind.ok() && config.mtp.num_layers > 0) {
    if (config.mtp.num_layers != 1) {
      if (error != nullptr)
        *error = "only one MTP layer is supported";
      return std::nullopt;
    }
    const std::string at = "mtp_layers.0.";
    MtpWeights mtp;
    mtp.linear = bind.Mxfp8("mtp_linear", hidden, 2 * hidden);
    mtp.norm_e = bind.Bf16("mtp_norm_e.weight", {hidden});
    mtp.norm_h = bind.Bf16("mtp_norm_h.weight", {hidden});
    mtp.norm = bind.Bf16("mtp_norm.weight", {hidden});
    mtp.mixer_norm = bind.Bf16(at + "attention_norm.weight", {hidden});
    mtp.attention = BindAttention(bind, config, config.mtp.dsa, at);
    mtp.ffn_norm = bind.Bf16(at + "ffn_norm.weight", {hidden});
    mtp.moe = BindMoe(bind, config, at);
    out.mtp = std::move(mtp);
  }
  if (!bind.ok()) {
    if (error != nullptr)
      *error = bind.error();
    return std::nullopt;
  }
  return out;
}

std::optional<VisionWeights> BindVision(const WeightSource& source,
                                        const Config& config,
                                        std::string* error) {
  if (!config.vision) {
    if (error != nullptr)
      *error = "params.json has no vision_encoder";
    return std::nullopt;
  }
  const VisionConfig& v = *config.vision;
  Binder bind(source, config.quant_block);
  const std::uint64_t hidden = v.hidden_size;
  const std::uint64_t inner = v.intermediate_size;
  const std::uint64_t merge = v.spatial_merge_size;
  const std::uint64_t model = config.hidden_size;
  const std::string at = "vision_encoder.";
  VisionWeights out;
  out.patch_conv = bind.Bf16(at + "patch_conv.weight",
                             {hidden, 3, v.patch_size, v.patch_size});
  out.ln_pre = bind.Bf16(at + "ln_pre.weight", {hidden});
  for (std::uint32_t i = 0; i < v.num_layers && bind.ok(); ++i) {
    const std::string l = at + "transformer.layers." + std::to_string(i) + ".";
    out.layers.push_back({
        .attention_norm = bind.Bf16(l + "attention_norm.weight", {hidden}),
        .wq = bind.Bf16(l + "attention.wq.weight", {hidden, hidden}),
        .wk = bind.Bf16(l + "attention.wk.weight", {hidden, hidden}),
        .wv = bind.Bf16(l + "attention.wv.weight", {hidden, hidden}),
        .wo = bind.Bf16(l + "attention.wo.weight", {hidden, hidden}),
        .ffn_norm = bind.Bf16(l + "ffn_norm.weight", {hidden}),
        .w1 = bind.Bf16(l + "feed_forward.w1.weight", {inner, hidden}),
        .w3 = bind.Bf16(l + "feed_forward.w3.weight", {inner, hidden}),
        .w2 = bind.Bf16(l + "feed_forward.w2.weight", {hidden, inner}),
    });
  }
  out.pre_mm_norm = bind.Bf16("pre_mm_projector_norm.weight", {hidden});
  out.merging_layer = bind.Bf16("patch_merger.merging_layer.weight",
                                {hidden, hidden * merge * merge});
  out.w_in = bind.Bf16("vision_language_adapter.w_in.weight", {model, hidden});
  out.w_out = bind.Bf16("vision_language_adapter.w_out.weight", {model, model});
  if (!bind.ok()) {
    if (error != nullptr)
      *error = bind.error();
    return std::nullopt;
  }
  return out;
}

}  // namespace gufo::models::mistral5
