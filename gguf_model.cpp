#include "gguf_model.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <span>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <variant>

namespace gufo::models::mistral5 {
namespace {

constexpr std::string_view kArch = "nemochonk";
/// Householder updates per GDP head and the squared-ReLU clamp: not stored,
/// fixed by the converter (gguf.md 2).
constexpr std::uint32_t kHouseholder = 3;
constexpr float kReluClamp = 16.0F;

class GgufError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw GgufError(message);
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
}

std::string Key(std::string_view name) {
  return std::string(kArch) + "." + std::string(name);
}

std::uint32_t U32(const core::GgufReader& r, const std::string& key) {
  const auto value = r.GetMetadataUint32(key);
  Require(value.has_value(), "the GGUF lacks " + key);
  return *value;
}

float F32(const core::GgufReader& r, const std::string& key) {
  const auto value = r.GetMetadataFloat32(key);
  Require(value.has_value(), "the GGUF lacks " + key);
  return *value;
}

std::string_view Str(const core::GgufReader& r, const std::string& key) {
  const auto value = r.GetMetadataString(key);
  Require(value.has_value(), "the GGUF lacks " + key);
  return *value;
}

/// An integer array, or a scalar repeated `count` times.
std::vector<std::int64_t> Ints(const core::GgufReader& r,
                               const std::string& key, std::size_t count) {
  const core::GgufMetadataValue* value = r.FindMetadata(key);
  Require(value != nullptr, "the GGUF lacks " + key);
  std::vector<std::int64_t> out;
  if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&value->value))
    out.assign(u->begin(), u->end());
  else if (const auto* s =
               std::get_if<std::vector<std::int64_t>>(&value->value))
    out = *s;
  else if (const auto* one = std::get_if<std::uint64_t>(&value->value))
    out.assign(count, static_cast<std::int64_t>(*one));
  else if (const auto* sone = std::get_if<std::int64_t>(&value->value))
    out.assign(count, *sone);
  Require(out.size() == count,
          key + " does not hold " + std::to_string(count) + " integers");
  return out;
}

/// The one nonzero value of `values` (all nonzero entries equal), or 0.
std::uint32_t Common(const std::vector<std::int64_t>& values,
                     const std::string& key) {
  std::int64_t common = 0;
  for (const std::int64_t v : values) {
    Require(v >= 0, key + " is negative");
    if (v == 0)
      continue;
    Require(common == 0 || common == v, key + " varies across blocks");
    common = v;
  }
  return static_cast<std::uint32_t>(common);
}

/// GPT-2's byte-level alphabet backwards: code point -> byte.
std::array<int, 324> Gpt2Bytes() {
  std::array<int, 324> byte_of{};
  byte_of.fill(-1);
  int extra = 0;
  for (int b = 0; b < 256; ++b) {
    const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) ||
                           (b >= 0xAE && b <= 0xFF);
    byte_of[printable ? b : 256 + extra++] = b;
  }
  return byte_of;
}

/// The bytes a GPT-2 byte-level string stands for; nullopt if a code point
/// is outside the alphabet.
std::optional<std::string> Gpt2Decode(std::string_view text,
                                      const std::array<int, 324>& byte_of) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size();) {
    const auto c = static_cast<unsigned char>(text[i]);
    std::uint32_t cp = 0;
    std::size_t length = 0;
    if (c < 0x80) {
      cp = c;
      length = 1;
    } else if ((c & 0xE0U) == 0xC0U && i + 1 < text.size()) {
      cp = ((c & 0x1FU) << 6) |
           (static_cast<unsigned char>(text[i + 1]) & 0x3FU);
      length = 2;
    } else {
      return std::nullopt;  // the alphabet ends at U+0143
    }
    if (cp >= byte_of.size() || byte_of[cp] < 0)
      return std::nullopt;
    out.push_back(static_cast<char>(byte_of[cp]));
    i += length;
  }
  return out;
}

Config ParseGguf(const core::GgufReader& r, const core::GgufReader* mtp,
                 const core::GgufReader* mmproj) {
  Require(r.GetMetadataString("general.architecture").value_or("") == kArch,
          "the GGUF's architecture is not nemochonk");
  Require(r.GetMetadataUint32(Key("nextn_predict_layers")).value_or(0) == 0,
          "the GGUF holds MTP layers: name the trunk's file, the MTP file "
          "beside it is found by itself");
  Config c;
  const std::uint32_t count = U32(r, Key("block_count"));
  Require(count > 0 && count <= 1024, Key("block_count") + " is out of range");
  c.hidden_size = U32(r, Key("embedding_length"));
  c.num_heads = U32(r, Key("attention.head_count"));
  c.head_dim = U32(r, Key("attention.key_length"));
  Require(U32(r, Key("attention.value_length")) == c.head_dim,
          "attention key and value lengths differ");
  c.vocab_size = U32(r, Key("vocab_size"));
  c.max_positions = U32(r, Key("context_length"));
  c.norm_eps = F32(r, Key("attention.layer_norm_rms_epsilon"));
  c.squared_relu_clamp = kReluClamp;
  c.logits_in_fp32 = true;
  c.quant_block = 32;

  const auto kv = Ints(r, Key("attention.head_count_kv"), count);
  const auto ffn = Ints(r, Key("feed_forward_length"), count);
  const auto expert_ffn = Ints(r, Key("expert_feed_forward_length"), count);
  c.num_kv_heads = Common(kv, Key("attention.head_count_kv"));
  c.dense_ffn_hidden = Common(ffn, Key("feed_forward_length"));
  c.moe.expert_hidden = Common(expert_ffn, Key("expert_feed_forward_length"));
  for (std::uint32_t b = 0; b < count; ++b) {
    Block block;
    block.mixer = kv[b] == 0 ? MixerKind::kGdp : MixerKind::kAttention;
    Require(ffn[b] == 0 || expert_ffn[b] == 0,
            "block " + std::to_string(b) + " has a dense FFN and experts");
    block.ffn = expert_ffn[b] > 0 ? FfnKind::kMoe
                : ffn[b] > 0      ? FfnKind::kDense
                                  : FfnKind::kNone;
    block.mixer_layer = b;
    block.ffn_layer = b;
    c.hybrid_pattern += block.mixer == MixerKind::kGdp ? 'M' : '*';
    if (block.ffn != FfnKind::kNone)
      c.hybrid_pattern += block.ffn == FfnKind::kMoe ? 'E' : '-';
    c.blocks.push_back(block);
  }
  c.num_sublayers = static_cast<std::uint32_t>(c.hybrid_pattern.size());

  c.dsa.top_k = U32(r, Key("attention.indexer.top_k"));
  c.dsa.num_heads = U32(r, Key("attention.indexer.head_count"));
  c.dsa.head_dim = U32(r, Key("attention.indexer.key_length"));
  c.dsa.norm_eps = F32(r, Key("attention.layer_norm_epsilon"));
  c.dsa.fp8_indexer = true;
  c.dsa.fp8_kv_cache = true;

  c.moe.num_experts = U32(r, Key("expert_count"));
  c.moe.experts_per_token = U32(r, Key("expert_used_count"));
  c.moe.latent_size = U32(r, Key("moe_latent_size"));
  c.moe.num_shared_experts = U32(r, Key("expert_shared_count"));
  c.moe.routed_scale = F32(r, Key("expert_weights_scale"));
  c.moe.latent_rms_norm = true;
  Require(r.GetMetadataBool(Key("expert_weights_norm")).value_or(false),
          "the router weights must be renormalized");
  Require(U32(r, Key("expert_gating_func")) == 2,
          "the router must gate with a sigmoid");
  Require(Str(r, Key("router_bias_space")) == "score",
          "the router bias must be added to the scores");
  Require(c.moe.experts_per_token <= c.moe.num_experts,
          "more experts per token than experts");

  c.gdp.num_qk_heads = U32(r, Key("ssm.group_count"));
  c.gdp.num_v_heads = U32(r, Key("ssm.time_step_rank"));
  c.gdp.qk_head_dim = U32(r, Key("ssm.state_size"));
  const std::uint32_t inner = U32(r, Key("ssm.inner_size"));
  Require(c.gdp.num_v_heads > 0 && inner % c.gdp.num_v_heads == 0,
          "ssm.inner_size is not a multiple of ssm.time_step_rank");
  c.gdp.v_head_dim = inner / c.gdp.num_v_heads;
  c.gdp.conv_kernel = U32(r, Key("ssm.conv_kernel"));
  c.gdp.num_householder = kHouseholder;
  Require(r.FindMetadata(Key("ssm.decay_min")) == nullptr,
          "a lower bound of the GDP decay is not implemented");

  c.wide_residual.num_residuals = U32(r, Key("hyper_connection.count"));

  if (mtp != nullptr) {
    Require(
        mtp->GetMetadataString("general.architecture").value_or("") == kArch,
        "the MTP file's architecture is not nemochonk");
    Require(U32(*mtp, Key("nextn_predict_layers")) == 1 &&
                U32(*mtp, Key("block_count")) == count + 1,
            "the MTP file does not hold one block after the trunk's");
    c.mtp.num_layers = 1;
    c.mtp.depth = 3;  // its training depth (params.json mtp.depth)
    c.mtp.dsa = c.dsa;
    c.mtp.dsa.fp8_kv_cache = false;
  }

  if (mmproj != nullptr) {
    const core::GgufReader& v = *mmproj;
    Require(
        v.GetMetadataString("clip.projector_type").value_or("") == "pixtral",
        "the vision file's projector is not pixtral");
    VisionConfig vc;
    vc.hidden_size = U32(v, "clip.vision.embedding_length");
    vc.intermediate_size = U32(v, "clip.vision.feed_forward_length");
    vc.num_layers = U32(v, "clip.vision.block_count");
    vc.num_heads = U32(v, "clip.vision.attention.head_count");
    vc.patch_size = U32(v, "clip.vision.patch_size");
    vc.image_size = U32(v, "clip.vision.image_size");
    vc.spatial_merge_size = U32(v, "clip.vision.spatial_merge_size");
    vc.rope_theta = F32(v, "clip.rope.freq_base");
    Require(U32(v, "clip.vision.projection_dim") == c.hidden_size,
            "the vision projector does not match the trunk");
    // The image tokens by name (tokenizer.ggml.tokens).
    const auto tokens = r.GetMetadataStringArray("tokenizer.ggml.tokens");
    const auto id = [&](std::string_view name) {
      const auto found = std::find(tokens.begin(), tokens.end(), name);
      Require(found != tokens.end(),
              "the vocabulary lacks " + std::string(name));
      return static_cast<std::uint32_t>(found - tokens.begin());
    };
    vc.image_token_id = id("[IMG]");
    vc.image_break_token_id = id("[IMG_BREAK]");
    vc.image_end_token_id = id("[IMG_END]");
    c.vision = vc;
  }
  return c;
}

TensorRef RefOf(const core::GgufTensorInfo& info) {
  TensorRef ref;
  ref.name = std::string(info.name);
  ref.shape.assign(info.dimensions.rbegin(), info.dimensions.rend());
  // Trailing unit dimensions of ggml's four are not part of the shape.
  while (ref.shape.size() > 1 && ref.shape.front() == 1)
    ref.shape.erase(ref.shape.begin());
  ref.data = static_cast<const std::byte*>(info.data);
  const std::uint64_t elements = info.ElementCount();
  std::size_t bytes = 0;
  if (info.type == kGgmlMxfp4) {
    ref.blocks = GgmlBlocks::kMxfp4;
    bytes = elements / 32 * 17;
  } else if (info.type == core::GgmlType::kQ8_0) {
    ref.blocks = GgmlBlocks::kQ8_0;
    bytes = elements / 32 * 34;
  } else if (info.type == core::GgmlType::kF32) {
    ref.dtype = StoredType::kF32;
    bytes = elements * 4;
  } else if (info.type == core::GgmlType::kF16) {
    ref.dtype = StoredType::kF16;
    bytes = elements * 2;
  } else if (info.type == core::GgmlType::kBF16) {
    ref.dtype = StoredType::kBF16;
    bytes = elements * 2;
  } else {
    // A type this extension does not read: the binder names it.
    ref.dtype = StoredType::kU8;
    ref.bytes = 0;
    return ref;
  }
  Require(info.dimensions.empty() || info.dimensions.front() % 32 == 0 ||
              ref.blocks == GgmlBlocks::kNone,
          ref.name + ": rows are not whole blocks");
  Require(bytes <= info.size_bytes, ref.name + " is truncated");
  ref.bytes = bytes;
  return ref;
}

std::string TypeText(const TensorRef& t) {
  if (t.blocks == GgmlBlocks::kQ8_0)
    return "Q8_0";
  if (t.blocks == GgmlBlocks::kMxfp4)
    return "MXFP4";
  if (t.bytes == 0)
    return "an unsupported type";
  return std::string(safetensors::Name(t.dtype));
}

std::string ShapeText(const std::vector<std::uint64_t>& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i)
    text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
  return text + "]";
}

/// Looks GGUF tensors up and checks them; keeps the first failure.
class GgufBinder {
public:
  explicit GgufBinder(const GgufModel& model) : model_(model) {}

  enum class Kind {
    kVector,  ///< F32 (or BF16)
    kMatrix,  ///< Q8_0 or BF16: a product matrix
    kRouter,  ///< F32 or BF16: narrowed to BF16 on upload
    kExperts,
  };

  const TensorRef* Get(const std::string& name, Kind kind,
                       const std::vector<std::uint64_t>& shape) {
    if (!error_.empty())
      return nullptr;
    const TensorRef* t = model_.Find(name);
    if (t == nullptr) {
      error_ = "the GGUF lacks " + name;
      return nullptr;
    }
    bool type_ok = false;
    switch (kind) {
      case Kind::kVector:
        type_ok =
            t->blocks == GgmlBlocks::kNone &&
            (t->dtype == StoredType::kF32 || t->dtype == StoredType::kBF16) &&
            t->bytes != 0;
        break;
      case Kind::kMatrix:
        type_ok = t->blocks == GgmlBlocks::kQ8_0 ||
                  (t->blocks == GgmlBlocks::kNone &&
                   t->dtype == StoredType::kBF16 && t->bytes != 0);
        break;
      case Kind::kRouter:
        type_ok =
            t->blocks == GgmlBlocks::kNone &&
            (t->dtype == StoredType::kF32 || t->dtype == StoredType::kBF16) &&
            t->bytes != 0;
        break;
      case Kind::kExperts:
        type_ok = t->blocks == GgmlBlocks::kMxfp4;
        break;
    }
    if (!type_ok || t->shape != shape) {
      error_ = name + " is " + TypeText(*t) + " " + ShapeText(t->shape) +
               ", which this extension does not read as " + ShapeText(shape);
      return nullptr;
    }
    return t;
  }

  const TensorRef* Vector(const std::string& name, std::uint64_t n) {
    return Get(name, Kind::kVector, {n});
  }
  const TensorRef* Matrix(const std::string& name, std::uint64_t rows,
                          std::uint64_t cols) {
    return Get(name, Kind::kMatrix, {rows, cols});
  }
  Mxfp8Linear Linear(const std::string& name, std::uint64_t rows,
                     std::uint64_t cols) {
    return {.weight = Matrix(name, rows, cols), .scale = nullptr};
  }

  Connection Link(const std::string& at, const std::string& what,
                  std::uint64_t residuals, bool writes) {
    Connection out;
    out.factors = true;
    out.read = Vector(at + "hc_" + what + "_read.weight", residuals);
    if (writes) {
      out.write = Vector(at + "hc_" + what + "_write.weight", residuals);
      out.retention = Get(at + "hc_" + what + "_mix.weight", Kind::kVector,
                          {residuals, residuals});
    }
    return out;
  }

  [[nodiscard]] bool ok() const { return error_.empty(); }
  [[nodiscard]] const std::string& error() const { return error_; }

private:
  const GgufModel& model_;
  std::string error_;
};

std::string Blk(std::uint32_t b) {
  return "blk." + std::to_string(b) + ".";
}

GdpWeights BindGdp(GgufBinder& bind, const Config& config,
                   const std::string& at) {
  const auto& gdp = config.gdp;
  const std::uint64_t hidden = config.hidden_size;
  const std::uint64_t heads = gdp.num_qk_heads;
  const std::uint64_t q = heads * gdp.qk_head_dim;
  const std::uint64_t k = heads * gdp.num_householder * gdp.qk_head_dim;
  const std::uint64_t v =
      gdp.num_v_heads * gdp.num_householder * gdp.v_head_dim;
  const std::uint64_t o = gdp.num_v_heads * gdp.v_head_dim;
  const std::uint64_t conv = gdp.conv_kernel;
  using Kind = GgufBinder::Kind;
  return {
      .wq = bind.Matrix(at + "attn_q.weight", q, hidden),
      .wk = bind.Matrix(at + "attn_k.weight", k, hidden),
      .wv = bind.Matrix(at + "attn_v.weight", v, hidden),
      .q_conv = bind.Get(at + "ssm_conv1d.weight#q", Kind::kVector, {q, conv}),
      .k_conv = bind.Get(at + "ssm_conv1d.weight#k", Kind::kVector, {k, conv}),
      .v_conv = bind.Get(at + "ssm_conv1d.weight#v", Kind::kVector, {v, conv}),
      .w_beta = bind.Matrix(at + "ssm_beta.weight", heads * gdp.num_householder,
                            hidden),
      .w_decay = bind.Matrix(at + "ssm_alpha.weight", heads, hidden),
      .a_log = nullptr,
      .a = bind.Vector(at + "ssm_a.weight", heads),
      .dt_bias = bind.Vector(at + "ssm_dt.bias", heads),
      .wo_gate = bind.Matrix(at + "attn_gate.weight", o, hidden),
      .o_norm = bind.Vector(at + "ssm_norm.weight", o),
      .wo = bind.Matrix(at + "attn_output.weight", hidden, o),
  };
}

AttentionWeights BindAttention(GgufBinder& bind, const Config& config,
                               const DsaConfig& dsa, const std::string& at) {
  const std::uint64_t hidden = config.hidden_size;
  const std::uint64_t q = std::uint64_t{config.num_heads} * config.head_dim;
  const std::uint64_t kv = std::uint64_t{config.num_kv_heads} * config.head_dim;
  const std::uint64_t index_q = std::uint64_t{dsa.num_heads} * dsa.head_dim;
  const std::string ix = at + "indexer.";
  AttentionWeights out;
  out.wq = bind.Linear(at + "attn_q.weight", q, hidden);
  out.wk = bind.Linear(at + "attn_k.weight", kv, hidden);
  out.wv = bind.Linear(at + "attn_v.weight", kv, hidden);
  out.wo = bind.Linear(at + "attn_output.weight", hidden, q);
  out.indexer = {
      .q_norm_weight = bind.Vector(ix + "q_norm.weight", hidden),
      .q_norm_bias = bind.Vector(ix + "q_norm.bias", hidden),
      .wq_b = bind.Linear(ix + "attn_q_b.weight", index_q, hidden),
      .wk = bind.Matrix(ix + "attn_k.weight", dsa.head_dim, hidden),
      .weights_proj = bind.Get(ix + "proj.weight", GgufBinder::Kind::kRouter,
                               {dsa.num_heads, hidden}),
      .k_norm_weight = bind.Vector(ix + "k_norm.weight", dsa.head_dim),
      .k_norm_bias = bind.Vector(ix + "k_norm.bias", dsa.head_dim),
  };
  return out;
}

MoeWeights BindMoe(GgufBinder& bind, const Config& config,
                   const std::string& at) {
  const auto& moe = config.moe;
  const std::uint64_t hidden = config.hidden_size;
  const std::uint64_t experts = moe.num_experts;
  const std::uint64_t latent = moe.latent_size;
  const std::uint64_t inner = moe.expert_hidden;
  const std::uint64_t shared = inner * moe.num_shared_experts;
  using Kind = GgufBinder::Kind;
  MoeWeights out;
  out.pre_norm = bind.Vector(at + "ffn_pre_exp_norm.weight", hidden);
  out.gate =
      bind.Get(at + "ffn_gate_inp.weight", Kind::kRouter, {experts, hidden});
  out.router_biases =
      bind.Get(at + "exp_probs_b.bias", Kind::kVector, {experts});
  out.down_proj = bind.Matrix(at + "ffn_latent_down.weight", latent, hidden);
  out.latent_norm = bind.Vector(at + "ffn_routed_norm.weight", latent);
  out.up_proj = bind.Matrix(at + "ffn_latent_up.weight", hidden, latent);
  out.shared_w1 = bind.Linear(at + "ffn_up_shexp.weight", shared, hidden);
  out.shared_w2 = bind.Linear(at + "ffn_down_shexp.weight", hidden, shared);
  // The whole tensors are checked once; the experts are their slices.
  bind.Get(at + "ffn_up_exps.weight", Kind::kExperts, {experts, inner, latent});
  bind.Get(at + "ffn_down_exps.weight", Kind::kExperts,
           {experts, latent, inner});
  out.experts.reserve(moe.num_experts);
  for (std::uint32_t e = 0; e < moe.num_experts && bind.ok(); ++e) {
    const std::string n = "#" + std::to_string(e);
    out.experts.push_back(
        {.w1 = {.codes = bind.Get(at + "ffn_up_exps.weight" + n, Kind::kExperts,
                                  {inner, latent}),
                .scales = nullptr},
         .w2 = {.codes = bind.Get(at + "ffn_down_exps.weight" + n,
                                  Kind::kExperts, {latent, inner}),
                .scales = nullptr}});
  }
  return out;
}

const std::array<std::string_view, 2> kSidecarPrefixes = {"mtp-", "mmproj-"};

std::filesystem::path FindSidecar(const std::filesystem::path& trunk,
                                  std::string_view prefix) {
  std::error_code ignored;
  for (const auto& dir :
       {trunk.parent_path(), trunk.parent_path().parent_path()}) {
    if (dir.empty() || !std::filesystem::is_directory(dir, ignored))
      continue;
    std::vector<std::filesystem::path> found;
    for (const auto& entry :
         std::filesystem::directory_iterator(dir, ignored)) {
      const std::string name = entry.path().filename().string();
      if (entry.is_regular_file(ignored) && name.starts_with(prefix) &&
          IsGgufPath(entry.path()))
        found.push_back(entry.path());
    }
    if (!found.empty()) {
      std::sort(found.begin(), found.end());
      return found.front();
    }
  }
  return {};
}

}  // namespace

bool IsGgufPath(const std::filesystem::path& path) {
  return path.extension() == ".gguf";
}

GgufFiles FindGgufSidecars(const std::filesystem::path& trunk) {
  GgufFiles files;
  files.trunk = trunk;
  files.mtp = FindSidecar(trunk, kSidecarPrefixes[0]);
  files.mmproj = FindSidecar(trunk, kSidecarPrefixes[1]);
  return files;
}

std::optional<Config> ConfigFromGguf(const core::GgufReader& trunk,
                                     const core::GgufReader* mtp,
                                     const core::GgufReader* mmproj,
                                     std::string* error) {
  try {
    return ParseGguf(trunk, mtp, mmproj);
  } catch (const std::exception& failure) {
    SetError(error, failure.what());
    return std::nullopt;
  }
}

bool IsNemochonkTrunk(const core::GgufReader& reader) {
  return reader.GetMetadataString("general.architecture").value_or("") ==
             kArch &&
         reader.GetMetadataString("general.type").value_or("model") ==
             "model" &&
         ConfigFromGguf(reader, nullptr, nullptr).has_value();
}

std::shared_ptr<const Tekken> TekkenFromGguf(const core::GgufReader& trunk,
                                             std::string* error) {
  try {
    Require(
        trunk.GetMetadataString("tokenizer.ggml.model").value_or("") == "gpt2",
        "the GGUF's tokenizer is not byte-level BPE");
    Require(trunk.GetMetadataString("tokenizer.ggml.pre").value_or("") ==
                "tekken-num3",
            "the GGUF's pre-tokenizer is not Tekken v15's (tekken-num3)");
    const auto tokens = trunk.GetMetadataStringArray("tokenizer.ggml.tokens");
    const auto types = Ints(trunk, "tokenizer.ggml.token_type", tokens.size());
    constexpr std::int64_t kNormal = 1;
    constexpr std::int64_t kControl = 3;
    std::int32_t num_special = 0;
    while (num_special < static_cast<std::int32_t>(tokens.size()) &&
           types[static_cast<std::size_t>(num_special)] == kControl)
      ++num_special;
    const auto byte_of = Gpt2Bytes();
    std::vector<std::string> pieces(tokens.size());
    for (std::size_t id = 0; id < tokens.size(); ++id) {
      if (static_cast<std::int32_t>(id) < num_special) {
        pieces[id] = std::string(tokens[id]);
        continue;
      }
      Require(types[id] == kNormal, "token " + std::to_string(id) +
                                        " follows the control tokens "
                                        "but is not a normal token");
      auto bytes = Gpt2Decode(tokens[id], byte_of);
      Require(bytes.has_value(),
              "token " + std::to_string(id) + " is not byte-level text");
      pieces[id] = std::move(*bytes);
    }
    return Tekken::FromPieces(std::move(pieces), num_special, error);
  } catch (const std::exception& failure) {
    SetError(error, failure.what());
    return nullptr;
  }
}

std::shared_ptr<const Tekken> LoadTokenizer(const std::filesystem::path& model,
                                            std::string* error) {
  if (!IsGgufPath(model))
    return Tekken::Load((model / "tekken.json").string(), error);
  std::string open_error;
  const auto trunk = core::GgufReader::OpenFile(
      model.string(), &open_error, {.allow_unsized_tensors = true});
  if (!trunk) {
    SetError(error,
             "cannot open " + model.filename().string() + ": " + open_error);
    return nullptr;
  }
  return TekkenFromGguf(*trunk, error);
}

GgufModel::~GgufModel() = default;

std::unique_ptr<GgufModel> GgufModel::Open(const GgufFiles& files,
                                           std::string* error) {
  std::unique_ptr<GgufModel> model(new GgufModel());
  model->files_ = files;
  const auto open = [&](const std::filesystem::path& path,
                        std::unique_ptr<core::GgufReader>* out) {
    std::string open_error;
    *out = core::GgufReader::OpenFile(path, &open_error,
                                      {.allow_unsized_tensors = true});
    if (!*out)
      SetError(error,
               "cannot open " + path.filename().string() + ": " + open_error);
    return *out != nullptr;
  };
  if (!open(files.trunk, &model->trunk_))
    return nullptr;
  if (!files.mtp.empty() && !open(files.mtp, &model->mtp_))
    return nullptr;
  if (!files.mmproj.empty() && !open(files.mmproj, &model->mmproj_))
    return nullptr;
  auto config = ConfigFromGguf(*model->trunk_, model->mtp_.get(),
                               model->mmproj_.get(), error);
  if (!config)
    return nullptr;
  model->config_ = std::move(*config);
  try {
    if (!model->AddFile(*model->trunk_, false, error) ||
        (model->mtp_ && !model->AddFile(*model->mtp_, true, error)) ||
        (model->mmproj_ && !model->AddFile(*model->mmproj_, false, error)) ||
        !model->Derive(error))
      return nullptr;
  } catch (const std::exception& failure) {
    SetError(error, failure.what());
    return nullptr;
  }
  return model;
}

bool GgufModel::AddFile(const core::GgufReader& reader, bool mtp_file,
                        std::string* error) {
  const std::string mtp_block =
      Blk(static_cast<std::uint32_t>(config_.blocks.size()));
  for (const core::GgufTensorInfo& info : reader.GetTensors()) {
    // The MTP file repeats the trunk's embedding and head.
    if (mtp_file && !std::string_view(info.name).starts_with(mtp_block))
      continue;
    TensorRef ref = RefOf(info);
    std::string name = ref.name;
    if (!tensors_.emplace(std::move(name), std::move(ref)).second) {
      SetError(error, std::string(info.name) + " is in two files");
      return false;
    }
  }
  return true;
}

bool GgufModel::Derive(std::string* error) {
  const auto& gdp = config_.gdp;
  const std::uint32_t heads = gdp.num_qk_heads;
  const std::uint32_t updates = gdp.num_householder;
  const UpdateOrder k_order{heads, updates, gdp.qk_head_dim};
  const UpdateOrder v_order{gdp.num_v_heads, updates, gdp.v_head_dim};
  const UpdateOrder beta_order{heads, updates, 1};
  const std::uint64_t q_channels = std::uint64_t{heads} * gdp.qk_head_dim;
  const std::uint64_t k_channels = q_channels * updates;
  const std::uint64_t v_channels =
      std::uint64_t{gdp.num_v_heads} * updates * gdp.v_head_dim;
  std::vector<TensorRef> derived;
  const std::uint32_t count =
      static_cast<std::uint32_t>(config_.blocks.size()) +
      config_.mtp.num_layers;
  for (std::uint32_t b = 0; b < count; ++b) {
    const std::string at = Blk(b);
    const bool is_gdp =
        b < config_.blocks.size() && config_.blocks[b].mixer == MixerKind::kGdp;
    if (is_gdp) {
      const auto set_order = [&](const std::string& name,
                                 const UpdateOrder& order) {
        const auto found = tensors_.find(at + name);
        if (found != tensors_.end())
          found->second.order = order;
      };
      set_order("attn_k.weight", k_order);
      set_order("attn_v.weight", v_order);
      set_order("ssm_beta.weight", beta_order);
      const auto conv = tensors_.find(at + "ssm_conv1d.weight");
      if (conv != tensors_.end()) {
        const TensorRef& t = conv->second;
        if (t.dtype != StoredType::kF32 || t.blocks != GgmlBlocks::kNone ||
            t.shape.size() != 2 ||
            t.shape[0] != q_channels + k_channels + v_channels) {
          SetError(error,
                   t.name + " is not F32 [" +
                       std::to_string(q_channels + k_channels + v_channels) +
                       ", kernel]");
          return false;
        }
        const std::uint64_t row_bytes = t.shape[1] * 4;
        const auto part = [&](const char* suffix, std::uint64_t first,
                              std::uint64_t rows, const UpdateOrder& order) {
          TensorRef p = t;
          p.name = t.name + suffix;
          p.shape = {rows, t.shape[1]};
          p.data = t.data + first * row_bytes;
          p.bytes = rows * row_bytes;
          p.order = order;
          derived.push_back(std::move(p));
        };
        part("#q", 0, q_channels, {});
        part("#k", q_channels, k_channels, k_order);
        part("#v", q_channels + k_channels, v_channels, v_order);
      }
    }
    for (const char* name : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) {
      const auto found = tensors_.find(at + name);
      if (found == tensors_.end())
        continue;
      const TensorRef& t = found->second;
      if (t.blocks != GgmlBlocks::kMxfp4 || t.shape.size() != 3)
        continue;  // the binder reports it
      const std::uint64_t experts = t.shape[0];
      const std::size_t expert_bytes = t.bytes / experts;
      for (std::uint64_t e = 0; e < experts; ++e) {
        TensorRef p = t;
        p.name = t.name + "#" + std::to_string(e);
        p.shape = {t.shape[1], t.shape[2]};
        p.data = t.data + e * expert_bytes;
        p.bytes = expert_bytes;
        derived.push_back(std::move(p));
      }
    }
  }
  for (TensorRef& t : derived) {
    std::string name = t.name;
    tensors_.emplace(std::move(name), std::move(t));
  }
  return true;
}

std::optional<CheckpointWeights> GgufModel::Bind(std::string* error) const {
  const Config& config = config_;
  GgufBinder bind(*this);
  const std::uint64_t hidden = config.hidden_size;
  const std::uint64_t residuals = config.wide_residual.num_residuals;
  CheckpointWeights out;
  // The embedding: Q8_0 or BF16 rows (gguf.md 4.1).
  out.embeddings = bind.Matrix("token_embd.weight", config.vocab_size, hidden);
  out.final_norm = bind.Vector("output_norm.weight", hidden);
  out.output = bind.Matrix("output.weight", config.vocab_size, hidden);
  Connection readout;
  readout.read = bind.Vector("hc_head_read.weight", residuals);
  out.readout = readout.read;
  out.factors = true;
  for (std::uint32_t b = 0; b < config.blocks.size() && bind.ok(); ++b) {
    const Block& block = config.blocks[b];
    const std::string at = Blk(b);
    BlockWeights weights;
    weights.block = block;
    weights.mixer_norm = bind.Vector(at + "attn_norm.weight", hidden);
    weights.mixer_connection = bind.Link(at, "attn", residuals, true);
    if (block.mixer == MixerKind::kGdp)
      weights.gdp = BindGdp(bind, config, at);
    else
      weights.attention = BindAttention(bind, config, config.dsa, at);
    if (block.ffn != FfnKind::kNone) {
      weights.ffn_norm = bind.Vector(at + "ffn_norm.weight", hidden);
      weights.ffn_connection = bind.Link(at, "ffn", residuals, true);
      if (block.ffn == FfnKind::kMoe) {
        weights.moe_reader = bind.Vector(at + "hc_moe_read.weight", residuals);
        weights.moe = BindMoe(bind, config, at);
      } else {
        weights.dense = DenseFfnWeights{
            .w1 = bind.Linear(at + "ffn_up.weight", config.dense_ffn_hidden,
                              hidden),
            .w2 = bind.Linear(at + "ffn_down.weight", hidden,
                              config.dense_ffn_hidden),
        };
      }
    }
    out.blocks.push_back(std::move(weights));
  }
  if (bind.ok() && config.mtp.num_layers > 0) {
    const std::string at =
        Blk(static_cast<std::uint32_t>(config.blocks.size()));
    MtpWeights mtp;
    mtp.linear = bind.Linear(at + "nextn.eh_proj.weight", hidden, 2 * hidden);
    mtp.norm_e = bind.Vector(at + "nextn.enorm.weight", hidden);
    mtp.norm_h = bind.Vector(at + "nextn.hnorm.weight", hidden);
    mtp.norm = bind.Vector(at + "nextn.shared_head_norm.weight", hidden);
    mtp.mixer_norm = bind.Vector(at + "attn_norm.weight", hidden);
    mtp.attention = BindAttention(bind, config, config.mtp.dsa, at);
    mtp.ffn_norm = bind.Vector(at + "ffn_norm.weight", hidden);
    mtp.moe = BindMoe(bind, config, at);
    out.mtp = std::move(mtp);
  }
  if (!bind.ok()) {
    SetError(error, bind.error());
    return std::nullopt;
  }
  return out;
}

std::optional<VisionWeights> GgufModel::BindVision(std::string* error) const {
  if (!config_.vision) {
    SetError(error, "no vision file (mmproj-*.gguf) beside the model");
    return std::nullopt;
  }
  const VisionConfig& v = *config_.vision;
  GgufBinder bind(*this);
  using Kind = GgufBinder::Kind;
  const std::uint64_t hidden = v.hidden_size;
  const std::uint64_t inner = v.intermediate_size;
  const std::uint64_t merge = v.spatial_merge_size;
  const std::uint64_t model = config_.hidden_size;
  // Vision matrices are BF16 (F32 where the converter widened them); the
  // uploader narrows F32 to BF16 when exact.
  const auto matrix = [&](const std::string& name,
                          std::vector<std::uint64_t> shape) {
    return bind.Get(name, Kind::kRouter, shape);
  };
  VisionWeights out;
  out.patch_conv =
      matrix("v.patch_embd.weight", {hidden, 3, v.patch_size, v.patch_size});
  out.ln_pre = bind.Vector("v.pre_ln.weight", hidden);
  for (std::uint32_t i = 0; i < v.num_layers && bind.ok(); ++i) {
    const std::string l = "v.blk." + std::to_string(i) + ".";
    out.layers.push_back({
        .attention_norm = bind.Vector(l + "ln1.weight", hidden),
        .wq = matrix(l + "attn_q.weight", {hidden, hidden}),
        .wk = matrix(l + "attn_k.weight", {hidden, hidden}),
        .wv = matrix(l + "attn_v.weight", {hidden, hidden}),
        .wo = matrix(l + "attn_out.weight", {hidden, hidden}),
        .ffn_norm = bind.Vector(l + "ln2.weight", hidden),
        .w1 = matrix(l + "ffn_gate.weight", {inner, hidden}),
        .w3 = matrix(l + "ffn_up.weight", {inner, hidden}),
        .w2 = matrix(l + "ffn_down.weight", {hidden, inner}),
    });
  }
  out.pre_mm_norm = bind.Vector("mm.input_norm.weight", hidden);
  out.merging_layer =
      matrix("mm.patch_merger.weight", {hidden, hidden * merge * merge});
  out.w_in = matrix("mm.1.weight", {model, hidden});
  out.w_out = matrix("mm.2.weight", {model, model});
  if (!bind.ok()) {
    SetError(error, bind.error());
    return std::nullopt;
  }
  return out;
}

const TensorRef* GgufModel::Find(std::string_view name) const {
  const auto found = tensors_.find(std::string(name));
  return found == tensors_.end() ? nullptr : &found->second;
}

std::vector<const TensorRef*> GgufModel::Tensors() const {
  std::vector<const TensorRef*> out;
  out.reserve(tensors_.size());
  for (const auto& [name, tensor] : tensors_)
    out.push_back(&tensor);
  return out;
}

void GgufModel::ReleasePages() const noexcept {
  for (const auto* reader : {trunk_.get(), mtp_.get(), mmproj_.get()}) {
    if (reader == nullptr)
      continue;
    for (const auto& region : reader->GetMappedRegions())
      platform::ReleaseMappedPages(region.data, region.size);
  }
}

std::vector<core::GgufMappedRegion> GgufModel::UploadRegions() const {
  std::vector<core::GgufMappedRegion> regions;
  for (const auto* reader : {trunk_.get(), mtp_.get(), mmproj_.get()}) {
    if (reader == nullptr)
      continue;
    for (const auto& region : reader->GetMappedRegions())
      regions.push_back(region);
  }
  return regions;
}

std::string GgufFingerprint(const GgufFiles& files, std::string* error) {
  crypto::Sha256Hasher hasher;
  const auto part = [&](std::string_view bytes) {
    const std::string length = std::to_string(bytes.size()) + ':';
    hasher.Update(std::span(
        reinterpret_cast<const std::uint8_t*>(length.data()), length.size()));
    hasher.Update(std::span(reinterpret_cast<const std::uint8_t*>(bytes.data()),
                            bytes.size()));
  };
  part("mistral5-gguf-v1");
  for (const auto& path : {files.trunk, files.mtp, files.mmproj}) {
    if (path.empty()) {
      part("-");
      continue;
    }
    std::string open_error;
    const auto reader = core::GgufReader::OpenFile(
        path, &open_error, {.allow_unsized_tensors = true});
    if (!reader) {
      SetError(error, "cannot open " + path.string() + ": " + open_error);
      return {};
    }
    // Each file of a split set: its name, size and the bytes before its
    // first tensor (the header).
    for (const auto& region : reader->GetMappedRegions()) {
      const auto* base = static_cast<const std::byte*>(region.data);
      std::size_t header = region.size;
      for (const auto& info : reader->GetTensors()) {
        const auto* at = static_cast<const std::byte*>(info.data);
        if (at >= base && at < base + region.size)
          header = std::min(header, static_cast<std::size_t>(at - base));
      }
      part(region.source_path.filename().string());
      part(std::to_string(region.size));
      part(std::string_view(reinterpret_cast<const char*>(base), header));
    }
  }
  return hasher.FinishHex();
}

}  // namespace gufo::models::mistral5
