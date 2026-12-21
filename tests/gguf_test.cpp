// The GGUF files against the consolidated checkpoint, on the host (spec
// gguf.md): the config from the metadata, the tokenizer from
// tokenizer.ggml.*, the probe, binding every tensor of the trunk, MTP and
// vision files with their types and shapes, and the bound trunk and MTP
// tensors' values against the checkpoint's (16 sampled rows each, four
// experts per block).
//
//   mistral5_gguf_test [TRUNK [MODEL]]
//
// TRUNK (or GUFO_MISTRAL5_GGUF) is the trunk's first file with the MTP and
// vision files beside it; MODEL (or GUFO_MISTRAL5_MODEL) the checkpoint
// directory. Exits 77 without them.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "checkpoint.hpp"
#include "config.hpp"
#include "gguf_model.hpp"
#include "probe.hpp"
#include "quant.hpp"
#include "tekken.hpp"
#include "weights.hpp"

namespace m5 = gufo::models::mistral5;
namespace core = gufo::core;

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

template<typename T>
void Same(const T& gguf, const T& checkpoint, const std::string& what) {
  if (!(gguf == checkpoint))
    throw std::runtime_error(what + ": GGUF " + std::to_string(gguf) +
                             ", checkpoint " + std::to_string(checkpoint));
}

void SameDsa(const m5::DsaConfig& g, const m5::DsaConfig& c,
             const std::string& at) {
  Same(g.top_k, c.top_k, at + ".top_k");
  Same(g.num_heads, c.num_heads, at + ".num_heads");
  Same(g.head_dim, c.head_dim, at + ".head_dim");
  Same(g.norm_eps, c.norm_eps, at + ".norm_eps");
  Same(g.fp8_indexer, c.fp8_indexer, at + ".fp8_indexer");
  Same(g.fp8_kv_cache, c.fp8_kv_cache, at + ".fp8_kv_cache");
}

/// Everything the runtime reads; the wide residual's initialisation
/// constants are the checkpoint's only (a GGUF stores the factors).
void SameConfig(const m5::Config& g, const m5::Config& c, bool mtp,
                bool vision) {
  Same(g.hidden_size, c.hidden_size, "hidden_size");
  Same(g.num_sublayers, c.num_sublayers, "num_sublayers");
  Same(g.num_heads, c.num_heads, "num_heads");
  Same(g.num_kv_heads, c.num_kv_heads, "num_kv_heads");
  Same(g.head_dim, c.head_dim, "head_dim");
  Same(g.dense_ffn_hidden, c.dense_ffn_hidden, "dense_ffn_hidden");
  Same(g.vocab_size, c.vocab_size, "vocab_size");
  Same(g.max_positions, c.max_positions, "max_positions");
  Same(g.norm_eps, c.norm_eps, "norm_eps");
  Same(g.squared_relu_clamp, c.squared_relu_clamp, "squared_relu_clamp");
  Same(g.logits_in_fp32, c.logits_in_fp32, "logits_in_fp32");
  Same(g.quant_block, c.quant_block, "quant_block");
  Check(g.hybrid_pattern == c.hybrid_pattern,
        "hybrid_pattern: GGUF " + g.hybrid_pattern + ", checkpoint " +
            c.hybrid_pattern);
  Same(g.blocks.size(), c.blocks.size(), "blocks");
  for (std::size_t b = 0; b < g.blocks.size(); ++b) {
    Check(g.blocks[b].mixer == c.blocks[b].mixer &&
              g.blocks[b].ffn == c.blocks[b].ffn,
          "block " + std::to_string(b) + " differs");
  }
  SameDsa(g.dsa, c.dsa, "dsa");
  Same(g.moe.num_experts, c.moe.num_experts, "moe.num_experts");
  Same(g.moe.experts_per_token, c.moe.experts_per_token,
       "moe.experts_per_token");
  Same(g.moe.expert_hidden, c.moe.expert_hidden, "moe.expert_hidden");
  Same(g.moe.latent_size, c.moe.latent_size, "moe.latent_size");
  Same(g.moe.num_shared_experts, c.moe.num_shared_experts,
       "moe.num_shared_experts");
  Same(g.moe.routed_scale, c.moe.routed_scale, "moe.routed_scale");
  Same(g.moe.latent_rms_norm, c.moe.latent_rms_norm, "moe.latent_rms_norm");
  Same(g.gdp.num_qk_heads, c.gdp.num_qk_heads, "gdp.num_qk_heads");
  Same(g.gdp.num_v_heads, c.gdp.num_v_heads, "gdp.num_v_heads");
  Same(g.gdp.qk_head_dim, c.gdp.qk_head_dim, "gdp.qk_head_dim");
  Same(g.gdp.v_head_dim, c.gdp.v_head_dim, "gdp.v_head_dim");
  Same(g.gdp.conv_kernel, c.gdp.conv_kernel, "gdp.conv_kernel");
  Same(g.gdp.num_householder, c.gdp.num_householder, "gdp.num_householder");
  Same(g.wide_residual.num_residuals, c.wide_residual.num_residuals,
       "wide_residual.num_residuals");
  if (mtp) {
    Same(g.mtp.num_layers, c.mtp.num_layers, "mtp.num_layers");
    Same(g.mtp.depth, c.mtp.depth, "mtp.depth");
    SameDsa(g.mtp.dsa, c.mtp.dsa, "mtp.dsa");
  } else {
    Same(g.mtp.num_layers, 0U, "mtp.num_layers without the MTP file");
  }
  Check(g.vision.has_value() == vision, "vision config presence");
  if (vision) {
    Check(c.vision.has_value(), "the checkpoint has no vision config");
    const m5::VisionConfig& gv = *g.vision;
    const m5::VisionConfig& cv = *c.vision;
    Same(gv.hidden_size, cv.hidden_size, "vision.hidden_size");
    Same(gv.intermediate_size, cv.intermediate_size,
         "vision.intermediate_size");
    Same(gv.num_layers, cv.num_layers, "vision.num_layers");
    Same(gv.num_heads, cv.num_heads, "vision.num_heads");
    Same(gv.patch_size, cv.patch_size, "vision.patch_size");
    Same(gv.image_size, cv.image_size, "vision.image_size");
    Same(gv.spatial_merge_size, cv.spatial_merge_size,
         "vision.spatial_merge_size");
    Same(gv.rope_theta, cv.rope_theta, "vision.rope_theta");
    Same(gv.image_token_id, cv.image_token_id, "vision.image_token_id");
    Same(gv.image_break_token_id, cv.image_break_token_id,
         "vision.image_break_token_id");
    Same(gv.image_end_token_id, cv.image_end_token_id,
         "vision.image_end_token_id");
  }
}

/// Every token's bytes and kind, and a few encodings.
void SameTokenizer(const m5::Tekken& g, const m5::Tekken& c) {
  Same(g.vocab_size(), c.vocab_size(), "vocab_size");
  Same(g.num_special(), c.num_special(), "num_special");
  Same(g.bos(), c.bos(), "bos");
  Same(g.eos(), c.eos(), "eos");
  for (m5::TokenId id = 0; id < c.vocab_size(); ++id) {
    Check(g.IsSpecial(id) == c.IsSpecial(id),
          "token " + std::to_string(id) + " differs in kind");
    Check(g.Piece(id) == c.Piece(id),
          "token " + std::to_string(id) + " differs: GGUF '" +
              std::string(g.Piece(id)) + "', checkpoint '" +
              std::string(c.Piece(id)) + "'");
  }
  for (const char* text :
       {"Hello, world!", "  1234567 apples\n\tund Äpfel 東京 🙂",
        "def f(x):\n    return x**2  # done", "\xff\xfe raw bytes"}) {
    Check(g.Encode(text) == c.Encode(text),
          std::string("encodings differ for '") + text + "'");
  }
}

// ---- Tensor values: every bound GGUF tensor against the checkpoint's ----

using RowFn = std::function<std::vector<float>(std::uint64_t)>;

/// [rows, columns] of a stored tensor; a vector is one row.
std::pair<std::uint64_t, std::uint64_t> RowsCols(const m5::TensorRef& t) {
  if (t.shape.size() <= 1)
    return {1, t.shape.empty() ? 1 : t.shape[0]};
  std::uint64_t cols = 1;
  for (std::size_t i = 1; i < t.shape.size(); ++i)
    cols *= t.shape[i];
  return {t.shape[0], cols};
}

float Plain(const m5::TensorRef& t, std::uint64_t i) {
  switch (t.dtype) {
    case m5::StoredType::kBF16: {
      std::uint16_t bits = 0;
      std::memcpy(&bits, t.data + 2 * i, 2);
      return m5::FromBf16(bits);
    }
    case m5::StoredType::kF16: {
      std::uint16_t bits = 0;
      std::memcpy(&bits, t.data + 2 * i, 2);
      return m5::FromF16(bits);
    }
    case m5::StoredType::kF32: {
      float value = 0.0F;
      std::memcpy(&value, t.data + 4 * i, 4);
      return value;
    }
    default:
      throw std::runtime_error(t.name + ": no plain floats");
  }
}

/// Row `row` of a tensor in the model's row order, in FP32.
std::vector<float> RowOf(const m5::TensorRef& t, std::uint64_t row) {
  const auto [rows, cols] = RowsCols(t);
  Check(row < rows, t.name + ": row out of range");
  const std::uint64_t at = t.order.StoredRow(row);
  std::vector<float> out(cols);
  if (t.blocks == m5::GgmlBlocks::kQ8_0) {
    const std::byte* p = t.data + at * (cols / 32 * 34);
    for (std::uint64_t b = 0; b < cols / 32; ++b, p += 34) {
      std::uint16_t d = 0;
      std::memcpy(&d, p, 2);
      const float scale = m5::FromF16(d);
      for (int j = 0; j < 32; ++j)
        out[b * 32 + j] =
            static_cast<float>(static_cast<std::int8_t>(p[2 + j])) * scale;
    }
  } else if (t.blocks == m5::GgmlBlocks::kMxfp4) {
    const std::byte* p = t.data + at * (cols / 32 * 17);
    for (std::uint64_t b = 0; b < cols / 32; ++b, p += 17) {
      const float scale = m5::FromE8m0(static_cast<std::uint8_t>(p[0]));
      for (int j = 0; j < 16; ++j) {
        const auto byte = static_cast<std::uint8_t>(p[1 + j]);
        out[b * 32 + j] = m5::FromE2m1(byte & 15U) * scale;
        out[b * 32 + 16 + j] = m5::FromE2m1(byte >> 4U) * scale;
      }
    }
  } else {
    for (std::uint64_t c = 0; c < cols; ++c)
      out[c] = Plain(t, at * cols + c);
  }
  return out;
}

std::vector<float> ExpertRow(const m5::Mxfp4Linear& l, std::uint64_t row) {
  if (l.scales == nullptr)
    return RowOf(*l.codes, row);
  const std::uint64_t half = RowsCols(*l.codes).second;
  std::vector<float> out(half * 2);
  const std::byte* codes = l.codes->data + row * half;
  const std::byte* scales = l.scales->data + row * (half * 2 / 32);
  for (std::uint64_t c = 0; c < half * 2; ++c) {
    const auto byte = static_cast<std::uint8_t>(codes[c / 2]);
    const std::uint8_t nibble = c % 2 == 0 ? byte & 15U : byte >> 4U;
    out[c] = m5::FromE2m1(nibble) *
             m5::FromE8m0(static_cast<std::uint8_t>(scales[c / 32]));
  }
  return out;
}

/// Relative RMS distance per tensor over sampled rows, the worst per role.
class ValueCheck {
public:
  /// `rows` sampled evenly (all when few); `tolerance` on the relative RMS
  /// distance ||gguf - checkpoint|| / ||checkpoint||.
  void Rows(const std::string& role, const std::string& name,
            std::uint64_t rows, const RowFn& gguf, const RowFn& checkpoint,
            double tolerance) {
    double err = 0.0;
    double ref = 0.0;
    const std::uint64_t samples = std::min<std::uint64_t>(rows, 16);
    for (std::uint64_t i = 0; i < samples; ++i) {
      const std::uint64_t row =
          samples == rows ? i : i * (rows - 1) / (samples - 1);
      const std::vector<float> g = gguf(row);
      const std::vector<float> c = checkpoint(row);
      Check(g.size() == c.size(), name + ": row lengths differ");
      for (std::size_t j = 0; j < g.size(); ++j) {
        const double d = static_cast<double>(g[j]) - c[j];
        err += d * d;
        ref += static_cast<double>(c[j]) * c[j];
      }
    }
    const double rel = ref > 0.0 ? std::sqrt(err / ref) : std::sqrt(err);
    Worst& w = worst_[role];
    if (rel >= w.rel) {
      w.rel = rel;
      w.name = name;
    }
    w.tolerance = tolerance;
    ++w.count;
    if (!(rel <= tolerance)) {
      ++failures_;
      if (failures_ <= 40)
        std::cout << "  MISMATCH " << name << " (" << role << "): rel " << rel
                  << " > " << tolerance << "\n";
    }
  }

  void Tensor(const std::string& role, const m5::TensorRef* g,
              const m5::TensorRef* c, double tolerance) {
    Check(g != nullptr && c != nullptr, role + ": unbound");
    Rows(
        role, g->name, RowsCols(*c).first,
        [g](std::uint64_t r) { return RowOf(*g, r); },
        [c](std::uint64_t r) { return RowOf(*c, r); }, tolerance);
  }

  /// CONV quantizes the BF16 weight; the MXFP8 scales are not applied
  /// (spec gguf.md 3.5).
  void Linear(const std::string& role, const m5::Mxfp8Linear& g,
              const m5::Mxfp8Linear& c, double tolerance) {
    Check(g.scale == nullptr, g.weight->name + ": a GGUF has no MXFP8 scales");
    Tensor(role, g.weight, c.weight, tolerance);
  }

  /// A vector the GGUF stores transformed (`f` of the checkpoint's value).
  void Mapped(const std::string& role, const m5::TensorRef* g,
              const m5::TensorRef* c, const std::function<float(float)>& f,
              double tolerance) {
    Check(g != nullptr && c != nullptr, role + ": unbound");
    Rows(
        role, g->name, 1, [g](std::uint64_t) { return RowOf(*g, 0); },
        [c, &f](std::uint64_t) {
          std::vector<float> v = RowOf(*c, 0);
          for (float& x : v)
            x = f(x);
          return v;
        },
        tolerance);
  }

  void Print() const {
    std::cout << "  role                     tensors  worst rel    tolerance  "
                 "at\n";
    for (const auto& [role, w] : worst_)
      std::cout << "  " << std::left << std::setw(24) << role << std::right
                << std::setw(8) << w.count << "  " << std::setw(10)
                << std::setprecision(3) << w.rel << "  " << std::setw(9)
                << w.tolerance << "  " << w.name << "\n";
  }

  [[nodiscard]] int failures() const { return failures_; }

private:
  struct Worst {
    double rel{0.0};
    double tolerance{0.0};
    int count{0};
    std::string name;
  };
  std::map<std::string, Worst> worst_;
  int failures_{0};
};

// Q8_0 of a BF16 matrix: about half a percent (0.9 % at most so far); plain
// values (BF16 widened to F32) exact; factors in FP32.
constexpr double kQ8 = 0.01;
constexpr double kExact = 1e-6;
constexpr double kFactor = 1e-5;

double TensorTolerance(const m5::TensorRef* g) {
  return g != nullptr && g->blocks == m5::GgmlBlocks::kQ8_0 ? kQ8 : kExact;
}

float Sigmoid(float x) {
  return 1.0F / (1.0F + std::exp(-x));
}

void CheckConnection(ValueCheck& check, const std::string& role,
                     const m5::Connection& g, const m5::Connection& c,
                     float max_forget) {
  Check(g.factors && !c.factors, role + ": factor flags");
  check.Mapped(role + ".read", g.read, c.read, Sigmoid, kFactor);
  if (c.write == nullptr)
    return;
  check.Mapped(
      role + ".write", g.write, c.write,
      [](float x) { return 2.0F * Sigmoid(x); }, kFactor);
  // The GGUF's retention is a diagonal matrix.
  const std::vector<float> rho = RowOf(*c.retention, 0);
  check.Rows(
      role + ".retention", g.retention->name, 3,
      [&g](std::uint64_t r) { return RowOf(*g.retention, r); },
      [&rho, max_forget](std::uint64_t r) {
        std::vector<float> row(3, 0.0F);
        row[r] = 1.0F - max_forget * Sigmoid(-rho[r]);
        return row;
      },
      kFactor);
}

void CheckAttention(ValueCheck& check, const std::string& at,
                    const m5::AttentionWeights& g,
                    const m5::AttentionWeights& c) {
  check.Linear(at + "attn.wq", g.wq, c.wq, kQ8);
  check.Linear(at + "attn.wk", g.wk, c.wk, kQ8);
  check.Linear(at + "attn.wv", g.wv, c.wv, kQ8);
  check.Linear(at + "attn.wo", g.wo, c.wo, kQ8);
  const m5::IndexerWeights& gi = g.indexer;
  const m5::IndexerWeights& ci = c.indexer;
  check.Tensor(at + "indexer.q_norm_w", gi.q_norm_weight, ci.q_norm_weight,
               kExact);
  check.Tensor(at + "indexer.q_norm_b", gi.q_norm_bias, ci.q_norm_bias, kExact);
  check.Linear(at + "indexer.wq_b", gi.wq_b, ci.wq_b, kQ8);
  check.Tensor(at + "indexer.wk", gi.wk, ci.wk, TensorTolerance(gi.wk));
  check.Tensor(at + "indexer.proj", gi.weights_proj, ci.weights_proj,
               TensorTolerance(gi.weights_proj));
  check.Tensor(at + "indexer.k_norm_w", gi.k_norm_weight, ci.k_norm_weight,
               kExact);
  check.Tensor(at + "indexer.k_norm_b", gi.k_norm_bias, ci.k_norm_bias, kExact);
}

void CheckMoe(ValueCheck& check, const std::string& at, const m5::MoeWeights& g,
              const m5::MoeWeights& c) {
  check.Tensor(at + "moe.pre_norm", g.pre_norm, c.pre_norm, kExact);
  check.Tensor(at + "moe.gate", g.gate, c.gate, TensorTolerance(g.gate));
  check.Tensor(at + "moe.router_biases", g.router_biases, c.router_biases,
               kExact);
  check.Tensor(at + "moe.down_proj", g.down_proj, c.down_proj,
               TensorTolerance(g.down_proj));
  check.Tensor(at + "moe.latent_norm", g.latent_norm, c.latent_norm, kExact);
  check.Tensor(at + "moe.up_proj", g.up_proj, c.up_proj,
               TensorTolerance(g.up_proj));
  check.Linear(at + "moe.shared_w1", g.shared_w1, c.shared_w1, kQ8);
  check.Linear(at + "moe.shared_w2", g.shared_w2, c.shared_w2, kQ8);
  Check(g.experts.size() == c.experts.size(), at + "expert counts differ");
  // MXFP4 on both sides: the same values. A few experts per block.
  const std::size_t n = c.experts.size();
  for (const std::size_t e : {std::size_t{0}, std::size_t{1}, n / 2, n - 1}) {
    for (const bool first : {true, false}) {
      const m5::Mxfp4Linear& gl = first ? g.experts[e].w1 : g.experts[e].w2;
      const m5::Mxfp4Linear& cl = first ? c.experts[e].w1 : c.experts[e].w2;
      check.Rows(
          at + (first ? "moe.experts.w1" : "moe.experts.w2"), gl.codes->name,
          RowsCols(*cl.codes).first,
          [&gl](std::uint64_t r) { return ExpertRow(gl, r); },
          [&cl](std::uint64_t r) { return ExpertRow(cl, r); }, 0.0);
    }
  }
}

/// Every bound tensor of the GGUF against the checkpoint's binding. Returns
/// the number of mismatches.
int CheckValues(const m5::CheckpointWeights& g, const m5::CheckpointWeights& c,
                const m5::Config& config) {
  ValueCheck check;
  const float max_forget = config.wide_residual.max_forget;
  check.Tensor("embeddings", g.embeddings, c.embeddings,
               TensorTolerance(g.embeddings));
  check.Tensor("final_norm", g.final_norm, c.final_norm, kExact);
  check.Tensor("output", g.output, c.output, TensorTolerance(g.output));
  check.Mapped("readout", g.readout, c.readout, Sigmoid, kFactor);
  Check(g.blocks.size() == c.blocks.size(), "block counts differ");
  for (std::size_t b = 0; b < c.blocks.size(); ++b) {
    const m5::BlockWeights& gb = g.blocks[b];
    const m5::BlockWeights& cb = c.blocks[b];
    check.Tensor("mixer_norm", gb.mixer_norm, cb.mixer_norm, kExact);
    CheckConnection(check, "mixer", gb.mixer_connection, cb.mixer_connection,
                    max_forget);
    if (cb.gdp) {
      const m5::GdpWeights& gg = *gb.gdp;
      const m5::GdpWeights& cg = *cb.gdp;
      check.Tensor("gdp.wq", gg.wq, cg.wq, TensorTolerance(gg.wq));
      check.Tensor("gdp.wk", gg.wk, cg.wk, TensorTolerance(gg.wk));
      check.Tensor("gdp.wv", gg.wv, cg.wv, TensorTolerance(gg.wv));
      check.Tensor("gdp.q_conv", gg.q_conv, cg.q_conv, kExact);
      check.Tensor("gdp.k_conv", gg.k_conv, cg.k_conv, kExact);
      check.Tensor("gdp.v_conv", gg.v_conv, cg.v_conv, kExact);
      check.Tensor("gdp.w_beta", gg.w_beta, cg.w_beta,
                   TensorTolerance(gg.w_beta));
      check.Tensor("gdp.w_decay", gg.w_decay, cg.w_decay,
                   TensorTolerance(gg.w_decay));
      check.Mapped(
          "gdp.a", gg.a, cg.a_log, [](float x) { return -std::exp(x); },
          kFactor);
      check.Tensor("gdp.dt_bias", gg.dt_bias, cg.dt_bias, kExact);
      check.Tensor("gdp.wo_gate", gg.wo_gate, cg.wo_gate,
                   TensorTolerance(gg.wo_gate));
      check.Tensor("gdp.o_norm", gg.o_norm, cg.o_norm, kExact);
      check.Tensor("gdp.wo", gg.wo, cg.wo, TensorTolerance(gg.wo));
    }
    if (cb.attention)
      CheckAttention(check, "", *gb.attention, *cb.attention);
    if (cb.ffn_norm != nullptr) {
      check.Tensor("ffn_norm", gb.ffn_norm, cb.ffn_norm, kExact);
      CheckConnection(check, "ffn", gb.ffn_connection, cb.ffn_connection,
                      max_forget);
    }
    if (cb.moe) {
      check.Mapped("moe_reader", gb.moe_reader, cb.moe_reader, Sigmoid,
                   kFactor);
      CheckMoe(check, "", *gb.moe, *cb.moe);
    }
    if (cb.dense) {
      check.Linear("dense.w1", gb.dense->w1, cb.dense->w1, kQ8);
      check.Linear("dense.w2", gb.dense->w2, cb.dense->w2, kQ8);
    }
  }
  if (c.mtp) {
    Check(g.mtp.has_value(), "the GGUF has no MTP module");
    const m5::MtpWeights& gm = *g.mtp;
    const m5::MtpWeights& cm = *c.mtp;
    check.Linear("mtp.linear", gm.linear, cm.linear, kQ8);
    check.Tensor("mtp.norm_e", gm.norm_e, cm.norm_e, kExact);
    check.Tensor("mtp.norm_h", gm.norm_h, cm.norm_h, kExact);
    check.Tensor("mtp.norm", gm.norm, cm.norm, kExact);
    check.Tensor("mtp.mixer_norm", gm.mixer_norm, cm.mixer_norm, kExact);
    CheckAttention(check, "mtp.", gm.attention, cm.attention);
    check.Tensor("mtp.ffn_norm", gm.ffn_norm, cm.ffn_norm, kExact);
    CheckMoe(check, "mtp.", gm.moe, cm.moe);
  }
  check.Print();
  return check.failures();
}

std::size_t ExpertSlices(const m5::CheckpointWeights& w) {
  std::size_t n = 0;
  for (const auto& b : w.blocks)
    n += b.moe ? b.moe->experts.size() : 0;
  return n;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const char* trunk_env = std::getenv("GUFO_MISTRAL5_GGUF");
    const char* model_env = std::getenv("GUFO_MISTRAL5_MODEL");
    const std::string trunk_path =
        argc > 1 ? argv[1] : (trunk_env != nullptr ? trunk_env : "");
    const std::string model_path =
        argc > 2 ? argv[2] : (model_env != nullptr ? model_env : "");
    if (trunk_path.empty() || model_path.empty()) {
      std::cout << "skipped: set GUFO_MISTRAL5_GGUF and GUFO_MISTRAL5_MODEL\n";
      return 77;
    }
    std::string error;
    const auto checkpoint = m5::LoadConfig(model_path, &error);
    Check(checkpoint.has_value(), error);

    // The probe takes the trunk and refuses the MTP and vision files.
    const m5::GgufFiles files = m5::FindGgufSidecars(trunk_path);
    Check(!files.mtp.empty(), "no MTP file beside the trunk");
    Check(!files.mmproj.empty(), "no vision file beside the trunk");
    Check(m5::ProbeMistral5(trunk_path), "the probe refuses the trunk");
    Check(!m5::ProbeMistral5(files.mtp.string()),
          "the probe takes the MTP file");
    Check(!m5::ProbeMistral5(files.mmproj.string()),
          "the probe takes the vision file");
    std::cout << "probe: trunk accepted, MTP and vision files refused\n";

    // The trunk alone: its config and tokenizer.
    {
      const auto reader = core::GgufReader::OpenFile(
          trunk_path, &error, {.allow_unsized_tensors = true});
      Check(reader != nullptr, error);
      const auto config = m5::ConfigFromGguf(*reader, nullptr, nullptr, &error);
      Check(config.has_value(), error);
      SameConfig(*config, *checkpoint, false, false);
      const auto gguf_tokens = m5::TekkenFromGguf(*reader, &error);
      Check(gguf_tokens != nullptr, error);
      const auto tokens = m5::Tekken::Load(
          (std::filesystem::path(model_path) / "tekken.json").string(), &error);
      Check(tokens != nullptr, error);
      SameTokenizer(*gguf_tokens, *tokens);
      std::cout << "trunk: config and " << tokens->vocab_size()
                << " tokens as the checkpoint's\n";
    }

    // All three files: the full config and every tensor bound.
    const auto model = m5::GgufModel::Open(files, &error);
    Check(model != nullptr, error);
    SameConfig(model->config(), *checkpoint, true, true);
    const auto weights = model->Bind(&error);
    Check(weights.has_value(), error);
    Check(weights->mtp.has_value(), "no MTP weights");
    Check(weights->factors, "the readout is not marked as factors");
    const auto vision = model->BindVision(&error);
    Check(vision.has_value(), error);
    std::cout << "bound: " << weights->blocks.size() << " blocks, "
              << ExpertSlices(*weights) << " expert slices, MTP, "
              << vision->layers.size() << " vision layers ("
              << model->Tensors().size() << " tensors)\n";

    // The values: each bound tensor against the checkpoint's (sampled rows).
    {
      const auto source = m5::OpenConsolidatedCheckpoint(model_path, &error);
      Check(source != nullptr, error);
      const auto reference = m5::BindCheckpoint(*source, *checkpoint, &error);
      Check(reference.has_value(), error);
      const int mismatches = CheckValues(*weights, *reference, *checkpoint);
      Check(mismatches == 0,
            std::to_string(mismatches) + " tensors differ from the checkpoint");
      std::cout << "values: every bound tensor as the checkpoint's\n";
    }

    // The cache identity follows the files.
    const std::string all = m5::GgufFingerprint(files, &error);
    Check(!all.empty(), error);
    Check(m5::GgufFingerprint(files, &error) == all,
          "the fingerprint is not stable");
    m5::GgufFiles trunk_only{.trunk = files.trunk, .mtp = {}, .mmproj = {}};
    Check(m5::GgufFingerprint(trunk_only, &error) != all,
          "the fingerprint ignores the MTP and vision files");
    std::cout << "fingerprint " << all.substr(0, 16) << "\n";
    std::cout << "ok\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << "FAIL: " << failure.what() << "\n";
    return 1;
  }
}
