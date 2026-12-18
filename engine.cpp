#include "engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "checkpoint.hpp"
#include "continuation_hooks.hpp"
#include "kernels/rocm/device_model.hpp"
#include "kernels/rocm/gemm.hpp"
#include "kernels/rocm/kernels.hpp"

namespace gufo::models::mistral5 {
namespace {

using rocm::ProductArgs;
using rocm::ProductOut;

constexpr int kSlotsMax = 16;

bool SetError(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
  return false;
}

/// Relative time of a block in a prefill pass of `n` tokens from
/// `position`, in milliseconds of a 2,048-token pass on Strix Halo (kernel
/// trace of 2026-12-18): a GDP mixer 22, an MoE 26, a dense FFN 19; an
/// attention mixer 4.9 plus 7.7 per 1,024 positions its queries see on
/// average (fitted to passes from positions 0 and 2,048). The rest scales
/// with the tokens alike, so only the shares matter.
double PassCost(const Block& block, std::uint32_t position, std::size_t n) {
  const double mixer =
      block.mixer == MixerKind::kGdp
          ? 22.0
          : 4.9 + 7.7 * (position + static_cast<double>(n) / 2.0) / 1024.0;
  switch (block.ffn) {
    case FfnKind::kNone:
      return mixer;
    case FfnKind::kMoe:
      return mixer + 26.0;
    case FfnKind::kDense:
      return mixer + 19.0;
  }
  return mixer;
}

}  // namespace

// --------------------------------------------------------------------- Model

Model::~Model() = default;

std::size_t Model::ResidentBytes() const noexcept {
  return (device_ ? device_->ResidentBytes() : 0) +
         (vision_ ? vision_->ResidentBytes() : 0);
}

std::shared_ptr<Model> Model::Load(const std::string& model_root,
                                   const ModelOptions& options,
                                   std::string* error) {
  std::shared_ptr<Model> m(new Model());
  m->options_ = options;
  auto config = LoadConfig(model_root, error);
  if (!config)
    return nullptr;
  m->config_ = std::move(*config);
  if (options.index_top_k != 0)
    m->config_.dsa.top_k = options.index_top_k;
  const Config& c = m->config_;
  if (c.hidden_size != 3072 || c.num_heads != rocm::kAttnHeads ||
      c.head_dim != rocm::kAttnDim || c.num_kv_heads != 1 ||
      c.gdp.num_qk_heads != rocm::kGdpHeads ||
      c.gdp.qk_head_dim != rocm::kGdpKeyDim ||
      c.gdp.v_head_dim != rocm::kGdpValueDim ||
      c.gdp.num_householder != rocm::kGdpSteps ||
      c.gdp.conv_kernel != rocm::kGdpConv ||
      c.dsa.num_heads != rocm::kIndexHeads ||
      c.dsa.head_dim != rocm::kIndexDim ||
      c.moe.experts_per_token > kSlotsMax || c.moe.num_experts > 512) {
    SetError(error, "this build supports Mistral 5 Nano's shapes only");
    return nullptr;
  }
  m->source_ = OpenConsolidatedCheckpoint(model_root, error);
  if (!m->source_)
    return nullptr;
  auto weights = BindCheckpoint(*m->source_, c, error);
  if (!weights)
    return nullptr;
  m->device_ = rocm::DeviceModel::Upload(*weights, *m->source_, c, error);
  if (!m->device_)
    return nullptr;
  if (options.vision) {
    const auto vision = BindVision(*m->source_, c, error);
    if (!vision)
      return nullptr;
    m->vision_ = rocm::DeviceVision::Upload(*vision, *m->source_, c, error);
    if (!m->vision_)
      return nullptr;
  }
  m->source_->ReleasePages();
  return m;
}

namespace {

/// The decode kernels' segment-sum scratch, for every product of the trunk.
rocm::ProductScratch ProductScratchSize(const rocm::DeviceModel& dm,
                                        const Config& c) {
  rocm::ProductScratch size;
  const auto add = [&](rocm::WeightFormat format, int rows, int cols,
                       int copies, int launch_copies) {
    size.partial_floats = std::max(
        size.partial_floats,
        rocm::ProductPartialFloats(format, rows, cols, copies, launch_copies));
    size.counter_count = std::max(size.counter_count,
                                  rocm::ProductCounters(rows, launch_copies));
  };
  const auto dense = [&](const auto& w) {
    constexpr auto format =
        std::is_same_v<std::decay_t<decltype(w)>, rocm::Bf16Matrix>
            ? rocm::WeightFormat::kBf16
            : rocm::WeightFormat::kMxfp8;
    if (w.rows > 0)
      add(format, w.rows, w.cols, 1, 1);
  };
  const int slots = static_cast<int>(c.moe.experts_per_token);
  const int assignments = static_cast<int>(kMaxPassTokens) * slots;
  for (const rocm::DeviceBlock& b : dm.blocks()) {
    dense(b.gdp.in);
    dense(b.gdp.out);
    dense(b.attention.qkv);
    dense(b.attention.wo);
    dense(b.attention.index_q);
    dense(b.attention.index_kw);
    dense(b.moe.gate);
    dense(b.moe.down);
    dense(b.moe.up);
    dense(b.moe.shared_w1);
    dense(b.moe.shared_w2);
    dense(b.dense_w1);
    dense(b.dense_w2);
    for (const auto* w : {&b.moe.w1, &b.moe.w2})
      if (w->rows > 0)
        add(rocm::WeightFormat::kMxfp4, w->rows, w->cols, slots, assignments);
  }
  return size;
}

}  // namespace

std::size_t Model::SessionBytes(std::uint32_t max_context) const {
  const Config& c = config_;
  const std::size_t t = kMaxPrefillPassTokens;
  const std::size_t q = kAttentionQueryChunk;
  const std::size_t h = c.hidden_size;
  const std::size_t slots = c.moe.experts_per_token;
  const std::size_t ffn =
      std::max<std::size_t>(c.dense_ffn_hidden, c.moe.expert_hidden);
  const std::size_t ctx = max_context;
  const std::size_t assignments = t * slots;
  // As CreateSession allocates them.
  std::size_t bf16 =
      t * (3 * h + 5 * h + rocm::kGdpProj + rocm::kGdpChannels + rocm::kGdpOut +
           rocm::kAttnQkv + rocm::kIndexDim + rocm::kIndexHeads + h +
           rocm::kIndexHeads * rocm::kIndexDim +
           rocm::kAttnHeads * rocm::kAttnDim + c.moe.latent_size +
           slots * c.moe.expert_hidden + slots * c.moe.latent_size +
           2 * c.moe.latent_size + ffn) +
      h + c.blocks.size() * kMaxPassTokens * 3 * h;
  std::size_t f32 =
      q * (rocm::kIndexQueryFloats + ctx +
           static_cast<std::size_t>(
               rocm::AttentionChunks(static_cast<int>(c.dsa.top_k))) *
               rocm::kAttnPartialFloats) +
      t * (c.moe.num_experts + slots +
           static_cast<std::size_t>(rocm::kGdpHeads) * rocm::kGdpPrepFloats) +
      c.vocab_size;
  std::size_t i32 = t + q * c.dsa.top_k + assignments + assignments + 1 +
                    3 * static_cast<std::size_t>(rocm::MaxExpertChunks(
                            static_cast<int>(assignments),
                            static_cast<int>(c.moe.num_experts)));
  std::size_t bytes = 0;
  for (const Block& b : c.blocks) {
    if (b.mixer == MixerKind::kGdp) {
      bf16 += static_cast<std::size_t>(rocm::kGdpConv - 1) * rocm::kGdpChannels;
      f32 += rocm::kGdpStateFloats;
    } else {
      bytes += ctx * (rocm::kKvRowBytes + rocm::kIndexDim);
      f32 += ctx * (rocm::kKvRowScales + 1);
    }
  }
  if (device_) {
    const auto scratch = ProductScratchSize(*device_, c);
    f32 += scratch.partial_floats;
    i32 += scratch.counter_count;
  }
  return bytes + 2 * bf16 + 4 * f32 + 4 * i32;
}

// ------------------------------------------------------------------- Session

struct Session::State {
  hipStream_t stream{nullptr};
  std::vector<void*> allocations;

  std::int32_t* tokens{nullptr};
  std::uint16_t* streams{nullptr};
  std::uint16_t* x_mix{nullptr};
  std::uint16_t* x_sc{nullptr};
  std::uint16_t* x_f{nullptr};
  std::uint16_t* u{nullptr};
  std::uint16_t* u2{nullptr};
  std::uint16_t* gdp_proj{nullptr};
  std::uint16_t* gdp_conv{nullptr};
  std::uint16_t* gdp_norm{nullptr};
  float* gdp_prep{nullptr};
  std::uint16_t* qkv{nullptr};
  std::uint16_t* index_kw{nullptr};
  std::uint16_t* index_u{nullptr};
  std::uint16_t* index_q{nullptr};
  float* index_query{nullptr};
  float* scores{nullptr};
  std::int32_t* selection{nullptr};
  float* attn_partials{nullptr};
  std::uint16_t* attn_out{nullptr};
  float* router_logits{nullptr};
  std::int32_t* ids{nullptr};
  float* gates{nullptr};
  std::uint16_t* latent{nullptr};
  std::uint16_t* expert_hidden{nullptr};
  std::uint16_t* expert_out{nullptr};
  std::uint16_t* latent_sum{nullptr};
  std::uint16_t* latent_normed{nullptr};
  std::uint16_t* ffn_hidden{nullptr};
  std::uint16_t* h_out{nullptr};
  float* logits{nullptr};
  std::uint16_t* trace{nullptr};
  rocm::ExpertGroups groups;
  rocm::ProductScratch scratch;

  std::vector<std::uint16_t*> conv_states;   ///< Per GDP block.
  std::vector<float*> gdp_states;            ///< Per GDP block.
  std::vector<rocm::AttentionCache> caches;  ///< Per attention block.
  std::size_t conv_bytes{0};
  std::size_t gdp_state_bytes{0};

  ~State() {
    if (stream != nullptr)
      static_cast<void>(hipStreamDestroy(stream));
    for (void* p : allocations)
      static_cast<void>(hipFree(p));
  }

  template<typename T>
  bool Allocate(T** p, std::size_t count) {
    void* raw = nullptr;
    if (hip::AllocateDevice(
            &raw, std::max<std::size_t>(count, 1) * sizeof(T)) != hipSuccess)
      return false;
    allocations.push_back(raw);
    *p = static_cast<T*>(raw);
    return true;
  }
};

Session::~Session() = default;

std::unique_ptr<Session> Model::CreateSession(std::uint32_t max_context,
                                              std::string* error) {
  if (max_context == 0 || max_context > options_.max_context) {
    SetError(error, "session context out of range");
    return nullptr;
  }
  std::unique_ptr<Session> s(new Session());
  s->model_ = shared_from_this();
  s->max_context_ = max_context;
  s->state_ = std::make_unique<Session::State>();
  Session::State& st = *s->state_;
  const Config& c = config_;
  const std::size_t t = kMaxPrefillPassTokens;
  const std::size_t q = kAttentionQueryChunk;
  const std::size_t h = c.hidden_size;
  const std::size_t slots = c.moe.experts_per_token;
  const std::size_t ffn =
      std::max<std::size_t>(c.dense_ffn_hidden, c.moe.expert_hidden);
  const std::size_t ctx = max_context;
  const std::size_t assignments = t * slots;
  bool ok =
      hipStreamCreateWithFlags(&st.stream, hipStreamNonBlocking) == hipSuccess;
  ok = ok && st.Allocate(&st.tokens, t) &&
       st.Allocate(&st.streams, t * 3 * h) && st.Allocate(&st.x_mix, t * h) &&
       st.Allocate(&st.x_sc, t * h) && st.Allocate(&st.x_f, t * h) &&
       st.Allocate(&st.u, t * h) && st.Allocate(&st.u2, t * h) &&
       st.Allocate(&st.gdp_proj, t * rocm::kGdpProj) &&
       st.Allocate(&st.gdp_conv, t * rocm::kGdpChannels) &&
       st.Allocate(&st.gdp_norm, t * rocm::kGdpOut) &&
       st.Allocate(&st.gdp_prep, t * rocm::kGdpHeads * rocm::kGdpPrepFloats) &&
       st.Allocate(&st.qkv, t * rocm::kAttnQkv) &&
       st.Allocate(&st.index_kw, t * (rocm::kIndexDim + rocm::kIndexHeads)) &&
       st.Allocate(&st.index_u, t * h) &&
       st.Allocate(&st.index_q, t * rocm::kIndexHeads * rocm::kIndexDim) &&
       st.Allocate(&st.index_query, q * rocm::kIndexQueryFloats) &&
       st.Allocate(&st.scores, q * ctx) &&
       st.Allocate(&st.selection, q * c.dsa.top_k) &&
       st.Allocate(&st.attn_partials,
                   q * rocm::AttentionChunks(static_cast<int>(c.dsa.top_k)) *
                       rocm::kAttnPartialFloats) &&
       st.Allocate(&st.attn_out, t * rocm::kAttnHeads * rocm::kAttnDim) &&
       st.Allocate(&st.router_logits, t * c.moe.num_experts) &&
       st.Allocate(&st.ids, assignments) &&
       st.Allocate(&st.gates, assignments) &&
       st.Allocate(&st.latent, t * c.moe.latent_size) &&
       st.Allocate(&st.expert_hidden, assignments * c.moe.expert_hidden) &&
       st.Allocate(&st.expert_out, assignments * c.moe.latent_size) &&
       st.Allocate(&st.latent_sum, t * c.moe.latent_size) &&
       st.Allocate(&st.latent_normed, t * c.moe.latent_size) &&
       st.Allocate(&st.ffn_hidden, t * ffn) && st.Allocate(&st.h_out, h) &&
       st.Allocate(&st.logits, c.vocab_size) &&
       st.Allocate(&st.trace, c.blocks.size() * kMaxPassTokens * 3 * h) &&
       st.Allocate(&st.groups.order, assignments) &&
       st.Allocate(&st.groups.chunks,
                   3 * static_cast<std::size_t>(rocm::MaxExpertChunks(
                           static_cast<int>(assignments),
                           static_cast<int>(c.moe.num_experts)))) &&
       st.Allocate(&st.groups.chunk_count, 1);
  st.scratch = ProductScratchSize(*device_, c);
  ok = ok &&
       st.Allocate(&st.scratch.partials,
                   std::max<std::size_t>(st.scratch.partial_floats, 1)) &&
       st.Allocate(&st.scratch.counters,
                   std::max<std::size_t>(st.scratch.counter_count, 1)) &&
       hipMemset(st.scratch.counters, 0,
                 std::max<std::size_t>(st.scratch.counter_count, 1) *
                     sizeof(unsigned)) == hipSuccess;
  st.conv_bytes = static_cast<std::size_t>(rocm::kGdpConv - 1) *
                  rocm::kGdpChannels * sizeof(std::uint16_t);
  st.gdp_state_bytes = rocm::kGdpStateFloats * sizeof(float);
  for (const Block& b : c.blocks) {
    if (!ok)
      break;
    if (b.mixer == MixerKind::kGdp) {
      std::uint16_t* conv = nullptr;
      float* state = nullptr;
      ok = st.Allocate(&conv, st.conv_bytes / 2) &&
           st.Allocate(&state, rocm::kGdpStateFloats);
      st.conv_states.push_back(conv);
      st.gdp_states.push_back(state);
    } else {
      rocm::AttentionCache cache;
      ok = st.Allocate(&cache.kv, ctx * rocm::kKvRowBytes) &&
           st.Allocate(&cache.kv_scales, ctx * rocm::kKvRowScales) &&
           st.Allocate(&cache.index, ctx * rocm::kIndexDim) &&
           st.Allocate(&cache.index_scales, ctx);
      st.caches.push_back(cache);
    }
  }
  if (!ok) {
    SetError(error, "could not allocate the session");
    return nullptr;
  }
  if (!s->Reset(error))
    return nullptr;
  return s;
}

bool Session::Reset(std::string* error) {
  if (hooks_ != nullptr)
    hooks_->BeforeReset();
  State& st = *state_;
  bool ok = true;
  for (std::uint16_t* conv : st.conv_states)
    ok = ok && hipMemsetAsync(conv, 0, st.conv_bytes, st.stream) == hipSuccess;
  for (float* state : st.gdp_states)
    ok = ok &&
         hipMemsetAsync(state, 0, st.gdp_state_bytes, st.stream) == hipSuccess;
  ok = ok && hipStreamSynchronize(st.stream) == hipSuccess;
  position_ = 0;
  coherent_ = ok;
  return ok || SetError(error, "could not reset the session");
}

void Session::SetPrefillYield(std::size_t groups, std::function<void()> yield) {
  yield_groups_ = yield ? std::max<std::size_t>(groups, 1) : 1;
  yield_ = std::move(yield);
}

std::vector<bool> Session::YieldPoints(std::size_t tokens) const {
  const auto& blocks = model_->config_.blocks;
  const std::size_t groups = std::min(yield_groups_, blocks.size());
  if (groups <= 1 || !yield_)
    return {};
  std::vector<double> cumulative(blocks.size());
  double total = 0.0;
  for (std::size_t bi = 0; bi < blocks.size(); ++bi)
    cumulative[bi] = total += PassCost(blocks[bi], position_, tokens);
  // A group ends at the block boundary nearest each share of the pass.
  std::vector<bool> after(blocks.size(), false);
  std::size_t bi = 0;
  for (std::size_t g = 1; g < groups; ++g) {
    const double target =
        total * static_cast<double>(g) / static_cast<double>(groups);
    while (bi + 1 < blocks.size() && cumulative[bi] < target)
      ++bi;
    std::size_t end = bi;
    if (end > 0 && target - cumulative[end - 1] < cumulative[end] - target)
      --end;
    if (end + 1 < blocks.size())
      after[end] = true;
  }
  return after;
}

bool Session::ReadLogits(std::span<float> logits, std::string* error) const {
  const Config& c = model_->config_;
  if (logits.size() != c.vocab_size)
    return SetError(error, "logits must hold one vocabulary row");
  if (!coherent_ || position_ == 0)
    return SetError(error, "the session has no frontier");
  if (hipMemcpy(logits.data(), state_->logits, logits.size_bytes(),
                hipMemcpyDeviceToHost) != hipSuccess)
    return SetError(error, "could not read the logits");
  return true;
}

void* Session::ContinuationData(ContinuationTensor tensor,
                                std::uint32_t layer) const {
  const State& st = *state_;
  const auto gdp = [&]() -> std::size_t {
    if (layer >= st.gdp_states.size())
      throw std::out_of_range("no such GDP block");
    return layer;
  };
  const auto attention = [&]() -> const rocm::AttentionCache& {
    if (layer >= st.caches.size())
      throw std::out_of_range("no such attention block");
    return st.caches[layer];
  };
  switch (tensor) {
    case ContinuationTensor::kLogits:
      return st.logits;
    case ContinuationTensor::kConv:
      return st.conv_states[gdp()];
    case ContinuationTensor::kGdpState:
      return st.gdp_states[gdp()];
    case ContinuationTensor::kKv:
      return attention().kv;
    case ContinuationTensor::kKvScales:
      return attention().kv_scales;
    case ContinuationTensor::kIndex:
      return attention().index;
    case ContinuationTensor::kIndexScales:
      return attention().index_scales;
  }
  throw std::invalid_argument("unknown continuation tensor");
}

std::vector<float> Session::ReadTrace() const {
  std::vector<float> streams(trace_rows_.size());
  for (std::size_t i = 0; i < streams.size(); ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(trace_rows_[i]) << 16;
    std::memcpy(&streams[i], &bits, 4);
  }
  return streams;
}

bool Session::Append(std::span<const std::int32_t> tokens,
                     std::span<float> logits, std::span<const InputRows> inputs,
                     std::string* error) {
  const Config& c = model_->config_;
  if (!logits.empty() && logits.size() != c.vocab_size)
    return SetError(error, "logits must hold one vocabulary row");
  if (!coherent_)
    return SetError(error, "the session is being restored");
  if (position_ + tokens.size() > max_context_)
    return SetError(error, "the session context is full");
  for (const std::int32_t id : tokens) {
    if (id < 0 || static_cast<std::uint32_t>(id) >= c.vocab_size)
      return SetError(error, "token id out of range");
  }
  if (tokens.empty())
    return logits.empty() || ReadLogits(logits, error);
  if (hooks_ != nullptr)
    hooks_->BeforeWrite(position_,
                        position_ + static_cast<std::uint32_t>(tokens.size()));
  // Traces keep the decode passes' layout (kMaxPassTokens rows per block).
  const std::size_t pass = trace_ ? kMaxPassTokens : kMaxPrefillPassTokens;
  std::vector<InputRows> pass_inputs;
  for (std::size_t i = 0; i < tokens.size(); i += pass) {
    const std::size_t n = std::min(pass, tokens.size() - i);
    // The inputs' parts within this pass, as rows of the pass.
    const std::size_t first = position_;  // RunPass advances it
    pass_inputs.clear();
    for (const InputRows& in : inputs) {
      const std::size_t lo = std::max<std::size_t>(first, in.position);
      const std::size_t hi =
          std::min<std::size_t>(first + n, std::size_t{in.position} + in.count);
      if (lo >= hi)
        continue;
      pass_inputs.push_back(
          {.position = static_cast<std::uint32_t>(lo - first),
           .count = static_cast<std::uint32_t>(hi - lo),
           .rows = in.rows + (lo - in.position) * c.hidden_size});
    }
    // The last pass leaves the frontier's logits on the device. After a
    // failure, or an exception from the yield, some blocks or passes may
    // have run: the state no longer matches a position.
    bool ran = false;
    try {
      ran = RunPass(tokens.subspan(i, n), pass_inputs, i + n == tokens.size(),
                    error);
    } catch (...) {
      coherent_ = false;
      throw;
    }
    if (!ran) {
      coherent_ = false;
      return false;
    }
  }
  if (!logits.empty() &&
      hipMemcpy(logits.data(), state_->logits, logits.size_bytes(),
                hipMemcpyDeviceToHost) != hipSuccess)
    return SetError(error, "could not read the logits");
  return true;
}

bool Session::RunPass(std::span<const std::int32_t> tokens,
                      std::span<const InputRows> inputs, bool want_logits,
                      std::string* error) {
  State& st = *state_;
  const rocm::DeviceModel& dm = *model_->device_;
  const Config& c = model_->config_;
  const hipStream_t s = st.stream;
  const int t = static_cast<int>(tokens.size());
  const int h = static_cast<int>(c.hidden_size);
  const float eps = c.norm_eps;
  const int slots = static_cast<int>(c.moe.experts_per_token);
  const int latent = static_cast<int>(c.moe.latent_size);
  hipError_t e = hipMemcpyAsync(st.tokens, tokens.data(), tokens.size_bytes(),
                                hipMemcpyHostToDevice, s);
  auto check = [&](hipError_t status) {
    if (e == hipSuccess)
      e = status;
  };
  auto product = [&](const auto& w, const std::uint16_t* x, int x_stride,
                     void* out, int out_stride, ProductOut kind, int rows) {
    const ProductArgs args{.x = x,
                           .x_stride = x_stride,
                           .rows = rows,
                           .out = out,
                           .out_stride = out_stride,
                           .kind = kind};
    // The matrix-core products, whose outputs do not depend on the number
    // of rows (gemm.hpp).
    if constexpr (std::is_same_v<std::decay_t<decltype(w)>, rocm::Bf16Matrix>)
      check(rocm::ProductBf16(w, args, st.scratch, s));
    else
      check(rocm::ProductMxfp8(w, args, st.scratch, s));
  };

  check(rocm::EmbedStreams(dm.embeddings(), st.tokens, st.streams, t, s));
  for (const InputRows& in : inputs)
    check(rocm::ReplaceStreamRows(
        in.rows, st.streams + static_cast<std::size_t>(in.position) * 3 * h,
        static_cast<int>(in.count), h, s));
  const std::vector<bool> yield_after = YieldPoints(tokens.size());
  std::size_t gdp_index = 0;
  std::size_t attn_index = 0;
  const auto& blocks = dm.blocks();
  for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
    const rocm::DeviceBlock& b = blocks[bi];
    check(rocm::ReadNorm(st.streams, b.mixer, b.mixer_norm, st.x_mix, t, h, eps,
                         s));
    if (b.block.ffn == FfnKind::kMoe)
      check(rocm::ReadNorm(st.streams, b.shortcut, b.shortcut_norm, st.x_sc, t,
                           h, eps, s));
    if (b.block.mixer == MixerKind::kGdp) {
      product(b.gdp.in, st.x_mix, h, st.gdp_proj, rocm::kGdpProj,
              ProductOut::kBf16, t);
      const rocm::GdpArgs g{.proj = st.gdp_proj,
                            .conv_weight = b.gdp.conv,
                            .conv_state = st.conv_states[gdp_index],
                            .conv_out = st.gdp_conv,
                            .a_log = b.gdp.a_log,
                            .dt_bias = b.gdp.dt_bias,
                            .o_norm = b.gdp.o_norm,
                            .state = st.gdp_states[gdp_index],
                            .out = st.gdp_norm,
                            .prep = st.gdp_prep,
                            .tokens = t};
      check(rocm::GdpConv(g, s));
      check(rocm::GdpRecurrence(g, s));
      product(b.gdp.out, st.gdp_norm, rocm::kGdpOut, st.u, h, ProductOut::kBf16,
              t);
      ++gdp_index;
    } else {
      const rocm::DeviceAttention& a = b.attention;
      product(a.qkv, st.x_mix, h, st.qkv, rocm::kAttnQkv, ProductOut::kBf16, t);
      product(a.index_kw, st.x_mix, h, st.index_kw,
              rocm::kIndexDim + rocm::kIndexHeads, ProductOut::kBf16, t);
      check(rocm::LayerNorm(st.x_mix, a.q_norm_w, a.q_norm_b, st.index_u, t, h,
                            c.dsa.norm_eps, s));
      product(a.index_q, st.index_u, h, st.index_q,
              rocm::kIndexHeads * rocm::kIndexDim, ProductOut::kBf16, t);
      const rocm::AttentionArgs args{
          .qkv = st.qkv,
          .index_kw = st.index_kw,
          .index_q = st.index_q,
          .k_norm_w = a.k_norm_w,
          .k_norm_b = a.k_norm_b,
          .index_eps = c.dsa.norm_eps,
          .cache = st.caches[attn_index],
          .position = static_cast<int>(position_),
          .tokens = t,
          .top_k = static_cast<int>(c.dsa.top_k),
          .index_query = st.index_query,
          .scores = st.scores,
          .score_stride = static_cast<int>(max_context_),
          .selection = st.selection,
          .partials = st.attn_partials,
          .out = st.attn_out};
      check(rocm::AttentionAppend(args, s));
      // The queries in chunks: every key of the pass is in the cache, and a
      // query sees those up to its own position.
      for (int first = 0; first < t;
           first += static_cast<int>(kAttentionQueryChunk)) {
        const auto f = static_cast<std::size_t>(first);
        rocm::AttentionArgs part = args;
        part.position = args.position + first;
        part.tokens =
            std::min(t - first, static_cast<int>(kAttentionQueryChunk));
        part.qkv = st.qkv + f * rocm::kAttnQkv;
        part.index_kw = st.index_kw + f * (rocm::kIndexDim + rocm::kIndexHeads);
        part.index_q = st.index_q + f * rocm::kIndexHeads * rocm::kIndexDim;
        part.out = st.attn_out + f * rocm::kAttnHeads * rocm::kAttnDim;
        check(rocm::AttentionSelect(part, s));
        check(rocm::AttentionRows(part, s));
      }
      product(a.wo, st.attn_out, rocm::kAttnHeads * rocm::kAttnDim, st.u, h,
              ProductOut::kBf16, t);
      ++attn_index;
    }
    check(rocm::WriteStreams(st.streams, st.u, nullptr, b.mixer, t, h, s));
    if (b.block.ffn != FfnKind::kNone) {
      check(
          rocm::ReadNorm(st.streams, b.ffn, b.ffn_norm, st.x_f, t, h, eps, s));
      if (b.block.ffn == FfnKind::kDense) {
        const int width = b.dense_w1.rows;
        product(b.dense_w1, st.x_f, h, st.ffn_hidden, width,
                ProductOut::kBf16ClampedRelu2, t);
        product(b.dense_w2, st.ffn_hidden, width, st.u, h, ProductOut::kBf16,
                t);
        check(rocm::WriteStreams(st.streams, st.u, nullptr, b.ffn, t, h, s));
      } else {
        const rocm::DeviceMoe& m = b.moe;
        product(m.gate, st.x_sc, h, st.router_logits, m.gate.rows,
                ProductOut::kF32, t);
        check(rocm::RouterTopK(st.router_logits, m.bias, m.gate.rows, slots,
                               c.moe.routed_scale, st.ids, st.gates, t, s));
        product(m.down, st.x_sc, h, st.latent, latent, ProductOut::kBf16, t);
        const rocm::ExpertArgs ea{.latent = st.latent,
                                  .ids = st.ids,
                                  .gates = st.gates,
                                  .hidden = st.expert_hidden,
                                  .out = st.expert_out,
                                  .tokens = t,
                                  .slots = slots};
        check(
            rocm::ExpertProductsWmma(m.w1, m.w2, ea, st.groups, st.scratch, s));
        check(
            rocm::SumSlots(st.expert_out, slots, latent, st.latent_sum, t, s));
        check(rocm::RmsNormB(st.latent_sum, m.latent_norm, st.latent_normed, t,
                             latent, eps, s));
        product(m.up, st.latent_normed, latent, st.u, h, ProductOut::kBf16, t);
        const int width = m.shared_w1.rows;
        product(m.shared_w1, st.x_f, h, st.ffn_hidden, width,
                ProductOut::kBf16ClampedRelu2, t);
        product(m.shared_w2, st.ffn_hidden, width, st.u2, h, ProductOut::kBf16,
                t);
        check(rocm::WriteStreams(st.streams, st.u, st.u2, b.ffn, t, h, s));
      }
    }
    if (trace_)
      check(hipMemcpyAsync(st.trace + bi * kMaxPassTokens * 3 * h, st.streams,
                           static_cast<std::size_t>(t) * 3 * h * 2,
                           hipMemcpyDeviceToDevice, s));
    if (!yield_after.empty() && yield_after[bi]) {
      // Other sessions decode now, with their own buffers and stream;
      // nothing of this pass is in flight.
      check(hipStreamSynchronize(s));
      if (e == hipSuccess)
        yield_();
    }
  }
  if (want_logits) {
    check(rocm::ReadNorm(st.streams + static_cast<std::size_t>(t - 1) * 3 * h,
                         dm.readout(), dm.final_norm(), st.h_out, 1, h, eps,
                         s));
    product(dm.output(), st.h_out, h, st.logits, dm.output().rows,
            ProductOut::kF32, 1);
  }
  check(hipStreamSynchronize(s));
  if (e == hipSuccess && trace_) {
    // [blocks][pass tokens][3][hidden] on the device, appended by token.
    const std::size_t blocks = c.blocks.size();
    const std::size_t row = static_cast<std::size_t>(3) * h;
    std::vector<std::uint16_t> pass(blocks * kMaxPassTokens * row);
    check(hipMemcpy(pass.data(), st.trace, pass.size() * 2,
                    hipMemcpyDeviceToHost));
    for (int token = 0; token < t; ++token)
      for (std::size_t bi = 0; bi < blocks; ++bi) {
        const auto* from = pass.data() + (bi * kMaxPassTokens + token) * row;
        trace_rows_.insert(trace_rows_.end(), from, from + row);
      }
  }
  if (e != hipSuccess)
    return SetError(error,
                    std::string("device pass failed: ") + hipGetErrorString(e));
  position_ += static_cast<std::uint32_t>(t);
  return true;
}

}  // namespace gufo::models::mistral5
