#include "engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "checkpoint.hpp"
#include "continuation_hooks.hpp"
#include "gguf_model.hpp"
#include "kernels/rocm/device_model.hpp"
#include "kernels/rocm/draft_head.hpp"
#include "kernels/rocm/gemm.hpp"
#include "kernels/rocm/head_screen.hpp"
#include "kernels/rocm/kernels.hpp"

namespace gufo::models::mistral5 {

static_assert(kMaxPassCheckpoints == rocm::kMaxGdpCaptures);
namespace {

/// GDP snapshot slots per block: a verify pass's tokens but the last.
constexpr std::size_t kGdpSnapshots = kMaxPassTokens - 1;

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

// -------------------------------------------------------------- Pass buffers

/// The buffers of a pass whose sizes grow with its tokens. A session's own
/// hold kMaxPassTokens rows (decoding, verify passes); longer passes borrow
/// the model's (Model::PassScratch), sized for kMaxPrefillPassTokens.
struct PassBuffers {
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
  rocm::ExpertGroups groups;
  /// With the MTP module: [tokens + 1][hidden], the frontier's final-normed
  /// readout in row 0 (kMtpHidden), the pass rows' after it.
  std::uint16_t* hidden{nullptr};
};

namespace {

/// Places buffers one after another, each at a 256-byte boundary, from
/// `base` (nullptr: only counts the bytes).
struct RegionCarver {
  std::uint8_t* base{nullptr};
  std::size_t bytes{0};

  template<typename T>
  void operator()(T** p, std::size_t count) {
    bytes = (bytes + 255) & ~std::size_t{255};
    *p = base != nullptr ? reinterpret_cast<T*>(base + bytes) : nullptr;
    bytes += std::max<std::size_t>(count, 1) * sizeof(T);
  }
};

/// Allocates `b` for passes of `t` tokens with `allocate(T** p, count)`.
/// The buffers of a GDP mixer, an attention mixer and an FFN or MoE block
/// share one region: a block runs its mixer, then its FFN, and nothing of
/// one of them is read after it.
template<typename Allocate>
bool AllocatePass(PassBuffers& b, std::size_t t, const Config& c, bool mtp,
                  Allocate&& allocate) {
  const std::size_t h = c.hidden_size;
  const std::size_t slots = c.moe.experts_per_token;
  const std::size_t ffn =
      std::max<std::size_t>(c.dense_ffn_hidden, c.moe.expert_hidden);
  const std::size_t assignments = t * slots;
  const auto gdp = [&](RegionCarver& place) {
    place(&b.gdp_proj, t * rocm::kGdpProj);
    place(&b.gdp_conv, t * rocm::kGdpChannels);
    place(&b.gdp_norm, t * rocm::kGdpOut);
    place(&b.gdp_prep, t * rocm::kGdpHeads * rocm::kGdpPrepFloats);
  };
  const auto attention = [&](RegionCarver& place) {
    place(&b.qkv, t * rocm::kAttnQkv);
    place(&b.index_kw, t * (rocm::kIndexDim + rocm::kIndexHeads));
    place(&b.index_u, t * h);
    place(&b.index_q, t * rocm::kIndexHeads * rocm::kIndexDim);
    place(&b.attn_out, t * rocm::kAttnHeads * rocm::kAttnDim);
  };
  const auto feed_forward = [&](RegionCarver& place) {
    place(&b.router_logits, t * c.moe.num_experts);
    place(&b.ids, assignments);
    place(&b.gates, assignments);
    place(&b.latent, t * c.moe.latent_size);
    place(&b.expert_hidden, assignments * c.moe.expert_hidden);
    place(&b.expert_out, assignments * c.moe.latent_size);
    place(&b.latent_sum, t * c.moe.latent_size);
    place(&b.latent_normed, t * c.moe.latent_size);
    place(&b.ffn_hidden, t * ffn);
    place(&b.groups.order, assignments);
    place(&b.groups.chunks, 3 * static_cast<std::size_t>(rocm::MaxExpertChunks(
                                    static_cast<int>(assignments),
                                    static_cast<int>(c.moe.num_experts))));
    place(&b.groups.chunk_count, 1);
  };
  RegionCarver count_gdp;
  RegionCarver count_attention;
  RegionCarver count_feed_forward;
  gdp(count_gdp);
  attention(count_attention);
  feed_forward(count_feed_forward);
  const std::size_t shared = std::max(
      {count_gdp.bytes, count_attention.bytes, count_feed_forward.bytes});
  std::uint8_t* region = nullptr;
  if (!(allocate(&b.tokens, t) && allocate(&b.streams, t * 3 * h) &&
        allocate(&b.x_mix, t * h) && allocate(&b.x_sc, t * h) &&
        allocate(&b.x_f, t * h) && allocate(&b.u, t * h) &&
        allocate(&b.u2, t * h) && allocate(&region, shared) &&
        (!mtp || allocate(&b.hidden, (t + 1) * h))))
    return false;
  RegionCarver at_gdp{.base = region};
  RegionCarver at_attention{.base = region};
  RegionCarver at_feed_forward{.base = region};
  gdp(at_gdp);
  attention(at_attention);
  feed_forward(at_feed_forward);
  return true;
}

/// Device bytes of AllocatePass.
std::size_t PassBytes(std::size_t t, const Config& c, bool mtp) {
  PassBuffers b;
  std::size_t bytes = 0;
  AllocatePass(b, t, c, mtp, [&bytes]<typename T>(T**, std::size_t count) {
    bytes += std::max<std::size_t>(count, 1) * sizeof(T);
    return true;
  });
  return bytes;
}

}  // namespace

// --------------------------------------------------------------------- Model

/// The model's pass buffers: one pass of more than kMaxPassTokens tokens at
/// a time holds them (Session::AppendPasses), its session's own swapped out.
struct Model::PassScratch {
  std::mutex mutex;
  PassBuffers buffers;
  /// The private state of AppendThrough's checkpoints, [kMaxPassCheckpoints]
  /// of: each GDP block's conv window and state, the logits and (MTP) the
  /// final-normed hidden of the boundary's last token.
  struct Checkpoints {
    std::uint16_t* conv{nullptr};    ///< [gdp][kGdpConv - 1][kGdpChannels]
    float* state{nullptr};           ///< [gdp][kGdpStateFloats]
    float* logits{nullptr};          ///< [vocab]
    std::uint16_t* hidden{nullptr};  ///< [hidden], with the MTP module
  } checkpoints;
  std::vector<void*> allocations;
  std::size_t bytes{0};

  ~PassScratch() {
    for (void* p : allocations)
      static_cast<void>(hipFree(p));
  }
};

Model::~Model() = default;

std::size_t Model::ResidentBytes() const noexcept {
  return (device_ ? device_->ResidentBytes() : 0) +
         (vision_ ? vision_->ResidentBytes() : 0) +
         (pass_scratch_ ? pass_scratch_->bytes : 0);
}

std::size_t Model::CheckpointBytes() const noexcept {
  const std::size_t gdp = config_.Count(MixerKind::kGdp);
  return gdp * (rocm::kGdpStateFloats * sizeof(float) +
                (rocm::kGdpConv - 1) * rocm::kGdpChannels * 2) +
         config_.vocab_size * sizeof(float) +
         (options_.mtp_drafts > 0 ? config_.hidden_size * 2 : 0);
}

bool Model::HeadScreened() const noexcept {
  return device_ && device_->head_screen().rows != 0;
}

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error) {
  std::shared_ptr<Model> m(new Model());
  m->options_ = options;
  // A GGUF trunk with the MTP and vision files beside it, opened only when
  // used (spec gguf.md 1); its metadata is the config.
  const GgufModel* gguf = nullptr;
  if (IsGgufPath(model_path)) {
    GgufFiles files = FindGgufSidecars(model_path);
    if (!options.mmproj.empty())
      files.mmproj = options.mmproj;
    if (!options.vision)
      files.mmproj.clear();
    if (options.mtp_drafts == 0)
      files.mtp.clear();
    if (options.vision && files.mmproj.empty()) {
      SetError(error,
               "no vision file (mmproj-*.gguf) beside " +
                   std::filesystem::path(model_path).filename().string());
      return nullptr;
    }
    if (options.mtp_drafts > 0 && files.mtp.empty()) {
      SetError(error,
               "no MTP file (mtp-*.gguf) beside " +
                   std::filesystem::path(model_path).filename().string());
      return nullptr;
    }
    auto opened = GgufModel::Open(files, error);
    if (!opened)
      return nullptr;
    m->config_ = opened->config();
    gguf = opened.get();
    m->source_ = std::move(opened);
  } else {
    auto config = LoadConfig(model_path, error);
    if (!config)
      return nullptr;
    m->config_ = std::move(*config);
  }
  if (options.index_top_k != 0) {
    m->config_.dsa.top_k = options.index_top_k;
    m->config_.mtp.dsa.top_k = options.index_top_k;
  }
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
  if (gguf == nullptr) {
    m->source_ = OpenConsolidatedCheckpoint(model_path, error);
    if (!m->source_)
      return nullptr;
  }
  auto weights = gguf != nullptr ? gguf->Bind(error)
                                 : BindCheckpoint(*m->source_, c, error);
  if (!weights)
    return nullptr;
  if (options.mtp_drafts >= kMaxPassTokens) {
    SetError(error, "at most " + std::to_string(kMaxPassTokens - 1) +
                        " MTP drafts per round");
    return nullptr;
  }
  m->device_ = rocm::DeviceModel::Upload(*weights, *m->source_, c,
                                         options.mtp_drafts > 0,
                                         options.bf16_weights, error);
  if (!m->device_)
    return nullptr;
  {
    auto scratch = std::make_unique<PassScratch>();
    const auto allocate = [&scratch]<typename T>(T** p, std::size_t count) {
      void* raw = nullptr;
      if (hip::AllocateDevice(
              &raw, std::max<std::size_t>(count, 1) * sizeof(T)) != hipSuccess)
        return false;
      scratch->allocations.push_back(raw);
      *p = static_cast<T*>(raw);
      return true;
    };
    const bool mtp = options.mtp_drafts > 0;
    const std::size_t gdp = c.Count(MixerKind::kGdp);
    const std::size_t n = kMaxPassCheckpoints;
    PassScratch::Checkpoints& cp = scratch->checkpoints;
    scratch->bytes =
        PassBytes(kMaxPrefillPassTokens, c, mtp) + n * m->CheckpointBytes();
    if (!AllocatePass(scratch->buffers, kMaxPrefillPassTokens, c, mtp,
                      allocate) ||
        !allocate(&cp.conv,
                  n * gdp * (rocm::kGdpConv - 1) * rocm::kGdpChannels) ||
        !allocate(&cp.state, n * gdp * rocm::kGdpStateFloats) ||
        !allocate(&cp.logits, n * c.vocab_size) ||
        (mtp && !allocate(&cp.hidden, n * c.hidden_size))) {
      SetError(error, "could not allocate the prefill pass buffers");
      return nullptr;
    }
    m->pass_scratch_ = std::move(scratch);
  }
  if (options.vision) {
    const auto vision = gguf != nullptr ? gguf->BindVision(error)
                                        : BindVision(*m->source_, c, error);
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
rocm::ProductScratch ProductScratchSize(const rocm::DeviceModel& dm) {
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
    if (w.rows > 0)
      add(rocm::FormatOf(w), w.rows, w.cols, 1, 1);
    if constexpr (std::is_same_v<std::decay_t<decltype(w)>, rocm::DenseMatrix>)
      if (rocm::ColumnProduct(w))
        size.partial_floats =
            std::max(size.partial_floats, rocm::ColumnPartialFloats(w.rows));
  };
  const auto attention = [&](const rocm::DeviceAttention& a) {
    dense(a.qkv);
    dense(a.wo);
    dense(a.index_q);
    dense(a.index_kw);
  };
  const auto moe = [&](const rocm::DeviceMoe& m) {
    dense(m.gate);
    dense(m.down);
    dense(m.up);
    dense(m.shared_w1);
    dense(m.shared_w2);
  };
  if (const rocm::DeviceMtp* mtp = dm.mtp()) {
    dense(mtp->linear);
    dense(mtp->draft_head);
    attention(mtp->attention);
    moe(mtp->moe);
  }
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
  }
  return size;
}

}  // namespace

std::size_t AttentionQueryChunk(std::uint32_t max_context,
                                std::uint32_t top_k) {
  const std::size_t per_query =
      sizeof(float) *
          (rocm::kIndexQueryFloats + static_cast<std::size_t>(max_context) +
           static_cast<std::size_t>(
               rocm::AttentionChunks(static_cast<int>(top_k))) *
               rocm::kAttnPartialFloats) +
      sizeof(std::int32_t) * top_k;
  const std::size_t fit = kAttentionScratchBytes / per_query / 32 * 32;
  return std::clamp<std::size_t>(fit, 32, 256);
}

std::size_t Model::SessionBytes(std::uint32_t max_context) const {
  const Config& c = config_;
  const std::size_t q = AttentionQueryChunk(max_context, c.dsa.top_k);
  const std::size_t h = c.hidden_size;
  const std::size_t ctx = max_context;
  // As CreateSession allocates them: its own pass buffers for decode passes,
  // the frontier's readout, the traces, the attention's query chunk and the
  // frontier's logits.
  std::size_t bytes = PassBytes(kMaxPassTokens, c, options_.mtp_drafts > 0);
  std::size_t bf16 = h + c.blocks.size() * kMaxPassTokens * 3 * h;
  std::size_t f32 = q * (rocm::kIndexQueryFloats + ctx +
                         static_cast<std::size_t>(rocm::AttentionChunks(
                             static_cast<int>(c.dsa.top_k))) *
                             rocm::kAttnPartialFloats) +
                    c.vocab_size;
  std::size_t i32 = q * c.dsa.top_k;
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
    const auto scratch = ProductScratchSize(*device_);
    f32 += scratch.partial_floats;
    i32 += scratch.counter_count;
  }
  if (const std::size_t drafts = options_.mtp_drafts; drafts > 0) {
    // As CreateSession allocates them: the MTP caches, the verify logits,
    // the GDP snapshots (verify passes of up to kMaxPassTokens tokens) and
    // the draft rows.
    std::size_t gdp = 0;
    for (const Block& b : c.blocks)
      gdp += b.mixer == MixerKind::kGdp;
    bytes += ctx * (rocm::kKvRowBytes + rocm::kIndexDim);
    f32 += ctx * (rocm::kKvRowScales + 1);
    bf16 +=
        2 * h + gdp * kGdpSnapshots * (rocm::kGdpConv - 1) * rocm::kGdpChannels;
    f32 += kMaxPassTokens * c.vocab_size + c.vocab_size + drafts +
           gdp * kGdpSnapshots * rocm::kGdpStateFloats;
    i32 += drafts + 1;
    const rocm::DeviceMtp* mtp = device_ ? device_->mtp() : nullptr;
    if (mtp != nullptr && mtp->draft_signs.rows != 0) {
      const auto list =
          static_cast<std::size_t>(rocm::ShortlistRows(mtp->draft_signs.rows));
      i32 += list;
      f32 += list;
    }
  }
  if (HeadScreened())
    bytes += rocm::ScreenScratchBytes(static_cast<int>(c.vocab_size)) +
             kMaxPassTokens * sizeof(std::uint64_t);
  return bytes + 2 * bf16 + 4 * f32 + 4 * i32;
}

// ------------------------------------------------------------------- Session

/// PassBuffers: the session's own, or a wide pass's borrowed ones
/// (Session::AppendPasses).
struct Session::State : PassBuffers {
  hipStream_t stream{nullptr};
  std::vector<void*> allocations;

  float* index_query{nullptr};
  float* scores{nullptr};
  std::int32_t* selection{nullptr};
  float* attn_partials{nullptr};
  std::uint16_t* h_out{nullptr};
  float* logits{nullptr};
  std::uint16_t* trace{nullptr};
  rocm::ProductScratch scratch;

  std::vector<std::uint16_t*> conv_states;   ///< Per GDP block.
  std::vector<float*> gdp_states;            ///< Per GDP block.
  std::vector<rocm::AttentionCache> caches;  ///< Per attention block.
  std::size_t conv_bytes{0};
  std::size_t gdp_state_bytes{0};

  // With the MTP module (Model::MtpDrafts() > 0).
  std::size_t drafts{0};
  rocm::AttentionCache mtp_cache;
  float* verify_logits{nullptr};  ///< [kMaxPassTokens][vocab]
  /// Per GDP block [kMaxPassTokens - 1][...]: the states after each
  /// verified token but the last.
  std::uint16_t* conv_snapshots{nullptr};
  float* state_snapshots{nullptr};
  std::int32_t* draft_tokens{nullptr};  ///< [drafts + 1]: anchor, drafts
  std::uint16_t* mtp_out{nullptr};      ///< [hidden]: a draft row's output
  std::uint16_t* mtp_residual{nullptr};
  float* mtp_logits{nullptr};   ///< [vocab]
  float* draft_probs{nullptr};  ///< [drafts]: each draft's MTP probability
  /// The draft head's shortlist (rocm::ShortlistDraft): token ids, logits.
  std::int32_t* shortlist{nullptr};
  float* shortlist_logits{nullptr};

  // With the head's screen (Model::HeadScreened()).
  std::byte* screen_scratch{nullptr};
  std::uint64_t* screen_argmax{nullptr};  ///< [kMaxPassTokens] keys
  std::uint64_t* argmax_host{nullptr};    ///< pinned copy of screen_argmax

  [[nodiscard]] std::size_t ConvWindow() const {
    return static_cast<std::size_t>(rocm::kGdpConv - 1) * rocm::kGdpChannels;
  }

  ~State() {
    if (stream != nullptr)
      static_cast<void>(hipStreamDestroy(stream));
    for (void* p : allocations)
      static_cast<void>(hipFree(p));
    if (argmax_host != nullptr)
      static_cast<void>(hipHostFree(argmax_host));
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
  const std::size_t q = AttentionQueryChunk(max_context, c.dsa.top_k);
  const std::size_t h = c.hidden_size;
  const std::size_t ctx = max_context;
  bool ok =
      hipStreamCreateWithFlags(&st.stream, hipStreamNonBlocking) == hipSuccess;
  ok = ok &&
       AllocatePass(st, kMaxPassTokens, c, options_.mtp_drafts > 0,
                    [&st](auto** p, std::size_t count) {
                      return st.Allocate(p, count);
                    }) &&
       st.Allocate(&st.index_query, q * rocm::kIndexQueryFloats) &&
       st.Allocate(&st.scores, q * ctx) &&
       st.Allocate(&st.selection, q * c.dsa.top_k) &&
       st.Allocate(&st.attn_partials,
                   q * rocm::AttentionChunks(static_cast<int>(c.dsa.top_k)) *
                       rocm::kAttnPartialFloats) &&
       st.Allocate(&st.h_out, h) && st.Allocate(&st.logits, c.vocab_size) &&
       st.Allocate(&st.trace, c.blocks.size() * kMaxPassTokens * 3 * h);
  st.scratch = ProductScratchSize(*device_);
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
  if (ok && options_.mtp_drafts > 0) {
    st.drafts = options_.mtp_drafts;
    const std::size_t gdp = st.conv_states.size();
    ok = st.Allocate(&st.mtp_cache.kv, ctx * rocm::kKvRowBytes) &&
         st.Allocate(&st.mtp_cache.kv_scales, ctx * rocm::kKvRowScales) &&
         st.Allocate(&st.mtp_cache.index, ctx * rocm::kIndexDim) &&
         st.Allocate(&st.mtp_cache.index_scales, ctx) &&
         st.Allocate(&st.verify_logits, kMaxPassTokens * c.vocab_size) &&
         st.Allocate(&st.conv_snapshots,
                     gdp * kGdpSnapshots * st.ConvWindow()) &&
         st.Allocate(&st.state_snapshots,
                     gdp * kGdpSnapshots * rocm::kGdpStateFloats) &&
         st.Allocate(&st.draft_tokens, st.drafts + 1) &&
         st.Allocate(&st.mtp_out, h) && st.Allocate(&st.mtp_residual, h) &&
         st.Allocate(&st.mtp_logits, c.vocab_size) &&
         st.Allocate(&st.draft_probs, st.drafts);
    const rocm::DeviceMtp* mtp = device_->mtp();
    if (ok && mtp != nullptr && mtp->draft_signs.rows != 0) {
      const auto list =
          static_cast<std::size_t>(rocm::ShortlistRows(mtp->draft_signs.rows));
      ok = st.Allocate(&st.shortlist, list) &&
           st.Allocate(&st.shortlist_logits, list);
    }
  }
  if (ok && HeadScreened()) {
    void* host = nullptr;
    ok =
        st.Allocate(&st.screen_scratch,
                    rocm::ScreenScratchBytes(static_cast<int>(c.vocab_size))) &&
        st.Allocate(&st.screen_argmax, kMaxPassTokens) &&
        hipHostMalloc(&host, kMaxPassTokens * sizeof(std::uint64_t)) ==
            hipSuccess;
    st.argmax_host = static_cast<std::uint64_t*>(host);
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
  verify_tokens_ = 0;
  frontier_screened_ = false;
  verify_screened_ = false;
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

bool Session::ReadLogits(std::span<float> logits, std::string* error,
                         bool screened) {
  const Config& c = model_->config_;
  if (logits.size() != c.vocab_size)
    return SetError(error, "logits must hold one vocabulary row");
  if (!coherent_ || position_ == 0)
    return SetError(error, "the session has no frontier");
  if (!screened && !CompleteLogits(error))
    return false;
  if (hipMemcpy(logits.data(), state_->logits, logits.size_bytes(),
                hipMemcpyDeviceToHost) != hipSuccess)
    return SetError(error, "could not read the logits");
  return true;
}

bool Session::CompleteLogits(std::string* error) {
  // An exposed checkpoint's logits are the whole head's.
  if (!frontier_screened_ || capture_ >= 0)
    return true;
  if (!coherent_ || position_ == 0)
    return SetError(error, "the session has no frontier");
  State& st = *state_;
  const rocm::DeviceModel& dm = *model_->device_;
  // The frontier's final-normed readout: the MTP's hidden row 0, or the
  // head input of the last pass without the MTP module.
  const ProductArgs args{
      .x = st.drafts > 0 ? st.hidden : st.h_out,
      .x_stride = static_cast<int>(model_->config_.hidden_size),
      .rows = 1,
      .out = st.logits,
      .out_stride = dm.output().rows,
      .kind = ProductOut::kF32};
  hipError_t e = rocm::Product(dm.output(), args, st.scratch, st.stream);
  if (e == hipSuccess)
    e = hipStreamSynchronize(st.stream);
  if (e != hipSuccess) {
    coherent_ = false;
    return SetError(error, std::string("could not complete the logits: ") +
                               hipGetErrorString(e));
  }
  frontier_screened_ = false;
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
  // AppendThrough's checkpoint `capture_`: its own copies of the private
  // state.
  if (capture_ >= 0) {
    const Model::PassScratch::Checkpoints& cp =
        model_->pass_scratch_->checkpoints;
    const auto i = static_cast<std::size_t>(capture_);
    const std::size_t blocks = st.gdp_states.size();
    switch (tensor) {
      case ContinuationTensor::kLogits:
        return cp.logits + i * model_->config_.vocab_size;
      case ContinuationTensor::kConv:
        return cp.conv +
               (i * blocks + gdp()) * (rocm::kGdpConv - 1) * rocm::kGdpChannels;
      case ContinuationTensor::kGdpState:
        return cp.state + (i * blocks + gdp()) * rocm::kGdpStateFloats;
      case ContinuationTensor::kMtpHidden:
        if (st.drafts == 0 || layer != 0)
          throw std::out_of_range("the session has no MTP state");
        return cp.hidden + i * model_->config_.hidden_size;
      default:
        break;
    }
  }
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
    case ContinuationTensor::kMtpKv:
    case ContinuationTensor::kMtpKvScales:
    case ContinuationTensor::kMtpIndex:
    case ContinuationTensor::kMtpIndexScales:
    case ContinuationTensor::kMtpHidden:
      if (st.drafts == 0 || layer != 0)
        throw std::out_of_range("the session has no MTP state");
      switch (tensor) {
        case ContinuationTensor::kMtpKv:
          return st.mtp_cache.kv;
        case ContinuationTensor::kMtpKvScales:
          return st.mtp_cache.kv_scales;
        case ContinuationTensor::kMtpIndex:
          return st.mtp_cache.index;
        case ContinuationTensor::kMtpIndexScales:
          return st.mtp_cache.index_scales;
        default:
          return st.hidden;
      }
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
  return AppendPasses(tokens, logits, inputs, false, false, error);
}

bool Session::Prefill(std::span<const std::int32_t> tokens,
                      std::span<float> logits,
                      std::span<const InputRows> inputs, std::string* error) {
  return AppendPasses(tokens, logits, inputs, false, true, error);
}

bool Session::AppendGreedy(std::span<const std::int32_t> tokens,
                           std::string* error) {
  return AppendPasses(tokens, {}, {}, true, false, error);
}

bool Session::AppendThrough(std::span<const std::int32_t> tokens,
                            std::span<const InputRows> inputs,
                            std::span<const std::size_t> boundaries,
                            const std::function<void(std::size_t)>& consume,
                            std::string* error) {
  if (!consume)
    return SetError(error, "in-pass checkpoints need a consumer");
  if (trace_)
    return SetError(error, "a traced session takes no in-pass checkpoints");
  if (tokens.size() <= kMaxPassTokens || tokens.size() > kMaxPrefillPassTokens)
    return SetError(error, "in-pass checkpoints need one prefill pass");
  if (boundaries.empty() || boundaries.size() > kMaxPassCheckpoints)
    return SetError(error, "too many in-pass checkpoints");
  std::vector<int> captures;
  for (std::size_t i = 0; i < boundaries.size(); ++i) {
    const std::size_t b = boundaries[i];
    if (b <= position_ || b >= position_ + tokens.size() ||
        (i > 0 && b <= boundaries[i - 1]))
      return SetError(error, "invalid in-pass checkpoint boundary");
    captures.push_back(static_cast<int>(b - position_));
  }
  return AppendPasses(tokens, {}, inputs, false, true, error, captures,
                      boundaries, &consume);
}

bool Session::AppendPasses(std::span<const std::int32_t> tokens,
                           std::span<float> logits,
                           std::span<const InputRows> inputs, bool screen,
                           bool prompt, std::string* error,
                           std::span<const int> captures,
                           std::span<const std::size_t> boundaries,
                           const std::function<void(std::size_t)>* consume) {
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
  if (verify_tokens_ != 0)
    return SetError(error, "a verify pass awaits its Keep");
  WriteHooks(position_, position_ + static_cast<std::uint32_t>(tokens.size()));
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
    // A pass of more tokens than the session's own buffers hold runs in the
    // model's, with the frontier's MTP readout copied in and out. The yield
    // inside it runs other sessions' decode passes, in their own buffers; a
    // wide pass there would find these taken.
    Model::PassScratch& wide = *model_->pass_scratch_;
    std::unique_lock<std::mutex> lock;
    if (n > kMaxPassTokens) {
      lock = std::unique_lock(wide.mutex, std::try_to_lock);
      if (!lock.owns_lock())
        return SetError(error, "another prefill pass holds the pass buffers");
    }
    struct Borrow {
      State& st;
      PassBuffers& other;
      bool active;
      Borrow(State& s, PassBuffers& o, bool on) : st(s), other(o), active(on) {
        if (active)
          std::swap(static_cast<PassBuffers&>(st), other);
      }
      ~Borrow() {
        if (!active)
          return;
        // Nothing of the pass may still use the buffers the next one takes.
        static_cast<void>(hipStreamSynchronize(st.stream));
        std::swap(static_cast<PassBuffers&>(st), other);
      }
    };
    {
      Borrow borrow(*state_, wide.buffers, lock.owns_lock());
      const std::size_t readout_bytes = c.hidden_size * sizeof(std::uint16_t);
      const bool carry = borrow.active && state_->hidden != nullptr;
      if (carry && hipMemcpyAsync(state_->hidden, wide.buffers.hidden,
                                  readout_bytes, hipMemcpyDeviceToDevice,
                                  state_->stream) != hipSuccess) {
        coherent_ = false;
        return SetError(error, "could not copy the frontier's readout");
      }
      // The last pass leaves the frontier's logits on the device. After a
      // failure, or an exception from the yield, some blocks or passes may
      // have run: the state no longer matches a position.
      bool ran = false;
      try {
        ran = RunPass(tokens.subspan(i, n), pass_inputs, i + n == tokens.size(),
                      false, false, screen, prompt, error, captures);
      } catch (...) {
        coherent_ = false;
        throw;
      }
      if (!ran) {
        coherent_ = false;
        return false;
      }
      if (carry && (hipMemcpyAsync(wide.buffers.hidden, state_->hidden,
                                   readout_bytes, hipMemcpyDeviceToDevice,
                                   state_->stream) != hipSuccess ||
                    hipStreamSynchronize(state_->stream) != hipSuccess)) {
        coherent_ = false;
        return SetError(error, "could not copy the frontier's readout");
      }
    }
    if (consume != nullptr) {
      // AppendThrough's checkpoints, exposed in turn while the pass buffers
      // that hold them stay locked.
      struct Expose {
        Session& session;
        ~Expose() { session.capture_ = -1; }
      } expose{*this};
      for (std::size_t k = 0; k < boundaries.size(); ++k) {
        capture_ = static_cast<int>(k);
        capture_position_ = static_cast<std::uint32_t>(boundaries[k]);
        (*consume)(k);
      }
    }
  }
  if (!logits.empty() &&
      hipMemcpy(logits.data(), state_->logits, logits.size_bytes(),
                hipMemcpyDeviceToHost) != hipSuccess)
    return SetError(error, "could not read the logits");
  return true;
}

void Session::WriteHooks(std::uint32_t first, std::uint32_t end) {
  if (hooks_ == nullptr)
    return;
  hooks_->BeforeWrite(first, end);
  // MTP row i holds the input of token i + 1.
  if (state_->drafts > 0 && end > 1)
    hooks_->BeforeWriteMtp(first > 0 ? first - 1 : 0, end - 1);
}

bool Session::RunPass(std::span<const std::int32_t> tokens,
                      std::span<const InputRows> inputs, bool want_logits,
                      bool all_logits, bool snapshots, bool screen, bool prompt,
                      std::string* error, std::span<const int> captures) {
  State& st = *state_;
  const rocm::DeviceModel& dm = *model_->device_;
  const Config& c = model_->config_;
  const hipStream_t s = st.stream;
  const int t = static_cast<int>(tokens.size());
  const int h = static_cast<int>(c.hidden_size);
  const float eps = c.norm_eps;
  const int slots = static_cast<int>(c.moe.experts_per_token);
  const int latent = static_cast<int>(c.moe.latent_size);
  // A prefill pass: every product on the matrix cores, whose outputs do not
  // depend on the number of rows (gemm.hpp), and the prefill attention and
  // GDP recurrence, which run token by token.
  const bool prefill = prompt || static_cast<std::size_t>(t) > kMaxPassTokens;
  hipError_t e = hipMemcpyAsync(st.tokens, tokens.data(), tokens.size_bytes(),
                                hipMemcpyHostToDevice, s);
  auto check = [&](hipError_t status) {
    if (e == hipSuccess)
      e = status;
  };
  auto product = [&](const auto& w, const std::uint16_t* x, int x_stride,
                     void* out, int out_stride, ProductOut kind, int rows,
                     bool cores) {
    const ProductArgs args{.x = x,
                           .x_stride = x_stride,
                           .rows = rows,
                           .out = out,
                           .out_stride = out_stride,
                           .kind = kind,
                           .prefill = cores};
    check(rocm::Product(w, args, st.scratch, s));
  };
  // The trunk's products, and the output head's (the logits of single rows
  // in every kind of pass: the GEMVs, unless a verify pass has more).
  auto trunk = [&](const auto& w, const std::uint16_t* x, int x_stride,
                   void* out, int out_stride, ProductOut kind, int rows) {
    product(w, x, x_stride, out, out_stride, kind, rows, prefill);
  };
  auto output = [&](const std::uint16_t* x, float* logits, int rows) {
    product(dm.output(), x, h, logits, dm.output().rows, ProductOut::kF32, rows,
            false);
  };

  check(rocm::EmbedStreams(dm.embeddings(), st.tokens, st.streams, t, s));
  for (const InputRows& in : inputs)
    check(rocm::ReplaceStreamRows(
        in.rows, st.streams + static_cast<std::size_t>(in.position) * 3 * h,
        static_cast<int>(in.count), h, s));
  const std::vector<bool> yield_after = YieldPoints(tokens.size());
  // In-pass checkpoints (AppendThrough): their private state goes to the
  // model's checkpoint buffers.
  const Model::PassScratch::Checkpoints* cp =
      captures.empty() ? nullptr : &model_->pass_scratch_->checkpoints;
  const std::size_t gdp_blocks = st.gdp_states.size();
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
      trunk(b.gdp.in, st.x_mix, h, st.gdp_proj, rocm::kGdpProj,
            ProductOut::kBf16, t);
      const rocm::GdpArgs g{
          .proj = st.gdp_proj,
          .conv_weight = b.gdp.conv,
          .conv_state = st.conv_states[gdp_index],
          .conv_out = st.gdp_conv,
          .a = b.gdp.a,
          .dt_bias = b.gdp.dt_bias,
          .o_norm = b.gdp.o_norm,
          .state = st.gdp_states[gdp_index],
          .out = st.gdp_norm,
          .prep = st.gdp_prep,
          .conv_snapshots = snapshots ? st.conv_snapshots + gdp_index *
                                                                kGdpSnapshots *
                                                                st.ConvWindow()
                                      : nullptr,
          .state_snapshots =
              snapshots ? st.state_snapshots +
                              gdp_index * kGdpSnapshots * rocm::kGdpStateFloats
                        : nullptr,
          .tokens = t,
          .prefill = prefill};
      rocm::GdpArgs gc = g;
      gc.captures.count = static_cast<int>(captures.size());
      for (std::size_t k = 0; k < captures.size(); ++k) {
        const std::size_t at = k * gdp_blocks + gdp_index;
        gc.captures.rows[k] = captures[k];
        gc.captures.conv[k] =
            cp->conv + at * (rocm::kGdpConv - 1) * rocm::kGdpChannels;
        gc.captures.state[k] = cp->state + at * rocm::kGdpStateFloats;
      }
      check(rocm::GdpConv(gc, s));
      check(rocm::GdpRecurrence(gc, s));
      trunk(b.gdp.out, st.gdp_norm, rocm::kGdpOut, st.u, h, ProductOut::kBf16,
            t);
      ++gdp_index;
    } else {
      const rocm::DeviceAttention& a = b.attention;
      trunk(a.qkv, st.x_mix, h, st.qkv, rocm::kAttnQkv, ProductOut::kBf16, t);
      trunk(a.index_kw, st.x_mix, h, st.index_kw,
            rocm::kIndexDim + rocm::kIndexHeads, ProductOut::kBf16, t);
      check(rocm::LayerNorm(st.x_mix, a.q_norm_w, a.q_norm_b, st.index_u, t, h,
                            c.dsa.norm_eps, s));
      trunk(a.index_q, st.index_u, h, st.index_q,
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
          .out = st.attn_out,
          .prefill = prefill};
      check(rocm::AttentionAppend(args, s));
      // The queries in chunks: every key of the pass is in the cache, and a
      // query sees those up to its own position.
      const int query_chunk =
          static_cast<int>(AttentionQueryChunk(max_context_, c.dsa.top_k));
      for (int first = 0; first < t; first += query_chunk) {
        const auto f = static_cast<std::size_t>(first);
        rocm::AttentionArgs part = args;
        part.position = args.position + first;
        part.tokens = std::min(t - first, query_chunk);
        part.qkv = st.qkv + f * rocm::kAttnQkv;
        part.index_kw = st.index_kw + f * (rocm::kIndexDim + rocm::kIndexHeads);
        part.index_q = st.index_q + f * rocm::kIndexHeads * rocm::kIndexDim;
        part.out = st.attn_out + f * rocm::kAttnHeads * rocm::kAttnDim;
        check(rocm::AttentionSelect(part, s));
        check(rocm::AttentionRows(part, s));
      }
      trunk(a.wo, st.attn_out, rocm::kAttnHeads * rocm::kAttnDim, st.u, h,
            ProductOut::kBf16, t);
      ++attn_index;
    }
    check(rocm::WriteStreams(st.streams, st.u, nullptr, b.mixer, t, h, s));
    if (b.block.ffn != FfnKind::kNone) {
      check(
          rocm::ReadNorm(st.streams, b.ffn, b.ffn_norm, st.x_f, t, h, eps, s));
      if (b.block.ffn == FfnKind::kDense) {
        const int width = b.dense_w1.rows;
        trunk(b.dense_w1, st.x_f, h, st.ffn_hidden, width,
              ProductOut::kBf16ClampedRelu2, t);
        trunk(b.dense_w2, st.ffn_hidden, width, st.u, h, ProductOut::kBf16, t);
        check(rocm::WriteStreams(st.streams, st.u, nullptr, b.ffn, t, h, s));
      } else {
        const rocm::DeviceMoe& m = b.moe;
        trunk(m.gate, st.x_sc, h, st.router_logits, m.gate.rows,
              ProductOut::kF32, t);
        check(rocm::RouterTopK(st.router_logits, m.bias, m.gate.rows, slots,
                               c.moe.routed_scale, st.ids, st.gates, t, s));
        trunk(m.down, st.x_sc, h, st.latent, latent, ProductOut::kBf16, t);
        const rocm::ExpertArgs ea{.latent = st.latent,
                                  .ids = st.ids,
                                  .gates = st.gates,
                                  .hidden = st.expert_hidden,
                                  .out = st.expert_out,
                                  .tokens = t,
                                  .slots = slots,
                                  .prefill = prefill};
        check(rocm::ExpertProductsWmma(m.w1, m.w2, ea, st.groups, s));
        check(
            rocm::SumSlots(st.expert_out, slots, latent, st.latent_sum, t, s));
        check(rocm::RmsNormB(st.latent_sum, m.latent_norm, st.latent_normed, t,
                             latent, eps, s));
        trunk(m.up, st.latent_normed, latent, st.u, h, ProductOut::kBf16, t);
        const int width = m.shared_w1.rows;
        trunk(m.shared_w1, st.x_f, h, st.ffn_hidden, width,
              ProductOut::kBf16ClampedRelu2, t);
        trunk(m.shared_w2, st.ffn_hidden, width, st.u2, h, ProductOut::kBf16,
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
  // The screened head (rocm::ScreenedHead) for greedy passes; its rows'
  // argmax keys come back with the pass.
  const int head_rows = all_logits ? t : 1;
  const bool screened = screen && want_logits && st.screen_scratch != nullptr &&
                        head_rows <= rocm::kScreenTokens;
  auto head = [&](const std::uint16_t* x, float* logits) {
    if (!screened) {
      output(x, logits, head_rows);
      return;
    }
    check(rocm::ScreenedHead(dm.output(), dm.head_screen(), x, h, head_rows,
                             logits, st.screen_scratch, st.screen_argmax, s));
    check(hipMemcpyAsync(
        st.argmax_host, st.screen_argmax,
        static_cast<std::size_t>(head_rows) * sizeof(std::uint64_t),
        hipMemcpyDeviceToHost, s));
  };
  // The checkpoints' logits (and hidden) from their last token's row, as
  // the unscreened head of a pass ending there; before the frontier's, which
  // keeps st.h_out.
  const auto checkpoint_logits = [&](std::size_t k) {
    return cp->logits + k * std::size_t{c.vocab_size};
  };
  if (st.drafts == 0) {
    for (std::size_t k = 0; k < captures.size(); ++k) {
      const auto last = static_cast<std::size_t>(captures[k] - 1);
      check(rocm::ReadNorm(st.streams + last * 3 * h, dm.readout(),
                           dm.final_norm(), st.h_out, 1, h, eps, s));
      output(st.h_out, checkpoint_logits(k), 1);
    }
    if (want_logits) {
      check(rocm::ReadNorm(st.streams + static_cast<std::size_t>(t - 1) * 3 * h,
                           dm.readout(), dm.final_norm(), st.h_out, 1, h, eps,
                           s));
      head(st.h_out, st.logits);
    }
  } else {
    // Every token's final-normed readout: the MTP's hidden inputs (rows
    // 1 .. t after the frontier's in row 0).
    std::uint16_t* readouts = st.hidden + h;
    check(rocm::ReadNorm(st.streams, dm.readout(), dm.final_norm(), readouts, t,
                         h, eps, s));
    for (std::size_t k = 0; k < captures.size(); ++k) {
      const std::uint16_t* row =
          readouts + static_cast<std::size_t>(captures[k] - 1) * h;
      output(row, checkpoint_logits(k), 1);
      check(hipMemcpyAsync(cp->hidden + k * static_cast<std::size_t>(h), row,
                           static_cast<std::size_t>(h) * 2,
                           hipMemcpyDeviceToDevice, s));
    }
    if (all_logits)
      head(readouts, st.verify_logits);
    else if (want_logits)
      head(readouts + static_cast<std::size_t>(t - 1) * h, st.logits);
    // MTP rows position - 1 .. position + t - 2 from (hidden, next token):
    // the first token of a sequence has no row.
    const int first = position_ == 0 ? 1 : 0;
    std::vector<InputRows> shifted;
    for (const InputRows& in : inputs) {
      const int lo = std::max<int>(static_cast<int>(in.position), first);
      const int hi = static_cast<int>(in.position + in.count);
      if (lo < hi)
        shifted.push_back(
            {.position = static_cast<std::uint32_t>(lo - first),
             .count = static_cast<std::uint32_t>(hi - lo),
             .rows = in.rows + static_cast<std::size_t>(lo - in.position) * h});
    }
    if (t > first && e == hipSuccess)
      check(MtpRows(st.tokens + first,
                    st.hidden + static_cast<std::size_t>(first) * h, t - first,
                    static_cast<int>(position_) - 1 + first, shifted, nullptr,
                    nullptr, false, prefill));
    check(hipMemcpyAsync(st.hidden, st.hidden + static_cast<std::size_t>(t) * h,
                         static_cast<std::size_t>(h) * 2,
                         hipMemcpyDeviceToDevice, s));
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
  if (all_logits) {
    verify_screened_ = screened;
    for (int i = 0; screened && i < t; ++i)
      verify_argmax_[i] = rocm::ArgmaxToken(st.argmax_host[i]);
  } else if (want_logits) {
    frontier_screened_ = screened;
    if (screened)
      frontier_argmax_ = rocm::ArgmaxToken(st.argmax_host[0]);
  }
  position_ += static_cast<std::uint32_t>(t);
  return true;
}

hipError_t Session::MtpRows(const std::int32_t* tokens,
                            const std::uint16_t* hiddens, int count, int row,
                            std::span<const InputRows> inputs,
                            std::int32_t* argmax, float* prob, bool full_logits,
                            bool prefill) {
  State& st = *state_;
  const rocm::DeviceModel& dm = *model_->device_;
  const rocm::DeviceMtp& mtp = *dm.mtp();
  const Config& c = model_->config_;
  const hipStream_t s = st.stream;
  const int h = static_cast<int>(c.hidden_size);
  const float eps = c.norm_eps;
  const int slots = static_cast<int>(c.moe.experts_per_token);
  const int latent = static_cast<int>(c.moe.latent_size);
  hipError_t e = hipSuccess;
  auto check = [&](hipError_t status) {
    if (e == hipSuccess)
      e = status;
  };
  // `prefill` for the rows' products; the last row's block below runs as
  // a decode pass's.
  auto product = [&](const auto& w, const std::uint16_t* x, int x_stride,
                     void* out, int out_stride, ProductOut kind, int rows,
                     bool cores = false) {
    const ProductArgs args{.x = x,
                           .x_stride = x_stride,
                           .rows = rows,
                           .out = out,
                           .out_stride = out_stride,
                           .kind = kind,
                           .prefill = cores};
    check(rocm::Product(w, args, st.scratch, s));
  };
  const auto at = [h](std::uint16_t* rows, int r) {
    return rows + static_cast<std::size_t>(r) * h;
  };
  // Spec model.md 9; the pass buffers are free between trunk passes.
  //   cat = [norm_e(embedding of the next token) | norm_h(hidden)]
  //   x = cat W_mtp^T; a_in = attention_norm(x); sc = shortcut_norm(x)
  std::uint16_t* embeds = st.x_f;
  std::uint16_t* cat = st.streams;
  std::uint16_t* x = st.u;
  check(rocm::EmbedRows(dm.embeddings(), tokens, embeds, h, count, s));
  for (const InputRows& in : inputs)
    check(hipMemcpyAsync(at(embeds, static_cast<int>(in.position)), in.rows,
                         static_cast<std::size_t>(in.count) * h * 2,
                         hipMemcpyDeviceToDevice, s));
  check(rocm::RmsNormB(embeds, h, mtp.norm_e, cat, 2 * h, count, h, eps, s));
  check(
      rocm::RmsNormB(hiddens, h, mtp.norm_h, cat + h, 2 * h, count, h, eps, s));
  product(mtp.linear, cat, 2 * h, x, h, ProductOut::kBf16, count, prefill);
  check(rocm::RmsNormB(x, mtp.attention_norm, st.x_mix, count, h, eps, s));
  // Keys and values of every row (the whole qkv product, so that a row's
  // keys do not depend on the pass).
  const rocm::DeviceAttention& a = mtp.attention;
  product(a.qkv, st.x_mix, h, st.qkv, rocm::kAttnQkv, ProductOut::kBf16, count,
          prefill);
  product(a.index_kw, st.x_mix, h, st.index_kw,
          rocm::kIndexDim + rocm::kIndexHeads, ProductOut::kBf16, count,
          prefill);
  const rocm::AttentionArgs args{.qkv = st.qkv,
                                 .index_kw = st.index_kw,
                                 .index_q = st.index_q,
                                 .k_norm_w = a.k_norm_w,
                                 .k_norm_b = a.k_norm_b,
                                 .index_eps = c.mtp.dsa.norm_eps,
                                 .cache = st.mtp_cache,
                                 .position = row,
                                 .tokens = count,
                                 .top_k = static_cast<int>(c.mtp.dsa.top_k),
                                 .index_query = st.index_query,
                                 .scores = st.scores,
                                 .score_stride = static_cast<int>(max_context_),
                                 .selection = st.selection,
                                 .partials = st.attn_partials,
                                 .out = st.attn_out};
  check(rocm::AttentionAppend(args, s));
  if (argmax == nullptr || e != hipSuccess)
    return e;

  // The last row through the whole block.
  const int last = count - 1;
  std::uint16_t* x_last = at(x, last);
  const std::uint16_t* a_in = at(st.x_mix, last);
  check(rocm::RmsNormB(x_last, mtp.shortcut_norm, st.x_sc, 1, h, eps, s));
  check(rocm::LayerNorm(a_in, a.q_norm_w, a.q_norm_b, st.index_u, 1, h,
                        c.mtp.dsa.norm_eps, s));
  product(a.index_q, st.index_u, h, st.index_q,
          rocm::kIndexHeads * rocm::kIndexDim, ProductOut::kBf16, 1);
  rocm::AttentionArgs query = args;
  query.position = row + last;
  query.tokens = 1;
  query.qkv = st.qkv + static_cast<std::size_t>(last) * rocm::kAttnQkv;
  query.index_kw = st.index_kw + static_cast<std::size_t>(last) *
                                     (rocm::kIndexDim + rocm::kIndexHeads);
  check(rocm::AttentionSelect(query, s));
  check(rocm::AttentionRows(query, s));
  // f_in, res = FusedAddRMSNorm(ffn_norm)(attention, x)
  std::uint16_t* attn = st.u2;
  product(a.wo, st.attn_out, rocm::kAttnHeads * rocm::kAttnDim, attn, h,
          ProductOut::kBf16, 1);
  check(rocm::AddRmsNormB(attn, nullptr, x_last, mtp.ffn_norm, st.mtp_residual,
                          st.x_f, 1, h, eps, s));
  // m = RoutedLatent(sc) + SharedExpert(f_in), a BF16 add
  const rocm::DeviceMoe& m = mtp.moe;
  product(m.gate, st.x_sc, h, st.router_logits, m.gate.rows, ProductOut::kF32,
          1);
  check(rocm::RouterTopK(st.router_logits, m.bias, m.gate.rows, slots,
                         c.moe.routed_scale, st.ids, st.gates, 1, s));
  product(m.down, st.x_sc, h, st.latent, latent, ProductOut::kBf16, 1);
  const rocm::ExpertArgs ea{.latent = st.latent,
                            .ids = st.ids,
                            .gates = st.gates,
                            .hidden = st.expert_hidden,
                            .out = st.expert_out,
                            .tokens = 1,
                            .slots = slots};
  check(rocm::ExpertProductsWmma(m.w1, m.w2, ea, st.groups, s));
  check(rocm::SumSlots(st.expert_out, slots, latent, st.latent_sum, 1, s));
  check(rocm::RmsNormB(st.latent_sum, m.latent_norm, st.latent_normed, 1,
                       latent, eps, s));
  std::uint16_t* routed = st.u;
  product(m.up, st.latent_normed, latent, routed, h, ProductOut::kBf16, 1);
  const int width = m.shared_w1.rows;
  product(m.shared_w1, st.x_f, h, st.ffn_hidden, width,
          ProductOut::kBf16ClampedRelu2, 1);
  std::uint16_t* shared = st.u2;
  product(m.shared_w2, st.ffn_hidden, width, shared, h, ProductOut::kBf16, 1);
  // out = FusedAddRMSNorm(mtp_norm)(m, res); logits from the shared head
  // (draft_head): the shortlist the sign copy picks, or the whole head
  // without one.
  check(rocm::AddRmsNormB(routed, shared, st.mtp_residual, mtp.norm, nullptr,
                          st.mtp_out, 1, h, eps, s));
  const int vocab = mtp.draft_head.rows;
  const bool shortlist = mtp.draft_signs.rows != 0;
  if (full_logits || !shortlist)
    product(mtp.draft_head, st.mtp_out, h, st.mtp_logits, vocab,
            ProductOut::kF32, 1);
  if (shortlist)
    check(rocm::ShortlistDraft(mtp.draft_signs, mtp.draft_head, st.mtp_out,
                               st.shortlist, st.shortlist_logits, argmax, prob,
                               s));
  else
    check(rocm::Argmax(st.mtp_logits, 1, vocab, argmax, prob, s));
  return e;
}

bool Session::Draft(std::int32_t anchor, std::span<std::int32_t> drafts,
                    float min_confidence, std::size_t* drafted,
                    std::string* error, std::vector<float>* logits) {
  State& st = *state_;
  const Config& c = model_->config_;
  if (drafted != nullptr)
    *drafted = 0;
  if (st.drafts == 0)
    return SetError(error, "the model was loaded without its MTP module");
  if (!coherent_)
    return SetError(error, "the session is being restored");
  if (verify_tokens_ != 0)
    return SetError(error, "a verify pass awaits its Keep");
  if (position_ == 0)
    return SetError(error, "the session has no frontier");
  if (anchor < 0 || static_cast<std::uint32_t>(anchor) >= c.vocab_size)
    return SetError(error, "token id out of range");
  if (drafts.size() > st.drafts)
    return SetError(error, "too many drafts");
  if (drafts.empty())
    return true;
  const auto count = static_cast<std::uint32_t>(drafts.size());
  // Rows position - 1 .. position + count - 2.
  if (position_ - 1 + count > max_context_)
    return SetError(error, "the session context is full");
  if (hooks_ != nullptr)
    hooks_->BeforeWriteMtp(position_ - 1, position_ - 1 + count);
  const hipStream_t s = st.stream;
  hipError_t e = hipMemcpyAsync(st.draft_tokens, &anchor, sizeof(anchor),
                                hipMemcpyHostToDevice, s);
  if (logits != nullptr)
    logits->resize(std::size_t{count} * c.vocab_size);
  // With a cut, each step waits for its probability before the next.
  const bool cut = min_confidence > 0.0F;
  float confidence = 1.0F;
  std::uint32_t steps = 0;
  while (steps < count && e == hipSuccess) {
    const std::uint32_t j = steps++;
    e = MtpRows(st.draft_tokens + j, j == 0 ? st.hidden : st.mtp_out, 1,
                static_cast<int>(position_ - 1 + j), {},
                st.draft_tokens + j + 1, st.draft_probs + j, logits != nullptr);
    if (logits != nullptr && e == hipSuccess)
      e = hipMemcpyAsync(logits->data() + std::size_t{j} * c.vocab_size,
                         st.mtp_logits, c.vocab_size * sizeof(float),
                         hipMemcpyDeviceToHost, s);
    if (cut && steps < count && e == hipSuccess) {
      float prob = 0.0F;
      e = hipMemcpyAsync(&prob, st.draft_probs + j, sizeof(prob),
                         hipMemcpyDeviceToHost, s);
      if (e == hipSuccess)
        e = hipStreamSynchronize(s);
      confidence *= prob;
      if (confidence < min_confidence)
        break;
    }
  }
  if (e == hipSuccess)
    e = hipMemcpyAsync(drafts.data(), st.draft_tokens + 1,
                       std::size_t{steps} * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost, s);
  if (e == hipSuccess)
    e = hipStreamSynchronize(s);
  if (e != hipSuccess)
    return SetError(error,
                    std::string("draft pass failed: ") + hipGetErrorString(e));
  if (drafted != nullptr)
    *drafted = steps;
  return true;
}

bool Session::Verify(std::span<const std::int32_t> tokens, std::string* error,
                     bool screen) {
  const Config& c = model_->config_;
  State& st = *state_;
  if (st.drafts == 0)
    return SetError(error, "the model was loaded without its MTP module");
  if (!coherent_)
    return SetError(error, "the session is being restored");
  if (verify_tokens_ != 0)
    return SetError(error, "a verify pass awaits its Keep");
  if (position_ == 0)
    return SetError(error, "the session has no frontier");
  if (tokens.empty() || tokens.size() > kMaxPassTokens)
    return SetError(error, "a verify pass takes 1 to " +
                               std::to_string(kMaxPassTokens) + " tokens");
  if (position_ + tokens.size() > max_context_)
    return SetError(error, "the session context is full");
  for (const std::int32_t id : tokens) {
    if (id < 0 || static_cast<std::uint32_t>(id) >= c.vocab_size)
      return SetError(error, "token id out of range");
  }
  WriteHooks(position_, position_ + static_cast<std::uint32_t>(tokens.size()));
  const std::uint32_t start = position_;
  bool ran = false;
  try {
    ran = RunPass(tokens, {}, true, true, true, screen, false, error);
  } catch (...) {
    coherent_ = false;
    throw;
  }
  if (!ran) {
    coherent_ = false;
    return false;
  }
  verify_start_ = start;
  verify_tokens_ = static_cast<std::uint32_t>(tokens.size());
  return true;
}

bool Session::ReadVerifyLogits(std::size_t row, std::span<float> logits,
                               std::string* error) const {
  const State& st = *state_;
  const Config& c = model_->config_;
  if (logits.size() != c.vocab_size)
    return SetError(error, "logits must hold one vocabulary row");
  if (row >= verify_tokens_)
    return SetError(error, "no such verify row");
  if (hipMemcpy(logits.data(), st.verify_logits + row * c.vocab_size,
                logits.size_bytes(), hipMemcpyDeviceToHost) != hipSuccess)
    return SetError(error, "could not read the logits");
  return true;
}

bool Session::Keep(std::size_t kept, std::string* error) {
  State& st = *state_;
  const Config& c = model_->config_;
  if (verify_tokens_ == 0)
    return SetError(error, "no verify pass to keep");
  if (kept == 0 || kept > verify_tokens_)
    return SetError(error, "a verify pass keeps 1 to all of its tokens");
  const hipStream_t s = st.stream;
  const std::size_t h = c.hidden_size;
  hipError_t e = hipSuccess;
  auto check = [&](hipError_t status) {
    if (e == hipSuccess)
      e = status;
  };
  if (kept < verify_tokens_) {
    // The states after the last kept token, and its hidden (RunPass moved
    // the last token's into row 0).
    for (std::size_t g = 0; g < st.gdp_states.size(); ++g) {
      const std::size_t slot = g * kGdpSnapshots + (kept - 1);
      check(hipMemcpyAsync(st.gdp_states[g],
                           st.state_snapshots + slot * rocm::kGdpStateFloats,
                           st.gdp_state_bytes, hipMemcpyDeviceToDevice, s));
      check(hipMemcpyAsync(st.conv_states[g],
                           st.conv_snapshots + slot * st.ConvWindow(),
                           st.conv_bytes, hipMemcpyDeviceToDevice, s));
    }
    check(hipMemcpyAsync(st.hidden, st.hidden + kept * h, h * 2,
                         hipMemcpyDeviceToDevice, s));
  }
  check(hipMemcpyAsync(st.logits, st.verify_logits + (kept - 1) * c.vocab_size,
                       c.vocab_size * sizeof(float), hipMemcpyDeviceToDevice,
                       s));
  check(hipStreamSynchronize(s));
  if (e != hipSuccess) {
    coherent_ = false;
    verify_tokens_ = 0;
    return SetError(error, std::string("keep failed: ") + hipGetErrorString(e));
  }
  position_ = verify_start_ + static_cast<std::uint32_t>(kept);
  frontier_screened_ = verify_screened_;
  frontier_argmax_ = verify_argmax_[kept - 1];
  verify_tokens_ = 0;
  return true;
}

}  // namespace gufo::models::mistral5
