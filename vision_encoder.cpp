#include "vision_encoder.hpp"

#include <algorithm>
#include <utility>

#include "kernels/rocm/kernels.hpp"
#include "kernels/rocm/vision.hpp"

namespace gufo::models::mistral5 {
namespace {

constexpr float kVisionEps = 1e-5F;
constexpr int kChunkRows = 1024;

/// Elements from one qkv row to the next: rows a multiple of 1 KiB apart
/// would put the attention's per-head reads on few memory channels.
int QkvStride(int hidden) {
  return rocm::ProductPitch(3 * hidden * 2) / 2;
}

}  // namespace

VisionEncoder::~VisionEncoder() {
  if (stream_ != nullptr)
    static_cast<void>(hipStreamSynchronize(stream_));
  for (void* p : {static_cast<void*>(patches_), static_cast<void*>(x_),
                  static_cast<void*>(a_), static_cast<void*>(attn_),
                  static_cast<void*>(big_), static_cast<void*>(m_),
                  static_cast<void*>(scratch_.partials),
                  static_cast<void*>(scratch_.counters)}) {
    if (p != nullptr)
      static_cast<void>(hipFree(p));
  }
  if (stream_ != nullptr)
    static_cast<void>(hipStreamDestroy(stream_));
}

std::unique_ptr<VisionEncoder> VisionEncoder::Create(
    const rocm::DeviceVision& vision, int max_patches, std::string* error) {
  auto fail = [&](std::string message) -> std::unique_ptr<VisionEncoder> {
    if (error != nullptr)
      *error = std::move(message);
    return nullptr;
  };
  const VisionConfig& c = vision.config();
  const int side = static_cast<int>(c.image_size / c.patch_size);
  if (max_patches <= 0 || max_patches > side * side)
    return fail("vision encoder: max_patches out of range");
  std::unique_ptr<VisionEncoder> e(new VisionEncoder(vision));
  e->max_patches_ = max_patches;
  if (hipStreamCreateWithFlags(&e->stream_, hipStreamNonBlocking) !=
      hipSuccess) {
    e->stream_ = nullptr;
    return fail("vision encoder: stream creation failed");
  }
  const auto n = static_cast<std::size_t>(max_patches);
  const std::size_t hidden = c.hidden_size;
  const std::size_t inner = c.intermediate_size;
  const auto model = static_cast<std::size_t>(vision.model_hidden());
  bool ok = true;
  const auto allocate = [&](std::uint16_t** p, std::size_t values) {
    if (!ok)
      return;
    const std::size_t bytes = std::max<std::size_t>(values, 1) * 2;
    if (hipMalloc(reinterpret_cast<void**>(p), bytes) != hipSuccess) {
      *p = nullptr;
      ok = false;
      return;
    }
    e->bytes_ += bytes;
  };
  allocate(&e->patches_, n * rocm::kVisionPatchColumns);
  allocate(&e->x_, n * hidden);
  allocate(&e->a_, n * hidden);
  allocate(&e->attn_, n * hidden);
  allocate(&e->big_, n * std::max<std::size_t>(
                             2 * inner, QkvStride(static_cast<int>(hidden))));
  // m_ also holds the attention's K and V^T between qkv and wo.
  allocate(&e->m_, std::max(n * std::max(inner, model),
                            rocm::VisionAttentionScratch(
                                max_patches, static_cast<int>(c.num_heads))));
  if (!ok)
    return fail("vision encoder: scratch allocation failed");

  // The decode kernels' segment sums for products of up to kSkinnyRows rows.
  rocm::ProductScratch& s = e->scratch_;
  const auto add = [&](const rocm::Bf16Matrix& w) {
    s.partial_floats = std::max(
        s.partial_floats, rocm::ProductPartialFloats(rocm::WeightFormat::kBf16,
                                                     w.rows, w.cols, 1, 1));
    s.counter_count =
        std::max(s.counter_count, rocm::ProductCounters(w.rows, 1));
  };
  add(vision.patch());
  for (const rocm::DeviceVisionLayer& l : vision.layers()) {
    add(l.qkv);
    add(l.wo);
    add(l.w13);
    add(l.w2);
  }
  add(vision.merge());
  add(vision.w_in());
  add(vision.w_out());
  const std::size_t partials = std::max<std::size_t>(s.partial_floats, 1);
  const std::size_t counters = std::max<std::size_t>(s.counter_count, 1);
  if (hipMalloc(reinterpret_cast<void**>(&s.partials),
                partials * sizeof(float)) != hipSuccess) {
    s.partials = nullptr;
    return fail("vision encoder: scratch allocation failed");
  }
  if (hipMalloc(reinterpret_cast<void**>(&s.counters),
                counters * sizeof(unsigned)) != hipSuccess ||
      hipMemset(s.counters, 0, counters * sizeof(unsigned)) != hipSuccess) {
    s.counters = nullptr;
    return fail("vision encoder: scratch allocation failed");
  }
  e->bytes_ += partials * sizeof(float) + counters * sizeof(unsigned);
  return e;
}

bool VisionEncoder::Encode(std::span<const std::uint16_t> patches,
                           int patch_rows, int patch_cols, std::uint16_t* out,
                           std::string* error,
                           const LayerCallback& after_layer) {
  auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return false;
  };
  const VisionConfig& c = vision_.config();
  const int n = patch_rows * patch_cols;
  if (patch_rows <= 0 || patch_cols <= 0 || patch_rows % 2 != 0 ||
      patch_cols % 2 != 0)
    return fail("vision encoder: the patch grid must be even and nonempty");
  if (n > max_patches_)
    return fail("vision encoder: image has more patches than the scratch");
  if (patches.size() != static_cast<std::size_t>(n) * rocm::kVisionPatchColumns)
    return fail("vision encoder: patch rows do not match the grid");
  const int hidden = static_cast<int>(c.hidden_size);
  const int inner = static_cast<int>(c.intermediate_size);
  const int heads = static_cast<int>(c.num_heads);
  const int model = vision_.model_hidden();
  const int qkv_stride = QkvStride(hidden);
  const int merged = n / 4;
  hipError_t status =
      hipMemcpyAsync(patches_, patches.data(), patches.size_bytes(),
                     hipMemcpyHostToDevice, stream_);
  // Products in chunks of kChunkRows rows: the prefill kernel reads a
  // weight tile once and the activation rows once per tile of 64 outputs,
  // so the activations must stay in the cache (1024 rows of an image: 4 to
  // 16 MiB; all 12,100 rows of a 1540 x 1540 image take twice as long).
  const auto product = [&](const rocm::Bf16Matrix& w, const std::uint16_t* x,
                           int rows, void* y, int out_stride = 0) {
    if (out_stride == 0)
      out_stride = w.rows;
    for (int r0 = 0; r0 < rows && status == hipSuccess; r0 += kChunkRows) {
      status =
          rocm::ProductBf16(w,
                            {.x = x + static_cast<std::size_t>(r0) * w.cols,
                             .x_stride = w.cols,
                             .rows = std::min(kChunkRows, rows - r0),
                             .out = static_cast<std::uint16_t*>(y) +
                                    static_cast<std::size_t>(r0) * out_stride,
                             .out_stride = out_stride,
                             .kind = rocm::ProductOut::kBf16},
                            scratch_, stream_);
    }
  };
  const auto step = [&](hipError_t s) {
    if (status == hipSuccess)
      status = s;
  };

  // vision.md 4.1: patch embedding and ln_pre.
  product(vision_.patch(), patches_, n, a_);
  step(
      rocm::RmsNormB(a_, vision_.ln_pre(), x_, n, hidden, kVisionEps, stream_));
  const std::size_t values = static_cast<std::size_t>(n) * hidden;
  int index = 0;
  for (const rocm::DeviceVisionLayer& l : vision_.layers()) {
    // 4.4, 4.5: attention.
    step(rocm::RmsNormB(x_, l.attention_norm, a_, n, hidden, kVisionEps,
                        stream_));
    product(l.qkv, a_, n, big_, qkv_stride);
    step(rocm::VisionAttention(big_, qkv_stride, patch_cols, n, heads,
                               vision_.rope_rows(), vision_.rope_cols(), m_,
                               attn_, stream_));
    product(l.wo, attn_, n, a_);
    step(rocm::VisionAdd(x_, a_, values, stream_));
    // 4.6: SwiGLU feed-forward.
    step(rocm::RmsNormB(x_, l.ffn_norm, a_, n, hidden, kVisionEps, stream_));
    product(l.w13, a_, n, big_);
    step(rocm::VisionSiluMul(big_, m_, n, inner, stream_));
    product(l.w2, m_, n, attn_);
    step(rocm::VisionAdd(x_, attn_, values, stream_));
    if (status != hipSuccess)
      return fail(std::string("vision encoder: ") + hipGetErrorString(status));
    if (after_layer)
      after_layer(index);
    ++index;
  }
  // 5: pre_mm norm, patch merger, adapter.
  step(rocm::RmsNormB(x_, vision_.pre_mm_norm(), a_, n, hidden, kVisionEps,
                      stream_));
  step(rocm::VisionMerge(a_, big_, patch_rows, patch_cols, hidden, stream_));
  product(vision_.merge(), big_, merged, attn_);
  product(vision_.w_in(), attn_, merged, m_);
  step(rocm::VisionGeluTanh(m_, static_cast<std::size_t>(merged) * model,
                            stream_));
  product(vision_.w_out(), m_, merged, out);
  if (status != hipSuccess)
    return fail(std::string("vision encoder: ") + hipGetErrorString(status));
  return true;
}

}  // namespace gufo::models::mistral5
