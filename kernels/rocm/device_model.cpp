#include "kernels/rocm/device_model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <initializer_list>
#include <thread>
#include <utility>

#include "kernels/rocm/gemm.hpp"
#include "quant.hpp"
#include "vision_image.hpp"

namespace gufo::models::mistral5::rocm {

/// Walks the weights twice: once to measure (no allocation, no reads), once
/// to allocate and copy, so the placement is decided from the total.
struct Uploader {
  const Config& config;
  DeviceModel* model{nullptr};
  /// Where allocations and their bytes are recorded (the uploaded object's).
  std::vector<void*>* allocations{nullptr};
  std::size_t* resident{nullptr};
  bool measure{true};
  std::size_t total{0};
  const hip::WeightAllocator* allocator{nullptr};
  hip::WeightUpload* stager{nullptr};
  /// BF16 product matrices as stored instead of as MXINT8 copies.
  bool bf16_weights{false};
  std::string error{};

  /// Padded rows arrive contiguously in a device bounce buffer through the
  /// stager (which reads around the page cache) and are spread from there.
  struct Spread {
    std::size_t offset, rows, row_bytes, pitch;
    void* dst;
  };
  static constexpr std::size_t kBounceBytes = std::size_t{256} << 20;
  std::uint8_t* bounce{nullptr};
  std::size_t bounce_used{0};
  std::vector<Spread> spreads{};

  ~Uploader() {
    if (bounce != nullptr)
      (void)hipFree(bounce);
  }

  bool ok() const { return error.empty(); }

  void* Allocate(std::size_t bytes, const std::string& what) {
    if (!ok())
      return nullptr;
    if (measure) {
      total += bytes;
      return nullptr;
    }
    void* p = nullptr;
    if (allocator->Allocate(&p, bytes) != hipSuccess) {
      error = "device allocation failed for " + what;
      return nullptr;
    }
    allocations->push_back(p);
    *resident += bytes;
    return p;
  }

  void CopyStored(const TensorRef& t, void* dst) {
    if (measure || !ok())
      return;
    if (!stager->CopyMapped(t.data, t.bytes, dst, &error) && error.empty())
      error = "upload failed for " + t.name;
  }

  void CopyHost(const void* src, std::size_t bytes, void* dst,
                const std::string& what) {
    if (measure || !ok())
      return;
    if (hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice) != hipSuccess)
      error = "upload failed for " + what;
  }

  /// `rows` rows of `row_bytes` bytes from mapped weights to rows `pitch`
  /// bytes apart.
  void CopyPitched(const std::byte* src, std::size_t rows,
                   std::size_t row_bytes, std::size_t pitch, void* dst,
                   const std::string& what) {
    if (measure || !ok())
      return;
    if (bounce == nullptr && hipMalloc(reinterpret_cast<void**>(&bounce),
                                       kBounceBytes) != hipSuccess) {
      bounce = nullptr;
      error = "bounce buffer allocation failed for " + what;
      return;
    }
    for (std::size_t r = 0; r < rows && ok();) {
      const std::size_t n =
          std::min(rows - r, (kBounceBytes - bounce_used) / row_bytes);
      if (n == 0) {
        SpreadBounced();
        continue;
      }
      if (!stager->CopyMapped(src + r * row_bytes, n * row_bytes,
                              bounce + bounce_used, &error)) {
        if (error.empty())
          error = "upload failed for " + what;
        return;
      }
      spreads.push_back({bounce_used, n, row_bytes, pitch,
                         static_cast<std::uint8_t*>(dst) + r * pitch});
      bounce_used += n * row_bytes;
      r += n;
    }
  }

  /// Waits for the queued uploads and spreads the bounced rows.
  void SpreadBounced() {
    if (spreads.empty())
      return;
    std::string wait_error;
    if (!stager->Finish(&wait_error) && ok())
      error = wait_error.empty() ? "weight upload failed" : wait_error;
    for (const Spread& s : spreads) {
      if (ok() && hipMemcpy2D(s.dst, s.pitch, bounce + s.offset, s.row_bytes,
                              s.row_bytes, s.rows,
                              hipMemcpyDeviceToDevice) != hipSuccess)
        error = "padded upload failed";
    }
    if (ok() && hipDeviceSynchronize() != hipSuccess)
      error = "padded upload failed";
    spreads.clear();
    bounce_used = 0;
  }

  static float StoredFloat(const TensorRef& t, std::size_t i) {
    if (t.dtype == StoredType::kF32) {
      float v = 0.0F;
      std::memcpy(&v, t.data + i * 4, 4);
      return v;
    }
    std::uint16_t raw = 0;
    std::memcpy(&raw, t.data + i * 2, 2);
    return FromBf16(raw);
  }

  /// FP32 copies of BF16 or F32 vectors, concatenated.
  const float* Floats(std::initializer_list<const TensorRef*> parts) {
    std::size_t count = 0;
    std::string what;
    for (const TensorRef* t : parts) {
      count += t->Elements();
      what += (what.empty() ? "" : "+") + t->name;
    }
    void* dst = Allocate(count * sizeof(float), what);
    if (measure || !ok())
      return static_cast<const float*>(dst);
    std::vector<float> host;
    host.reserve(count);
    for (const TensorRef* t : parts) {
      if (t->dtype != StoredType::kBF16 && t->dtype != StoredType::kF32) {
        error = t->name + " is neither BF16 nor F32";
        return nullptr;
      }
      for (std::size_t i = 0; i < t->Elements(); ++i)
        host.push_back(StoredFloat(*t, i));
    }
    CopyHost(host.data(), host.size() * sizeof(float), dst, what);
    return static_cast<const float*>(dst);
  }

  /// BF16 matrices with equal columns, stacked by rows; a product's rows
  /// rocm::ProductPitch apart.
  Bf16Matrix Bf16(std::initializer_list<const TensorRef*> parts,
                  bool product = true) {
    Bf16Matrix m;
    std::string what;
    for (const TensorRef* t : parts) {
      if (t->dtype != StoredType::kBF16 || t->shape.size() != 2 ||
          (m.cols != 0 && static_cast<int>(t->shape[1]) != m.cols)) {
        error = t->name + " cannot be stacked as a BF16 matrix";
        return m;
      }
      m.cols = static_cast<int>(t->shape[1]);
      m.rows += static_cast<int>(t->shape[0]);
      what += (what.empty() ? "" : "+") + t->name;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(m.cols) * 2;
    const std::size_t pitch =
        product ? static_cast<std::size_t>(ProductPitch(m.cols * 2))
                : row_bytes;
    m.pitch = static_cast<int>(pitch / 2);
    auto* dst = static_cast<std::uint8_t*>(
        Allocate(static_cast<std::size_t>(m.rows) * pitch, what));
    std::size_t offset = 0;
    for (const TensorRef* t : parts) {
      const std::size_t rows = t->bytes / row_bytes;
      if (pitch == row_bytes)
        CopyStored(*t, dst + offset);
      else
        CopyPitched(t->data, rows, row_bytes, pitch, dst + offset, t->name);
      offset += rows * pitch;
    }
    m.data = reinterpret_cast<const std::uint16_t*>(dst);
    return m;
  }

  /// MXFP8 linears with equal columns, quantized on the host and stacked.
  Mxfp8Matrix Mxfp8(std::initializer_list<const Mxfp8Linear*> parts) {
    Mxfp8Matrix m;
    std::string what;
    for (const Mxfp8Linear* l : parts) {
      const TensorRef& w = *l->weight;
      if (m.cols != 0 && static_cast<int>(w.shape[1]) != m.cols) {
        error = w.name + " cannot be stacked";
        return m;
      }
      m.cols = static_cast<int>(w.shape[1]);
      m.rows += static_cast<int>(w.shape[0]);
      what += (what.empty() ? "" : "+") + w.name;
    }
    const std::size_t blocks = static_cast<std::size_t>(m.cols) / 32;
    const auto pitch = static_cast<std::size_t>(ProductPitch(m.cols));
    m.pitch = static_cast<int>(pitch);
    auto* codes = static_cast<std::uint8_t*>(
        Allocate(static_cast<std::size_t>(m.rows) * pitch, what));
    auto* exps = static_cast<std::uint8_t*>(
        Allocate(static_cast<std::size_t>(m.rows) * blocks, what + " scales"));
    m.codes = codes;
    m.exponents = exps;
    if (measure || !ok())
      return m;
    std::vector<std::uint8_t> host_codes(static_cast<std::size_t>(m.rows) *
                                         pitch);
    std::vector<std::uint8_t> host_exps(static_cast<std::size_t>(m.rows) *
                                        blocks);
    std::size_t row0 = 0;
    for (const Mxfp8Linear* l : parts) {
      const auto rows = static_cast<std::size_t>(l->weight->shape[0]);
      if (!QuantizeParallel(*l, rows, static_cast<std::size_t>(m.cols), pitch,
                            host_codes.data() + row0 * pitch,
                            host_exps.data() + row0 * blocks))
        return m;
      row0 += rows;
    }
    CopyHost(host_codes.data(), host_codes.size(), codes, what);
    CopyHost(host_exps.data(), host_exps.size(), exps, what + " scales");
    return m;
  }

  /// Codes of row r at codes + r * pitch.
  bool QuantizeParallel(const Mxfp8Linear& l, std::size_t rows,
                        std::size_t cols, std::size_t pitch,
                        std::uint8_t* codes, std::uint8_t* exps) {
    return ParallelRows(rows, [&](std::size_t r0, std::size_t r1,
                                  std::string* e) {
      for (std::size_t r = r0; r < r1; ++r) {
        if (!QuantizeMxfp8Rows(l.weight->data + r * cols * 2,
                               l.scale->data + r * (cols / 32) * 4, 1, cols, 32,
                               codes + r * pitch, exps + r * (cols / 32), e)) {
          *e = l.weight->name + ": " + *e;
          return;
        }
      }
    });
  }

  /// Runs body(r0, r1, error) over ranges of `rows` rows on up to 16
  /// threads; false with `error` set when a range failed.
  template<typename Body>
  bool ParallelRows(std::size_t rows, const Body& body) {
    const std::size_t threads =
        std::clamp<std::size_t>(std::thread::hardware_concurrency() / 2, 1, 16);
    const std::size_t per = (rows + threads - 1) / threads;
    std::vector<std::string> errors(threads);
    std::vector<std::thread> pool;
    for (std::size_t i = 0; i < threads; ++i) {
      const std::size_t r0 = std::min(rows, i * per);
      const std::size_t r1 = std::min(rows, r0 + per);
      if (r0 == r1)
        break;
      pool.emplace_back([&, i, r0, r1] { body(r0, r1, &errors[i]); });
    }
    for (std::thread& t : pool)
      t.join();
    for (const std::string& e : errors) {
      if (!e.empty()) {
        error = e;
        return false;
      }
    }
    return true;
  }

  /// BF16 matrices with equal columns, stacked by rows, as one MXINT8
  /// matrix quantized on the host (QuantizeMxint8Rows), rows
  /// rocm::ProductPitch apart.
  DenseMatrix Mxint8(std::initializer_list<const TensorRef*> parts) {
    DenseMatrix m{.format = WeightFormat::kMxint8};
    std::string what;
    for (const TensorRef* t : parts) {
      if (t->dtype != StoredType::kBF16 || t->shape.size() != 2 ||
          t->shape[1] % 32 != 0 ||
          (m.cols != 0 && static_cast<int>(t->shape[1]) != m.cols)) {
        error = t->name + " cannot be stacked as an MXINT8 matrix";
        return m;
      }
      m.cols = static_cast<int>(t->shape[1]);
      m.rows += static_cast<int>(t->shape[0]);
      what += (what.empty() ? "" : "+") + t->name;
    }
    what += " (MXINT8)";
    const auto cols = static_cast<std::size_t>(m.cols);
    const std::size_t blocks = cols / 32;
    const auto pitch = static_cast<std::size_t>(ProductPitch(m.cols));
    const auto rows = static_cast<std::size_t>(m.rows);
    m.pitch = static_cast<int>(pitch);
    auto* codes = static_cast<std::uint8_t*>(Allocate(rows * pitch, what));
    auto* exps =
        static_cast<std::uint8_t*>(Allocate(rows * blocks, what + " scales"));
    m.data = codes;
    m.exponents = exps;
    if (measure || !ok())
      return m;
    std::vector<std::uint8_t> host_codes(rows * pitch);
    std::vector<std::uint8_t> host_exps(rows * blocks);
    std::size_t row0 = 0;
    for (const TensorRef* t : parts) {
      const auto part_rows = static_cast<std::size_t>(t->shape[0]);
      const bool done = ParallelRows(
          part_rows, [&](std::size_t r0, std::size_t r1, std::string* e) {
            for (std::size_t r = r0; r < r1; ++r) {
              if (!QuantizeMxint8Rows(t->data + r * cols * 2, 1, cols,
                                      host_codes.data() + (row0 + r) * pitch,
                                      host_exps.data() + (row0 + r) * blocks,
                                      e)) {
                *e = t->name + ": " + *e;
                return;
              }
            }
          });
      if (!done)
        return m;
      row0 += part_rows;
    }
    CopyHost(host_codes.data(), host_codes.size(), codes, what);
    CopyHost(host_exps.data(), host_exps.size(), exps, what + " scales");
    return m;
  }

  /// A product matrix of BF16 weights: MXINT8 unless `bf16_weights`.
  DenseMatrix Dense(std::initializer_list<const TensorRef*> parts) {
    if (!bf16_weights)
      return Mxint8(parts);
    const Bf16Matrix b = Bf16(parts);
    return {.format = WeightFormat::kBf16,
            .data = b.data,
            .rows = b.rows,
            .cols = b.cols,
            .pitch = b.pitch * 2};
  }

  Mxfp4Experts Experts(const std::vector<ExpertWeights>& experts, bool first,
                       const std::string& what) {
    Mxfp4Experts m;
    if (experts.empty()) {
      error = what + " has no experts";
      return m;
    }
    const Mxfp4Linear& l0 = first ? experts[0].w1 : experts[0].w2;
    m.experts = static_cast<int>(experts.size());
    m.rows = static_cast<int>(l0.codes->shape[0]);
    m.cols = static_cast<int>(l0.codes->shape[1] * 2);
    const std::size_t code_bytes = l0.codes->bytes;
    const std::size_t scale_bytes = l0.scales->bytes;
    const std::size_t row_bytes = static_cast<std::size_t>(m.cols) / 2;
    const auto pitch =
        static_cast<std::size_t>(ProductPitch(static_cast<int>(row_bytes)));
    const std::size_t expert_bytes = static_cast<std::size_t>(m.rows) * pitch;
    m.pitch = static_cast<int>(pitch);
    auto* codes = static_cast<std::uint8_t*>(
        Allocate(expert_bytes * experts.size(), what));
    auto* scales = static_cast<std::uint8_t*>(
        Allocate(scale_bytes * experts.size(), what + " scales"));
    m.codes = codes;
    m.scales = scales;
    if (measure)
      return m;
    for (std::size_t e = 0; e < experts.size() && ok(); ++e) {
      const Mxfp4Linear& l = first ? experts[e].w1 : experts[e].w2;
      if (l.codes->bytes != code_bytes || l.scales->bytes != scale_bytes) {
        error = l.codes->name + " differs in size from expert 0";
        return m;
      }
      if (pitch == row_bytes)
        CopyStored(*l.codes, codes + e * expert_bytes);
      else
        CopyPitched(l.codes->data, static_cast<std::size_t>(m.rows), row_bytes,
                    pitch, codes + e * expert_bytes, l.codes->name);
      CopyStored(*l.scales, scales + e * scale_bytes);
    }
    return m;
  }

  ConnectionFactors Factors(const Connection& c) {
    ConnectionFactors f;
    const int n = static_cast<int>(config.wide_residual.num_residuals);
    if (n != 3 || c.read == nullptr || c.read->Elements() != 3) {
      error = "connections must have three streams";
      return f;
    }
    auto sigmoid = [](float x) { return 1.0F / (1.0F + std::exp(-x)); };
    for (int s = 0; s < 3; ++s) {
      // The read factor is rounded to the stream dtype (BF16).
      f.read[s] = FromBf16(RoundBf16(sigmoid(StoredFloat(*c.read, s))));
      if (c.write != nullptr && c.retention != nullptr) {
        f.omega[s] = 2.0F * sigmoid(StoredFloat(*c.write, s));
        f.rho[s] = 1.0F - config.wide_residual.max_forget *
                              sigmoid(-StoredFloat(*c.retention, s));
      }
    }
    return f;
  }

  static std::uint16_t RoundBf16(float x) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
  }

  DeviceMoe Moe(const MoeWeights& w, const std::string& what) {
    DeviceMoe m;
    m.gate = Bf16({w.gate});
    m.bias = Floats({w.router_biases});
    m.down = Dense({w.down_proj});
    m.latent_norm = Floats({w.latent_norm});
    m.up = Dense({w.up_proj});
    m.shared_w1 = Mxfp8({&w.shared_w1});
    m.shared_w2 = Mxfp8({&w.shared_w2});
    m.w1 = Experts(w.experts, true, what + " experts w1");
    m.w2 = Experts(w.experts, false, what + " experts w2");
    return m;
  }

  DeviceAttention Attention(const AttentionWeights& w) {
    DeviceAttention a;
    a.qkv = Mxfp8({&w.wq, &w.wk, &w.wv});
    a.wo = Mxfp8({&w.wo});
    a.index_q = Mxfp8({&w.indexer.wq_b});
    a.index_kw = Dense({w.indexer.wk, w.indexer.weights_proj});
    a.q_norm_w = Floats({w.indexer.q_norm_weight});
    a.q_norm_b = Floats({w.indexer.q_norm_bias});
    a.k_norm_w = Floats({w.indexer.k_norm_weight});
    a.k_norm_b = Floats({w.indexer.k_norm_bias});
    return a;
  }

  DeviceGdp Gdp(const GdpWeights& w) {
    DeviceGdp g;
    g.in = Dense({w.wq, w.wk, w.wv, w.wo_gate, w.w_decay, w.w_beta});
    g.conv = Floats({w.q_conv, w.k_conv, w.v_conv});
    g.a_log = Floats({w.a_log});
    g.dt_bias = Floats({w.dt_bias});
    g.o_norm = Floats({w.o_norm});
    g.out = Dense({w.wo});
    return g;
  }

  void Mtp(const MtpWeights& w, const TensorRef& output) {
    DeviceMtp& m = model->mtp_.emplace();
    m.draft_head = bf16_weights ? Mxint8({&output}) : model->output_;
    m.linear = Mxfp8({&w.linear});
    m.norm_e = Floats({w.norm_e});
    m.norm_h = Floats({w.norm_h});
    m.norm = Floats({w.norm});
    m.attention_norm = Floats({w.mixer_norm});
    m.attention = Attention(w.attention);
    m.ffn_norm = Floats({w.ffn_norm});
    m.shortcut_norm = Floats({w.moe.pre_norm});
    m.moe = Moe(w.moe, "MTP");
  }

  void Model(const CheckpointWeights& w, bool mtp) {
    model->embeddings_ = Bf16({w.embeddings}, false);
    model->output_ = Dense({w.output});
    model->final_norm_ = Floats({w.final_norm});
    Connection readout;
    readout.read = w.readout;
    model->readout_ = Factors(readout);
    model->blocks_.clear();
    model->blocks_.resize(w.blocks.size());
    for (std::size_t i = 0; i < w.blocks.size() && ok(); ++i) {
      const BlockWeights& b = w.blocks[i];
      DeviceBlock& d = model->blocks_[i];
      d.block = b.block;
      d.mixer_norm = Floats({b.mixer_norm});
      d.mixer = Factors(b.mixer_connection);
      if (b.gdp)
        d.gdp = Gdp(*b.gdp);
      if (b.attention)
        d.attention = Attention(*b.attention);
      if (b.ffn_norm != nullptr) {
        d.ffn_norm = Floats({b.ffn_norm});
        d.ffn = Factors(b.ffn_connection);
      }
      if (b.moe) {
        Connection reader;
        reader.read = b.moe_reader;
        d.shortcut = Factors(reader);
        d.shortcut_norm = Floats({b.moe->pre_norm});
        d.moe = Moe(*b.moe, "block " + std::to_string(i));
      }
      if (b.dense) {
        d.dense_w1 = Mxfp8({&b.dense->w1});
        d.dense_w2 = Mxfp8({&b.dense->w2});
      }
    }
    if (mtp && ok()) {
      if (!w.mtp)
        error = "the checkpoint has no MTP module";
      else
        Mtp(*w.mtp, *w.output);
    }
  }
};

struct VisionUploader {
  Uploader& up;

  /// The patch convolution [hidden][3][p][p] as a [hidden][640] product
  /// matrix, zero beyond the 588 stored columns.
  Bf16Matrix Patch(const TensorRef* t) {
    Bf16Matrix m;
    const auto rows = static_cast<int>(t->shape[0]);
    const auto values = static_cast<std::size_t>(t->Elements() / t->shape[0]);
    if (values != kVisionPatchValues) {
      up.error = t->name + " does not hold 3 x 14 x 14 values per row";
      return m;
    }
    m.rows = rows;
    m.cols = kVisionPatchColumns;
    const auto pitch =
        static_cast<std::size_t>(ProductPitch(kVisionPatchColumns * 2));
    m.pitch = static_cast<int>(pitch / 2);
    auto* dst = static_cast<std::uint8_t*>(
        up.Allocate(static_cast<std::size_t>(rows) * pitch, t->name));
    m.data = reinterpret_cast<const std::uint16_t*>(dst);
    if (up.measure || !up.ok())
      return m;
    std::vector<std::uint8_t> host(static_cast<std::size_t>(rows) * pitch, 0);
    for (int r = 0; r < rows; ++r)
      std::memcpy(host.data() + r * pitch, t->data + r * values * 2,
                  values * 2);
    up.CopyHost(host.data(), host.size(), dst, t->name);
    return m;
  }

  const float* HostFloats(const std::vector<float>& values,
                          const std::string& what) {
    void* dst = up.Allocate(values.size() * sizeof(float), what);
    up.CopyHost(values.data(), values.size() * sizeof(float), dst, what);
    return static_cast<const float*>(dst);
  }

  void Vision(DeviceVision* v, const VisionWeights& w) {
    const VisionConfig& c = *up.config.vision;
    v->config_ = c;
    v->model_hidden_ = static_cast<int>(up.config.hidden_size);
    v->patch_ = Patch(w.patch_conv);
    v->ln_pre_ = up.Floats({w.ln_pre});
    v->layers_.clear();
    v->layers_.resize(w.layers.size());
    for (std::size_t i = 0; i < w.layers.size() && up.ok(); ++i) {
      const VisionLayerWeights& l = w.layers[i];
      DeviceVisionLayer& d = v->layers_[i];
      d.attention_norm = up.Floats({l.attention_norm});
      d.qkv = up.Bf16({l.wq, l.wk, l.wv});
      d.wo = up.Bf16({l.wo});
      d.ffn_norm = up.Floats({l.ffn_norm});
      d.w13 = up.Bf16({l.w1, l.w3});
      d.w2 = up.Bf16({l.w2});
    }
    v->pre_mm_norm_ = up.Floats({w.pre_mm_norm});
    v->merge_ = up.Bf16({w.merging_layer});
    v->w_in_ = up.Bf16({w.w_in});
    v->w_out_ = up.Bf16({w.w_out});
    std::vector<float> rows;
    std::vector<float> cols;
    VisionRopeTable(c.hidden_size / c.num_heads, c.image_size / c.patch_size,
                    c.rope_theta, &rows, &cols);
    v->rope_rows_ = HostFloats(rows, "vision RoPE rows");
    v->rope_cols_ = HostFloats(cols, "vision RoPE columns");
  }
};

DeviceModel::~DeviceModel() {
  for (void* p : allocations_)
    static_cast<void>(hipFree(p));
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const CheckpointWeights& weights, const WeightSource& source,
    const Config& config, bool mtp, bool bf16_weights, std::string* error) {
  auto fail = [&](std::string message) -> std::unique_ptr<DeviceModel> {
    if (error != nullptr)
      *error = std::move(message);
    return nullptr;
  };
  if (config.quant_block != 32)
    return fail("MXFP8 linears need blocks of 32");

  std::unique_ptr<DeviceModel> model(new DeviceModel());
  Uploader measure{.config = config,
                   .model = model.get(),
                   .allocations = &model->allocations_,
                   .resident = &model->bytes_,
                   .bf16_weights = bf16_weights};
  measure.Model(weights, mtp);
  if (!measure.ok())
    return fail(measure.error);

  const auto regions = source.UploadRegions();
  std::string stager_error;
  auto stager = hip::WeightUpload::Create(regions, &stager_error);
  if (!stager)
    return fail(stager_error.empty() ? "weight upload setup failed"
                                     : stager_error);
  const hip::WeightAllocator allocator(measure.total);
  Uploader upload{.config = config,
                  .model = model.get(),
                  .allocations = &model->allocations_,
                  .resident = &model->bytes_,
                  .measure = false,
                  .allocator = &allocator,
                  .stager = stager.get(),
                  .bf16_weights = bf16_weights};
  upload.Model(weights, mtp);
  upload.SpreadBounced();
  std::string finish_error;
  const bool finished = stager->Finish(&finish_error);
  if (!upload.ok())
    return fail(upload.error);
  if (!finished)
    return fail(finish_error.empty() ? "weight upload failed" : finish_error);
  return model;
}

DeviceVision::~DeviceVision() {
  for (void* p : allocations_)
    static_cast<void>(hipFree(p));
}

std::unique_ptr<DeviceVision> DeviceVision::Upload(const VisionWeights& weights,
                                                   const WeightSource& source,
                                                   const Config& config,
                                                   std::string* error) {
  auto fail = [&](std::string message) -> std::unique_ptr<DeviceVision> {
    if (error != nullptr)
      *error = std::move(message);
    return nullptr;
  };
  if (!config.vision)
    return fail("the model has no vision encoder");
  const VisionConfig& c = *config.vision;
  if (c.num_heads == 0 || c.hidden_size / c.num_heads != 128 ||
      c.patch_size != 14 || c.spatial_merge_size != 2 ||
      c.image_size % c.patch_size != 0)
    return fail("the vision kernels need head dim 128, patch 14, merge 2");

  std::unique_ptr<DeviceVision> vision(new DeviceVision());
  Uploader measure{.config = config,
                   .allocations = &vision->allocations_,
                   .resident = &vision->bytes_};
  VisionUploader{measure}.Vision(vision.get(), weights);
  if (!measure.ok())
    return fail(measure.error);

  std::string stager_error;
  auto stager =
      hip::WeightUpload::Create(source.UploadRegions(), &stager_error);
  if (!stager)
    return fail(stager_error.empty() ? "weight upload setup failed"
                                     : stager_error);
  const hip::WeightAllocator allocator(measure.total);
  Uploader upload{.config = config,
                  .allocations = &vision->allocations_,
                  .resident = &vision->bytes_,
                  .measure = false,
                  .allocator = &allocator,
                  .stager = stager.get()};
  VisionUploader{upload}.Vision(vision.get(), weights);
  upload.SpreadBounced();
  std::string finish_error;
  const bool finished = stager->Finish(&finish_error);
  if (!upload.ok())
    return fail(upload.error);
  if (!finished)
    return fail(finish_error.empty() ? "weight upload failed" : finish_error);
  return vision;
}

}  // namespace gufo::models::mistral5::rocm
