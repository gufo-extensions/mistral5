// The matrix products of kernels/rocm/gemm.hpp without the model.
//
//   mistral5_products_test check
//   mistral5_products_test bench [ROWS [REPEATS [mxint8|bf16]]]
//
// check: random BF16, MXFP8, MXINT8 and MXFP4 matrices (scales across the
// E8M0 range, zero and subnormal codes) against a double-precision reference,
// and every activation row's outputs bit-identical whatever the number of
// rows in the product (one row, the decode kernel's widths and the prefill
// kernel's).
//
// bench: the trunk's products at Mistral 5 Nano's shapes with ROWS rows
// (default 1), each timed over distinct copies of its weights (at least
// 128 MB, more than Strix Halo's 32 MB MALL), and their sum per token; the
// checkpoint's BF16 matrices as MXINT8 (default) or BF16.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/rocm/gemm.hpp"

namespace rocm = gufo::models::mistral5::rocm;

namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

template<typename T>
class DeviceBuffer {
public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) { Reset(count); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      (void)hipFree(data_);
      data_ = std::exchange(other.data_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }
  ~DeviceBuffer() { (void)hipFree(data_); }

  void Reset(std::size_t count) {
    (void)hipFree(data_);
    data_ = nullptr;
    count_ = count;
    if (count > 0)
      Check(hipMalloc(&data_, count * sizeof(T)), "hipMalloc");
  }
  void Upload(const std::vector<T>& host) {
    Reset(host.size());
    Check(hipMemcpy(data_, host.data(), host.size() * sizeof(T),
                    hipMemcpyHostToDevice),
          "upload");
  }
  std::vector<T> Download() const {
    std::vector<T> host(count_);
    Check(hipMemcpy(host.data(), data_, count_ * sizeof(T),
                    hipMemcpyDeviceToHost),
          "download");
    return host;
  }
  void Zero() {
    if (count_ > 0)
      Check(hipMemset(data_, 0, count_ * sizeof(T)), "hipMemset");
  }
  T* get() const { return data_; }
  std::size_t size() const { return count_; }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

float Bf16ToF32(std::uint16_t v) {
  const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

std::uint16_t F32ToBf16(float f) {
  std::uint32_t bits;
  std::memcpy(&bits, &f, 4);
  bits += 0x7FFFU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

double E8m0(std::uint8_t e) {
  return std::ldexp(1.0, static_cast<int>(e) - 127);
}

double E4m3(std::uint8_t c) {
  const int e = (c >> 3) & 15;
  const int m = c & 7;
  const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
  return (c & 0x80U) != 0 ? -v : v;
}

double E2m1(std::uint8_t nibble) {
  static constexpr double kMagnitude[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  const double v = kMagnitude[nibble & 7U];
  return (nibble & 8U) != 0 ? -v : v;
}

std::mt19937 rng(20261218);

std::vector<std::uint16_t> RandomBf16(std::size_t count, float scale) {
  std::normal_distribution<float> d(0.0F, scale);
  std::vector<std::uint16_t> v(count);
  for (auto& x : v)
    x = F32ToBf16(d(rng));
  return v;
}

/// E8M0 scales: mostly the checkpoint's range, some at the edges of the
/// widening's fast paths and at subnormal results.
std::vector<std::uint8_t> RandomScales(std::size_t count, bool extremes) {
  static constexpr std::uint8_t kEdges[] = {0, 1, 2,  3,   5,   6,  7,
                                            8, 9, 10, 150, 180, 200};
  std::uniform_int_distribution<int> normal(112, 132);
  std::uniform_int_distribution<int> pick(0, 99);
  std::uniform_int_distribution<int> edge(0, sizeof(kEdges) - 1);
  std::vector<std::uint8_t> v(count);
  for (auto& e : v)
    e = static_cast<std::uint8_t>(extremes && pick(rng) < 10 ? kEdges[edge(rng)]
                                                             : normal(rng));
  return v;
}

/// e4m3 codes, finite; a quarter of the bytes (`subnormal`: all) zero or
/// subnormal.
std::vector<std::uint8_t> RandomE4m3(std::size_t count,
                                     bool subnormal = false) {
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_int_distribution<int> small(0, 7);
  std::uniform_int_distribution<int> pick(0, 3);
  std::vector<std::uint8_t> v(count);
  for (auto& c : v) {
    int b = byte(rng);
    if (subnormal || pick(rng) == 0)
      b = (b & 0x80) | small(rng);
    if ((b & 0x7F) == 0x7F)
      b &= 0xFE;
    c = static_cast<std::uint8_t>(b);
  }
  return v;
}

std::vector<std::uint8_t> RandomBytes(std::size_t count) {
  std::uniform_int_distribution<int> byte(0, 255);
  std::vector<std::uint8_t> v(count);
  for (auto& c : v)
    c = static_cast<std::uint8_t>(byte(rng));
  return v;
}

/// `rows` rows of `row_bytes` bytes, ProductPitch() apart on the device.
template<typename T>
DeviceBuffer<std::uint8_t> UploadPitched(const std::vector<T>& host, int rows,
                                         int row_bytes, int* pitch) {
  *pitch = rocm::ProductPitch(row_bytes);
  DeviceBuffer<std::uint8_t> d(static_cast<std::size_t>(rows) * *pitch);
  d.Zero();
  Check(hipMemcpy2D(d.get(), *pitch, host.data(), row_bytes, row_bytes, rows,
                    hipMemcpyHostToDevice),
        "upload");
  return d;
}

/// The decode kernel's segment sums for products up to `rows` x `cols` with
/// `copies` / `launch_copies` as in gemm.hpp.
struct Scratch {
  DeviceBuffer<float> partials;
  DeviceBuffer<unsigned> counters;

  void Grow(rocm::WeightFormat format, int rows, int cols, int copies,
            int launch_copies) {
    const std::size_t floats =
        rocm::ProductPartialFloats(format, rows, cols, copies, launch_copies);
    const std::size_t counters_needed =
        rocm::ProductCounters(rows, launch_copies);
    if (floats > partials.size())
      partials.Reset(floats);
    if (counters_needed > counters.size()) {
      counters.Reset(counters_needed);
      counters.Zero();
    }
  }
  rocm::ProductScratch view() const {
    return {.partials = partials.get(),
            .partial_floats = partials.size(),
            .counters = counters.get(),
            .counter_count = counters.size()};
  }
};

// ------------------------------------------------------------------ check

enum class Kind {
  kBf16,
  kMxfp8,
  kMxint8,
  /// Bench shapes: a BF16 matrix of the checkpoint, kMxint8 or kBf16.
  kDense,
};

rocm::WeightFormat FormatOf(Kind k) {
  switch (k) {
    case Kind::kBf16:
      return rocm::WeightFormat::kBf16;
    case Kind::kMxfp8:
      return rocm::WeightFormat::kMxfp8;
    default:
      return rocm::WeightFormat::kMxint8;
  }
}

/// E8M0 scales for MXINT8 codes: the checkpoint's range, with `extremes`
/// some down to the smallest the widening takes (2^-126) and up to 2^73.
std::vector<std::uint8_t> RandomInt8Scales(std::size_t count, bool extremes) {
  static constexpr std::uint8_t kEdges[] = {1, 2, 3, 5, 8, 10, 150, 180, 200};
  std::uniform_int_distribution<int> normal(112, 126);
  std::uniform_int_distribution<int> pick(0, 99);
  std::uniform_int_distribution<int> edge(0, sizeof(kEdges) - 1);
  std::vector<std::uint8_t> v(count);
  for (auto& e : v)
    e = static_cast<std::uint8_t>(extremes && pick(rng) < 10 ? kEdges[edge(rng)]
                                                             : normal(rng));
  return v;
}

struct DenseCase {
  const char* name;
  Kind kind;
  int rows;
  int cols;
  bool extremes;
  bool subnormal{false};
};

/// Row counts of the product runs: one row (several rows of x), the decode
/// kernel's widths and the prefill kernel's.
constexpr int kRowCounts[] = {1, 3, 8, 16, 17, 40, 130};
constexpr int kMaxRows = 130;

int CheckDense(const DenseCase& c, hipStream_t stream) {
  const std::size_t n = static_cast<std::size_t>(c.rows) * c.cols;
  const auto x_host =
      RandomBf16(static_cast<std::size_t>(kMaxRows) * c.cols, 1.0F);
  std::vector<double> w_ref(n);
  DeviceBuffer<std::uint8_t> codes;
  DeviceBuffer<std::uint8_t> scales;
  int pitch = 0;
  if (c.kind == Kind::kBf16) {
    const auto w = RandomBf16(n, 0.05F);
    for (std::size_t i = 0; i < n; ++i)
      w_ref[i] = Bf16ToF32(w[i]);
    codes = UploadPitched(w, c.rows, c.cols * 2, &pitch);
  } else if (c.kind == Kind::kMxint8) {
    const auto w = RandomBytes(n);
    const auto e = RandomInt8Scales(n / 32, c.extremes);
    for (std::size_t i = 0; i < n; ++i)
      w_ref[i] = (static_cast<int>(w[i]) - 128) * E8m0(e[i / 32]);
    codes = UploadPitched(w, c.rows, c.cols, &pitch);
    scales.Upload(e);
  } else {
    const auto w = RandomE4m3(n, c.subnormal);
    const auto e = RandomScales(n / 32, c.extremes);
    for (std::size_t i = 0; i < n; ++i)
      w_ref[i] = E4m3(w[i]) * E8m0(e[i / 32]);
    codes = UploadPitched(w, c.rows, c.cols, &pitch);
    scales.Upload(e);
  }
  DeviceBuffer<std::uint16_t> x;
  x.Upload(x_host);
  Scratch scratch;
  scratch.Grow(FormatOf(c.kind), c.rows, c.cols, 1, 1);

  const auto run = [&](int rows, int x_offset, rocm::ProductOut kind,
                       std::size_t out_bytes) {
    DeviceBuffer<std::uint8_t> out(static_cast<std::size_t>(rows) * c.rows *
                                   out_bytes);
    rocm::ProductArgs args;
    args.x = x.get() + static_cast<std::size_t>(x_offset) * c.cols;
    args.x_stride = c.cols;
    args.rows = rows;
    args.out = out.get();
    args.out_stride = c.rows;
    args.kind = kind;
    if (c.kind == Kind::kBf16)
      Check(rocm::ProductBf16(
                {reinterpret_cast<const std::uint16_t*>(codes.get()), c.rows,
                 c.cols, pitch / 2},
                args, scratch.view(), stream),
            "ProductBf16");
    else if (c.kind == Kind::kMxint8)
      Check(rocm::ProductDense({.format = rocm::WeightFormat::kMxint8,
                                .data = codes.get(),
                                .exponents = scales.get(),
                                .rows = c.rows,
                                .cols = c.cols,
                                .pitch = pitch},
                               args, scratch.view(), stream),
            "ProductDense");
    else
      Check(
          rocm::ProductMxfp8({codes.get(), scales.get(), c.rows, c.cols, pitch},
                             args, scratch.view(), stream),
          "ProductMxfp8");
    Check(hipStreamSynchronize(stream), "sync");
    return out.Download();
  };

  int failures = 0;
  double worst = 0.0;
  for (const auto [kind, bytes] :
       {std::pair{rocm::ProductOut::kF32, std::size_t{4}},
        std::pair{rocm::ProductOut::kBf16, std::size_t{2}},
        std::pair{rocm::ProductOut::kBf16ClampedRelu2, std::size_t{2}}}) {
    const std::size_t row_bytes = static_cast<std::size_t>(c.rows) * bytes;
    // Row r's outputs of the widest run, which every other run must equal.
    const auto wide = run(kMaxRows, 0, kind, bytes);
    for (const int rows : kRowCounts) {
      // One-row runs read rows 0, 7 and 129 of x; the others start at 0.
      const std::vector<int> offsets =
          rows == 1 ? std::vector<int>{0, 7, kMaxRows - 1}
                    : std::vector<int>{0};
      for (const int offset : offsets) {
        const auto out = run(rows, offset, kind, bytes);
        for (int r = 0; r < rows; ++r) {
          if (std::memcmp(out.data() + r * row_bytes,
                          wide.data() + (offset + r) * row_bytes,
                          row_bytes) != 0) {
            if (failures++ < 5)
              std::fprintf(stderr,
                           "%s: kind %d, row %d of a %d-row product differs "
                           "from the %d-row product\n",
                           c.name, static_cast<int>(kind), offset + r, rows,
                           kMaxRows);
          }
        }
      }
    }
    if (kind != rocm::ProductOut::kF32)
      continue;
    // The FP32 outputs against the reference.
    std::vector<float> values(wide.size() / 4);
    std::memcpy(values.data(), wide.data(), wide.size());
    for (int r = 0; r < kMaxRows; r += 9) {
      for (int o = 0; o < c.rows; ++o) {
        double sum = 0.0;
        double magnitude = 0.0;
        for (int k = 0; k < c.cols; ++k) {
          const double t =
              w_ref[static_cast<std::size_t>(o) * c.cols + k] *
              Bf16ToF32(x_host[static_cast<std::size_t>(r) * c.cols + k]);
          sum += t;
          magnitude += std::fabs(t);
        }
        const double got = values[static_cast<std::size_t>(r) * c.rows + o];
        const double error = std::fabs(got - sum) / (magnitude + 1e-30);
        worst = std::max(worst, error);
        if (!(error <= 1e-4)) {
          if (failures++ < 5)
            std::fprintf(stderr, "%s: row %d output %d: %.9g, reference %.9g\n",
                         c.name, r, o, got, sum);
        }
      }
    }
  }
  std::printf("%-22s %6d x %-6d %2d splits, largest relative error %.2e%s\n",
              c.name, c.rows, c.cols,
              rocm::ProductSplits(FormatOf(c.kind), c.rows, c.cols, 1), worst,
              failures == 0 ? "" : ", FAILED");
  return failures;
}

int CheckExperts(hipStream_t stream) {
  constexpr int kExperts = 24;
  constexpr int kSlots = 10;
  constexpr int kLatent = 768;
  constexpr int kHidden = 4096;
  constexpr int kTokens = 40;
  const std::size_t up_n =
      static_cast<std::size_t>(kExperts) * kHidden * kLatent;
  const std::size_t down_n =
      static_cast<std::size_t>(kExperts) * kLatent * kHidden;
  const auto up_codes = RandomBytes(up_n / 2);
  // Extreme scales would saturate most activations of the up product.
  const auto up_scales = RandomScales(up_n / 32, false);
  const auto down_codes = RandomBytes(down_n / 2);
  const auto down_scales = RandomScales(down_n / 32, true);
  const auto latent =
      RandomBf16(static_cast<std::size_t>(kTokens) * kLatent, 1.0F);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(kTokens) * kSlots);
  std::vector<float> gates(ids.size());
  std::uniform_int_distribution<int> expert(0, kExperts - 1);
  std::uniform_real_distribution<float> gate(0.0F, 1.0F);
  for (int t = 0; t < kTokens; ++t)
    for (int s = 0; s < kSlots; ++s) {
      int e;
      do {
        e = expert(rng);
      } while (std::find(ids.begin() + t * kSlots, ids.begin() + t * kSlots + s,
                         e) != ids.begin() + t * kSlots + s);
      ids[static_cast<std::size_t>(t) * kSlots + s] = e;
      gates[static_cast<std::size_t>(t) * kSlots + s] = gate(rng);
    }

  DeviceBuffer<std::uint8_t> d_up_scales, d_down_scales;
  int up_pitch = 0;
  int down_pitch = 0;
  auto d_up_codes =
      UploadPitched(up_codes, kExperts * kHidden, kLatent / 2, &up_pitch);
  auto d_down_codes =
      UploadPitched(down_codes, kExperts * kLatent, kHidden / 2, &down_pitch);
  d_up_scales.Upload(up_scales);
  d_down_scales.Upload(down_scales);
  DeviceBuffer<std::uint16_t> d_latent;
  d_latent.Upload(latent);
  DeviceBuffer<std::int32_t> d_ids;
  d_ids.Upload(ids);
  DeviceBuffer<float> d_gates;
  d_gates.Upload(gates);
  const int assignments = kTokens * kSlots;
  DeviceBuffer<std::int32_t> order(assignments);
  DeviceBuffer<std::int32_t> chunks(
      3 *
      static_cast<std::size_t>(rocm::MaxExpertChunks(assignments, kExperts)));
  DeviceBuffer<std::int32_t> chunk_count(1);
  Scratch scratch;
  const int skinny_assignments = rocm::kSkinnyExpertTokens * kSlots;
  scratch.Grow(rocm::WeightFormat::kMxfp4, kHidden, kLatent, kSlots,
               skinny_assignments);
  scratch.Grow(rocm::WeightFormat::kMxfp4, kLatent, kHidden, kSlots,
               skinny_assignments);
  const rocm::Mxfp4Experts w1{d_up_codes.get(), d_up_scales.get(), kExperts,
                              kHidden,          kLatent,           up_pitch};
  const rocm::Mxfp4Experts w2{
      d_down_codes.get(), d_down_scales.get(), kExperts, kLatent, kHidden,
      down_pitch};

  struct Result {
    std::vector<std::uint16_t> hidden;
    std::vector<std::uint16_t> out;
  };
  const auto run = [&](int tokens) {
    DeviceBuffer<std::uint16_t> hidden(static_cast<std::size_t>(tokens) *
                                       kSlots * kHidden);
    DeviceBuffer<std::uint16_t> out(static_cast<std::size_t>(tokens) * kSlots *
                                    kLatent);
    rocm::ExpertArgs a;
    a.latent = d_latent.get();
    a.ids = d_ids.get();
    a.gates = d_gates.get();
    a.hidden = hidden.get();
    a.out = out.get();
    a.tokens = tokens;
    a.slots = kSlots;
    Check(rocm::ExpertProductsWmma(
              w1, w2, a, {order.get(), chunks.get(), chunk_count.get()},
              scratch.view(), stream),
          "ExpertProductsWmma");
    Check(hipStreamSynchronize(stream), "sync");
    return Result{hidden.Download(), out.Download()};
  };

  int failures = 0;
  const Result wide = run(kTokens);
  for (const int tokens : {1, 2, 8, 9, 17}) {
    const Result r = run(tokens);
    if (std::memcmp(r.hidden.data(), wide.hidden.data(), r.hidden.size() * 2) !=
            0 ||
        std::memcmp(r.out.data(), wide.out.data(), r.out.size() * 2) != 0) {
      ++failures;
      std::fprintf(stderr,
                   "experts: %d tokens differ from the %d-token product\n",
                   tokens, kTokens);
    }
  }

  // The reference: the up product before its activation is not visible, so
  // the activation is compared on the reference's sums; the down product
  // reads the kernel's hidden rows.
  const auto up_weight = [&](int e, int row, int k) {
    const std::size_t i =
        (static_cast<std::size_t>(e) * kHidden + row) * kLatent + k;
    const std::uint8_t byte = up_codes[i / 2];
    return E2m1(i % 2 == 0 ? byte & 15 : byte >> 4) * E8m0(up_scales[i / 32]);
  };
  const auto down_weight = [&](int e, int row, int k) {
    const std::size_t i =
        (static_cast<std::size_t>(e) * kLatent + row) * kHidden + k;
    const std::uint8_t byte = down_codes[i / 2];
    return E2m1(i % 2 == 0 ? byte & 15 : byte >> 4) * E8m0(down_scales[i / 32]);
  };
  const auto activation = [](double acc) {
    const float h = Bf16ToF32(F32ToBf16(static_cast<float>(acc)));
    float t = Bf16ToF32(F32ToBf16(16.0F * std::tanh(h / 16.0F)));
    t = t < 0.0F ? 0.0F : t;
    return Bf16ToF32(F32ToBf16(t * t));
  };
  double worst_hidden = 0.0;
  double worst_out = 0.0;
  for (int t = 0; t < kTokens; t += 13) {
    for (int s = 0; s < kSlots; s += 3) {
      const int a = t * kSlots + s;
      const int e = ids[a];
      for (int o = 0; o < kHidden; o += 37) {
        double sum = 0.0;
        double magnitude = 0.0;
        for (int k = 0; k < kLatent; ++k) {
          const double v =
              up_weight(e, o, k) *
              Bf16ToF32(latent[static_cast<std::size_t>(t) * kLatent + k]);
          sum += v;
          magnitude += std::fabs(v);
        }
        const double got =
            Bf16ToF32(wide.hidden[static_cast<std::size_t>(a) * kHidden + o]);
        const double want = activation(sum);
        // One BF16 step of the pre-activation moves the square by about
        // 2^-7 of it; the sum itself by FP32 rounding.
        const double error = std::fabs(got - want) /
                             (std::fabs(want) + magnitude * 1e-3 + 1e-30);
        worst_hidden = std::max(worst_hidden, error);
        if (!(error <= 2e-2) && failures++ < 5)
          std::fprintf(stderr, "experts: hidden %d/%d: %.9g, reference %.9g\n",
                       a, o, got, want);
      }
      for (int o = 0; o < kLatent; o += 11) {
        double sum = 0.0;
        double magnitude = 0.0;
        for (int k = 0; k < kHidden; ++k) {
          const double v =
              down_weight(e, o, k) *
              Bf16ToF32(wide.hidden[static_cast<std::size_t>(a) * kHidden + k]);
          sum += v;
          magnitude += std::fabs(v);
        }
        const double want = sum * gates[a];
        const double got =
            Bf16ToF32(wide.out[static_cast<std::size_t>(a) * kLatent + o]);
        const double error =
            std::fabs(got - want) / ((magnitude * gates[a]) + 1e-30);
        worst_out = std::max(worst_out, error);
        if (!(error <= 1e-2) && failures++ < 5)
          std::fprintf(stderr, "experts: out %d/%d: %.9g, reference %.9g\n", a,
                       o, got, want);
      }
    }
  }
  std::printf(
      "%-22s %6d x %-6d %2d splits, largest relative error %.2e\n",
      "experts up", kHidden, kLatent,
      rocm::ProductSplits(rocm::WeightFormat::kMxfp4, kHidden, kLatent, kSlots),
      worst_hidden);
  std::printf(
      "%-22s %6d x %-6d %2d splits, largest relative error %.2e%s\n",
      "experts down", kLatent, kHidden,
      rocm::ProductSplits(rocm::WeightFormat::kMxfp4, kLatent, kHidden, kSlots),
      worst_out, failures == 0 ? "" : ", FAILED");
  return failures;
}

int RunCheck() {
  hipStream_t stream;
  Check(hipStreamCreate(&stream), "stream");
  int failures = 0;
  const DenseCase cases[] = {
      {"bf16 padded rows", Kind::kBf16, 200, 3072, false},
      {"bf16 768 columns", Kind::kBf16, 4608, 768, false},
      {"bf16 192 columns", Kind::kBf16, 18528, 192, false},
      {"mxfp8 16 splits", Kind::kMxfp8, 200, 4096, true},
      {"mxfp8 3 splits", Kind::kMxfp8, 1600, 3072, true},
      {"mxfp8 one split", Kind::kMxfp8, 4096, 3072, true},
      {"mxfp8 subnormal codes", Kind::kMxfp8, 512, 1024, false, true},
      {"mxint8 16 splits", Kind::kMxint8, 200, 4096, true},
      {"mxint8 3 splits", Kind::kMxint8, 1600, 3072, true},
      {"mxint8 one split", Kind::kMxint8, 4096, 3072, true},
      {"mxint8 768 columns", Kind::kMxint8, 4608, 768, false},
  };
  for (const DenseCase& c : cases)
    failures += CheckDense(c, stream);
  failures += CheckExperts(stream);
  Check(hipStreamDestroy(stream), "stream");
  std::printf("mistral5 products: %s\n", failures == 0 ? "ok" : "FAILED");
  return failures == 0 ? 0 : 1;
}

// ------------------------------------------------------------------ bench

constexpr double kRotation = 128e6;
constexpr std::size_t kPatternBytes = std::size_t{1} << 24;

/// `bytes` at `dst` as copies of `pattern`.
void Fill(std::uint8_t* dst, std::size_t bytes,
          const std::vector<std::uint8_t>& pattern) {
  for (std::size_t at = 0; at < bytes; at += pattern.size())
    Check(
        hipMemcpy(dst + at, pattern.data(),
                  std::min(pattern.size(), bytes - at), hipMemcpyHostToDevice),
        "upload");
}

class Timer {
public:
  Timer(hipStream_t stream, int repeats) : stream_(stream), repeats_(repeats) {
    Check(hipEventCreate(&start_), "event");
    Check(hipEventCreate(&stop_), "event");
  }
  ~Timer() {
    (void)hipEventDestroy(start_);
    (void)hipEventDestroy(stop_);
  }
  /// Seconds per call of run(i).
  double Time(const std::function<void(int)>& run) {
    for (int i = 0; i < 3; ++i)
      run(i);
    Check(hipEventRecord(start_, stream_), "record");
    for (int i = 0; i < repeats_; ++i)
      run(i);
    Check(hipEventRecord(stop_, stream_), "record");
    Check(hipEventSynchronize(stop_), "sync");
    float ms = 0.0F;
    Check(hipEventElapsedTime(&ms, start_, stop_), "elapsed");
    return ms / 1e3 / repeats_;
  }

private:
  hipStream_t stream_;
  int repeats_;
  hipEvent_t start_{};
  hipEvent_t stop_{};
};

struct BenchShape {
  const char* name;
  Kind kind;
  int rows;
  int cols;
  rocm::ProductOut out;
  int per_token;  ///< calls per decoded token
};

// Per token: 32 GDP blocks, 8 DSA blocks, 28 MoE and 4 dense FFNs.
constexpr BenchShape kShapes[] = {
    {"gdp in", Kind::kDense, 18528, 3072, rocm::ProductOut::kBf16, 32},
    {"gdp out", Kind::kDense, 3072, 1536, rocm::ProductOut::kBf16, 32},
    {"dsa qkv", Kind::kMxfp8, 4608, 3072, rocm::ProductOut::kBf16, 8},
    {"dsa wo", Kind::kMxfp8, 3072, 4096, rocm::ProductOut::kBf16, 8},
    {"dsa index q", Kind::kMxfp8, 512, 3072, rocm::ProductOut::kBf16, 8},
    {"dsa index kw", Kind::kDense, 132, 3072, rocm::ProductOut::kBf16, 8},
    {"router", Kind::kBf16, 512, 3072, rocm::ProductOut::kF32, 28},
    {"latent down", Kind::kDense, 768, 3072, rocm::ProductOut::kBf16, 28},
    {"latent up", Kind::kDense, 3072, 768, rocm::ProductOut::kBf16, 28},
    {"shared w1", Kind::kMxfp8, 4096, 3072, rocm::ProductOut::kBf16ClampedRelu2,
     28},
    {"shared w2", Kind::kMxfp8, 3072, 4096, rocm::ProductOut::kBf16, 28},
    {"dense w1", Kind::kMxfp8, 12288, 3072, rocm::ProductOut::kBf16ClampedRelu2,
     4},
    {"dense w2", Kind::kMxfp8, 3072, 12288, rocm::ProductOut::kBf16, 4},
    {"head", Kind::kDense, 262144, 3072, rocm::ProductOut::kF32, 1},
};

int RunBench(int rows, int repeats, Kind dense) {
  hipStream_t stream;
  Check(hipStreamCreate(&stream), "stream");
  Timer timer(stream, repeats);
  double token_seconds = 0.0;
  double token_bytes = 0.0;
  DeviceBuffer<std::uint16_t> x;
  x.Upload(RandomBf16(static_cast<std::size_t>(rows) * 12288, 1.0F));
  DeviceBuffer<std::uint8_t> out(static_cast<std::size_t>(rows) * 262144 * 4);
  std::printf("%d rows, %d repeats, pitch of 4096-byte rows %d\n", rows,
              repeats, rocm::ProductPitch(4096));
  for (BenchShape s : kShapes) {
    if (s.kind == Kind::kDense)
      s.kind = dense;
    const std::size_t n = static_cast<std::size_t>(s.rows) * s.cols;
    const double bytes = s.kind == Kind::kBf16 ? 2.0 * n : n * (1.0 + 1.0 / 32);
    const int copies =
        std::max(1, static_cast<int>(std::ceil(kRotation / bytes)));
    // One allocation of `copies` matrices, filled with a repeated random
    // block; MXFP8 scales of the checkpoint's range.
    const int pitch =
        rocm::ProductPitch(s.kind == Kind::kBf16 ? 2 * s.cols : s.cols);
    const std::size_t data_bytes = static_cast<std::size_t>(s.rows) * pitch;
    DeviceBuffer<std::uint8_t> data(static_cast<std::size_t>(copies) *
                                    data_bytes);
    DeviceBuffer<std::uint8_t> scales;
    if (s.kind == Kind::kBf16) {
      const auto w = RandomBf16(kPatternBytes / 2, 0.05F);
      std::vector<std::uint8_t> pattern(kPatternBytes);
      std::memcpy(pattern.data(), w.data(), pattern.size());
      Fill(data.get(), data.size(), pattern);
    } else {
      Fill(data.get(), data.size(),
           s.kind == Kind::kMxint8 ? RandomBytes(kPatternBytes)
                                   : RandomE4m3(kPatternBytes));
      scales.Reset(static_cast<std::size_t>(copies) * (n / 32));
      Fill(scales.get(), scales.size(),
           s.kind == Kind::kMxint8 ? RandomInt8Scales(kPatternBytes / 32, false)
                                   : RandomScales(kPatternBytes / 32, false));
    }
    Scratch scratch;
    scratch.Grow(FormatOf(s.kind), s.rows, s.cols, 1, 1);
    rocm::ProductArgs args;
    args.x = x.get();
    args.x_stride = s.cols;
    args.rows = rows;
    args.out = out.get();
    args.out_stride = s.rows;
    args.kind = s.out;
    const double seconds = timer.Time([&](int i) {
      const int c = i % copies;
      if (s.kind == Kind::kBf16)
        Check(rocm::ProductBf16({reinterpret_cast<const std::uint16_t*>(
                                     data.get() + c * data_bytes),
                                 s.rows, s.cols, pitch / 2},
                                args, scratch.view(), stream),
              "ProductBf16");
      else if (s.kind == Kind::kMxint8)
        Check(rocm::ProductDense({.format = rocm::WeightFormat::kMxint8,
                                  .data = data.get() + c * data_bytes,
                                  .exponents = scales.get() + c * (n / 32),
                                  .rows = s.rows,
                                  .cols = s.cols,
                                  .pitch = pitch},
                                 args, scratch.view(), stream),
              "ProductDense");
      else
        Check(rocm::ProductMxfp8(
                  {data.get() + c * data_bytes, scales.get() + c * (n / 32),
                   s.rows, s.cols, pitch},
                  args, scratch.view(), stream),
              "ProductMxfp8");
    });
    token_seconds += seconds * s.per_token;
    token_bytes += bytes * s.per_token;
    std::printf(
        "%-14s %6d x %-6d %5s %2d seg %9.1f us %7.1f GB/s  x%-2d %7.2f ms\n",
        s.name, s.rows, s.cols,
        s.kind == Kind::kBf16    ? "bf16"
        : s.kind == Kind::kMxfp8 ? "mxfp8"
                                 : "mxint8",
        rocm::ProductSplits(FormatOf(s.kind), s.rows, s.cols, 1), seconds * 1e6,
        bytes / seconds / 1e9, s.per_token, seconds * s.per_token * 1e3);
  }

  // The routed experts of one MoE layer: 512 experts, ten per token, a new
  // draw per call.
  {
    constexpr int kExperts = 512;
    constexpr int kSlots = 10;
    constexpr int kLatent = 768;
    constexpr int kHidden = 4096;
    const std::size_t per_expert = static_cast<std::size_t>(kHidden) * kLatent;
    const int up_pitch = rocm::ProductPitch(kLatent / 2);
    const int down_pitch = rocm::ProductPitch(kHidden / 2);
    DeviceBuffer<std::uint8_t> up_codes(static_cast<std::size_t>(kExperts) *
                                        kHidden * up_pitch);
    DeviceBuffer<std::uint8_t> down_codes(static_cast<std::size_t>(kExperts) *
                                          kLatent * down_pitch);
    DeviceBuffer<std::uint8_t> up_scales(kExperts * per_expert / 32);
    DeviceBuffer<std::uint8_t> down_scales(kExperts * per_expert / 32);
    Fill(up_codes.get(), up_codes.size(), RandomBytes(kPatternBytes));
    Fill(down_codes.get(), down_codes.size(), RandomBytes(kPatternBytes));
    Fill(up_scales.get(), up_scales.size(),
         RandomScales(kPatternBytes / 32, false));
    Fill(down_scales.get(), down_scales.size(),
         RandomScales(kPatternBytes / 32, false));
    const int assignments = rows * kSlots;
    constexpr int kDraws = 64;
    std::vector<std::int32_t> ids(static_cast<std::size_t>(kDraws) *
                                  assignments);
    std::uniform_int_distribution<int> expert(0, kExperts - 1);
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const std::size_t token_first = i - i % kSlots;
      int e;
      do {
        e = expert(rng);
      } while (std::find(ids.begin() + token_first, ids.begin() + i, e) !=
               ids.begin() + i);
      ids[i] = e;
    }
    DeviceBuffer<std::int32_t> d_ids;
    d_ids.Upload(ids);
    DeviceBuffer<float> gates;
    gates.Upload(std::vector<float>(assignments, 0.1F));
    DeviceBuffer<std::uint16_t> latent;
    latent.Upload(RandomBf16(static_cast<std::size_t>(rows) * kLatent, 1.0F));
    DeviceBuffer<std::uint16_t> hidden(static_cast<std::size_t>(assignments) *
                                       kHidden);
    DeviceBuffer<std::uint16_t> expert_out(
        static_cast<std::size_t>(assignments) * kLatent);
    DeviceBuffer<std::int32_t> order(assignments);
    DeviceBuffer<std::int32_t> chunks(
        3 *
        static_cast<std::size_t>(rocm::MaxExpertChunks(assignments, kExperts)));
    DeviceBuffer<std::int32_t> chunk_count(1);
    Scratch scratch;
    scratch.Grow(rocm::WeightFormat::kMxfp4, kHidden, kLatent, kSlots,
                 assignments);
    scratch.Grow(rocm::WeightFormat::kMxfp4, kLatent, kHidden, kSlots,
                 assignments);
    const rocm::Mxfp4Experts w1{up_codes.get(), up_scales.get(), kExperts,
                                kHidden,        kLatent,         up_pitch};
    const rocm::Mxfp4Experts w2{down_codes.get(), down_scales.get(),
                                kExperts,         kLatent,
                                kHidden,          down_pitch};
    const double seconds = timer.Time([&](int i) {
      rocm::ExpertArgs a;
      a.latent = latent.get();
      a.ids = d_ids.get() + static_cast<std::size_t>(i % kDraws) * assignments;
      a.gates = gates.get();
      a.hidden = hidden.get();
      a.out = expert_out.get();
      a.tokens = rows;
      a.slots = kSlots;
      Check(rocm::ExpertProductsWmma(
                w1, w2, a, {order.get(), chunks.get(), chunk_count.get()},
                scratch.view(), stream),
            "ExpertProductsWmma");
    });
    // Distinct experts read per call: at most all of them.
    const double read = std::min<double>(assignments, kExperts) * 2.0 *
                        per_expert * (0.5 + 1.0 / 32);
    token_seconds += seconds * 28;
    token_bytes += read * 28;
    std::printf(
        "%-14s %6d x %-6d %5s %2d/%-2d %8.1f us %7.1f GB/s  x%-2d %7.2f ms\n",
        "experts", kHidden, kLatent, "mxfp4",
        rocm::ProductSplits(rocm::WeightFormat::kMxfp4, kHidden, kLatent,
                            kSlots),
        rocm::ProductSplits(rocm::WeightFormat::kMxfp4, kLatent, kHidden,
                            kSlots),
        seconds * 1e6, read / seconds / 1e9, 28, seconds * 28 * 1e3);
  }
  std::printf("products per pass: %.2f ms, %.2f GB, %.1f GB/s; %.1f passes/s\n",
              token_seconds * 1e3, token_bytes / 1e9,
              token_bytes / token_seconds / 1e9, 1.0 / token_seconds);
  Check(hipStreamDestroy(stream), "stream");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "check";
    if (mode == "check")
      return RunCheck();
    if (mode == "bench") {
      const int rows = argc > 2 ? std::atoi(argv[2]) : 1;
      const int repeats = argc > 3 ? std::atoi(argv[3]) : 50;
      const std::string weights = argc > 4 ? argv[4] : "mxint8";
      Require(rows >= 1 && rows * 10 <= rocm::kMaxGroupedAssignments &&
                  repeats >= 1 && (weights == "mxint8" || weights == "bf16"),
              "bad arguments");
      return RunBench(rows, repeats,
                      weights == "bf16" ? Kind::kBf16 : Kind::kMxint8);
    }
    std::fprintf(stderr,
                 "usage: mistral5_products_test check | bench [ROWS [REPEATS "
                 "[mxint8|bf16]]]\n");
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mistral5_products_test: %s\n", e.what());
    return 1;
  }
}
