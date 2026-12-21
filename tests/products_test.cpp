// The matrix products of kernels/rocm/gemm.hpp without the model.
//
//   mistral5_products_test check
//   mistral5_products_test bench [ROWS [REPEATS [mxint8|bf16|q8_0]]]
//
// check: random BF16, MXFP8, MXINT8, Q8_0 and MXFP4 matrices (scales across
// the E8M0 and F16 ranges, zero and subnormal codes) against a
// double-precision reference, and every activation row's outputs
// bit-identical whatever the number of rows in the product (one row, the
// decode kernel's widths and the prefill kernel's; a prompt's one to eight
// rows on the matrix cores as the prefill kernel's). Also the GGUF upload's
// repacks (spec gguf.md 3.3, 4): Q8_0 rows in the update reorder, MXFP4
// nibble pairs and pair planes, the decay rate and the Q8_0 embedding
// lookup. And the screened head (head_screen.hpp) against the whole head:
// the same argmax, every candidate's logit bit for bit, every row left out
// below the largest. And the indexer's scores bit for bit against a host
// emulation, its two top-k kernels against a host selection.
//
// bench: the trunk's products at Mistral 5 Nano's shapes with ROWS rows
// (default 1), each timed over distinct copies of its weights (at least
// 128 MB, more than Strix Halo's 32 MB MALL), and their sum per token; the
// checkpoint's BF16 matrices as MXINT8 (default) or BF16, or (q8_0) every
// matrix but the router and the experts as Q8_0, as in Unsloth's GGUF.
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
#include "kernels/rocm/gguf_repack.hpp"
#include "kernels/rocm/head_screen.hpp"
#include "kernels/rocm/kernels.hpp"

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

double F16(std::uint16_t h) {
  const int e = (h >> 10) & 31;
  const int m = h & 1023;
  const double v = e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25);
  return (h & 0x8000U) != 0 ? -v : v;
}

/// `v` rounded to F16: to nearest even, or (`toward_zero`, as
/// v_cvt_pkrtz) toward zero with magnitudes beyond 65504 kept at 65504.
double ToF16(double v, bool toward_zero) {
  const double a = std::fabs(v);
  if (a == 0.0)
    return v;
  if (a >= 65504.0 && (toward_zero || a < 65520.0))
    return std::copysign(65504.0, v);
  int k = 0;
  std::frexp(a, &k);
  const double ulp = std::ldexp(1.0, std::max(k - 11, -24));
  const double q = toward_zero ? std::floor(a / ulp) : std::nearbyint(a / ulp);
  return std::copysign(q * ulp, v);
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

/// Experts' codes (`[experts][rows][cols / 2]`) and scales in kMxfp4Planes
/// order, repacked on the device as the upload does.
struct PlaneExperts {
  DeviceBuffer<std::uint8_t> codes;
  DeviceBuffer<std::uint8_t> scales;
};
PlaneExperts UploadPlanes(const std::vector<std::uint8_t>& codes,
                          const std::vector<std::uint8_t>& scales, int experts,
                          int rows, int cols) {
  DeviceBuffer<std::uint8_t> raw_codes;
  DeviceBuffer<std::uint8_t> raw_scales;
  raw_codes.Upload(codes);
  raw_scales.Upload(scales);
  PlaneExperts p;
  p.codes.Reset(codes.size());
  p.scales.Reset(scales.size());
  const std::size_t code_bytes = static_cast<std::size_t>(rows) * cols / 2;
  const std::size_t scale_bytes = static_cast<std::size_t>(rows) * cols / 32;
  for (int e = 0; e < experts; ++e) {
    Check(rocm::RepackMxfp4Planes(
              raw_codes.get() + e * code_bytes, false, 0, rows, cols, rows,
              p.codes.get() + e * code_bytes, nullptr, nullptr),
          "RepackMxfp4Planes");
    Check(rocm::PlaneScales(raw_scales.get() + e * scale_bytes, 0, rows, cols,
                            rows, p.scales.get() + e * scale_bytes, nullptr),
          "PlaneScales");
  }
  Check(hipDeviceSynchronize(), "planes");
  return p;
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
  void GrowFloats(std::size_t floats) {
    if (floats > partials.size())
      partials.Reset(floats);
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
  kQ8_0,
  /// Bench shapes: a BF16 matrix of the checkpoint, kMxint8, kBf16 or kQ8_0.
  kDense,
};

rocm::WeightFormat FormatOf(Kind k) {
  switch (k) {
    case Kind::kBf16:
      return rocm::WeightFormat::kBf16;
    case Kind::kMxfp8:
      return rocm::WeightFormat::kMxfp8;
    case Kind::kQ8_0:
      return rocm::WeightFormat::kQ8_0;
    default:
      return rocm::WeightFormat::kMxint8;
  }
}

/// Q8_0 scales as F16 bits: magnitudes of llama.cpp's amax / 127 for
/// weights of the checkpoint's range, with `extremes` some zero, subnormal,
/// negative or large.
std::vector<std::uint16_t> RandomQ8Scales(std::size_t count, bool extremes) {
  static constexpr std::uint16_t kEdges[] = {0x0000, 0x0001, 0x0200, 0x03FF,
                                             0x0400, 0x8C00, 0xA000, 0x5000,
                                             0x5BFF, 0x3C00};
  std::uniform_int_distribution<int> exponent(3, 10);  // 2^-12 .. 2^-5
  std::uniform_int_distribution<int> mantissa(0, 1023);
  std::uniform_int_distribution<int> pick(0, 99);
  std::uniform_int_distribution<int> edge(0, sizeof(kEdges) / 2 - 1);
  std::vector<std::uint16_t> v(count);
  for (auto& d : v)
    d = static_cast<std::uint16_t>(extremes && pick(rng) < 10
                                       ? kEdges[edge(rng)]
                                       : (exponent(rng) << 10) | mantissa(rng));
  return v;
}

/// The bytes of F16 values.
std::vector<std::uint8_t> Bytes(const std::vector<std::uint16_t>& v) {
  std::vector<std::uint8_t> b(v.size() * 2);
  std::memcpy(b.data(), v.data(), b.size());
  return b;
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
  /// With a column copy (DenseMatrix::col_codes) and this fraction of the
  /// activations exact zeros (some negative zeros), as after ReLU^2.
  double zeros{-1.0};
};

/// Row counts of the product runs: one row (several rows of x), the GEMV's
/// widths, the skinny matrix-core kernel's and the prefill kernel's.
constexpr int kRowCounts[] = {1, 2, 3, 4, 5, 8, 9, 16, 17, 40, 130};
constexpr int kMaxRows = 130;

int CheckDense(const DenseCase& c, hipStream_t stream) {
  const std::size_t n = static_cast<std::size_t>(c.rows) * c.cols;
  auto x_host = RandomBf16(static_cast<std::size_t>(kMaxRows) * c.cols, 1.0F);
  if (c.zeros >= 0.0) {
    // Zeros clustered by column as in the model's hidden rows: a column is
    // zero in most rows or in few.
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> column_rate(static_cast<std::size_t>(c.cols));
    for (auto& rate : column_rate)
      rate = u(rng) < c.zeros ? 0.95 : 0.05;
    for (std::size_t i = 0; i < x_host.size(); ++i)
      if (u(rng) < column_rate[i % c.cols])
        x_host[i] = u(rng) < 0.1 ? 0x8000U : 0U;
  }
  std::vector<double> w_ref(n);
  std::vector<double> w_f16;
  std::vector<double> x_f16;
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
  } else if (c.kind == Kind::kQ8_0) {
    const auto w = RandomBytes(n);
    const auto d = RandomQ8Scales(n / 32, c.extremes);
    for (std::size_t i = 0; i < n; ++i)
      w_ref[i] = (static_cast<int>(w[i]) - 128) * F16(d[i / 32]);
    // The matrix-core kernels multiply F16 weights q * d, rounded once, by
    // activations converted to F16 toward zero.
    w_f16.resize(n);
    for (std::size_t i = 0; i < n; ++i)
      w_f16[i] = ToF16(w_ref[i], false);
    x_f16.resize(x_host.size());
    for (std::size_t i = 0; i < x_host.size(); ++i)
      x_f16[i] = ToF16(Bf16ToF32(x_host[i]), true);
    codes = UploadPitched(w, c.rows, c.cols, &pitch);
    scales.Upload(Bytes(d));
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
  DeviceBuffer<std::uint8_t> col_codes;
  DeviceBuffer<std::uint8_t> col_scales;
  if (c.zeros >= 0.0) {
    col_codes.Reset(n);
    col_scales.Reset(n / 32 * (c.kind == Kind::kQ8_0 ? 2 : 1));
    const rocm::DenseMatrix source{.format = FormatOf(c.kind),
                                   .data = codes.get(),
                                   .scales = scales.get(),
                                   .rows = c.rows,
                                   .cols = c.cols,
                                   .pitch = pitch};
    Check(rocm::BuildColumns(source, col_codes.get(), col_scales.get(), stream),
          "BuildColumns");
    scratch.GrowFloats(rocm::ColumnPartialFloats(c.rows));
  }

  const auto run = [&](int rows, int x_offset, rocm::ProductOut kind,
                       std::size_t out_bytes, bool prefill = false) {
    DeviceBuffer<std::uint8_t> out(static_cast<std::size_t>(rows) * c.rows *
                                   out_bytes);
    rocm::ProductArgs args;
    args.x = x.get() + static_cast<std::size_t>(x_offset) * c.cols;
    args.x_stride = c.cols;
    args.rows = rows;
    args.out = out.get();
    args.out_stride = c.rows;
    args.kind = kind;
    args.prefill = prefill;
    if (c.kind == Kind::kBf16)
      Check(rocm::ProductBf16(
                {reinterpret_cast<const std::uint16_t*>(codes.get()), c.rows,
                 c.cols, pitch / 2},
                args, scratch.view(), stream),
            "ProductBf16");
    else
      Check(rocm::ProductDense({.format = FormatOf(c.kind),
                                .data = codes.get(),
                                .scales = scales.get(),
                                .rows = c.rows,
                                .cols = c.cols,
                                .pitch = pitch,
                                .col_codes = col_codes.get(),
                                .col_scales = col_scales.get()},
                               args, scratch.view(), stream),
            "ProductDense");
    Check(hipStreamSynchronize(stream), "sync");
    return out.Download();
  };

  int failures = 0;
  double worst = 0.0;
  double worst_gemv = 0.0;
  double worst_exact = 0.0;
  for (const auto [kind, bytes] :
       {std::pair{rocm::ProductOut::kF32, std::size_t{4}},
        std::pair{rocm::ProductOut::kBf16, std::size_t{2}},
        std::pair{rocm::ProductOut::kBf16ClampedRelu2, std::size_t{2}}}) {
    const std::size_t row_bytes = static_cast<std::size_t>(c.rows) * bytes;
    // Row r's outputs of the widest run, which every run of the matrix-core
    // kernels must equal (also of up to kGemvRows rows of a prompt,
    // ProductArgs::prefill), and of a GEMV run of kGemvRows rows, which
    // every narrower run must equal.
    const auto wide = run(kMaxRows, 0, kind, bytes);
    for (const int rows : kRowCounts) {
      // One-row runs read rows 0, 7 and 129 of x; the others start at 0.
      const std::vector<int> offsets =
          rows == 1 ? std::vector<int>{0, 7, kMaxRows - 1}
                    : std::vector<int>{0};
      for (const int offset : offsets) {
        const auto out = run(rows, offset, kind, bytes);
        const bool gemv = rows <= rocm::kGemvRows;
        const int base =
            gemv ? std::min(offset, kMaxRows - rocm::kGemvRows) : 0;
        const auto narrow =
            gemv ? run(rocm::kGemvRows, base, kind, bytes) : wide;
        const int width = gemv ? rocm::kGemvRows : kMaxRows;
        for (int r = 0; r < rows; ++r) {
          if (std::memcmp(out.data() + r * row_bytes,
                          narrow.data() + (offset - base + r) * row_bytes,
                          row_bytes) != 0) {
            if (failures++ < 5)
              std::fprintf(stderr,
                           "%s: kind %d, row %d of a %d-row product differs "
                           "from the %d-row product\n",
                           c.name, static_cast<int>(kind), offset + r, rows,
                           width);
          }
        }
        if (!gemv)
          continue;
        const auto cores = run(rows, offset, kind, bytes, true);
        for (int r = 0; r < rows; ++r) {
          if (std::memcmp(cores.data() + r * row_bytes,
                          wide.data() + (offset + r) * row_bytes,
                          row_bytes) != 0) {
            if (failures++ < 5)
              std::fprintf(stderr,
                           "%s: kind %d, row %d of a %d-row prefill product "
                           "differs from the %d-row product\n",
                           c.name, static_cast<int>(kind), offset + r, rows,
                           kMaxRows);
          }
        }
      }
    }
    if (kind != rocm::ProductOut::kF32)
      continue;
    // The FP32 outputs of both kinds of kernel against the reference: every
    // ninth row of the widest run, the GEMV's kGemvRows rows.
    std::vector<float> values(wide.size() / 4);
    std::memcpy(values.data(), wide.data(), wide.size());
    const auto narrow = run(rocm::kGemvRows, 0, kind, bytes);
    std::vector<float> narrow_values(narrow.size() / 4);
    std::memcpy(narrow_values.data(), narrow.data(), narrow.size());
    // Q8_0's matrix-core outputs against the F16 operands they multiply;
    // their distance from the exact product is reported.
    struct Checked {
      int row;
      const float* values;
      double* worst;
      bool f16;
    };
    std::vector<Checked> checked;
    for (int r = 0; r < kMaxRows; r += 9)
      checked.push_back({r,
                         values.data() + static_cast<std::size_t>(r) * c.rows,
                         &worst, !w_f16.empty()});
    for (int r = 0; r < rocm::kGemvRows; ++r)
      checked.push_back(
          {r, narrow_values.data() + static_cast<std::size_t>(r) * c.rows,
           &worst_gemv, false});
    for (const auto& [r, row_values, row_worst, f16] : checked) {
      for (int o = 0; o < c.rows; ++o) {
        double sum = 0.0;
        double exact = 0.0;
        double magnitude = 0.0;
        for (int k = 0; k < c.cols; ++k) {
          const std::size_t wi = static_cast<std::size_t>(o) * c.cols + k;
          const std::size_t xi = static_cast<std::size_t>(r) * c.cols + k;
          const double t = w_ref[wi] * Bf16ToF32(x_host[xi]);
          exact += t;
          magnitude += std::fabs(t);
          sum += f16 ? w_f16[wi] * x_f16[xi] : t;
        }
        const double got = row_values[o];
        const double error = std::fabs(got - sum) / (magnitude + 1e-30);
        *row_worst = std::max(*row_worst, error);
        if (f16)
          worst_exact = std::max(worst_exact,
                                 std::fabs(got - exact) / (magnitude + 1e-30));
        if (!(error <= 1e-4)) {
          if (failures++ < 5)
            std::fprintf(stderr, "%s: row %d output %d: %.9g, reference %.9g\n",
                         c.name, r, o, got, sum);
        }
      }
    }
  }
  char f16_note[64] = "";
  if (!w_f16.empty())
    std::snprintf(f16_note, sizeof(f16_note), " (%.2e from exact)",
                  worst_exact);
  std::printf(
      "%-22s %6d x %-6d %2d splits, largest relative error %.2e%s, GEMV "
      "%.2e%s\n",
      c.name, c.rows, c.cols,
      rocm::ProductSplits(FormatOf(c.kind), c.rows, c.cols, 1), worst, f16_note,
      worst_gemv, failures == 0 ? "" : ", FAILED");
  return failures;
}

/// Each row's E8M0 scales within 5 of a base of its own drawn from
/// [lo, hi]: the checkpoint's expert rows spread by at most 5 (one by 32),
/// its matrices by 60, so that the fold holds (FoldExact) with a bias per
/// row.
std::vector<std::uint8_t> RowScales(std::size_t rows, int blocks, int lo,
                                    int hi) {
  std::uniform_int_distribution<int> base(lo, hi);
  std::uniform_int_distribution<int> offset(-5, 5);
  std::vector<std::uint8_t> v(rows * blocks);
  for (std::size_t r = 0; r < rows; ++r) {
    const int b = base(rng);
    for (int k = 0; k < blocks; ++k)
      v[r * blocks + k] = static_cast<std::uint8_t>(b + offset(rng));
  }
  return v;
}

/// The routed experts against a reference; `fold`: scales that fold
/// exactly (ExpertFoldKernel), compared with GemmKernel's outputs too.
int CheckExperts(hipStream_t stream, bool fold) {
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
  const auto up_scales =
      fold ? RowScales(static_cast<std::size_t>(kExperts) * kHidden,
                       kLatent / 32, 110, 126)
           : RandomScales(up_n / 32, false);
  const auto down_codes = RandomBytes(down_n / 2);
  const auto down_scales =
      fold ? RowScales(static_cast<std::size_t>(kExperts) * kLatent,
                       kHidden / 32, 95, 135)
           : RandomScales(down_n / 32, true);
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

  DeviceBuffer<std::uint8_t> d_up_scales;
  int up_pitch = 0;
  auto d_up_codes =
      UploadPitched(up_codes, kExperts * kHidden, kLatent / 2, &up_pitch);
  d_up_scales.Upload(up_scales);
  const PlaneExperts d_down =
      UploadPlanes(down_codes, down_scales, kExperts, kLatent, kHidden);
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
  rocm::Mxfp4Experts w1{d_up_codes.get(), d_up_scales.get(), kExperts,
                        kHidden,          kLatent,           up_pitch};
  rocm::Mxfp4Experts w2{d_down.codes.get(),
                        d_down.scales.get(),
                        kExperts,
                        kLatent,
                        kHidden,
                        0,
                        rocm::WeightFormat::kMxfp4Planes};
  int failures = 0;
  {
    bool up_exact = false;
    bool down_exact = false;
    Check(rocm::FoldExact(w1, &up_exact, stream), "FoldExact");
    Check(rocm::FoldExact(w2, &down_exact, stream), "FoldExact");
    // Without `fold` the down scales reach the E8M0 edges.
    if (up_exact != fold || down_exact != fold) {
      ++failures;
      std::fprintf(stderr, "experts: FoldExact up %d down %d, expected %d\n",
                   up_exact, down_exact, fold);
    }
    w1.fold = up_exact;
    w2.fold = down_exact;
  }

  struct Result {
    std::vector<std::uint16_t> hidden;
    std::vector<std::uint16_t> out;
  };
  const auto run = [&](int tokens, bool prefill = false) {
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
    a.prefill = prefill;
    Check(
        rocm::ExpertProductsWmma(
            w1, w2, a, {order.get(), chunks.get(), chunk_count.get()}, stream),
        "ExpertProductsWmma");
    Check(hipStreamSynchronize(stream), "sync");
    return Result{hidden.Download(), out.Download()};
  };

  // Up to kGemvRows tokens (the GEMV) against a run of kGemvRows tokens,
  // more (the matrix cores), and a prompt's few (ExpertArgs::prefill),
  // against the widest run.
  const Result wide = run(kTokens);
  const Result narrow = run(rocm::kGemvRows);
  for (const int tokens : {1, 2, 3, 8, 9, 17}) {
    for (const bool prefill : {false, true}) {
      if (prefill && tokens > rocm::kGemvRows)
        continue;
      const Result r = run(tokens, prefill);
      const bool gemv = tokens <= rocm::kGemvRows && !prefill;
      const Result& want = gemv ? narrow : wide;
      if (std::memcmp(r.hidden.data(), want.hidden.data(),
                      r.hidden.size() * 2) != 0 ||
          std::memcmp(r.out.data(), want.out.data(), r.out.size() * 2) != 0) {
        ++failures;
        std::fprintf(stderr,
                     "experts: %d tokens%s differ from the %d-token product\n",
                     tokens, prefill ? " (prefill)" : "",
                     gemv ? rocm::kGemvRows : kTokens);
      }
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
  // Every thirteenth token of the widest run, the first tokens of the GEMV's.
  for (const auto& [t, run_result] :
       std::vector<std::pair<int, const Result*>>{{0, &wide},
                                                  {13, &wide},
                                                  {26, &wide},
                                                  {39, &wide},
                                                  {0, &narrow},
                                                  {5, &narrow}}) {
    const Result& res = *run_result;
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
            Bf16ToF32(res.hidden[static_cast<std::size_t>(a) * kHidden + o]);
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
              Bf16ToF32(res.hidden[static_cast<std::size_t>(a) * kHidden + k]);
          sum += v;
          magnitude += std::fabs(v);
        }
        const double want = sum * gates[a];
        const double got =
            Bf16ToF32(res.out[static_cast<std::size_t>(a) * kLatent + o]);
        const double error =
            std::fabs(got - want) / ((magnitude * gates[a]) + 1e-30);
        worst_out = std::max(worst_out, error);
        if (!(error <= 1e-2) && failures++ < 5)
          std::fprintf(stderr, "experts: out %d/%d: %.9g, reference %.9g\n", a,
                       o, got, want);
      }
    }
  }
  // The fold against GemmKernel on the same weights.
  char versus[96] = "";
  if (fold) {
    w1.fold = false;
    w2.fold = false;
    const Result plain = run(kTokens);
    const auto differ = [](const std::vector<std::uint16_t>& a,
                           const std::vector<std::uint16_t>& b) {
      std::size_t n = 0;
      for (std::size_t i = 0; i < a.size(); ++i)
        n += a[i] != b[i] ? 1 : 0;
      return n;
    };
    std::snprintf(versus, sizeof(versus),
                  ", %zu of %zu hidden and %zu of %zu out differ from BF16",
                  differ(wide.hidden, plain.hidden), plain.hidden.size(),
                  differ(wide.out, plain.out), plain.out.size());
  }
  std::printf("%-22s %6d x %-6d largest relative error %.2e\n",
              fold ? "experts up (fold)" : "experts up", kHidden, kLatent,
              worst_hidden);
  std::printf("%-22s %6d x %-6d largest relative error %.2e%s%s\n",
              fold ? "experts down (fold)" : "experts down", kLatent, kHidden,
              worst_out, versus, failures == 0 ? "" : ", FAILED");
  return failures;
}

/// The GGUF repacks against host loops over random blocks (gguf.md 3.3, 4).
int CheckGgufRepack(hipStream_t stream) {
  int failures = 0;
  const auto fail = [&](const std::string& what) {
    std::printf("  gguf %s: FAILED\n", what.c_str());
    ++failures;
  };

  // Q8_0: 24 heads x 3 updates x 4 rows, stored update-major, repacked in
  // two chunks to destination rows offset by row0.
  {
    constexpr int kHeads = 24, kUpdates = 3, kPer = 4, kCols = 96;
    constexpr int kRows = kHeads * kUpdates * kPer;
    constexpr int kRow0 = 5;
    constexpr int kPerRow = kCols / 32;
    const std::vector<std::uint8_t> blocks =
        RandomBytes(static_cast<std::size_t>(kRows) * kPerRow * 34);
    const std::size_t pitch = rocm::ProductPitch(kCols);
    DeviceBuffer<std::uint8_t> src;
    src.Upload(blocks);
    DeviceBuffer<std::uint8_t> codes((kRow0 + kRows) * pitch);
    DeviceBuffer<std::uint16_t> scales(static_cast<std::size_t>(kRow0 + kRows) *
                                       kPerRow);
    codes.Zero();
    scales.Zero();
    const rocm::RowOrder order{kHeads, kUpdates, kPer};
    const int split = 100;
    Check(rocm::RepackQ8_0(src.get(), 0, split, kCols, order, kRow0,
                           codes.get(), pitch, scales.get(), stream),
          "RepackQ8_0");
    Check(rocm::RepackQ8_0(
              src.get() + static_cast<std::size_t>(split) * kPerRow * 34, split,
              kRows - split, kCols, order, kRow0, codes.get(), pitch,
              scales.get(), stream),
          "RepackQ8_0");
    Check(hipStreamSynchronize(stream), "sync");
    const auto got_codes = codes.Download();
    const auto got_scales = scales.Download();
    bool ok = true;
    for (int stored = 0; stored < kRows && ok; ++stored) {
      const int i = stored % kPer;
      const int h = (stored / kPer) % kHeads;
      const int u = stored / kPer / kHeads;
      const int row = kRow0 + (h * kUpdates + u) * kPer + i;
      for (int b = 0; b < kPerRow; ++b) {
        const std::uint8_t* block =
            blocks.data() +
            (static_cast<std::size_t>(stored) * kPerRow + b) * 34;
        const std::uint16_t d =
            static_cast<std::uint16_t>(block[0] | (block[1] << 8));
        ok = ok && got_scales[static_cast<std::size_t>(row) * kPerRow + b] == d;
        for (int j = 0; j < 32; ++j)
          ok = ok && got_codes[row * pitch + b * 32 + j] ==
                         static_cast<std::uint8_t>(block[2 + j] ^ 0x80U);
      }
    }
    if (!ok)
      fail("q8_0 update reorder");
  }

  // MXFP4: GGML's halves (element j < 16 low nibble of q[j], j + 16 its high
  // nibble) into pairs (element 2k low nibble of byte k).
  {
    constexpr int kRows = 37, kCols = 128, kPerRow = kCols / 32;
    const std::vector<std::uint8_t> blocks =
        RandomBytes(static_cast<std::size_t>(kRows) * kPerRow * 17);
    const std::size_t pitch = 80;
    DeviceBuffer<std::uint8_t> src;
    src.Upload(blocks);
    DeviceBuffer<std::uint8_t> codes(kRows * pitch);
    DeviceBuffer<std::uint8_t> scales(static_cast<std::size_t>(kRows) *
                                      kPerRow);
    Check(rocm::RepackMxfp4(src.get(), kRows, kCols, codes.get(), pitch,
                            scales.get(), stream),
          "RepackMxfp4");
    Check(hipStreamSynchronize(stream), "sync");
    const auto got_codes = codes.Download();
    const auto got_scales = scales.Download();
    bool ok = true;
    for (int r = 0; r < kRows; ++r) {
      for (int b = 0; b < kPerRow; ++b) {
        const std::uint8_t* block =
            blocks.data() + (static_cast<std::size_t>(r) * kPerRow + b) * 17;
        ok = ok &&
             got_scales[static_cast<std::size_t>(r) * kPerRow + b] == block[0];
        for (int e = 0; e < 32; ++e) {
          const std::uint8_t want =
              e < 16 ? block[1 + e] & 15U : block[1 + e - 16] >> 4;
          const std::uint8_t byte = got_codes[r * pitch + b * 16 + e / 2];
          const std::uint8_t have = e % 2 == 0 ? byte & 15U : byte >> 4;
          ok = ok && have == want;
        }
      }
    }
    if (!ok)
      fail("mxfp4 nibble order");

    // The same blocks into pair planes, in two chunks of rows (as bounced),
    // and the row repack's codes and scales through the planes' other path.
    constexpr std::int64_t kSplit = 20;
    const std::size_t plane_bytes = static_cast<std::size_t>(kRows) * kCols / 2;
    DeviceBuffer<std::uint8_t> planes(plane_bytes);
    DeviceBuffer<std::uint8_t> plane_scales(static_cast<std::size_t>(kRows) *
                                            kPerRow);
    DeviceBuffer<std::uint8_t> planes2(plane_bytes);
    DeviceBuffer<std::uint8_t> plane_scales2(static_cast<std::size_t>(kRows) *
                                             kPerRow);
    std::vector<std::uint8_t> rows_packed(plane_bytes);
    for (int r = 0; r < kRows; ++r)
      std::memcpy(rows_packed.data() + static_cast<std::size_t>(r) * kCols / 2,
                  got_codes.data() + r * pitch, kCols / 2);
    DeviceBuffer<std::uint8_t> packed;
    packed.Upload(rows_packed);
    for (const auto& [first, count] :
         {std::pair<std::int64_t, std::int64_t>{0, kSplit},
          std::pair<std::int64_t, std::int64_t>{kSplit, kRows - kSplit}}) {
      Check(rocm::RepackMxfp4Planes(src.get() + first * kPerRow * 17, true,
                                    first, count, kCols, kRows, planes.get(),
                                    plane_scales.get(), stream),
            "RepackMxfp4Planes");
      Check(rocm::RepackMxfp4Planes(packed.get() + first * kCols / 2, false,
                                    first, count, kCols, kRows, planes2.get(),
                                    nullptr, stream),
            "RepackMxfp4Planes");
      Check(rocm::PlaneScales(scales.get() + first * kPerRow, first, count,
                              kCols, kRows, plane_scales2.get(), stream),
            "PlaneScales");
    }
    Check(hipStreamSynchronize(stream), "sync");
    const auto got_planes = planes.Download();
    const auto got_planes2 = planes2.Download();
    const auto got_plane_scales = plane_scales.Download();
    const auto got_plane_scales2 = plane_scales2.Download();
    ok = got_planes == got_planes2 && got_plane_scales == got_plane_scales2;
    for (int r = 0; r < kRows; ++r)
      for (int b = 0; b < kPerRow; ++b) {
        ok =
            ok &&
            got_plane_scales[(static_cast<std::size_t>(b / 4) * kRows + r) * 4 +
                             b % 4] ==
                got_scales[static_cast<std::size_t>(r) * kPerRow + b];
        for (int k = 0; k < 16; ++k)
          ok = ok &&
               got_planes[(static_cast<std::size_t>(b) * 16 + k) * kRows + r] ==
                   got_codes[r * pitch + b * 16 + k];
      }
    if (!ok)
      fail("mxfp4 pair planes");
  }

  // The decay rate -exp(A_log).
  {
    std::vector<float> a_log(24);
    std::uniform_real_distribution<float> uniform(-3.0F, 3.0F);
    for (float& v : a_log)
      v = uniform(rng);
    DeviceBuffer<float> values;
    values.Upload(a_log);
    Check(rocm::NegExp(values.get(), 24, stream), "NegExp");
    Check(hipStreamSynchronize(stream), "sync");
    const auto got = values.Download();
    bool ok = true;
    for (int h = 0; h < 24; ++h) {
      const double want = -std::exp(static_cast<double>(a_log[h]));
      ok = ok && std::abs(got[h] - want) <= 4e-7 * std::abs(want);
    }
    if (!ok)
      fail("decay rate");
  }

  // The Q8_0 embedding: bf16((code - 128) d) per value, all three streams.
  {
    constexpr int kVocab = 64, kHidden = 3072, kPerRow = kHidden / 32;
    std::vector<std::uint8_t> codes =
        RandomBytes(static_cast<std::size_t>(kVocab) * kHidden);
    const std::vector<std::uint16_t> d =
        RandomQ8Scales(static_cast<std::size_t>(kVocab) * kPerRow, true);
    DeviceBuffer<std::uint8_t> table;
    table.Upload(codes);
    DeviceBuffer<std::uint8_t> table_scales;
    table_scales.Upload(Bytes(d));
    const std::vector<std::int32_t> tokens = {0, 63, 17, 17, 42, 1};
    DeviceBuffer<std::int32_t> ids;
    ids.Upload(tokens);
    const int count = static_cast<int>(tokens.size());
    DeviceBuffer<std::uint16_t> streams(static_cast<std::size_t>(count) * 3 *
                                        kHidden);
    const rocm::DenseMatrix matrix{.format = rocm::WeightFormat::kQ8_0,
                                   .data = table.get(),
                                   .scales = table_scales.get(),
                                   .rows = kVocab,
                                   .cols = kHidden,
                                   .pitch = kHidden};
    Check(rocm::EmbedStreams(matrix, ids.get(), streams.get(), count, stream),
          "EmbedStreams");
    Check(hipStreamSynchronize(stream), "sync");
    const auto got = streams.Download();
    bool ok = true;
    for (int t = 0; t < count; ++t) {
      for (int h = 0; h < kHidden; ++h) {
        const std::size_t at =
            static_cast<std::size_t>(tokens[t]) * kHidden + h;
        const float value =
            static_cast<float>(static_cast<int>(codes[at]) - 128) *
            static_cast<float>(F16(d[at / 32]));
        const std::uint16_t want = F32ToBf16(value);
        for (int s = 0; s < 3; ++s)
          ok = ok &&
               got[(static_cast<std::size_t>(t) * 3 + s) * kHidden + h] == want;
      }
    }
    if (!ok)
      fail("q8_0 embedding");
  }
  std::printf("  gguf repacks: %s\n", failures == 0 ? "ok" : "FAILED");
  return failures;
}

/// e4m3 code to its value (0x7F and 0xFF excluded).
float E4m3Value(std::uint8_t c) {
  const int e = (c >> 3) & 15;
  const int m = c & 7;
  const float v = e == 0
                      ? std::ldexp(static_cast<float>(m), -9)
                      : std::ldexp(1.0F + static_cast<float>(m) / 8.0F, e - 7);
  return (c & 0x80) != 0 ? -v : v;
}

/// The indexer's scores (AttentionScores) against a host emulation: per
/// head one FMA chain over the dimensions in order on the widened codes,
/// then the weighted ReLUs added in head order. Decode and verify passes
/// (FP32 FMA chains) bit for bit, for every tile they use; prefill passes
/// (matrix cores) within their summation's rounding, and a query's scores
/// the same bits in passes of different widths. Every e4m3 code, key scales
/// from 2^-14 to 2^9, query scales from 2^-12 to 2^-2.
int CheckIndexScores(hipStream_t stream) {
  int failures = 0;
  constexpr int kPosition = 3000;
  constexpr int kMaxTokens = 40;
  constexpr int kQueryDims = rocm::kIndexHeads * rocm::kIndexDim;
  constexpr int kLongest = kPosition + kMaxTokens;
  std::mt19937 rng(23);
  const auto code = [&] {
    auto c = static_cast<std::uint8_t>(rng());
    return (c & 0x7F) == 0x7F ? static_cast<std::uint8_t>(c ^ 1) : c;
  };
  std::vector<std::uint8_t> keys(static_cast<std::size_t>(kLongest) *
                                 rocm::kIndexDim);
  for (std::uint8_t& c : keys)
    c = code();
  std::vector<float> scales(kLongest);
  for (int s = 0; s < kLongest; ++s)
    scales[s] = s % 50 == 7 ? 0x1p9F
                : s % 50 == 8
                    ? 0x1p7F
                    : std::ldexp(1.0F, -2 - static_cast<int>(rng() % 13));
  // Queries: codes, a scale per head and the head weights.
  std::vector<std::uint8_t> q_codes(static_cast<std::size_t>(kMaxTokens) *
                                    kQueryDims);
  for (std::uint8_t& c : q_codes)
    c = code();
  std::vector<float> q_scales(kMaxTokens * rocm::kIndexHeads);
  for (float& x : q_scales)
    x = std::ldexp(1.0F, -2 - static_cast<int>(rng() % 11));
  std::vector<float> weights(kMaxTokens * rocm::kIndexHeads);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (float& w : weights)
    w = normal(rng) * 0.05F;
  // Both layouts of index_query: dequantized (decode) and FP16 codes
  // (prefill: 2^-8 times the values, then sigma * 2^16, then the weights).
  std::vector<float> dequantized(
      static_cast<std::size_t>(kMaxTokens) * rocm::kIndexQueryFloats, 0.0F);
  std::vector<float> halves = dequantized;
  for (int t = 0; t < kMaxTokens; ++t) {
    float* d = dequantized.data() +
               static_cast<std::size_t>(t) * rocm::kIndexQueryFloats;
    float* h =
        halves.data() + static_cast<std::size_t>(t) * rocm::kIndexQueryFloats;
    auto* h16 = reinterpret_cast<std::uint16_t*>(h);
    for (int i = 0; i < kQueryDims; ++i) {
      const std::uint8_t c =
          q_codes[static_cast<std::size_t>(t) * kQueryDims + i];
      d[i] =
          E4m3Value(c) * q_scales[t * rocm::kIndexHeads + i / rocm::kIndexDim];
      h16[i] =
          static_cast<std::uint16_t>(((c & 0x7F) << 7) | ((c & 0x80) << 8));
    }
    for (int k = 0; k < rocm::kIndexHeads; ++k) {
      d[kQueryDims + k] = weights[t * rocm::kIndexHeads + k];
      h[kQueryDims / 2 + k] = q_scales[t * rocm::kIndexHeads + k] * 0x1p16F;
      h[kQueryDims / 2 + rocm::kIndexHeads + k] =
          weights[t * rocm::kIndexHeads + k];
    }
  }
  // The host's scores, and per score a bound on the matrix cores' rounding:
  // 2^-19 of sum_h |w_h| sum_d |q_d k_d|, plus 2^-22 of the score.
  std::vector<float> want(static_cast<std::size_t>(kMaxTokens) * kLongest,
                          0.0F);
  std::vector<float> bound(want.size(), 0.0F);
  for (int t = 0; t < kMaxTokens; ++t) {
    const float* q = dequantized.data() +
                     static_cast<std::size_t>(t) * rocm::kIndexQueryFloats;
    for (int s = 0; s <= kPosition + t; ++s) {
      float score = 0.0F;
      double magnitude = 0.0;
      for (int h = 0; h < rocm::kIndexHeads; ++h) {
        float dot = 0.0F;
        double abs_sum = 0.0;
        for (int d = 0; d < rocm::kIndexDim; ++d) {
          const float k =
              E4m3Value(
                  keys[static_cast<std::size_t>(s) * rocm::kIndexDim + d]) *
              scales[s];
          dot = std::fma(q[h * rocm::kIndexDim + d], k, dot);
          abs_sum +=
              std::fabs(static_cast<double>(q[h * rocm::kIndexDim + d]) * k);
        }
        const float w = q[kQueryDims + h];
        const volatile float term = w * (dot > 0.0F ? dot : 0.0F);
        score = score + term;
        magnitude += std::fabs(static_cast<double>(w)) * abs_sum;
      }
      const std::size_t i = static_cast<std::size_t>(t) * kLongest + s;
      want[i] = score;
      bound[i] = static_cast<float>(std::ldexp(magnitude, -19) +
                                    std::ldexp(std::fabs(score), -22));
    }
  }
  DeviceBuffer<std::uint8_t> d_keys;
  d_keys.Upload(keys);
  DeviceBuffer<float> d_scales;
  d_scales.Upload(scales);
  DeviceBuffer<float> d_dequantized;
  d_dequantized.Upload(dequantized);
  DeviceBuffer<float> d_halves;
  d_halves.Upload(halves);
  DeviceBuffer<float> d_scores(want.size());
  const auto run = [&](int tokens, bool prefill) {
    d_scores.Zero();
    rocm::AttentionArgs args;
    args.cache.index = d_keys.get();
    args.cache.index_scales = d_scales.get();
    args.position = kPosition;
    args.tokens = tokens;
    args.top_k = 2048;
    args.index_query = prefill ? d_halves.get() : d_dequantized.get();
    args.scores = d_scores.get();
    args.score_stride = kLongest;
    args.prefill = prefill;
    Check(rocm::AttentionScores(args, stream), "AttentionScores");
    Check(hipStreamSynchronize(stream), "scores");
    return d_scores.Download();
  };
  for (const int tokens : {1, 3, 8}) {
    const auto got = run(tokens, false);
    std::size_t bad = 0;
    for (int t = 0; t < tokens; ++t)
      for (int s = 0; s <= kPosition + t; ++s) {
        const std::size_t i = static_cast<std::size_t>(t) * kLongest + s;
        bad += std::memcmp(&got[i], &want[i], sizeof(float)) != 0 ? 1 : 0;
      }
    if (bad != 0) {
      std::printf("  index scores, decode %d tokens: %zu differ\n", tokens,
                  bad);
      ++failures;
    }
  }
  const auto wide = run(kMaxTokens, true);
  // A prompt's widths: 13 rows, and 3 (fewer than a decode pass holds).
  const auto narrow = run(13, true);
  const auto few = run(3, true);
  std::size_t outside = 0;
  std::size_t moved = 0;
  double largest = 0.0;
  for (int t = 0; t < kMaxTokens; ++t)
    for (int s = 0; s <= kPosition + t; ++s) {
      const std::size_t i = static_cast<std::size_t>(t) * kLongest + s;
      const double error = std::fabs(static_cast<double>(wide[i]) - want[i]);
      largest = std::max(largest, error / std::max(1e-30, double{bound[i]}));
      outside += error > bound[i] ? 1 : 0;
      if (t < 13)
        moved += std::memcmp(&wide[i], &narrow[i], sizeof(float)) != 0 ? 1 : 0;
      if (t < 3)
        moved += std::memcmp(&wide[i], &few[i], sizeof(float)) != 0 ? 1 : 0;
    }
  std::printf(
      "  index scores, prefill: largest error %.2f of its bound, %zu outside, "
      "%zu differ between pass widths\n",
      largest, outside, moved);
  if (outside != 0 || moved != 0)
    ++failures;
  std::printf("  index scores: %s\n", failures == 0 ? "ok" : "FAILED");
  return failures;
}

/// The indexer's top-k kernels (AttentionTopK) on planted score rows
/// against a host reference: the top_k positions by score key (both zeros
/// one key), ties to the later position, ascending. Rows of random scores
/// of both signs, of scores rounded to few values (wide ties, -0 beside
/// +0), of scores crowding one 12-bit bin and of equal scores (the list
/// kernel's fallback), and of ties among the listed keys.
int CheckTopK(hipStream_t stream) {
  int failures = 0;
  constexpr int kTopK = 2048;
  const auto key_of = [](float x) {
    if (x == 0.0F)
      x = 0.0F;
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
  };
  struct TopKCase {
    const char* name;
    int position;
    int tokens;
    std::function<float(int, int, std::mt19937&)> score;  // (row, pos)
  };
  const std::vector<TopKCase> cases = {
      {"random", 60000, 6,
       [](int, int, std::mt19937& g) {
         return std::normal_distribution<float>(0.1F, 1.0F)(g);
       }},
      {"random short", 2046, 5,
       [](int, int, std::mt19937& g) {
         return std::normal_distribution<float>(0.0F, 1.0F)(g);
       }},
      {"few values", 50000, 4,
       [](int, int, std::mt19937& g) {
         const float x = std::normal_distribution<float>(0.0F, 1.0F)(g);
         const float r = std::round(x * 8.0F) / 8.0F;
         return r == 0.0F && (g() & 1) != 0 ? -0.0F : r;
       }},
      {"few values short", 6000, 3,
       [](int, int, std::mt19937& g) {
         return static_cast<float>(static_cast<int>(g() % 5)) * 0.25F;
       }},
      {"one bin", 40000, 3,
       [](int, int p, std::mt19937&) {
         return 1.0F + static_cast<float>(p % 4096) * 0x1p-23F;
       }},
      {"equal", 20000, 3, [](int, int, std::mt19937&) { return 0.0F; }},
      {"ties in the list", 70000, 4,
       [](int, int, std::mt19937& g) {
         // Multiples of 2^-12 in [1, 4): about 4,400 per 12-bit bin, each
         // value about six times.
         return 1.0F + static_cast<float>(g() % 12288) * 0x1p-12F;
       }},
  };
  std::mt19937 rng(17);
  for (const TopKCase& c : cases) {
    const int longest = c.position + c.tokens;
    // An odd stride: rows start at every alignment.
    const int stride = longest + 3;
    std::vector<float> scores(static_cast<std::size_t>(c.tokens) * stride,
                              0.0F);
    for (int t = 0; t < c.tokens; ++t)
      for (int p = 0; p <= c.position + t; ++p)
        scores[static_cast<std::size_t>(t) * stride + p] = c.score(t, p, rng);
    std::vector<std::int32_t> want(static_cast<std::size_t>(c.tokens) * kTopK,
                                   -1);
    for (int t = 0; t < c.tokens; ++t) {
      const int length = c.position + t + 1;
      if (length <= kTopK)
        continue;
      std::vector<std::pair<std::uint32_t, int>> ranked(length);
      for (int p = 0; p < length; ++p)
        ranked[p] = {key_of(scores[static_cast<std::size_t>(t) * stride + p]),
                     p};
      std::nth_element(ranked.begin(), ranked.begin() + kTopK, ranked.end(),
                       std::greater<>());
      std::vector<std::int32_t> kept(kTopK);
      for (int i = 0; i < kTopK; ++i)
        kept[i] = ranked[i].second;
      std::sort(kept.begin(), kept.end());
      std::copy(kept.begin(), kept.end(),
                want.begin() + static_cast<std::ptrdiff_t>(t) * kTopK);
    }
    DeviceBuffer<float> d_scores;
    d_scores.Upload(scores);
    DeviceBuffer<std::int32_t> d_sel(want.size());
    rocm::AttentionArgs args;
    args.position = c.position;
    args.tokens = c.tokens;
    args.top_k = kTopK;
    args.scores = d_scores.get();
    args.score_stride = stride;
    args.selection = d_sel.get();
    const std::pair<rocm::TopKKind, const char*> kinds[] = {
        {rocm::TopKKind::kRadix, "radix"}, {rocm::TopKKind::kList, "list"}};
    for (const auto& [kind, kind_name] : kinds) {
      Check(hipMemsetAsync(d_sel.get(), 0xFF, want.size() * 4, stream),
            "memset");
      Check(rocm::AttentionTopK(args, kind, stream), "AttentionTopK");
      Check(hipStreamSynchronize(stream), "top-k");
      const auto got = d_sel.Download();
      int bad_rows = 0;
      for (int t = 0; t < c.tokens; ++t)
        if (!std::equal(
                want.begin() + static_cast<std::ptrdiff_t>(t) * kTopK,
                want.begin() + static_cast<std::ptrdiff_t>(t + 1) * kTopK,
                got.begin() + static_cast<std::ptrdiff_t>(t) * kTopK))
          ++bad_rows;
      if (bad_rows != 0) {
        std::printf("  top-k %s, %s: %d of %d rows differ\n", c.name, kind_name,
                    bad_rows, c.tokens);
        ++failures;
      }
    }
  }
  std::printf("  top-k: %s\n", failures == 0 ? "ok" : "FAILED");
  return failures;
}

/// The screened head of an MXINT8 or Q8_0 head of random codes against the
/// whole head (ProductDense's GEMV): activation rows with a planted winner
/// (a row of codes 128 +- 100 by the signs of x), the even ones also with
/// an identical copy further down (a tie: the lower row wins), and the last
/// without one (so close to every row is a candidate).
int CheckScreen(Kind kind, hipStream_t stream) {
  constexpr int kRows = 40000;
  constexpr int kCols = 3072;
  constexpr int kTokens = rocm::kScreenTokens;
  const std::size_t n = static_cast<std::size_t>(kRows) * kCols;
  auto w = RandomBytes(n);
  std::vector<std::uint8_t> scale_bytes;
  std::vector<std::uint16_t> q8_scales;
  std::vector<std::uint8_t> e8_scales;
  if (kind == Kind::kQ8_0)
    q8_scales = RandomQ8Scales(n / 32, false);
  else
    e8_scales = RandomInt8Scales(n / 32, false);
  const auto x_host =
      RandomBf16(static_cast<std::size_t>(kTokens) * kCols, 1.0F);
  const auto copy_row = [&](int from, int to) {
    std::copy_n(w.begin() + static_cast<std::ptrdiff_t>(from) * kCols, kCols,
                w.begin() + static_cast<std::ptrdiff_t>(to) * kCols);
    for (int b = 0; b < kCols / 32; ++b) {
      const std::size_t s = static_cast<std::size_t>(from) * (kCols / 32) + b;
      const std::size_t d = static_cast<std::size_t>(to) * (kCols / 32) + b;
      if (kind == Kind::kQ8_0)
        q8_scales[d] = q8_scales[s];
      else
        e8_scales[d] = e8_scales[s];
    }
  };
  for (int t = 0; t + 1 < kTokens; ++t) {
    const int winner = 101 + 7 * t;
    for (int c = 0; c < kCols; ++c)
      w[static_cast<std::size_t>(winner) * kCols + c] =
          static_cast<std::uint8_t>(
              (x_host[static_cast<std::size_t>(t) * kCols + c] & 0x8000U) != 0
                  ? 28
                  : 228);
    if (t % 2 == 0)
      copy_row(winner, winner + 30000);
  }
  scale_bytes = kind == Kind::kQ8_0 ? Bytes(q8_scales) : e8_scales;
  int pitch = 0;
  const auto codes = UploadPitched(w, kRows, kCols, &pitch);
  DeviceBuffer<std::uint8_t> scales;
  scales.Upload(scale_bytes);
  DeviceBuffer<std::uint16_t> x;
  x.Upload(x_host);
  const rocm::DenseMatrix head{.format = FormatOf(kind),
                               .data = codes.get(),
                               .scales = scales.get(),
                               .rows = kRows,
                               .cols = kCols,
                               .pitch = pitch};
  DeviceBuffer<std::uint8_t> screen_codes(rocm::ScreenCodeBytes(head));
  DeviceBuffer<std::uint16_t> screen_scales(rocm::ScreenScaleBytes(head) / 2);
  DeviceBuffer<float> screen_bound(kRows);
  const rocm::ScreenMatrix screen{.codes = screen_codes.get(),
                                  .scales = screen_scales.get(),
                                  .bound = screen_bound.get(),
                                  .rows = kRows,
                                  .cols = kCols};
  Check(rocm::BuildScreen(head, screen, stream), "BuildScreen");
  DeviceBuffer<std::uint8_t> screen_scratch(rocm::ScreenScratchBytes(kRows));
  DeviceBuffer<std::uint64_t> argmax(kTokens);
  Scratch scratch;
  scratch.Grow(FormatOf(kind), kRows, kCols, 1, 1);
  DeviceBuffer<float> full(static_cast<std::size_t>(kTokens) * kRows);
  rocm::ProductArgs args;
  args.x = x.get();
  args.x_stride = kCols;
  args.rows = kTokens;
  args.out = full.get();
  args.out_stride = kRows;
  args.kind = rocm::ProductOut::kF32;
  Check(rocm::ProductDense(head, args, scratch.view(), stream), "ProductDense");
  Check(hipStreamSynchronize(stream), "sync");
  const auto whole = full.Download();

  int failures = 0;
  std::size_t fewest = n;
  std::size_t most = 0;
  for (const int tokens : {1, 3, kTokens}) {
    DeviceBuffer<float> logits(static_cast<std::size_t>(tokens) * kRows);
    Check(rocm::ScreenedHead(head, screen, x.get(), kCols, tokens, logits.get(),
                             screen_scratch.get(), argmax.get(), stream),
          "ScreenedHead");
    Check(hipStreamSynchronize(stream), "sync");
    const auto screened = logits.Download();
    const auto keys = argmax.Download();
    for (int t = 0; t < tokens; ++t) {
      const float* want = whole.data() + static_cast<std::size_t>(t) * kRows;
      const float* got = screened.data() + static_cast<std::size_t>(t) * kRows;
      const auto best =
          static_cast<int>(std::max_element(want, want + kRows) - want);
      std::size_t candidates = 0;
      bool ok = rocm::ArgmaxToken(keys[t]) == best;
      for (int r = 0; r < kRows; ++r) {
        if (std::isinf(got[r]) && got[r] < 0.0F) {
          ok = ok && want[r] < want[best];
        } else {
          ++candidates;
          ok = ok && std::memcmp(&got[r], &want[r], sizeof(float)) == 0;
        }
      }
      if (t + 1 < kTokens) {
        fewest = std::min(fewest, candidates);
        most = std::max(most, candidates);
        // The planted winner, and the lower of two equal rows.
        ok = ok && best == 101 + 7 * t;
      }
      if (!ok) {
        std::printf(
            "  screened head %s, %d rows, row %d: argmax %d, want %d (%zu "
            "candidates)\n",
            kind == Kind::kQ8_0 ? "q8_0" : "mxint8", tokens, t,
            rocm::ArgmaxToken(keys[t]), best, candidates);
        ++failures;
      }
    }
  }
  std::printf(
      "  screened head %-6s %d x %d: %s, %zu to %zu candidates with a "
      "winner\n",
      kind == Kind::kQ8_0 ? "q8_0" : "mxint8", kRows, kCols,
      failures == 0 ? "ok" : "FAILED", fewest, most);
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
      {"q8_0 16 splits", Kind::kQ8_0, 200, 4096, true},
      {"q8_0 3 splits", Kind::kQ8_0, 1600, 3072, true},
      {"q8_0 one split", Kind::kQ8_0, 4096, 3072, true},
      {"q8_0 768 columns", Kind::kQ8_0, 4608, 768, false},
      {"q8_0 192 columns", Kind::kQ8_0, 18528, 192, false},
      {"q8_0 columns", Kind::kQ8_0, 3072, 4096, true, false, 0.5},
      {"mxint8 columns", Kind::kMxint8, 1024, 12288, true, false, 0.7},
      {"mxfp8 columns", Kind::kMxfp8, 512, 4096, true, true, 0.9},
  };
  for (const DenseCase& c : cases)
    failures += CheckDense(c, stream);
  failures += CheckExperts(stream, false);
  failures += CheckExperts(stream, true);
  {
    // Every BF16 sum: the prefill kernels' activation tables.
    unsigned up = 0;
    unsigned relu2 = 0;
    Check(rocm::CheckActivationTables(&up, &relu2, stream),
          "CheckActivationTables");
    std::printf("activation tables: experts %u, relu2 %u of 65536 differ\n", up,
                relu2);
    if (up != 0 || relu2 != 0)
      ++failures;
  }
  failures += CheckGgufRepack(stream);
  failures += CheckScreen(Kind::kMxint8, stream);
  failures += CheckScreen(Kind::kQ8_0, stream);
  failures += CheckIndexScores(stream);
  failures += CheckTopK(stream);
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
  /// With a column copy, this fraction of the activations zero (the
  /// model's ReLU^2 hidden rows, measured on Mistral 5 Nano's decode).
  double zeros{-1.0};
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
    {"shared w2", Kind::kMxfp8, 3072, 4096, rocm::ProductOut::kBf16, 28, 0.51},
    {"dense w1", Kind::kMxfp8, 12288, 3072, rocm::ProductOut::kBf16ClampedRelu2,
     4},
    {"dense w2", Kind::kMxfp8, 3072, 12288, rocm::ProductOut::kBf16, 4, 0.72},
    {"head", Kind::kDense, 262144, 3072, rocm::ProductOut::kF32, 1},
};

int RunBench(int rows, int repeats, Kind dense) {
  const bool gguf = dense == Kind::kQ8_0;
  hipStream_t stream;
  Check(hipStreamCreate(&stream), "stream");
  Timer timer(stream, repeats);
  double token_seconds = 0.0;
  double token_bytes = 0.0;
  DeviceBuffer<std::uint16_t> x;
  const auto x_host = RandomBf16(static_cast<std::size_t>(rows) * 12288, 1.0F);
  x.Upload(x_host);
  DeviceBuffer<std::uint8_t> out(static_cast<std::size_t>(rows) * 262144 * 4);
  std::printf("%d rows, %d repeats, pitch of 4096-byte rows %d\n", rows,
              repeats, rocm::ProductPitch(4096));
  for (BenchShape s : kShapes) {
    if (s.kind == Kind::kDense || (gguf && s.kind == Kind::kMxfp8))
      s.kind = dense;
    const std::size_t n = static_cast<std::size_t>(s.rows) * s.cols;
    const double bytes = s.kind == Kind::kBf16   ? 2.0 * n
                         : s.kind == Kind::kQ8_0 ? n * (1.0 + 2.0 / 32)
                                                 : n * (1.0 + 1.0 / 32);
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
           s.kind == Kind::kMxfp8 ? RandomE4m3(kPatternBytes)
                                  : RandomBytes(kPatternBytes));
      const std::size_t scale_bytes = s.kind == Kind::kQ8_0 ? 2 : 1;
      scales.Reset(static_cast<std::size_t>(copies) * (n / 32) * scale_bytes);
      Fill(scales.get(), scales.size(),
           s.kind == Kind::kMxint8 ? RandomInt8Scales(kPatternBytes / 32, false)
           : s.kind == Kind::kQ8_0
               ? Bytes(RandomQ8Scales(kPatternBytes / 32, false))
               : RandomScales(kPatternBytes / 32, false));
    }
    Scratch scratch;
    scratch.Grow(FormatOf(s.kind), s.rows, s.cols, 1, 1);
    DeviceBuffer<std::uint8_t> col_codes;
    DeviceBuffer<std::uint8_t> col_scales;
    DeviceBuffer<std::uint16_t> sparse_x;
    if (s.zeros >= 0.0 && s.kind != Kind::kBf16) {
      // A column copy of every copy of the weights.
      const std::size_t scale_bytes = s.kind == Kind::kQ8_0 ? 2 : 1;
      col_codes.Reset(static_cast<std::size_t>(copies) * n);
      col_scales.Reset(static_cast<std::size_t>(copies) * (n / 32) *
                       scale_bytes);
      for (int c = 0; c < copies; ++c)
        Check(rocm::BuildColumns(
                  {.format = FormatOf(s.kind),
                   .data = data.get() + c * data_bytes,
                   .scales = scales.get() + c * (n / 32) * scale_bytes,
                   .rows = s.rows,
                   .cols = s.cols,
                   .pitch = pitch},
                  col_codes.get() + c * n,
                  col_scales.get() + c * (n / 32) * scale_bytes, stream),
              "BuildColumns");
      scratch.GrowFloats(rocm::ColumnPartialFloats(s.rows));
      std::vector<std::uint16_t> host = x_host;
      std::uniform_real_distribution<double> u(0.0, 1.0);
      for (auto& v : host)
        if (u(rng) < s.zeros)
          v = 0;
      sparse_x.Upload(host);
    }
    rocm::ProductArgs args;
    args.x = sparse_x.get() != nullptr ? sparse_x.get() : x.get();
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
      else
        Check(rocm::ProductDense(
                  {.format = FormatOf(s.kind),
                   .data = data.get() + c * data_bytes,
                   .scales = scales.get() +
                             c * (n / 32) * (s.kind == Kind::kQ8_0 ? 2 : 1),
                   .rows = s.rows,
                   .cols = s.cols,
                   .pitch = pitch,
                   .col_codes = col_codes.get() == nullptr
                                    ? nullptr
                                    : col_codes.get() + c * n,
                   .col_scales = col_scales.get() == nullptr
                                     ? nullptr
                                     : col_scales.get() +
                                           c * (n / 32) *
                                               (s.kind == Kind::kQ8_0 ? 2 : 1)},
                  args, scratch.view(), stream),
              "ProductDense");
    });
    token_seconds += seconds * s.per_token;
    token_bytes += bytes * s.per_token;
    std::printf(
        "%-14s %6d x %-6d %5s %2d seg %9.1f us %7.1f GB/s  x%-2d %7.2f ms\n",
        s.name, s.rows, s.cols,
        s.kind == Kind::kBf16    ? "bf16"
        : s.kind == Kind::kMxfp8 ? "mxfp8"
        : s.kind == Kind::kQ8_0  ? "q8_0"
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
    DeviceBuffer<std::uint8_t> up_codes(static_cast<std::size_t>(kExperts) *
                                        kHidden * up_pitch);
    // The down matrices in pair planes (random bytes: any order).
    DeviceBuffer<std::uint8_t> down_codes(static_cast<std::size_t>(kExperts) *
                                          kLatent * kHidden / 2);
    DeviceBuffer<std::uint8_t> up_scales(kExperts * per_expert / 32);
    DeviceBuffer<std::uint8_t> down_scales(kExperts * per_expert / 32);
    Fill(up_codes.get(), up_codes.size(), RandomBytes(kPatternBytes));
    Fill(down_codes.get(), down_codes.size(), RandomBytes(kPatternBytes));
    // Scales in [114, 126]: every row folds (FoldExact), whatever its bias.
    std::vector<std::uint8_t> scale_pattern(kPatternBytes / 32);
    {
      std::uniform_int_distribution<int> e(114, 126);
      for (auto& v : scale_pattern)
        v = static_cast<std::uint8_t>(e(rng));
    }
    Fill(up_scales.get(), up_scales.size(), scale_pattern);
    Fill(down_scales.get(), down_scales.size(), scale_pattern);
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
    rocm::Mxfp4Experts w1{up_codes.get(), up_scales.get(), kExperts,
                          kHidden,        kLatent,         up_pitch};
    rocm::Mxfp4Experts w2{down_codes.get(),
                          down_scales.get(),
                          kExperts,
                          kLatent,
                          kHidden,
                          0,
                          rocm::WeightFormat::kMxfp4Planes};
    bool up_exact = false;
    bool down_exact = false;
    Check(rocm::FoldExact(w1, &up_exact, stream), "FoldExact");
    Check(rocm::FoldExact(w2, &down_exact, stream), "FoldExact");
    if (!up_exact || !down_exact)
      throw std::runtime_error("bench experts do not fold");
    // The fold kernel (counted per pass), then GemmKernel's BF16 weights.
    for (const bool fold : {true, false}) {
      w1.fold = fold;
      w2.fold = fold;
      const double seconds = timer.Time([&](int i) {
        rocm::ExpertArgs a;
        a.latent = latent.get();
        a.ids =
            d_ids.get() + static_cast<std::size_t>(i % kDraws) * assignments;
        a.gates = gates.get();
        a.hidden = hidden.get();
        a.out = expert_out.get();
        a.tokens = rows;
        a.slots = kSlots;
        Check(rocm::ExpertProductsWmma(
                  w1, w2, a, {order.get(), chunks.get(), chunk_count.get()},
                  stream),
              "ExpertProductsWmma");
      });
      // Distinct experts read per call: at most all of them.
      const double read = std::min<double>(assignments, kExperts) * 2.0 *
                          per_expert * (0.5 + 1.0 / 32);
      if (fold) {
        token_seconds += seconds * 28;
        token_bytes += read * 28;
      }
      std::printf(
          "%-14s %6d x %-6d %5s %2d/%-2d %8.1f us %7.1f GB/s  x%-2d %7.2f "
          "ms\n",
          fold ? "experts" : "experts bf16", kHidden, kLatent, "mxfp4", 1,
          1,  // no split reductions
          seconds * 1e6, read / seconds / 1e9, 28, seconds * 28 * 1e3);
      if (rows <= rocm::kExpertGemvTokens)
        break;  // the GEMV either way
    }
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
      Require(
          rows >= 1 && rows * 10 <= rocm::kMaxGroupedAssignments &&
              repeats >= 1 &&
              (weights == "mxint8" || weights == "bf16" || weights == "q8_0"),
          "bad arguments");
      return RunBench(rows, repeats,
                      weights == "bf16"   ? Kind::kBf16
                      : weights == "q8_0" ? Kind::kQ8_0
                                          : Kind::kMxint8);
    }
    std::fprintf(stderr,
                 "usage: mistral5_products_test check | bench [ROWS [REPEATS "
                 "[mxint8|bf16|q8_0]]]\n");
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mistral5_products_test: %s\n", e.what());
    return 1;
  }
}
