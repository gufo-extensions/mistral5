// The GPU vision encoder and projector against tools/reference/vision.py.
//
//   mistral5_vision_encoder_test fixture [MODEL]
//     Encodes the generated images of tests/fixtures/vision_golden.json that
//     carry embedding rows and compares them with the reference's BF16 path
//     (`embeddings_bf16`) and FP32 path (`embeddings_fp32`): the GPU's
//     distance to the FP32 path must stay near the BF16 reference's own.
//     Also checks that encoding is deterministic. MODEL is the checkpoint
//     directory or a GGUF trunk with its vision file (mmproj-*.gguf) beside
//     it (spec gguf.md 6).
//   mistral5_vision_encoder_test probe MODEL --image SPEC|FILE ...
//       [--ref REF.safetensors] [--ref-fp32 REF.safetensors] [--repeat N]
//     Times the encoder per image and, with `vision.py --save` files of the
//     same images (BF16 path, and --fp32), compares pixels, encoder rows and
//     embeddings.

#include "vision_encoder.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/image.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "checkpoint.hpp"
#include "config.hpp"
#include "gguf_model.hpp"
#include "kernels/rocm/device_model.hpp"
#include "tests/vision_generate.hpp"
#include "vision_image.hpp"
#include "weights.hpp"

namespace m5 = gufo::models::mistral5;
namespace json = gufo::json;

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

float FromBf16(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
  float v = 0.0F;
  std::memcpy(&v, &wide, 4);
  return v;
}

struct Loaded {
  std::unique_ptr<m5::WeightSource> source;
  m5::Config config;
  std::unique_ptr<m5::rocm::DeviceVision> vision;
  double seconds{0.0};
};

Loaded LoadVision(const std::string& model) {
  const auto t0 = std::chrono::steady_clock::now();
  std::string error;
  Loaded out;
  std::optional<m5::VisionWeights> weights;
  if (m5::IsGgufPath(model)) {
    m5::GgufFiles files = m5::FindGgufSidecars(model);
    files.mtp.clear();
    auto gguf = m5::GgufModel::Open(files, &error);
    Check(gguf != nullptr, "GGUF: " + error);
    out.config = gguf->config();
    weights = gguf->BindVision(&error);
    out.source = std::move(gguf);
  } else {
    auto config = m5::LoadConfig(model, &error);
    Check(config.has_value(), "params.json: " + error);
    out.config = *config;
    out.source = m5::OpenConsolidatedCheckpoint(model, &error);
    Check(out.source != nullptr, "checkpoint: " + error);
    weights = m5::BindVision(*out.source, out.config, &error);
  }
  Check(weights.has_value(), "vision weights: " + error);
  out.vision =
      m5::rocm::DeviceVision::Upload(*weights, *out.source, out.config, &error);
  Check(out.vision != nullptr, "vision upload: " + error);
  out.source->ReleasePages();
  out.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  return out;
}

struct Encoded {
  int patch_rows{0};
  int patch_cols{0};
  std::vector<std::uint16_t> embeddings;  ///< [tokens][model hidden]
  std::vector<std::uint16_t> encoder;     ///< [patches][hidden]
  double seconds{0.0};
};

Encoded Encode(m5::VisionEncoder& encoder, const m5::PreparedImage& image,
               int model_hidden, int hidden, std::uint16_t* device_out) {
  Encoded out;
  out.patch_rows = static_cast<int>(image.PatchRows(14));
  out.patch_cols = static_cast<int>(image.PatchColumns(14));
  const std::size_t patches =
      static_cast<std::size_t>(out.patch_rows) * out.patch_cols;
  std::vector<std::uint16_t> packed(patches * m5::rocm::kVisionPatchColumns);
  m5::PackPatches(image, 14, m5::rocm::kVisionPatchColumns, packed);
  const auto t0 = std::chrono::steady_clock::now();
  std::string error;
  Check(encoder.Encode(packed, out.patch_rows, out.patch_cols, device_out,
                       &error),
        error);
  Check(hipStreamSynchronize(encoder.stream()) == hipSuccess,
        "vision encoder stream failed");
  out.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  out.embeddings.resize(patches / 4 * model_hidden);
  out.encoder.resize(patches * hidden);
  Check(hipMemcpy(out.embeddings.data(), device_out, out.embeddings.size() * 2,
                  hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(out.encoder.data(), encoder.encoder_rows(),
                      out.encoder.size() * 2,
                      hipMemcpyDeviceToHost) == hipSuccess,
        "copy back failed");
  return out;
}

struct Diff {
  double rel{0.0};  ///< ||a - b|| / ||b||
  double max_abs{0.0};
  double cos{0.0};  ///< smallest row cosine
};

template<typename A, typename B>
Diff Compare(const std::vector<A>& a, const std::vector<B>& b,
             std::size_t width, float (*fa)(A), float (*fb)(B)) {
  Check(a.size() == b.size() && width > 0 && a.size() % width == 0,
        "compared rows differ in size");
  Diff d;
  d.cos = 1.0;
  double err = 0.0;
  double norm = 0.0;
  for (std::size_t r = 0; r < a.size() / width; ++r) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (std::size_t i = r * width; i < (r + 1) * width; ++i) {
      const double x = fa(a[i]);
      const double y = fb(b[i]);
      err += (x - y) * (x - y);
      norm += y * y;
      ab += x * y;
      aa += x * x;
      bb += y * y;
      d.max_abs = std::max(d.max_abs, std::fabs(x - y));
    }
    d.cos = std::min(d.cos, ab / std::sqrt(aa * bb));
  }
  d.rel = std::sqrt(err / norm);
  return d;
}

float Bf16Value(std::uint16_t v) {
  return FromBf16(v);
}
float FloatValue(float v) {
  return v;
}

std::vector<std::uint16_t> HexRows(const json::Value& rows) {
  std::vector<std::uint16_t> out;
  for (const auto& row : rows.items()) {
    const std::string& hex = row.str();
    Check(hex.size() % 4 == 0, "bad hex row");
    for (std::size_t i = 0; i < hex.size(); i += 4)
      out.push_back(static_cast<std::uint16_t>(
          std::stoul(hex.substr(i, 4), nullptr, 16)));
  }
  return out;
}

json::Value LoadFixture() {
  const std::string path = GUFO_MISTRAL5_VISION_GOLDEN;
  std::ifstream input(path, std::ios::binary);
  Check(static_cast<bool>(input), "cannot open " + path);
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return json::parse(buffer.str());
}

struct DeviceBuffer {
  std::uint16_t* data{nullptr};
  explicit DeviceBuffer(std::size_t values) {
    Check(hipMalloc(reinterpret_cast<void**>(&data),
                    std::max<std::size_t>(values, 1) * 2) == hipSuccess,
          "device allocation failed");
  }
  ~DeviceBuffer() {
    if (data != nullptr)
      static_cast<void>(hipFree(data));
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

int TestFixture(const std::string& model) {
  const json::Value fixture = LoadFixture();
  struct Case {
    std::string spec;
    std::vector<std::uint16_t> bf16;
    std::vector<std::uint16_t> fp32;
    m5::PreparedImage image;
  };
  std::vector<Case> cases;
  int max_patches = 0;
  for (const auto& entry : fixture.find("cases")->items()) {
    const json::Value* rows = entry.find("embeddings_bf16");
    if (rows == nullptr)
      continue;
    Case c;
    c.spec = entry.member_str("image");
    c.bf16 = HexRows(*rows);
    if (const json::Value* fp32 = entry.find("embeddings_fp32"))
      c.fp32 = HexRows(*fp32);
    c.image =
        m5::PrepareImage(m5::testing::ToRgb(m5::testing::Generate(c.spec)));
    max_patches = std::max(
        max_patches,
        static_cast<int>(c.image.PatchRows(14) * c.image.PatchColumns(14)));
    cases.push_back(std::move(c));
  }
  Check(!cases.empty(), "the fixture has no embedding rows");

  const Loaded loaded = LoadVision(model);
  const int hidden = static_cast<int>(loaded.config.vision->hidden_size);
  const int model_hidden = loaded.vision->model_hidden();
  std::string error;
  auto encoder = m5::VisionEncoder::Create(*loaded.vision, max_patches, &error);
  Check(encoder != nullptr, error);
  DeviceBuffer out(static_cast<std::size_t>(max_patches) / 4 * model_hidden);
  std::cout << "mistral5 vision: weights on the device in " << std::fixed
            << std::setprecision(1) << loaded.seconds << " s ("
            << loaded.vision->ResidentBytes() / (1 << 20) << " MiB)\n";

  // Squared distances to the FP32 path, pooled over the images: the GPU's
  // and the BF16 reference's, and the FP32 path's squared norm.
  double gpu_err = 0.0, ref_err = 0.0, exact_norm = 0.0;
  std::vector<Encoded> first;
  for (const Case& c : cases)
    first.push_back(Encode(*encoder, c.image, model_hidden, hidden, out.data));
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const Case& c = cases[i];
    const Encoded& e = first[i];
    // Again, after the other images: the scratch's history must not matter.
    const Encoded again =
        Encode(*encoder, c.image, model_hidden, hidden, out.data);
    Check(again.embeddings == e.embeddings,
          c.spec + ": encoding is not deterministic");
    Check(e.embeddings.size() == c.bf16.size(),
          c.spec + ": " + std::to_string(e.embeddings.size() / model_hidden) +
              " rows, the fixture has " +
              std::to_string(c.bf16.size() / model_hidden));
    const Diff to_bf16 =
        Compare(e.embeddings, c.bf16, model_hidden, Bf16Value, Bf16Value);
    std::cout << std::setprecision(4) << std::scientific << c.spec << ": "
              << e.embeddings.size() / model_hidden << " rows; vs BF16 ref rel "
              << to_bf16.rel << " (row cos >= " << std::fixed
              << std::setprecision(5) << to_bf16.cos << ")";
    if (!c.fp32.empty()) {
      const Diff to_fp32 =
          Compare(e.embeddings, c.fp32, model_hidden, Bf16Value, Bf16Value);
      const Diff ref_fp32 =
          Compare(c.bf16, c.fp32, model_hidden, Bf16Value, Bf16Value);
      std::cout << std::scientific << std::setprecision(4)
                << "; vs FP32 path rel " << to_fp32.rel
                << ", BF16 ref vs FP32 path rel " << ref_fp32.rel;
      double norm = 0.0;
      for (const std::uint16_t v : c.fp32)
        norm += static_cast<double>(FromBf16(v)) * FromBf16(v);
      gpu_err += to_fp32.rel * to_fp32.rel * norm;
      ref_err += ref_fp32.rel * ref_fp32.rel * norm;
      exact_norm += norm;
      // Single images scatter (0.5x to 1.3x the reference's distance on
      // five images); far beyond that is a bug.
      Check(to_fp32.rel <= 2.5 * ref_fp32.rel,
            c.spec +
                ": far further from the FP32 path than the BF16 "
                "reference");
    }
    std::cout << "\n";
    Check(to_bf16.rel < 0.12, c.spec + ": too far from the BF16 reference");
  }
  if (exact_norm > 0.0) {
    // The GPU runs the BF16 semantics with other summation orders (and P
    // in two BF16 parts): its distance to the exact path must be of the
    // BF16 reference's size.
    const double gpu = std::sqrt(gpu_err / exact_norm);
    const double ref = std::sqrt(ref_err / exact_norm);
    std::cout << std::scientific << std::setprecision(4)
              << "pooled distance to the FP32 path: GPU " << gpu
              << ", BF16 reference " << ref << "\n";
    Check(gpu <= 1.5 * ref,
          "further from the FP32 path than the BF16 reference");
  }
  std::cout << "mistral5 vision: " << cases.size()
            << " images encoded deterministically, within the reference's "
               "BF16 error\n";
  return 0;
}

struct RefTensor {
  std::vector<std::uint64_t> shape;
  const std::byte* data{nullptr};
};

std::vector<float> FloatValues(const RefTensor& t) {
  std::size_t n = 1;
  for (const auto d : t.shape)
    n *= d;
  std::vector<float> out(n);
  std::memcpy(out.data(), t.data, n * sizeof(float));
  return out;
}

using RefMap = std::map<std::string, RefTensor>;

RefMap OpenRef(const std::string& path,
               gufo::platform::ReadOnlyMappedFile* mapping) {
  RefMap ref;
  if (path.empty())
    return ref;
  std::string error;
  *mapping = gufo::platform::ReadOnlyMappedFile::Open(path, &error);
  Check(mapping->valid(), "cannot open " + path + ": " + error);
  const auto* bytes = reinterpret_cast<const std::byte*>(mapping->data());
  const auto header = gufo::safetensors::Parse({bytes, mapping->size()});
  for (const auto& t : header.tensors)
    ref[t.name] = {t.shape, bytes + header.payload_offset + t.begin};
  return ref;
}

int Probe(const std::string& model, const std::vector<std::string>& images,
          const std::string& ref_path, const std::string& ref32_path,
          int repeat) {
  gufo::platform::ReadOnlyMappedFile mapping;
  gufo::platform::ReadOnlyMappedFile mapping32;
  RefMap ref = OpenRef(ref_path, &mapping);
  RefMap ref32 = OpenRef(ref32_path, &mapping32);
  std::vector<m5::PreparedImage> prepared;
  int max_patches = 0;
  for (const std::string& spec : images) {
    m5::RgbImage rgb;
    if (spec.rfind("gen:", 0) == 0)
      rgb = m5::testing::ToRgb(m5::testing::Generate(spec));
    else
      rgb = m5::DecodeModelImage(gufo::core::ReadImageFile(spec));
    prepared.push_back(m5::PrepareImage(rgb));
    max_patches = std::max(max_patches,
                           static_cast<int>(prepared.back().PatchRows(14) *
                                            prepared.back().PatchColumns(14)));
    std::cout << spec << ": " << rgb.width << "x" << rgb.height << " -> "
              << prepared.back().grid.columns << "x"
              << prepared.back().grid.rows << " tokens\n";
  }
  const Loaded loaded = LoadVision(model);
  const int hidden = static_cast<int>(loaded.config.vision->hidden_size);
  const int model_hidden = loaded.vision->model_hidden();
  std::string error;
  auto encoder = m5::VisionEncoder::Create(*loaded.vision, max_patches, &error);
  Check(encoder != nullptr, error);
  DeviceBuffer out(static_cast<std::size_t>(max_patches) / 4 * model_hidden);
  std::cout << std::fixed << std::setprecision(1) << "weights "
            << loaded.seconds << " s, "
            << loaded.vision->ResidentBytes() / (1 << 20) << " MiB; scratch "
            << encoder->ScratchBytes() / (1 << 20) << " MiB\n";
  bool ok = true;
  for (std::size_t n = 0; n < images.size(); ++n) {
    std::vector<double> times;
    Encoded e;
    for (int k = 0; k < std::max(repeat, 1); ++k) {
      Encoded run =
          Encode(*encoder, prepared[n], model_hidden, hidden, out.data);
      if (k > 0 && run.embeddings != e.embeddings) {
        std::cout << "  run " << k << " differs from run 0\n";
        ok = false;
      }
      times.push_back(run.seconds);
      if (k == 0)
        e = std::move(run);
    }
    std::sort(times.begin(), times.end());
    const int patches = e.patch_rows * e.patch_cols;
    std::cout << images[n] << ": " << patches << " patches, " << patches / 4
              << " rows; encode " << std::setprecision(1) << times[0] * 1e3
              << " ms (median " << times[times.size() / 2] * 1e3 << " ms of "
              << times.size() << ")\n";
    const std::string key = std::to_string(n);
    if (ref.contains(key + ".pixels")) {
      const auto pixels = FloatValues(ref[key + ".pixels"]);
      const bool same = pixels.size() == prepared[n].pixels.size() &&
                        std::memcmp(pixels.data(), prepared[n].pixels.data(),
                                    pixels.size() * 4) == 0;
      std::cout << "  pixels " << (same ? "identical" : "DIFFER") << "\n";
      ok = ok && same;
    }
    for (const auto& [name, width, rows] :
         {std::tuple{std::string(".encoder"), hidden, &e.encoder},
          std::tuple{std::string(".embeddings"), model_hidden,
                     &e.embeddings}}) {
      const auto w = static_cast<std::size_t>(width);
      std::cout << std::scientific << std::setprecision(3) << "  "
                << name.substr(1) << ":";
      if (ref.contains(key + name)) {
        const Diff d = Compare(*rows, FloatValues(ref[key + name]), w,
                               Bf16Value, FloatValue);
        std::cout << " vs ref rel " << d.rel << " (max abs " << d.max_abs
                  << ")";
      }
      if (ref32.contains(key + name)) {
        const auto exact = FloatValues(ref32[key + name]);
        const Diff d = Compare(*rows, exact, w, Bf16Value, FloatValue);
        std::cout << "; vs FP32 path rel " << d.rel;
        if (ref.contains(key + name)) {
          const Diff r = Compare(FloatValues(ref[key + name]), exact, w,
                                 FloatValue, FloatValue);
          std::cout << ", ref vs FP32 path rel " << r.rel << " (ratio "
                    << std::fixed << std::setprecision(2) << d.rel / r.rel
                    << ")";
        }
      }
      std::cout << "\n";
    }
  }
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "fixture") {
      const char* model =
          argc > 2 ? argv[2] : std::getenv("GUFO_MISTRAL5_MODEL");
      if (model == nullptr || *model == '\0') {
        std::cout << "GUFO_MISTRAL5_MODEL is not set; skipping\n";
        return 77;
      }
      return TestFixture(model);
    }
    if (mode == "probe" && argc > 2) {
      std::vector<std::string> images;
      std::string ref;
      std::string ref32;
      int repeat = 3;
      for (int i = 3; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--image" && i + 1 < argc)
          images.emplace_back(argv[++i]);
        else if (flag == "--ref" && i + 1 < argc)
          ref = argv[++i];
        else if (flag == "--ref-fp32" && i + 1 < argc)
          ref32 = argv[++i];
        else if (flag == "--repeat" && i + 1 < argc)
          repeat = std::stoi(argv[++i]);
        else
          throw std::invalid_argument("unknown option " + flag);
      }
      Check(!images.empty(), "probe needs --image");
      return Probe(argv[2], images, ref, ref32, repeat);
    }
    std::cerr << "usage: mistral5_vision_encoder_test fixture [MODEL]\n"
                 "       mistral5_vision_encoder_test probe MODEL --image "
                 "SPEC|FILE ... [--ref REF.safetensors]\n"
                 "         [--ref-fp32 REF.safetensors] [--repeat N]\n";
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "mistral5_vision_encoder_test: " << error.what() << "\n";
    return 1;
  }
}
