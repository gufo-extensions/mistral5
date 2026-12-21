// Weight formats and checkpoint binding.
//
//   mistral5_checkpoint_test quant               E4M3, E2M1, E8M0 and MXFP8
//                                                requantization, no model
//   mistral5_checkpoint_test checkpoint [MODEL]  binds every trunk and MTP
//                                                tensor; requantizes the
//                                                linears of
//                                                tests/fixtures/mxfp8_golden.json
//                                                (tools/reference/mxfp8_golden.py)

#include "checkpoint.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/sha256.hpp>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "config.hpp"
#include "quant.hpp"
#include "weights.hpp"

namespace m5 = gufo::models::mistral5;
namespace json = gufo::json;

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

// The nearest E4M3FN value to `value` after clamping, ties to the even code.
std::uint8_t NearestE4m3(float value) {
  const double target = std::clamp(static_cast<double>(value), -448.0, 448.0);
  std::uint8_t best = 0;
  double best_distance = std::numeric_limits<double>::infinity();
  for (int code = 0; code < 256; ++code) {
    if ((code & 0x7F) == 0x7F)
      continue;  // NaN
    const double candidate = m5::FromE4m3(static_cast<std::uint8_t>(code));
    if (std::signbit(candidate) != std::signbit(target) && candidate == 0.0)
      continue;  // keep the sign of zero
    const double distance = std::fabs(candidate - target);
    if (distance < best_distance ||
        (distance == best_distance && (code & 1) == 0 && (best & 1) != 0)) {
      best = static_cast<std::uint8_t>(code);
      best_distance = distance;
    }
  }
  return best;
}

int TestQuant() {
  std::vector<float> values = {
      0.0F,       -0.0F,       448.0F,         -448.0F,        449.0F,
      1e30F,      -1e30F,      464.0F,         480.0F,         0.015625F,
      0.0078125F, 0.00390625F, 1.0F / 1024.0F, 3.0F / 1024.0F, 1e-30F,
      1.0625F,    1.1875F,     17.0F,          19.0F,          -0.001F};
  // Every midpoint between neighbouring codes, and just beside it.
  for (int code = 0; code < 0x7E; ++code) {
    const float low = m5::FromE4m3(static_cast<std::uint8_t>(code));
    const float high = m5::FromE4m3(static_cast<std::uint8_t>(code + 1));
    const float middle = (low + high) / 2.0F;
    for (const float v : {middle, std::nextafter(middle, 0.0F),
                          std::nextafter(middle, 1000.0F), low, high}) {
      values.push_back(v);
      values.push_back(-v);
    }
  }
  std::mt19937 random(5);
  std::uniform_real_distribution<float> exponent(-12.0F, 9.5F);
  for (int i = 0; i < 200000; ++i) {
    const float v = std::exp2(exponent(random));
    values.push_back((i & 1) != 0 ? -v : v);
  }
  for (const float v : values) {
    const std::uint8_t got = m5::ToE4m3(v);
    const std::uint8_t want = NearestE4m3(v);
    Check(got == want, "ToE4m3(" + std::to_string(v) +
                           ") = " + std::to_string(got) + ", want " +
                           std::to_string(want));
  }
  Check(m5::ToE4m3(std::nanf("")) == 0x7F, "NaN code");
  for (int code = 0; code < 256; ++code) {
    if ((code & 0x7F) == 0x7F)
      continue;
    Check(m5::ToE4m3(m5::FromE4m3(static_cast<std::uint8_t>(code))) == code,
          "E4M3 round trip of " + std::to_string(code));
  }
  Check(m5::FromE4m3(0x7E) == 448.0F && m5::FromE4m3(0x01) == 1.0F / 512.0F,
        "E4M3 extremes");
  const float e2m1[16] = {0,     0.5F,  1,  1.5F,  2,  3,  4,  6,
                          -0.0F, -0.5F, -1, -1.5F, -2, -3, -4, -6};
  for (int n = 0; n < 16; ++n)
    Check(m5::FromE2m1(static_cast<std::uint8_t>(n)) == e2m1[n],
          "E2M1 " + std::to_string(n));
  Check(m5::FromE8m0(127) == 1.0F && m5::FromE8m0(120) == 1.0F / 128.0F,
        "E8M0");

  // Two rows of 64 with scales 2^-3 and 2^4; then a bad scale.
  std::vector<std::uint16_t> weights(128);
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const float v = (static_cast<float>(i) - 50.0F) * 0.37F;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    weights[i] = static_cast<std::uint16_t>(bits >> 16);
  }
  std::vector<float> scales = {0.125F, 0.125F, 16.0F, 16.0F};
  std::vector<std::uint8_t> codes(128);
  std::vector<std::uint8_t> exponents(4);
  std::string error;
  Check(m5::QuantizeMxfp8Rows(weights.data(), scales.data(), 2, 64, 32,
                              codes.data(), exponents.data(), &error),
        "MXFP8: " + error);
  for (std::size_t i = 0; i < codes.size(); ++i) {
    const float scale = scales[i / 32];
    Check(codes[i] == m5::ToE4m3(m5::FromBf16(weights[i]) / scale),
          "MXFP8 code " + std::to_string(i));
  }
  Check(exponents[0] == 124 && exponents[2] == 131, "MXFP8 exponents");
  scales[3] = 3.0F;
  Check(!m5::QuantizeMxfp8Rows(weights.data(), scales.data(), 2, 64, 32,
                               codes.data(), exponents.data(), &error),
        "a scale that is no power of two");

  // MXINT8: blocks of random magnitudes, a zero block, blocks at and just
  // past 127 * 2^k, a tiny block and an infinite weight.
  std::vector<std::uint16_t> blocks;
  const auto push = [&](float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    blocks.push_back(static_cast<std::uint16_t>(bits >> 16));
  };
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (int b = 0; b < 2000; ++b) {
    const float magnitude = std::exp2(exponent(random) - 8.0F);
    for (int i = 0; i < 32; ++i)
      push(normal(random) * magnitude);
  }
  for (int i = 0; i < 32; ++i)
    push(i % 2 == 0 ? 0.0F : -0.0F);
  for (const float top : {127.0F / 64.0F, 127.5F / 64.0F, 0.75F, 1e-38F})
    for (int i = 0; i < 32; ++i)
      push(i == 7 ? -top : top * static_cast<float>(i) / 40.0F);
  const std::size_t int8_blocks = blocks.size() / 32;
  std::vector<std::uint8_t> int8_codes(blocks.size());
  std::vector<std::uint8_t> int8_exponents(int8_blocks);
  Check(
      m5::QuantizeMxint8Rows(blocks.data(), 5, blocks.size() / 5,
                             int8_codes.data(), int8_exponents.data(), &error),
      "MXINT8: " + error);
  for (std::size_t b = 0; b < int8_blocks; ++b) {
    float amax = 0.0F;
    for (int i = 0; i < 32; ++i)
      amax = std::max(amax, std::fabs(m5::FromBf16(blocks[b * 32 + i])));
    const int k = static_cast<int>(int8_exponents[b]) - 127;
    const std::string at = "MXINT8 block " + std::to_string(b);
    if (amax == 0.0F) {
      Check(k == 0, at + ": zero block scale");
    } else {
      Check(amax <= std::ldexp(127.0F, k), at + ": scale too small");
      Check(k == -126 || amax > std::ldexp(127.0F, k - 1),
            at + ": scale not the smallest");
    }
    for (int i = 0; i < 32; ++i) {
      const std::size_t j = b * 32 + i;
      const float w = m5::FromBf16(blocks[j]);
      const float got = m5::FromMxint8(int8_codes[j], int8_exponents[b]);
      Check(int8_codes[j] >= 1, at + ": code -128");
      Check(got == std::ldexp(std::nearbyint(std::ldexp(w, -k)), k),
            at + ": code of column " + std::to_string(i));
      std::uint32_t bits = 0;
      std::memcpy(&bits, &got, 4);
      Check((bits & 0xFFFFU) == 0, at + ": not a BF16 value");
    }
  }
  const std::size_t edge = int8_blocks - 4;
  Check(int8_exponents[edge] == 121 && int8_codes[(edge) * 32 + 7] == 1,
        "MXINT8 at 127 * 2^-6");
  Check(int8_exponents[edge + 1] == 122, "MXINT8 just past 127 * 2^-6");
  Check(int8_exponents[edge + 3] == 1, "MXINT8 smallest scale");
  blocks[5] = 0x7F80;  // +inf
  Check(!m5::QuantizeMxint8Rows(blocks.data(), 1, 32, int8_codes.data(),
                                int8_exponents.data(), &error),
        "an infinite weight");

  // F16 against the compiler's conversion, over every F16 value and the
  // midpoints between neighbours (ties to even), and GGML's Q8_0 rounding.
  std::size_t f16_values = 0;
  for (std::uint32_t h = 0; h < 0x7C00U; ++h) {
    for (const float sign : {1.0F, -1.0F}) {
      const float v = sign * m5::FromF16(static_cast<std::uint16_t>(h));
      const float next = sign * m5::FromF16(static_cast<std::uint16_t>(h + 1));
      for (const float x : {v, (v + next) * 0.5F, std::nextafter(v, next)}) {
        const _Float16 want = static_cast<_Float16>(x);
        Check(m5::ToF16(x) == __builtin_bit_cast(std::uint16_t, want),
              "F16 of " + std::to_string(x));
        ++f16_values;
      }
    }
  }
  Check(m5::ToF16(65520.0F) == 0x7C00U && m5::ToF16(65519.0F) == 0x7BFFU,
        "F16 overflow");
  std::vector<float> row(64);
  for (std::size_t i = 0; i < row.size(); ++i)
    row[i] = (static_cast<float>(i) - 20.5F) * 0.01F;
  std::vector<std::uint8_t> q8_codes(64);
  std::vector<std::uint16_t> q8_scales(2);
  m5::QuantizeQ8_0Row(row.data(), 64, q8_codes.data(), q8_scales.data());
  for (std::size_t b = 0; b < 2; ++b) {
    float amax = 0.0F;
    for (std::size_t i = 0; i < 32; ++i)
      amax = std::max(amax, std::fabs(row[b * 32 + i]));
    const float d = m5::FromF16(q8_scales[b]);
    Check(q8_scales[b] == m5::ToF16(amax / 127.0F), "Q8_0 scale");
    for (std::size_t i = 0; i < 32; ++i) {
      const float w = row[b * 32 + i];
      const int q = static_cast<int>(q8_codes[b * 32 + i]) - 128;
      Check(q == static_cast<int>(std::roundf(w * (1.0F / (amax / 127.0F)))),
            "Q8_0 code");
      Check(std::fabs(static_cast<float>(q) * d - w) <= 0.51F * d + 1e-6F,
            "Q8_0 error");
    }
  }
  std::cout << "mistral5 quant: " << values.size() << " E4M3 values, "
            << int8_blocks << " MXINT8 blocks, " << f16_values
            << " F16 values ok\n";
  return 0;
}

json::Value LoadFixture() {
  std::filesystem::path path = GUFO_MISTRAL5_MXFP8_GOLDEN;
  if (!std::filesystem::exists(path)) {
    if (const char* directory = std::getenv("GUFO_FIXTURE_DIR"))
      path = std::filesystem::path(directory) / path.filename();
  }
  std::ifstream input(path, std::ios::binary);
  Check(static_cast<bool>(input), "cannot open " + path.string());
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return json::parse(buffer.str());
}

std::string Hex(const std::vector<std::uint8_t>& bytes) {
  gufo::crypto::Sha256Hasher hasher;
  hasher.Update(bytes);
  return hasher.FinishHex();
}

int TestCheckpoint(const std::string& model) {
  std::string error;
  const auto config = m5::LoadConfig(model, &error);
  Check(config.has_value(), "params.json: " + error);
  const auto opened = std::chrono::steady_clock::now();
  const auto source = m5::OpenConsolidatedCheckpoint(model, &error);
  Check(source != nullptr, "checkpoint: " + error);
  const auto weights = m5::BindCheckpoint(*source, *config, &error);
  Check(weights.has_value(), "bind: " + error);
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - opened)
          .count();

  std::size_t gdp = 0, attention = 0, moe = 0, dense = 0, experts = 0;
  for (const auto& block : weights->blocks) {
    gdp += block.gdp.has_value();
    attention += block.attention.has_value();
    moe += block.moe.has_value();
    dense += block.dense.has_value();
    if (block.moe)
      experts += block.moe->experts.size();
  }
  Check(weights->blocks.size() == 40 && gdp == 32 && attention == 8 &&
            moe == 28 && dense == 4 && experts == 28 * 512,
        "block counts");
  Check(weights->mtp.has_value() && weights->mtp->moe.experts.size() == 512,
        "MTP module");
  const auto vision = m5::BindVision(*source, *config, &error);
  Check(vision.has_value(), "vision: " + error);
  Check(vision->layers.size() == 30, "vision layers");
  std::size_t vision_tensors = 0;
  for (const m5::TensorRef* tensor : source->Tensors()) {
    const std::string& name = tensor->name;
    vision_tensors += name.starts_with("vision_encoder.") ||
                      name.starts_with("vision_language_adapter.") ||
                      name.starts_with("patch_merger.") ||
                      name.starts_with("pre_mm_projector_norm.");
  }
  Check(vision_tensors == 2 + 30 * 9 + 4, "the checkpoint holds " +
                                              std::to_string(vision_tensors) +
                                              " vision tensors, 276 bound");

  // Every block scale in the checkpoint is a positive power of two.
  std::size_t scale_tensors = 0;
  for (const m5::TensorRef* tensor : source->Tensors()) {
    if (!tensor->name.ends_with(".qscale_weight"))
      continue;
    Check(tensor->dtype == m5::StoredType::kF32, tensor->name + " not F32");
    for (std::size_t i = 0; i < tensor->bytes; i += 4) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, tensor->data + i, 4);
      const std::uint32_t biased = (bits >> 23) & 0xFF;
      Check((bits & 0x807FFFFFU) == 0 && biased != 0 && biased != 0xFF,
            tensor->name + " has a scale that is no power of two");
    }
    ++scale_tensors;
  }

  const json::Value fixture = LoadFixture();
  std::size_t checked = 0;
  for (const auto& entry : fixture.find("tensors")->items()) {
    const std::string name = entry.member_str("name");
    const m5::TensorRef* weight = source->Find(name + ".weight");
    const m5::TensorRef* scale = source->Find(name + ".qscale_weight");
    Check(weight != nullptr && scale != nullptr, "missing " + name);
    const std::size_t rows = entry.member_size("rows");
    const std::size_t cols = entry.member_size("cols");
    std::vector<std::uint8_t> codes(rows * cols);
    std::vector<std::uint8_t> exponents(rows * cols / 32);
    Check(m5::QuantizeMxfp8Rows(weight->data, scale->data, rows, cols, 32,
                                codes.data(), exponents.data(), &error),
          name + ": " + error);
    Check(Hex(codes) == entry.member_str("codes_sha256"),
          name + ": E4M3 codes differ from torch's");
    Check(Hex(exponents) == entry.member_str("exponents_sha256"),
          name + ": scale exponents differ");
    ++checked;
  }
  source->ReleasePages();

  // The disk cache identity: stable, and it changes with the files' contents
  // it covers.
  const std::string fingerprint = m5::CheckpointFingerprint(model, &error);
  Check(fingerprint.size() == 64, "fingerprint: " + error);
  Check(m5::CheckpointFingerprint(model, &error) == fingerprint,
        "the fingerprint changes between calls");
  Check(m5::CheckpointFingerprint(std::filesystem::path(model) / "missing",
                                  &error)
            .empty(),
        "a fingerprint for a missing checkpoint");

  std::cout << "mistral5 checkpoint: " << source->Tensors().size()
            << " tensors mapped and bound in " << seconds << " s, "
            << scale_tensors << " scale tensors are powers of two, " << checked
            << " linears requantize as in vLLM, fingerprint "
            << fingerprint.substr(0, 16) << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "quant")
      return TestQuant();
    if (mode == "checkpoint") {
      const char* model =
          argc > 2 ? argv[2] : std::getenv("GUFO_MISTRAL5_MODEL");
      if (model == nullptr || *model == '\0') {
        std::cout << "GUFO_MISTRAL5_MODEL is not set; skipping\n";
        return 77;
      }
      return TestCheckpoint(model);
    }
    std::cerr << "usage: mistral5_checkpoint_test quant | checkpoint [MODEL]\n";
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
}
