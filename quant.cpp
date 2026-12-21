#include "quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>

namespace gufo::models::mistral5 {

std::uint8_t ToE4m3(float value) {
  if (std::isnan(value))
    return 0x7F;
  const std::uint8_t sign = std::signbit(value) ? 0x80 : 0x00;
  const double magnitude =
      std::min(static_cast<double>(std::fabs(value)), double{kE4m3Max});
  constexpr double kMinNormal = 0.015625;  // 2^-6
  if (magnitude < kMinNormal) {
    // Subnormals are multiples of 2^-9; code 8 is 2^-6, the smallest normal.
    const auto steps =
        static_cast<std::uint8_t>(std::nearbyint(magnitude * 512.0));
    return sign | steps;
  }
  int exponent = 0;
  const double fraction = std::frexp(magnitude, &exponent);  // [0.5, 1)
  exponent -= 1;                                             // value in [1, 2)
  auto mantissa =
      static_cast<int>(std::nearbyint((2.0 * fraction - 1.0) * 8.0));
  if (mantissa == 8) {
    mantissa = 0;
    ++exponent;
  }
  return sign | static_cast<std::uint8_t>(((exponent + 7) << 3) | mantissa);
}

float FromE4m3(std::uint8_t code) {
  const float sign = (code & 0x80) != 0 ? -1.0F : 1.0F;
  const int exponent = (code >> 3) & 0xF;
  const int mantissa = code & 0x7;
  if (exponent == 0xF && mantissa == 0x7)
    return std::nanf("");
  if (exponent == 0)
    return sign * std::ldexp(static_cast<float>(mantissa), -9);
  return sign *
         std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F, exponent - 7);
}

float FromE2m1(std::uint8_t nibble) {
  static constexpr float kValues[8] = {0.0F, 0.5F, 1.0F, 1.5F,
                                       2.0F, 3.0F, 4.0F, 6.0F};
  const float value = kValues[nibble & 0x7];
  return (nibble & 0x8) != 0 ? -value : value;
}

std::uint16_t ToF16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
  if (std::isnan(value))
    return static_cast<std::uint16_t>(sign | 0x7E00U);
  const double magnitude = std::fabs(static_cast<double>(value));
  if (magnitude >= 65520.0)  // rounds past the largest finite F16 (65504)
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  if (magnitude < std::ldexp(1.0, -14)) {
    // Subnormal: multiples of 2^-24 (64 rounds to 0x0400, the smallest
    // normal, which the encoding carries over).
    const auto steps = static_cast<std::uint16_t>(
        std::nearbyint(magnitude * std::ldexp(1.0, 24)));
    return static_cast<std::uint16_t>(sign | steps);
  }
  int exponent = 0;
  const double fraction = std::frexp(magnitude, &exponent);  // [0.5, 1)
  exponent -= 1;                                             // [1, 2)
  auto mantissa =
      static_cast<int>(std::nearbyint((2.0 * fraction - 1.0) * 1024.0));
  if (mantissa == 1024) {
    mantissa = 0;
    ++exponent;
  }
  return static_cast<std::uint16_t>(
      sign | static_cast<std::uint16_t>(((exponent + 15) << 10) | mantissa));
}

float FromF16(std::uint16_t bits) {
  const float sign = (bits & 0x8000U) != 0 ? -1.0F : 1.0F;
  const int exponent = (bits >> 10) & 0x1F;
  const int mantissa = bits & 0x3FF;
  if (exponent == 0x1F)
    return mantissa != 0 ? std::nanf("") : sign * INFINITY;
  if (exponent == 0)
    return sign * std::ldexp(static_cast<float>(mantissa), -24);
  return sign * std::ldexp(static_cast<float>(1024 + mantissa), exponent - 25);
}

void QuantizeQ8_0Row(const float* values, std::size_t cols, std::uint8_t* codes,
                     std::uint16_t* scales) {
  constexpr std::size_t kBlock = 32;
  for (std::size_t b = 0; b < cols / kBlock; ++b) {
    const float* x = values + b * kBlock;
    float amax = 0.0F;
    for (std::size_t i = 0; i < kBlock; ++i)
      amax = std::max(amax, std::fabs(x[i]));
    const float d = amax / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    scales[b] = ToF16(d);
    for (std::size_t i = 0; i < kBlock; ++i)
      codes[b * kBlock + i] = static_cast<std::uint8_t>(
          static_cast<int>(std::roundf(x[i] * id)) + 128);
  }
}

float FromE8m0(std::uint8_t code) {
  if (code == 0xFF)
    return std::nanf("");
  return std::ldexp(1.0F, static_cast<int>(code) - 127);
}

float FromBf16(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
  float value = 0.0F;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

bool QuantizeMxfp8Rows(const void* bf16_weights, const void* f32_scales,
                       std::size_t rows, std::size_t cols, std::size_t block,
                       std::uint8_t* codes, std::uint8_t* exponents,
                       std::string* error) {
  if (block == 0 || cols % block != 0) {
    if (error != nullptr)
      *error = "columns are not a multiple of the block";
    return false;
  }
  const auto* weights = static_cast<const std::uint8_t*>(bf16_weights);
  const auto* scales = static_cast<const std::uint8_t*>(f32_scales);
  const std::size_t blocks = cols / block;
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t b = 0; b < blocks; ++b) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, scales + (r * blocks + b) * 4, 4);
      const std::uint32_t biased = (bits >> 23) & 0xFF;
      if ((bits & 0x807FFFFFU) != 0 || biased == 0 || biased == 0xFF) {
        if (error != nullptr)
          *error = "scale at row " + std::to_string(r) + ", block " +
                   std::to_string(b) + " is not a positive power of two";
        return false;
      }
      exponents[r * blocks + b] = static_cast<std::uint8_t>(biased);
      float scale = 0.0F;
      std::memcpy(&scale, &bits, 4);
      for (std::size_t c = b * block; c < (b + 1) * block; ++c) {
        std::uint16_t raw = 0;
        std::memcpy(&raw, weights + (r * cols + c) * 2, 2);
        codes[r * cols + c] = ToE4m3(FromBf16(raw) / scale);
      }
    }
  }
  return true;
}

bool QuantizeMxint8Rows(const void* bf16_weights, std::size_t rows,
                        std::size_t cols, std::uint8_t* codes,
                        std::uint8_t* exponents, std::string* error) {
  constexpr std::size_t kBlock = 32;
  const auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return false;
  };
  if (cols % kBlock != 0)
    return fail("columns are not a multiple of 32");
  const auto* weights = static_cast<const std::uint8_t*>(bf16_weights);
  const std::size_t blocks = cols / kBlock;
  float values[kBlock];
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t b = 0; b < blocks; ++b) {
      float amax = 0.0F;
      for (std::size_t i = 0; i < kBlock; ++i) {
        std::uint16_t raw = 0;
        std::memcpy(&raw, weights + (r * cols + b * kBlock + i) * 2, 2);
        values[i] = FromBf16(raw);
        if (!std::isfinite(values[i]))
          return fail("weight at row " + std::to_string(r) + ", column " +
                      std::to_string(b * kBlock + i) + " is not finite");
        amax = std::max(amax, std::fabs(values[i]));
      }
      int k = 0;
      if (amax > 0.0F) {
        int e = 0;
        std::frexp(amax, &e);  // amax < 2^e, so 127 * 2^(e - 6) > amax
        k = e - 7;
        if (amax > std::ldexp(127.0F, k))
          ++k;
      }
      // Weights below 2^-126 keep the smallest scale the widening takes.
      k = std::max(k, -126);
      if (k > 120)
        return fail("block " + std::to_string(b) + " of row " +
                    std::to_string(r) + " needs scale 2^" + std::to_string(k));
      exponents[r * blocks + b] = static_cast<std::uint8_t>(k + 127);
      for (std::size_t i = 0; i < kBlock; ++i) {
        const float q = std::nearbyint(std::ldexp(values[i], -k));
        codes[r * cols + b * kBlock + i] =
            static_cast<std::uint8_t>(static_cast<int>(q) + 128);
      }
    }
  }
  return true;
}

float FromMxint8(std::uint8_t code, std::uint8_t exponent) {
  return std::ldexp(static_cast<float>(static_cast<int>(code) - 128),
                    static_cast<int>(exponent) - 127);
}

}  // namespace gufo::models::mistral5
