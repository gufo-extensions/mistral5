#include "quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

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

}  // namespace gufo::models::mistral5
