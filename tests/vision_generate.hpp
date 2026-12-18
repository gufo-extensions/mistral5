#ifndef GUFO_MODELS_MISTRAL5_TESTS_VISION_GENERATE_HPP_
#define GUFO_MODELS_MISTRAL5_TESTS_VISION_GENERATE_HPP_

// The generated test images of tools/reference/vision.py (`gen:pattern:WxH`
// RGB and `gen:alpha:WxH` RGBA), rebuilt from their integer formulas.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "vision_image.hpp"

namespace gufo::models::mistral5::testing {

struct Generated {
  std::uint32_t width{0};
  std::uint32_t height{0};
  bool alpha{false};
  std::vector<std::uint8_t> bytes;  ///< RGB, or RGBA with `alpha`
};

inline Generated Generate(const std::string& spec) {
  const std::size_t second = spec.find(':', 4);
  if (spec.rfind("gen:", 0) != 0 || second == std::string::npos)
    throw std::invalid_argument("not a generated image: " + spec);
  const std::string name = spec.substr(4, second - 4);
  const std::string size = spec.substr(second + 1);
  const std::size_t x_at = size.find('x');
  Generated out;
  out.width = static_cast<std::uint32_t>(std::stoul(size.substr(0, x_at)));
  out.height = static_cast<std::uint32_t>(std::stoul(size.substr(x_at + 1)));
  if (name != "pattern" && name != "alpha")
    throw std::invalid_argument("generator " + name + " is not rebuilt in C++");
  out.alpha = name == "alpha";
  const auto mod = [](long long v) {
    return static_cast<std::uint8_t>(((v % 256) + 256) % 256);
  };
  for (long long y = 0; y < out.height; ++y) {
    for (long long x = 0; x < out.width; ++x) {
      out.bytes.push_back(mod(3 * x + 5 * y));
      out.bytes.push_back(mod(x * y + 17));
      out.bytes.push_back(mod(255 - 2 * x + y));
      if (out.alpha)
        out.bytes.push_back(mod(7 * x + 11 * y));
    }
  }
  return out;
}

/// vision.py `to_rgb`: RGBA is composited onto white.
inline RgbImage ToRgb(const Generated& image) {
  if (image.alpha)
    return CompositeOnWhite(image.width, image.height, image.bytes);
  return {image.width, image.height, image.bytes};
}

}  // namespace gufo::models::mistral5::testing

#endif  // GUFO_MODELS_MISTRAL5_TESTS_VISION_GENERATE_HPP_
