#include "vision_image.hpp"

#include <math.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gufo/ext/image.hpp>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gufo::models::mistral5 {
namespace {

constexpr std::array<std::uint8_t, 8> kPngSignature{0x89, 'P',  'N',  'G',
                                                    '\r', '\n', 0x1a, '\n'};

bool IsPng(std::span<const std::uint8_t> bytes) {
  return bytes.size() >= kPngSignature.size() &&
         std::memcmp(bytes.data(), kPngSignature.data(),
                     kPngSignature.size()) == 0;
}

std::uint32_t ReadBe32(const std::uint8_t* p) {
  return (std::uint32_t{p[0]} << 24) | (std::uint32_t{p[1]} << 16) |
         (std::uint32_t{p[2]} << 8) | std::uint32_t{p[3]};
}

/// Calls `visit(type, data)` for each PNG chunk until it returns false or
/// the chunks end; a truncated chunk ends the walk.
template<typename Visit>
void ForEachPngChunk(std::span<const std::uint8_t> bytes, Visit visit) {
  for (std::size_t offset = 8; offset + 12 <= bytes.size();) {
    const std::size_t length = ReadBe32(bytes.data() + offset);
    if (length > bytes.size() - offset - 12)
      return;
    const std::string_view type(
        reinterpret_cast<const char*>(bytes.data() + offset + 4), 4);
    if (!visit(type, bytes.subspan(offset + 8, length)))
      return;
    offset += length + 12;
  }
}

/// Whether a PNG carries transparency: an alpha channel (colour types 4 and
/// 6) or a tRNS chunk.
bool PngHasTransparency(std::span<const std::uint8_t> bytes) {
  bool alpha = false;
  ForEachPngChunk(
      bytes, [&](std::string_view type, std::span<const std::uint8_t> data) {
        if (type == "IHDR" && data.size() >= 10) {
          const std::uint8_t colour = data[9];
          alpha = colour == 4 || colour == 6;
        } else if (type == "tRNS") {
          alpha = true;
        }
        return !alpha && type != "IDAT";
      });
  return alpha;
}

/// Orientation tag 0x0112 of IFD0 in a TIFF structure (EXIF payload).
unsigned TiffOrientation(std::span<const std::uint8_t> data) {
  if (data.size() < 8)
    return 1;
  const bool little = data[0] == 'I' && data[1] == 'I';
  if (!little && !(data[0] == 'M' && data[1] == 'M'))
    return 1;
  const auto read = [&](std::size_t pos, std::size_t size) -> std::uint32_t {
    if (pos > data.size() || size > data.size() - pos)
      return 0;
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < size; ++i)
      value |= std::uint32_t{data[pos + i]}
               << (8 * (little ? i : size - 1 - i));
    return value;
  };
  if (read(2, 2) != 42)
    return 1;
  const std::size_t ifd = read(4, 4);
  if (ifd > data.size() || data.size() - ifd < 2)
    return 1;
  const std::size_t count = read(ifd, 2);
  if (count > (data.size() - ifd - 2) / 12)
    return 1;
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t p = ifd + 2 + i * 12;
    if (read(p, 2) == 0x112 && read(p + 2, 2) == 3 && read(p + 4, 4) == 1) {
      const unsigned value = read(p + 8, 2);
      return value >= 1 && value <= 8 ? value : 1;
    }
  }
  return 1;
}

// ------------------------------------------------------------- INTER_AREA

/// One source index and its weight (OpenCV's DecimateAlpha).
struct AreaEntry {
  int source;
  float weight;
};

/// computeResizeAreaTab: per destination index the entries, in order.
std::vector<std::vector<AreaEntry>> AreaTable(int src_size, int dst_size,
                                              double scale) {
  std::vector<std::vector<AreaEntry>> table(static_cast<std::size_t>(dst_size));
  for (int d = 0; d < dst_size; ++d) {
    const double f1 = d * scale;
    const double f2 = f1 + scale;
    const double cell = std::min(scale, src_size - f1);
    int s1 = static_cast<int>(std::ceil(f1));
    int s2 = static_cast<int>(std::floor(f2));
    s2 = std::min(s2, src_size - 1);
    s1 = std::min(s1, s2);
    auto& entries = table[static_cast<std::size_t>(d)];
    if (s1 - f1 > 1e-3)
      entries.push_back({s1 - 1, static_cast<float>((s1 - f1) / cell)});
    for (int s = s1; s < s2; ++s)
      entries.push_back({s, static_cast<float>(1.0 / cell)});
    if (f2 - s2 > 1e-3)
      entries.push_back(
          {s2,
           static_cast<float>(std::min(std::min(f2 - s2, 1.0), cell) / cell)});
  }
  return table;
}

/// resizeAreaFast_: block means for integer scales on both axes.
std::vector<float> AreaFast(std::span<const float> src, int sw, int cn, int dw,
                            int dh, int isx, int isy) {
  std::vector<float> out(static_cast<std::size_t>(dw) * dh * cn);
  const int area = isx * isy;
  const float scale = 1.0F / static_cast<float>(area);
  std::vector<std::size_t> offsets;
  offsets.reserve(static_cast<std::size_t>(area));
  for (int y = 0; y < isy; ++y)
    for (int x = 0; x < isx; ++x)
      offsets.push_back(static_cast<std::size_t>(y) * sw * cn +
                        static_cast<std::size_t>(x) * cn);
  for (int dy = 0; dy < dh; ++dy) {
    for (int dx = 0; dx < dw; ++dx) {
      const float* base = src.data() +
                          static_cast<std::size_t>(dy) * isy * sw * cn +
                          static_cast<std::size_t>(dx) * isx * cn;
      for (int c = 0; c < cn; ++c) {
        const float* s = base + c;
        float sum = 0.0F;
        int k = 0;
        for (; k <= area - 4; k += 4)
          sum += ((s[offsets[k]] + s[offsets[k + 1]]) + s[offsets[k + 2]]) +
                 s[offsets[k + 3]];
        for (; k < area; ++k)
          sum += s[offsets[k]];
        out[(static_cast<std::size_t>(dy) * dw + dx) * cn + c] = sum * scale;
      }
    }
  }
  return out;
}

/// resizeArea_: the general downscale.
std::vector<float> AreaGeneral(std::span<const float> src, int sw, int sh,
                               int cn, int dw, int dh, double scale_x,
                               double scale_y) {
  const auto xtab = AreaTable(sw, dw, scale_x);
  const auto ytab = AreaTable(sh, dh, scale_y);
  const std::size_t width = static_cast<std::size_t>(dw) * cn;
  std::vector<float> out(width * dh);
  std::vector<float> buf(width);
  std::vector<float> sum(width);
  for (int dy = 0; dy < dh; ++dy) {
    bool first = true;
    for (const AreaEntry& y : ytab[static_cast<std::size_t>(dy)]) {
      const float* row =
          src.data() + static_cast<std::size_t>(y.source) * sw * cn;
      std::fill(buf.begin(), buf.end(), 0.0F);
      for (int dx = 0; dx < dw; ++dx) {
        float* b = buf.data() + static_cast<std::size_t>(dx) * cn;
        for (const AreaEntry& x : xtab[static_cast<std::size_t>(dx)]) {
          const float* s = row + static_cast<std::size_t>(x.source) * cn;
          for (int c = 0; c < cn; ++c)
            b[c] = b[c] + s[c] * x.weight;
        }
      }
      for (std::size_t i = 0; i < width; ++i)
        sum[i] = first ? y.weight * buf[i] : sum[i] + y.weight * buf[i];
      first = false;
    }
    std::copy(sum.begin(), sum.end(),
              out.begin() + static_cast<std::ptrdiff_t>(dy * width));
  }
  return out;
}

/// The two-tap "area" coefficients of cv::hal::resize for one axis.
struct LinearAxis {
  std::vector<int> source;
  std::vector<float> w0;
  std::vector<float> w1;
  int copy_from{0};  ///< x axis: from here on, out = src[source] ("xmax").
};

LinearAxis LinearCoefficients(int src_size, int dst_size, double scale,
                              double inv_scale) {
  LinearAxis axis;
  axis.source.resize(static_cast<std::size_t>(dst_size));
  axis.w0.resize(static_cast<std::size_t>(dst_size));
  axis.w1.resize(static_cast<std::size_t>(dst_size));
  axis.copy_from = dst_size;
  for (int d = 0; d < dst_size; ++d) {
    int s = static_cast<int>(std::floor(d * scale));
    auto f = static_cast<float>((d + 1) - (s + 1) * inv_scale);
    f = f <= 0 ? 0.0F : f - static_cast<float>(std::floor(f));
    if (s + 1 >= src_size) {
      axis.copy_from = std::min(axis.copy_from, d);
      if (s >= src_size - 1) {
        f = 0.0F;
        s = src_size - 1;
      }
    }
    axis.source[static_cast<std::size_t>(d)] = s;
    axis.w0[static_cast<std::size_t>(d)] = 1.0F - f;
    axis.w1[static_cast<std::size_t>(d)] = f;
  }
  return axis;
}

/// Any axis upscaled: separable two-tap interpolation (HResizeLinear,
/// VResizeLinear).
std::vector<float> AreaLinear(std::span<const float> src, int sw, int sh,
                              int cn, int dw, int dh, double scale_x,
                              double inv_x, double scale_y, double inv_y) {
  // The y coefficients are those of LinearCoefficients without its clamp:
  // VResizeLinear clamps the two source rows instead.
  const LinearAxis xa = LinearCoefficients(sw, dw, scale_x, inv_x);
  const std::size_t width = static_cast<std::size_t>(dw) * cn;
  // Horizontal pass of every source row.
  std::vector<float> hor(width * sh);
  for (int y = 0; y < sh; ++y) {
    const float* row = src.data() + static_cast<std::size_t>(y) * sw * cn;
    float* h = hor.data() + static_cast<std::size_t>(y) * width;
    for (int dx = 0; dx < dw; ++dx) {
      const std::size_t s = static_cast<std::size_t>(xa.source[dx]) * cn;
      for (int c = 0; c < cn; ++c) {
        h[static_cast<std::size_t>(dx) * cn + c] =
            dx < xa.copy_from
                ? row[s + c] * xa.w0[dx] + row[s + cn + c] * xa.w1[dx]
                : row[s + c];
      }
    }
  }
  // Vertical: the rows sy and sy + 1, both clamped to the image.
  std::vector<float> out(width * dh);
  for (int dy = 0; dy < dh; ++dy) {
    const int s = static_cast<int>(std::floor(dy * scale_y));
    auto f = static_cast<float>((dy + 1) - (s + 1) * inv_y);
    f = f <= 0 ? 0.0F : f - static_cast<float>(std::floor(f));
    const float b0 = 1.0F - f;
    const float b1 = f;
    const float* r0 =
        hor.data() + static_cast<std::size_t>(std::clamp(s, 0, sh - 1)) * width;
    const float* r1 =
        hor.data() +
        static_cast<std::size_t>(std::clamp(s + 1, 0, sh - 1)) * width;
    float* o = out.data() + static_cast<std::size_t>(dy) * width;
    for (std::size_t i = 0; i < width; ++i)
      o[i] = r0[i] * b0 + r1[i] * b1;
  }
  return out;
}

std::uint16_t ToBf16(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, 4);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<std::uint16_t>((bits >> 16) | 0x40U);
  bits += 0x7FFFU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

}  // namespace

RgbImage CompositeOnWhite(std::uint32_t width, std::uint32_t height,
                          std::span<const std::uint8_t> rgba) {
  const std::size_t pixels = std::size_t{width} * height;
  if (rgba.size() != pixels * 4)
    throw std::invalid_argument("RGBA buffer does not match the image size");
  RgbImage out{width, height, std::vector<std::uint8_t>(pixels * 3)};
  for (std::size_t i = 0; i < pixels; ++i) {
    const std::uint32_t a = rgba[4 * i + 3];
    for (int c = 0; c < 3; ++c) {
      // Pillow's DIV255 of 255 (255 - a) + c a, i.e. that over 255 rounded.
      const std::uint32_t t = 255U * (255U - a) + rgba[4 * i + c] * a + 128U;
      out.rgb[3 * i + c] = static_cast<std::uint8_t>(((t >> 8) + t) >> 8);
    }
  }
  return out;
}

unsigned PngExifOrientation(std::span<const std::uint8_t> bytes) {
  unsigned orientation = 1;
  if (!IsPng(bytes))
    return orientation;
  ForEachPngChunk(
      bytes, [&](std::string_view type, std::span<const std::uint8_t> data) {
        if (type == "eXIf") {
          orientation = TiffOrientation(data);
          return false;
        }
        return true;
      });
  return orientation;
}

RgbImage Orient(RgbImage image, unsigned orientation) {
  if (orientation <= 1 || orientation > 8)
    return image;
  const std::uint32_t w = image.width;
  const std::uint32_t h = image.height;
  const bool transpose = orientation >= 5;
  RgbImage out{transpose ? h : w, transpose ? w : h,
               std::vector<std::uint8_t>(image.rgb.size())};
  for (std::uint32_t y = 0; y < out.height; ++y) {
    for (std::uint32_t x = 0; x < out.width; ++x) {
      std::uint32_t sx = x;
      std::uint32_t sy = y;
      switch (orientation) {
        case 2:
          sx = w - 1 - x;
          break;
        case 3:
          sx = w - 1 - x;
          sy = h - 1 - y;
          break;
        case 4:
          sy = h - 1 - y;
          break;
        case 5:
          sx = y;
          sy = x;
          break;
        case 6:
          sx = y;
          sy = h - 1 - x;
          break;
        case 7:
          sx = w - 1 - y;
          sy = h - 1 - x;
          break;
        case 8:
          sx = w - 1 - y;
          sy = x;
          break;
        default:
          break;
      }
      std::memcpy(out.rgb.data() + (std::size_t{y} * out.width + x) * 3,
                  image.rgb.data() + (std::size_t{sy} * w + sx) * 3, 3);
    }
  }
  return out;
}

RgbImage DecodeModelImage(std::span<const std::uint8_t> bytes) {
  if (IsPng(bytes) && PngHasTransparency(bytes)) {
    // DecodeImage drops alpha; the RGBA decoder keeps it but leaves the
    // eXIf orientation to the caller.
    const core::RgbaImage rgba = core::DecodeImageRgba(bytes);
    return Orient(CompositeOnWhite(rgba.width, rgba.height, rgba.rgba),
                  PngExifOrientation(bytes));
  }
  core::Image image = core::DecodeImage(bytes);
  return {image.width, image.height, std::move(image.pixels)};
}

std::vector<float> ResizeArea(std::span<const float> src, int src_width,
                              int src_height, int channels, int dst_width,
                              int dst_height) {
  if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0 ||
      channels <= 0 ||
      src.size() != static_cast<std::size_t>(src_width) * src_height * channels)
    throw std::invalid_argument("ResizeArea: bad sizes");
  if (src_width == dst_width && src_height == dst_height)
    return {src.begin(), src.end()};
  const double inv_x = static_cast<double>(dst_width) / src_width;
  const double inv_y = static_cast<double>(dst_height) / src_height;
  const double scale_x = 1.0 / inv_x;
  const double scale_y = 1.0 / inv_y;
  // saturate_cast<int>(double) rounds half to even, as nearbyint does.
  const int isx = static_cast<int>(std::nearbyint(scale_x));
  const int isy = static_cast<int>(std::nearbyint(scale_y));
  const double eps = std::numeric_limits<double>::epsilon();
  const bool fast =
      std::abs(scale_x - isx) < eps && std::abs(scale_y - isy) < eps;
  if (scale_x >= 1 && scale_y >= 1) {
    if (fast)
      return AreaFast(src, src_width, channels, dst_width, dst_height, isx,
                      isy);
    return AreaGeneral(src, src_width, src_height, channels, dst_width,
                       dst_height, scale_x, scale_y);
  }
  return AreaLinear(src, src_width, src_height, channels, dst_width, dst_height,
                    scale_x, inv_x, scale_y, inv_y);
}

PreparedImage PrepareImage(const RgbImage& image,
                           const ImageTokenConfig& config) {
  if (image.width == 0 || image.height == 0 ||
      image.rgb.size() != std::size_t{image.width} * image.height * 3)
    throw std::invalid_argument("PrepareImage: bad image");
  PreparedImage out;
  out.grid = ImageTokenGrid(image.width, image.height, config);
  const std::uint32_t cell = config.patch_size * config.spatial_merge_size;
  out.width = out.grid.columns * cell;
  out.height = out.grid.rows * cell;
  std::vector<float> src(image.rgb.size());
  for (std::size_t i = 0; i < src.size(); ++i)
    src[i] = static_cast<float>(image.rgb[i]);
  const std::vector<float> resized = ResizeArea(
      src, static_cast<int>(image.width), static_cast<int>(image.height), 3,
      static_cast<int>(out.width), static_cast<int>(out.height));
  // mistral-common's normalize: / 255, - mean, / std, each in float32.
  constexpr double kMean[3] = {0.48145466, 0.4578275, 0.40821073};
  constexpr double kStd[3] = {0.26862954, 0.26130258, 0.27577711};
  const std::size_t plane = std::size_t{out.width} * out.height;
  out.pixels.resize(plane * 3);
  for (int c = 0; c < 3; ++c) {
    const auto mean = static_cast<float>(kMean[c]);
    const auto std = static_cast<float>(kStd[c]);
    for (std::size_t i = 0; i < plane; ++i) {
      float x = resized[i * 3 + c] / 255.0F;
      x = x - mean;
      out.pixels[c * plane + i] = x / std;
    }
  }
  return out;
}

void PackPatches(const PreparedImage& image, std::uint32_t patch,
                 std::size_t row_pitch, std::span<std::uint16_t> out) {
  const std::uint32_t cols = image.width / patch;
  const std::uint32_t rows = image.height / patch;
  const std::size_t values = std::size_t{3} * patch * patch;
  if (row_pitch < values || out.size() != std::size_t{rows} * cols * row_pitch)
    throw std::invalid_argument("PackPatches: bad output size");
  std::fill(out.begin(), out.end(), std::uint16_t{0});
  const std::size_t plane = std::size_t{image.width} * image.height;
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t q = 0; q < cols; ++q) {
      std::uint16_t* dst = out.data() + (std::size_t{r} * cols + q) * row_pitch;
      for (std::uint32_t c = 0; c < 3; ++c)
        for (std::uint32_t i = 0; i < patch; ++i)
          for (std::uint32_t j = 0; j < patch; ++j)
            *dst++ =
                ToBf16(image.pixels[c * plane +
                                    std::size_t{r * patch + i} * image.width +
                                    q * patch + j]);
    }
  }
}

void VisionRopeTable(std::uint32_t head_dim, std::uint32_t side, float theta,
                     std::vector<float>* rows, std::vector<float>* cols) {
  // torch: 1.0 / (theta ** (arange(0, dim, 2).float() / dim)) in float32
  // (the power rounded once from double, the reciprocal and the angle r * f
  // in float). torch.polar then calls the C library's float cos and sin
  // (glibc's cosf and sinf, which are not correctly rounded: about 2 % of
  // the entries differ by an ulp from the rounded exact values), so the
  // table calls them too.
  const std::uint32_t pairs = head_dim / 4;
  std::vector<float> freqs(head_dim / 2);
  for (std::uint32_t k = 0; k < freqs.size(); ++k) {
    const float exponent =
        static_cast<float>(2 * k) / static_cast<float>(head_dim);
    const auto power = static_cast<float>(
        std::pow(static_cast<double>(theta), static_cast<double>(exponent)));
    freqs[k] = 1.0F / power;
  }
  const auto fill = [&](std::vector<float>* out, std::uint32_t parity) {
    out->assign(std::size_t{side} * pairs * 2, 0.0F);
    for (std::uint32_t p = 0; p < side; ++p) {
      for (std::uint32_t i = 0; i < pairs; ++i) {
        const float angle = static_cast<float>(p) * freqs[2 * i + parity];
        const std::size_t at = (std::size_t{p} * pairs + i) * 2;
        (*out)[at] = cosf(angle);
        (*out)[at + 1] = sinf(angle);
      }
    }
  };
  fill(rows, 0);
  fill(cols, 1);
}

}  // namespace gufo::models::mistral5
