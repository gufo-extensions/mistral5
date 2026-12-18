#ifndef GUFO_MODELS_MISTRAL5_QUANT_HPP_
#define GUFO_MODELS_MISTRAL5_QUANT_HPP_

#include <cstddef>
#include <cstdint>
#include <string>

namespace gufo::models::mistral5 {

/// The largest finite E4M3FN value.
inline constexpr float kE4m3Max = 448.0F;

/// The E4M3FN code of `value` (1 sign, 4 exponent bits with bias 7, 3
/// mantissa bits, no infinities): rounded to nearest even after clamping to
/// +-448, as vLLM's `clamp(...).to(torch.float8_e4m3fn)`. NaN gives 0x7F.
[[nodiscard]] std::uint8_t ToE4m3(float value);
[[nodiscard]] float FromE4m3(std::uint8_t code);
/// An E2M1 nibble: bit 3 the sign, bits 0-2 index {0, .5, 1, 1.5, 2, 3, 4, 6}.
[[nodiscard]] float FromE2m1(std::uint8_t nibble);
/// 2^(code - 127); code 255 is NaN.
[[nodiscard]] float FromE8m0(std::uint8_t code);
[[nodiscard]] float FromBf16(std::uint16_t bits);

/// vLLM's `quantize_weight_to_mxfp8` for `rows` x `cols` BF16 weights (row
/// major, little endian, any alignment) with F32 scales `[rows, cols /
/// block]`: codes[r][c] = ToE4m3(f32(w[r][c]) / scale[r][c / block]) and
/// exponents[r][b] = the scale's biased exponent. False with `error` set
/// when a scale is not a positive normal power of two.
[[nodiscard]] bool QuantizeMxfp8Rows(const void* bf16_weights,
                                     const void* f32_scales, std::size_t rows,
                                     std::size_t cols, std::size_t block,
                                     std::uint8_t* codes,
                                     std::uint8_t* exponents,
                                     std::string* error = nullptr);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_QUANT_HPP_
