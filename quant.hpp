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

/// MXINT8 (the OCP MX format's INT8 elements, here as integers): a block of
/// 32 BF16 weights as int8 codes q with one E8M0 scale 2^k, w ~ q * 2^k.
/// k is the smallest exponent with max |w| <= 127 * 2^k and q =
/// nearbyint(w / 2^k), so |q| <= 127 and q * 2^k is exactly a BF16 value
/// (at most 7 significant bits). A block of zeros gets k = 0, and k is at
/// least -126 (blocks of FP32-subnormal weights round to that grid).
///
/// `rows` x `cols` BF16 weights (row major, little endian, any alignment,
/// cols a multiple of 32) to codes biased by 128 (q + 128, 1..255) `[rows]
/// [cols]` and biased exponents k + 127 `[rows][cols / 32]`. False with
/// `error` set when a weight is not finite or a block needs a scale above
/// 2^120 (the kernels' widening assumes 2^-126 .. 2^120).
[[nodiscard]] bool QuantizeMxint8Rows(const void* bf16_weights,
                                      std::size_t rows, std::size_t cols,
                                      std::uint8_t* codes,
                                      std::uint8_t* exponents,
                                      std::string* error = nullptr);
/// The weight an MXINT8 code (biased by 128) and its exponent stand for.
[[nodiscard]] float FromMxint8(std::uint8_t code, std::uint8_t exponent);

/// The F16 bits of `value`, rounded to nearest even (overflow to infinity).
[[nodiscard]] std::uint16_t ToF16(float value);
[[nodiscard]] float FromF16(std::uint16_t bits);

/// GGML's Q8_0 (`quantize_row_q8_0_ref`) for `cols` FP32 values (a multiple
/// of 32): per block of 32, d = max |w| / 127, q = round(w / d) (halves away
/// from zero, as roundf), stored as codes biased by 128 (q + 128) and the
/// F16 bits of d (spec gguf.md 3.4).
void QuantizeQ8_0Row(const float* values, std::size_t cols, std::uint8_t* codes,
                     std::uint16_t* scales);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_QUANT_HPP_
