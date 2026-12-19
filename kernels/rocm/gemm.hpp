#ifndef GUFO_MODELS_MISTRAL5_KERNELS_ROCM_GEMM_HPP_
#define GUFO_MODELS_MISTRAL5_KERNELS_ROCM_GEMM_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels/rocm/device_model.hpp"

/// Matrix products of the trunk on the matrix cores (WMMA, BF16 operands,
/// FP32 accumulation), for any number of activation rows.
///
/// Every output is computed the same way whatever the number of rows and
/// whichever kernel runs it: the reduction columns are cut into segments of
/// 256 columns; each segment accumulates 16 columns per WMMA from zero, in
/// column order, and the segments' sums are added in order in FP32 starting
/// from the first (short chains: gfx11's WMMA rounds toward zero when it
/// adds into a large accumulator). A WMMA output element depends only on its
/// own activation row and weight row, so a token's results do not depend on
/// the pass that carries it: decoding one token at a time, verifying eight
/// and prefilling 2048 give the same bits.
///
/// Up to kSkinnyRows rows run the decode kernel (per 16 weight rows,
/// ProductSplits() waves over ranges of whole segments, the last wave of a
/// tile adding the segments of all ranges); more rows run the prefill kernel
/// (blocks of kGemmBlockRows rows, the segments added in registers).

namespace gufo::models::mistral5::rocm {

/// What a product stores.
enum class ProductOut {
  kBf16,  ///< bf16(acc)
  kF32,   ///< acc
  /// The dense FFN / shared expert activation on the BF16 product:
  /// bf16(relu(16 tanh(a / 16))^2) with a = bf16(acc) (spec model.md 5).
  kBf16ClampedRelu2,
};

struct ProductArgs {
  const std::uint16_t* x{nullptr};  ///< BF16 [rows][x_stride]
  int x_stride{0};
  int rows{0};
  void* out{nullptr};  ///< [rows][out_stride] BF16 or FP32
  int out_stride{0};
  ProductOut kind{ProductOut::kBf16};
};

/// The routed experts of `tokens` rows, `slots` experts each (spec model.md
/// 6.2, with the Triton fallback's rounding points):
///   hidden[t][j] = act(bf16(latent[t] W1[e]^T)),  act(h) = bf16(t^2),
///                  t = relu(bf16(16 tanh(h / 16)))
///   out[t][j]    = bf16(g[t][j] * (hidden[t][j] W2[e]^T))
/// with e = ids[t][j].
struct ExpertArgs {
  const std::uint16_t* latent{nullptr};  ///< BF16 [tokens][latent]
  const std::int32_t* ids{nullptr};      ///< [tokens][slots]
  const float* gates{nullptr};           ///< [tokens][slots]
  std::uint16_t* hidden{nullptr};        ///< BF16 [tokens][slots][hidden]
  std::uint16_t* out{nullptr};           ///< BF16 [tokens][slots][latent]
  int tokens{0};
  int slots{0};
};

inline constexpr int kGemmBlockRows = 128;
inline constexpr int kExpertChunkRows = 64;
/// Most activation rows of the decode kernel.
inline constexpr int kSkinnyRows = 16;
/// Reduction columns per step; matrices need a multiple of it.
inline constexpr int kProductStep = 64;

/// Bytes from one weight row to the next for rows of `row_bytes` bytes (a
/// multiple of 16). A decode wave reads sixteen rows at once, and on Strix
/// Halo rows a multiple of 1 KiB apart put those reads on few memory
/// channels (a third of the bandwidth), so such rows are padded by 64 bytes.
[[nodiscard]] int ProductPitch(int row_bytes);

/// Decode waves per 16 weight rows (ranges of the reduction columns) of a
/// matrix with `rows` weight rows per copy and `cols` columns, `copies` of
/// which a decode pass reads at once (the routed experts of one token; 1
/// otherwise).
[[nodiscard]] int ProductSplits(WeightFormat format, int rows, int cols,
                                int copies);

/// Scratch of the decode kernel's segment sums: `partials` holds floats,
/// `counters` unsigned values that are zero before the first launch (the
/// kernels leave them zero).
struct ProductScratch {
  float* partials{nullptr};
  std::size_t partial_floats{0};
  unsigned* counters{nullptr};
  std::size_t counter_count{0};
};
/// The scratch one decode launch of a product needs: `copies` as for
/// ProductSplits, `launch_copies` the copies the launch computes (the
/// assignments of a pass for the routed experts; 1 otherwise).
[[nodiscard]] std::size_t ProductPartialFloats(WeightFormat format, int rows,
                                               int cols, int copies,
                                               int launch_copies);
[[nodiscard]] std::size_t ProductCounters(int rows, int launch_copies);

/// out = x W^T for any number of rows.
hipError_t ProductBf16(const Bf16Matrix& w, const ProductArgs& args,
                       const ProductScratch& scratch, hipStream_t stream);
hipError_t ProductDense(const DenseMatrix& w, const ProductArgs& args,
                        const ProductScratch& scratch, hipStream_t stream);
hipError_t ProductMxfp8(const Mxfp8Matrix& w, const ProductArgs& args,
                        const ProductScratch& scratch, hipStream_t stream);
inline hipError_t Product(const Bf16Matrix& w, const ProductArgs& args,
                          const ProductScratch& scratch, hipStream_t stream) {
  return ProductBf16(w, args, scratch, stream);
}
inline hipError_t Product(const DenseMatrix& w, const ProductArgs& args,
                          const ProductScratch& scratch, hipStream_t stream) {
  return ProductDense(w, args, scratch, stream);
}
inline hipError_t Product(const Mxfp8Matrix& w, const ProductArgs& args,
                          const ProductScratch& scratch, hipStream_t stream) {
  return ProductMxfp8(w, args, scratch, stream);
}
[[nodiscard]] inline WeightFormat FormatOf(const Bf16Matrix&) {
  return WeightFormat::kBf16;
}
[[nodiscard]] inline WeightFormat FormatOf(const DenseMatrix& w) {
  return w.format;
}
[[nodiscard]] inline WeightFormat FormatOf(const Mxfp8Matrix&) {
  return WeightFormat::kMxfp8;
}

/// The routed experts. Up to
/// kSkinnyExpertTokens tokens one decode launch per matrix covers every
/// assignment; more tokens group the assignments by expert (`groups`) for
/// the prefill kernel.
inline constexpr int kSkinnyExpertTokens = 8;
struct ExpertGroups {
  std::int32_t* order{nullptr};   ///< [assignments]
  std::int32_t* chunks{nullptr};  ///< [MaxExpertChunks][3]
  std::int32_t* chunk_count{nullptr};
};
/// Chunks of at most kExpertChunkRows assignments of one expert.
[[nodiscard]] constexpr int MaxExpertChunks(int assignments, int experts) {
  return assignments / kExpertChunkRows +
         (experts < assignments ? experts : assignments);
}
/// Assignments one grouped launch takes: a prefill pass of 2048 tokens with
/// 10 experts each.
inline constexpr int kMaxGroupedAssignments = 20480;
hipError_t ExpertProductsWmma(const Mxfp4Experts& w1, const Mxfp4Experts& w2,
                              const ExpertArgs& args,
                              const ExpertGroups& groups,
                              const ProductScratch& scratch,
                              hipStream_t stream);

}  // namespace gufo::models::mistral5::rocm

#endif  // GUFO_MODELS_MISTRAL5_KERNELS_ROCM_GEMM_HPP_
