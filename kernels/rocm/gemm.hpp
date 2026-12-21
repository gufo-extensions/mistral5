#ifndef GUFO_MODELS_MISTRAL5_KERNELS_ROCM_GEMM_HPP_
#define GUFO_MODELS_MISTRAL5_KERNELS_ROCM_GEMM_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels/rocm/device_model.hpp"

/// Matrix products of the trunk, FP32 accumulation, for any number of
/// activation rows.
///
/// Up to kGemvRows rows (decode and verification passes) run GEMVs on the
/// vector units: one wave per weight row, each lane summing sixteen columns
/// of a 512-column stripe from zero (v_dot2_f32_bf16 on BF16 pairs) and
/// adding that sum to its accumulator (Q8_0: times the block's scale), then
/// a fixed tree over the lanes. Matrices with a column copy (the ReLU^2
/// inputs of the shared expert and the dense FFN) are read by columns
/// instead, skipping the columns whose input is zero in every row. An
/// output depends only on its own activation row and weight row, so decoding
/// one token at a time and verifying up to eight give the same bits.
///
/// More rows, and every product of a prompt's passes (ProductArgs::prefill),
/// run on the matrix cores (WMMA, BF16 operands): the reduction
/// columns are cut into segments of 256 columns; each segment accumulates
/// 16 columns per WMMA from zero, in column order, and the segments' sums
/// are added in order in FP32 starting from the first (short chains: gfx11's
/// WMMA rounds toward zero when it adds into a large accumulator). Q8_0
/// weights, whose scales are F16 and not powers of two, are widened to their
/// codes: each block of 32 columns is two WMMAs from zero, and a segment's
/// sum is the FMA chain of its blocks' sums times their scales, in column
/// order. These rows agree with the GEMVs' to rounding, not bit for bit.
///
/// Up to kSkinnyRows rows run the skinny kernel (per 16 weight
/// rows, ProductSplits() waves over ranges of whole segments, the last wave
/// of a tile adding the segments of all ranges); more rows run the prefill
/// kernel (blocks of kGemmBlockRows rows, the segments added in registers).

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
  /// The matrix-core kernels for every number of rows (a prompt's passes,
  /// whose rows then do not depend on how the prompt is cut into passes);
  /// otherwise up to kGemvRows rows run the GEMVs.
  bool prefill{false};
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
  /// The grouped matrix-core products for every number of tokens, as
  /// ProductArgs::prefill.
  bool prefill{false};
};

inline constexpr int kGemmBlockRows = 128;
/// Assignments per chunk of the grouped expert products: GemmKernel's, and
/// the fold kernel's (both matrices folded, ExpertProductsWmma).
inline constexpr int kExpertChunkRows = 64;
inline constexpr int kFoldChunkRows = 96;
/// Most activation rows of the decode and verification GEMV (FP32
/// accumulation on the vector units): kMaxPassTokens of the engine.
inline constexpr int kGemvRows = 8;
/// Most activation rows of the skinny matrix-core kernel.
inline constexpr int kSkinnyRows = 16;
/// Reduction columns per step; matrices need a multiple of it.
inline constexpr int kProductStep = 64;

/// Bytes from one weight row to the next for rows of `row_bytes` bytes (a
/// multiple of 16). A decode wave reads sixteen rows at once, and on Strix
/// Halo rows a multiple of 1 KiB apart put those reads on few memory
/// channels (a third of the bandwidth), so such rows are padded by 64 bytes.
[[nodiscard]] int ProductPitch(int row_bytes);

/// Waves per 16 weight rows (ranges of the reduction columns) of the
/// matrix-core kernel of up to kSkinnyRows rows, for a matrix with `rows`
/// weight rows per copy and `cols` columns, `copies` of which a pass reads
/// at once (1 for every product of the model).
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

/// Reduction-column slices of a column product (DenseMatrix::col_codes):
/// each slice's partial sums are added in slice order.
inline constexpr int kColumnSlices = 32;
/// Whether ProductDense reads `w`'s column copy for up to kGemvRows rows:
/// a 1-byte format with a column copy, rows a multiple of 4 and columns of
/// 32 * kColumnSlices.
[[nodiscard]] bool ColumnProduct(const DenseMatrix& w);
/// Scratch floats (ProductScratch::partials) of a column product of `rows`
/// weight rows.
[[nodiscard]] std::size_t ColumnPartialFloats(int rows);
/// Fills `codes` and `scales` with the column copy of `w` (layout in
/// DenseMatrix).
hipError_t BuildColumns(const DenseMatrix& w, std::uint8_t* codes,
                        std::uint8_t* scales, hipStream_t stream);

/// out = x W^T for any number of rows. Up to kGemvRows rows of a matrix
/// with a column copy (ColumnProduct) read the copy and skip the columns
/// whose input is zero in every row.
hipError_t ProductBf16(const Bf16Matrix& w, const ProductArgs& args,
                       const ProductScratch& scratch, hipStream_t stream);
hipError_t ProductDense(const DenseMatrix& w, const ProductArgs& args,
                        const ProductScratch& scratch, hipStream_t stream);
inline hipError_t Product(const Bf16Matrix& w, const ProductArgs& args,
                          const ProductScratch& scratch, hipStream_t stream) {
  return ProductBf16(w, args, scratch, stream);
}
inline hipError_t Product(const DenseMatrix& w, const ProductArgs& args,
                          const ProductScratch& scratch, hipStream_t stream) {
  return ProductDense(w, args, scratch, stream);
}
[[nodiscard]] inline WeightFormat FormatOf(const Bf16Matrix&) {
  return WeightFormat::kBf16;
}
[[nodiscard]] inline WeightFormat FormatOf(const DenseMatrix& w) {
  return w.format;
}

/// The routed experts. Up to kExpertGemvTokens tokens (and not
/// ExpertArgs::prefill) one GEMV launch per matrix covers every assignment
/// (FP32 vector products, as the dense products of up to kGemvRows rows);
/// otherwise the assignments are grouped by expert (`groups`) for the
/// matrix cores.
inline constexpr int kExpertGemvTokens = kGemvRows;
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
/// Assignments one grouped launch takes: 16384 tokens with 10 experts each
/// (prefill passes hold at most 2048 tokens; the products bench goes
/// further).
inline constexpr int kMaxGroupedAssignments = 163840;
/// Experts with `fold` set (FoldExact) run with F16 weights that carry
/// their blocks' scales (exact), the others with BF16 weights.
hipError_t ExpertProductsWmma(const Mxfp4Experts& w1, const Mxfp4Experts& w2,
                              const ExpertArgs& args,
                              const ExpertGroups& groups, hipStream_t stream);

/// Whether `w`'s scales fold exactly into F16 weights (synchronous; for
/// load time): every row's bias from its first two blocks puts every
/// nonzero block's weights in the normal F16 range, and the shape suits the
/// fold kernel (rows and columns multiples of 256).
hipError_t FoldExact(const Mxfp4Experts& w, bool* exact, hipStream_t stream);

/// For tests: the numbers of BF16 values whose activation through the
/// prefill kernels' tables differs from the direct one (synchronous): the
/// experts' (`up`) and the dense products' clamped relu2.
hipError_t CheckActivationTables(unsigned* up, unsigned* relu2,
                                 hipStream_t stream);

}  // namespace gufo::models::mistral5::rocm

#endif  // GUFO_MODELS_MISTRAL5_KERNELS_ROCM_GEMM_HPP_
