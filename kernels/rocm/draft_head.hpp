#ifndef GUFO_MODELS_MISTRAL5_KERNELS_ROCM_DRAFT_HEAD_HPP_
#define GUFO_MODELS_MISTRAL5_KERNELS_ROCM_DRAFT_HEAD_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels/rocm/device_model.hpp"

/// The MTP drafts' output head without reading the whole head per draft.
///
/// A draft step ranks the vocabulary with the signs of the head's weights
/// (one bit a weight, an eighth of the MXINT8 or Q8_0 head's bytes): row r
/// scores scale[r] * sum_c sign(w[r][c]) x[c], scale[r] the row's mean
/// absolute weight. The vocabulary is cut into chunks of kSignChunk rows;
/// each chunk's best ShortlistPerChunk() rows by that score form the
/// shortlist, whose logits the head itself then gives (FP32 dot products,
/// the head's codes times its scales). The draft is the shortlist's largest
/// logit (the lowest token id on ties) and its probability the softmax over
/// the shortlist. The verify pass still judges every draft with the whole
/// head, so the shortlist changes which tokens are proposed, never the
/// tokens decoding produces.
namespace gufo::models::mistral5::rocm {

/// Columns of a head the sign scores take (the hidden size of the model;
/// the score kernel tabulates its inputs for every group of four columns
/// in 48 KiB of LDS).
inline constexpr int kSignCols = 3072;
/// Rows per chunk of the vocabulary (two per thread of a 1024-thread block).
inline constexpr int kSignChunk = 2048;
/// Shortlist length the chunks share.
inline constexpr int kShortlistTarget = 1536;

/// Whether `head` can have a sign copy: kSignCols columns and MXINT8 or
/// Q8_0 weights (its shape alone: the upload measures before it
/// allocates).
[[nodiscard]] bool SignCopySupported(const DenseMatrix& head);
/// Best rows each chunk of a `rows`-row head contributes.
[[nodiscard]] int ShortlistPerChunk(int rows);
/// Rows of a `rows`-row head's shortlist (chunks times ShortlistPerChunk).
[[nodiscard]] int ShortlistRows(int rows);

/// Writes the sign copy of `head` (SignCopySupported) into `bits`
/// (cols / 32 words a row) and `scale` ([rows] floats).
hipError_t BuildSignCopy(const DenseMatrix& head, std::uint32_t* bits,
                         float* scale, hipStream_t stream);

/// The draft from one BF16 row `x` ([cols]): the shortlist's token ids into
/// `shortlist` and their logits into `logits` (ShortlistRows each), the
/// draft into `*token` and its shortlist softmax probability into `*prob`
/// (device).
hipError_t ShortlistDraft(const SignMatrix& signs, const DenseMatrix& head,
                          const std::uint16_t* x, std::int32_t* shortlist,
                          float* logits, std::int32_t* token, float* prob,
                          hipStream_t stream);

}  // namespace gufo::models::mistral5::rocm

#endif  // GUFO_MODELS_MISTRAL5_KERNELS_ROCM_DRAFT_HEAD_HPP_
