#ifndef GUFO_MODELS_MISTRAL5_KERNELS_ROCM_KERNELS_HPP_
#define GUFO_MODELS_MISTRAL5_KERNELS_ROCM_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

#include "kernels/rocm/device_model.hpp"

/// Kernels of the Mistral 5 Nano trunk other than the matrix products. They
/// follow the CPU reference tools/reference/forward.py (and the specs in
/// docs/models/mistral-5-nano/spec) operation by operation, including where
/// it rounds to BF16. Activations are BF16 rows; every launch is
/// asynchronous on `stream`.
namespace gufo::models::mistral5::rocm {

/// GDP layout of the stacked input projection (DeviceGdp::in).
inline constexpr int kGdpHeads = 24;
inline constexpr int kGdpKeyDim = 128;
inline constexpr int kGdpValueDim = 64;
inline constexpr int kGdpSteps = 3;  ///< Householder steps per token.
inline constexpr int kGdpConv = 4;
inline constexpr int kGdpQ = kGdpHeads * kGdpKeyDim;                ///< 3072
inline constexpr int kGdpK = kGdpHeads * kGdpSteps * kGdpKeyDim;    ///< 9216
inline constexpr int kGdpV = kGdpHeads * kGdpSteps * kGdpValueDim;  ///< 4608
inline constexpr int kGdpChannels = kGdpQ + kGdpK + kGdpV;          ///< 16896
inline constexpr int kGdpOut = kGdpHeads * kGdpValueDim;            ///< 1536
inline constexpr int kGdpDecay = kGdpChannels + kGdpOut;            ///< 18432
inline constexpr int kGdpBeta = kGdpDecay + kGdpHeads;              ///< 18456
inline constexpr int kGdpProj = kGdpBeta + kGdpHeads * kGdpSteps;   ///< 18528
/// FP32 recurrent state per layer: [heads][value_dim][key_dim].
/// Per token and head, GdpRecurrence's scratch: 1 / |q|, 1 / |k_j|, the
/// betas and the decay.
inline constexpr int kGdpPrepFloats = 8;
inline constexpr int kGdpStateFloats = kGdpHeads * kGdpValueDim * kGdpKeyDim;

/// Attention layout.
inline constexpr int kAttnHeads = 16;
inline constexpr int kAttnDim = 256;
inline constexpr int kAttnQkv = kAttnHeads * kAttnDim + 2 * kAttnDim;  // 4608
inline constexpr int kIndexHeads = 4;
inline constexpr int kIndexDim = 128;
inline constexpr int kKvRowBytes = 2 * kAttnDim;  ///< e4m3 K | V
inline constexpr int kKvRowScales = 4;            ///< sK0 sK1 sV0 sV1
/// Index query scratch per row: dequantized query [4][128], then weights [4].
inline constexpr int kIndexQueryFloats = kIndexHeads * kIndexDim + kIndexHeads;
/// Keys one attention block takes: a token's keys (its selection, or every
/// position up to its own) in chunks of this many, in order.
inline constexpr int kAttnChunkKeys = 128;
/// Floats of a chunk's partial result: per head the logits' maximum and the
/// sum of exp(logit - maximum), then the output weighted the same way
/// [heads][dim].
inline constexpr int kAttnPartialFloats =
    2 * kAttnHeads + kAttnHeads * kAttnDim;
/// Chunks of a token with up to top_k keys.
constexpr int AttentionChunks(int top_k) {
  return (top_k + kAttnChunkKeys - 1) / kAttnChunkKeys;
}

/// streams[t][s] = table[tokens[t]] for the three streams. The table is
/// BF16 or Q8_0 (row-major, codes biased by 128, `pitch` bytes per row):
/// a Q8_0 value is bf16((code - 128) d) (spec gguf.md 4.1).
hipError_t EmbedStreams(const DenseMatrix& table, const std::int32_t* tokens,
                        std::uint16_t* streams, int rows, hipStream_t stream);

/// streams[t][s] = rows[t] for the three streams, t < count: input rows
/// (image embeddings) in place of token embeddings.
hipError_t ReplaceStreamRows(const std::uint16_t* rows, std::uint16_t* streams,
                             int count, int hidden, hipStream_t stream);

/// out[t] = RMSNorm(bf16(sum_s read[s] streams[t][s]), weight), variant A:
/// one BF16 rounding after the weight (spec model.md 3.1, 4).
hipError_t ReadNorm(const std::uint16_t* streams, const ConnectionFactors& f,
                    const float* weight, std::uint16_t* out, int rows,
                    int hidden, float eps, hipStream_t stream);

/// streams[t][s] = bf16(streams[t][s] rho_s + u omega_s) with u = u1 (+ u2)
/// in FP32 (spec model.md 3.2).
hipError_t WriteStreams(std::uint16_t* streams, const std::uint16_t* u1,
                        const std::uint16_t* u2, const ConnectionFactors& f,
                        int rows, int hidden, hipStream_t stream);

/// RMSNorm variant B: y = bf16(x rsqrt(mean(x^2) + eps)), out = bf16(y w).
hipError_t RmsNormB(const std::uint16_t* x, const float* weight,
                    std::uint16_t* out, int rows, int width, float eps,
                    hipStream_t stream);

/// As above on rows `x_stride` and `out_stride` elements apart.
hipError_t RmsNormB(const std::uint16_t* x, int x_stride, const float* weight,
                    std::uint16_t* out, int out_stride, int rows, int width,
                    float eps, hipStream_t stream);

/// vLLM's fused add + RMSNorm (the MTP's, spec model.md 4, 9): s = v +
/// residual in FP32 with v = a, or bf16(a + b) when `b` is given;
/// residual_out (if given) = bf16(s), out = bf16(bf16(s rsqrt(mean(s^2) +
/// eps)) w). Rows of `width` elements, contiguous; `residual_out` may be
/// `residual`.
hipError_t AddRmsNormB(const std::uint16_t* a, const std::uint16_t* b,
                       const std::uint16_t* residual, const float* weight,
                       std::uint16_t* residual_out, std::uint16_t* out,
                       int rows, int width, float eps, hipStream_t stream);

/// out[t][0, hidden) = table[tokens[t]], rows `out_stride` elements apart.
/// The table as in EmbedStreams.
hipError_t EmbedRows(const DenseMatrix& table, const std::int32_t* tokens,
                     std::uint16_t* out, int out_stride, int rows,
                     hipStream_t stream);

/// out[r] = the index of the largest of values[r][0, width) (the lowest
/// index on ties); with `prob`, prob[r] = its softmax probability.
hipError_t Argmax(const float* values, int rows, int width, std::int32_t* out,
                  float* prob, hipStream_t stream);

/// LayerNorm with weight and bias in FP32, BF16 out.
hipError_t LayerNorm(const std::uint16_t* x, const float* weight,
                     const float* bias, std::uint16_t* out, int rows, int width,
                     float eps, hipStream_t stream);

/// Most in-pass checkpoints of one prefill pass (Session::AppendThrough).
inline constexpr int kMaxGdpCaptures = 6;

/// A prefill pass's in-pass checkpoints for one GDP block: after the first
/// rows[i] tokens (ascending, 1 to tokens - 1), the conv window into conv[i]
/// ([kGdpConv - 1][kGdpChannels]) and the state into state[i]
/// (kGdpStateFloats), as a pass of those tokens would leave them.
struct GdpCaptures {
  int count{0};
  int rows[kMaxGdpCaptures]{};
  std::uint16_t* conv[kMaxGdpCaptures]{};
  float* state[kMaxGdpCaptures]{};
};

struct GdpArgs {
  const std::uint16_t* proj{nullptr};  ///< [tokens][kGdpProj]
  const float* conv_weight{nullptr};   ///< [kGdpChannels][kGdpConv]
  std::uint16_t* conv_state{nullptr};  ///< [kGdpConv - 1][kGdpChannels]
  std::uint16_t* conv_out{nullptr};    ///< [tokens][kGdpChannels]
  const float* a{nullptr};             ///< decay rate -exp(A_log) [heads]
  const float* dt_bias{nullptr};
  const float* o_norm{nullptr};
  float* state{nullptr};        ///< kGdpStateFloats
  std::uint16_t* out{nullptr};  ///< [tokens][kGdpOut], the gated norm
  float* prep{nullptr};         ///< scratch [tokens][kGdpHeads][kGdpPrepFloats]
  /// Optional (speculative verify): the conv window [tokens - 1][kGdpConv -
  /// 1][kGdpChannels] and the state [tokens - 1][kGdpStateFloats] after each
  /// token but the last, whose are conv_state and state.
  std::uint16_t* conv_snapshots{nullptr};
  float* state_snapshots{nullptr};
  int tokens{0};
  /// A pass of more than kMaxPassTokens tokens (no snapshots): the
  /// recurrence over all tokens' prepared inputs with a wave per head and
  /// eight state rows. Passes of up to that many (decoding, verification)
  /// take a block per head.
  bool prefill{false};
  /// Prefill passes only: the in-pass checkpoints to take.
  GdpCaptures captures{};
};

/// Causal depthwise conv + SiLU over the raw q|k|v projections of `tokens`
/// consecutive tokens of one sequence; shifts the conv window.
hipError_t GdpConv(const GdpArgs& args, hipStream_t stream);
/// The FP32 delta-product recurrence over those tokens (one at a time, as
/// decode does) and the gated per-head RMSNorm of its output. Needs `prep`.
hipError_t GdpRecurrence(const GdpArgs& args, hipStream_t stream);

/// One sequence's attention caches: e4m3 K | V rows with their four
/// power-of-two scales, and the indexer's e4m3 keys with one scale each.
struct AttentionCache {
  std::uint8_t* kv{nullptr};     ///< [context][kKvRowBytes]
  float* kv_scales{nullptr};     ///< [context][kKvRowScales]
  std::uint8_t* index{nullptr};  ///< [context][kIndexDim]
  float* index_scales{nullptr};  ///< [context]
};

struct AttentionArgs {
  const std::uint16_t* qkv{nullptr};       ///< [tokens][kAttnQkv]
  const std::uint16_t* index_kw{nullptr};  ///< [tokens][kIndexDim + heads]
  const std::uint16_t* index_q{nullptr};   ///< [tokens][heads * kIndexDim]
  const float* k_norm_w{nullptr};
  const float* k_norm_b{nullptr};
  float index_eps{1e-6F};
  AttentionCache cache;
  int position{0};  ///< Of the first token.
  int tokens{0};
  int top_k{2048};
  float* index_query{nullptr};       ///< scratch [tokens][kIndexQueryFloats]
  float* scores{nullptr};            ///< scratch [tokens][score_stride]
  int score_stride{0};               ///< >= position + tokens
  std::int32_t* selection{nullptr};  ///< scratch [tokens][top_k]
  /// scratch [tokens][AttentionChunks(top_k)][kAttnPartialFloats]; not
  /// read for prefill rows.
  float* partials{nullptr};
  std::uint16_t* out{nullptr};  ///< [tokens][kAttnHeads * kAttnDim]
  /// Rows of a pass of more than kMaxPassTokens tokens: one block per token
  /// over its chunks with a running softmax. Passes of up to that many
  /// (decoding, verification) take a block per chunk and a combining pass.
  bool prefill{false};
};

/// Quantizes the tokens' K/V rows and indexer keys into the cache at their
/// positions (spec attention.md 4, 5).
hipError_t AttentionAppend(const AttentionArgs& args, hipStream_t stream);
/// For tokens whose context exceeds top_k: indexer scores over every earlier
/// position and the top_k positions (ties to the later position), ascending.
hipError_t AttentionSelect(const AttentionArgs& args, hipStream_t stream);
/// AttentionSelect's score step on index_query already written (for tests).
hipError_t AttentionScores(const AttentionArgs& args, hipStream_t stream);
/// AttentionSelect's top-k step on scores already written, for tests and
/// timing: the radix select over memory (any row) or the two-read list
/// (top_k <= 2048, rows below 2^24 positions; AttentionSelect's choice).
/// Both select the same positions.
enum class TopKKind { kRadix, kList };
hipError_t AttentionTopK(const AttentionArgs& args, TopKKind kind,
                         hipStream_t stream);
/// Sparse MQA of the tokens over their selections (all positions up to their
/// own while the context fits top_k): per chunk of kAttnChunkKeys keys on
/// the matrix cores, the chunks combined in order (with a running softmax
/// for prefill rows).
hipError_t AttentionRows(const AttentionArgs& args, hipStream_t stream);

/// Sigmoid router with bias in score space: ids[t] = the top_k experts by
/// sigmoid(logit) + bias (ties to the lower expert), gates[t] their sigmoid
/// scores normalized to sum `scale`.
hipError_t RouterTopK(const float* logits, const float* bias, int experts,
                      int top_k, float scale, std::int32_t* ids, float* gates,
                      int rows, hipStream_t stream);

/// out[t] = bf16(sum_j parts[t][j]) in FP32, slots in order.
hipError_t SumSlots(const std::uint16_t* parts, int slots, int width,
                    std::uint16_t* out, int rows, hipStream_t stream);

}  // namespace gufo::models::mistral5::rocm

#endif  // GUFO_MODELS_MISTRAL5_KERNELS_ROCM_KERNELS_HPP_
