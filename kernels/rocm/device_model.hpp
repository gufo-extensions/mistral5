#ifndef GUFO_MODELS_MISTRAL5_KERNELS_ROCM_DEVICE_MODEL_HPP_
#define GUFO_MODELS_MISTRAL5_KERNELS_ROCM_DEVICE_MODEL_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "checkpoint.hpp"
#include "config.hpp"
#include "vision_image.hpp"
#include "weights.hpp"

namespace gufo::models::mistral5::rocm {

/// BF16 matrix `[rows][cols]`, row-major, rows `pitch` elements apart
/// (0: cols; the products' matrices use rocm::ProductPitch).
struct Bf16Matrix {
  const std::uint16_t* data{nullptr};
  int rows{0};
  int cols{0};
  int pitch{0};
};

/// How a product matrix holds its weights.
enum class WeightFormat {
  kBf16,    ///< BF16
  kMxfp8,   ///< e4m3 codes, an E8M0 scale per 32 columns
  kMxint8,  ///< int8 codes, an E8M0 scale per 32 columns
  kMxfp4,   ///< e2m1 codes, an E8M0 scale per 32 columns (routed experts)
  kQ8_0,    ///< int8 codes, an F16 scale per 32 columns (GGUF Q8_0)
  /// e2m1 codes and E8M0 scales as kMxfp4, stored by pair planes (the
  /// routed experts' down matrices, Mxfp4Experts).
  kMxfp4Planes,
};

/// A product matrix in one of the dense formats, rows `pitch` bytes apart:
///  - kBf16: `data` BF16 `[rows][cols]`;
///  - kMxint8: `data` int8 codes biased by 128 `[rows][cols]`, `scales` E8M0
///    `[rows][cols / 32]`; element (r, c) is (code - 128) * 2^(scale - 127),
///    a BF16 value (the MXINT8 copy of a BF16 matrix, QuantizeMxint8Rows);
///  - kMxfp8: `data` e4m3 codes `[rows][cols]`, `scales` E8M0
///    `[rows][cols / 32]`; element (r, c) is code * 2^(scale - 127);
///  - kQ8_0: `data` int8 codes biased by 128 `[rows][cols]`, `scales` F16
///    `[rows][cols / 32]` (two bytes each); element (r, c) is
///    (code - 128) * scale, which the products apply per 32 columns.
///
/// A matrix whose input has many exact zeros (the ReLU^2 hidden of the
/// shared expert and of the dense FFN) also has a column copy for the
/// decode products (1-byte formats): `col_codes` `[cols][rows]` and
/// `col_scales` `[cols / 32][rows]` (one byte, or two for kQ8_0), the
/// codes and scales as above.
struct DenseMatrix {
  WeightFormat format{WeightFormat::kBf16};
  const void* data{nullptr};
  const std::uint8_t* scales{nullptr};
  int rows{0};
  int cols{0};
  int pitch{0};
  const std::uint8_t* col_codes{nullptr};
  const std::uint8_t* col_scales{nullptr};
};

/// The sign copy of a product matrix, for ranking its rows (the MTP draft
/// head, kernels/rocm/draft_head.hpp): `bits` `[cols / 128][rows][4]`
/// words, bit i of word k of (q, r) set when weight (r, 128 q + 32 k + i)
/// is >= 0; `scale[r]` the mean absolute weight of row r.
struct SignMatrix {
  const std::uint32_t* bits{nullptr};
  const float* scale{nullptr};
  int rows{0};
  int cols{0};
};

/// The Q4 screen of the output head (kernels/rocm/head_screen.hpp): codes
/// `[rows][cols / 2]`, byte j of block b holding columns 32 b + 2 j (low
/// nibble) and 32 b + 2 j + 1 as q + 8 for q in [-8, 7]; F16 scales
/// `[rows][cols / 32]`; `bound[r]` >= |w_r - w4_r| plus the rounding margin
/// of both dot products. rows 0: no screen.
struct ScreenMatrix {
  std::uint8_t* codes{nullptr};
  std::uint16_t* scales{nullptr};
  float* bound{nullptr};
  int rows{0};
  int cols{0};
};

/// MXFP4 experts, element 2k of a block of 32 in the low nibble of its byte
/// k and element 2k + 1 in the high nibble:
///  - kMxfp4: codes `[experts][rows][cols / 2]`, rows `pitch` bytes apart
///    (0: cols / 2) and experts rows * pitch, and E8M0 scales
///    `[experts][rows][cols / 32]`, as stored per expert;
///  - kMxfp4Planes (the down matrices): codes `[experts][cols / 32][16]
///    [rows]`, byte k of block b of every row of an expert in one plane of
///    `rows` contiguous bytes, and scales `[experts][cols / 128][rows][4]`,
///    the scales of a row's blocks 4q .. 4q + 3 in one word; `pitch` 0. The
///    decode products read only the planes whose two inputs are not both
///    zero (the ReLU^2 hidden is mostly zeros).
struct Mxfp4Experts {
  const std::uint8_t* codes{nullptr};
  const std::uint8_t* scales{nullptr};
  int experts{0};
  int rows{0};
  int cols{0};
  int pitch{0};
  WeightFormat format{WeightFormat::kMxfp4};
  /// The prefill products may fold the scales into F16 weights (FoldExact,
  /// set at load).
  bool fold{false};
};

/// The constant factors of one wide-residual connection (spec model.md 3):
/// read a_s = bf16(sigmoid(r_s)), write omega_s = 2 sigmoid(w_s), retention
/// rho_s = 1 - max_forget sigmoid(-g_s).
struct ConnectionFactors {
  float read[3]{};
  float omega[3]{};
  float rho[3]{};
};

/// One GDP mixer. `in` stacks the six input projections in the order
/// q (3072) | k (9216) | v (4608) | z = wo_gate (1536) | decay (24) |
/// beta (72), so one product computes them all.
struct DeviceGdp {
  DenseMatrix in;
  const float* conv{nullptr};     ///< [q|k|v channels][4], FP32
  const float* a{nullptr};        ///< decay rate -exp(A_log) [heads]
  const float* dt_bias{nullptr};  ///< [heads]
  const float* o_norm{nullptr};   ///< [heads * v_dim]
  DenseMatrix out;                ///< wo
};

struct DeviceAttention {
  DenseMatrix qkv;       ///< wq | wk | wv, [4096 + 256 + 256][hidden]
  DenseMatrix wo;        ///< [hidden][4096]
  DenseMatrix index_q;   ///< indexer wq_b [heads * dim][hidden]
  DenseMatrix index_kw;  ///< indexer wk | weights_proj [dim + heads][hidden]
  const float* q_norm_w{nullptr};  ///< indexer q_input_norm [hidden]
  const float* q_norm_b{nullptr};
  const float* k_norm_w{nullptr};  ///< indexer k_norm [dim]
  const float* k_norm_b{nullptr};
};

struct DeviceMoe {
  Bf16Matrix gate;             ///< [experts][hidden], always BF16
  const float* bias{nullptr};  ///< router_biases [experts]
  DenseMatrix down;            ///< routed_expert_down_proj [latent][hidden]
  const float* latent_norm{nullptr};  ///< [latent]
  DenseMatrix up;         ///< routed_expert_up_proj [hidden][latent]
  DenseMatrix shared_w1;  ///< [expert_hidden][hidden]
  DenseMatrix shared_w2;  ///< [hidden][expert_hidden]
  Mxfp4Experts w1;        ///< [experts][expert_hidden][latent]
  Mxfp4Experts w2;        ///< [experts][latent][expert_hidden]
};

struct DeviceBlock {
  Block block;
  const float* mixer_norm{nullptr};
  ConnectionFactors mixer;
  DeviceGdp gdp;              ///< When block.mixer is kGdp.
  DeviceAttention attention;  ///< When block.mixer is kAttention.
  const float* ffn_norm{nullptr};
  ConnectionFactors ffn;
  /// The MoE's routed path: shortcut_moe_pre_norm and the reader factors.
  const float* shortcut_norm{nullptr};
  ConnectionFactors shortcut;
  DeviceMoe moe;         ///< When block.ffn is kMoe.
  DenseMatrix dense_w1;  ///< When block.ffn is kDense.
  DenseMatrix dense_w2;
};

/// The multi-token prediction module (spec model.md 9): one attention + MoE
/// block on a plain residual, all norms variant B.
struct DeviceMtp {
  DenseMatrix linear;  ///< mtp_linear [hidden][2 * hidden]
  const float* norm_e{nullptr};
  const float* norm_h{nullptr};
  const float* norm{nullptr};  ///< mtp_norm, before the shared head
  const float* attention_norm{nullptr};
  DeviceAttention attention;
  const float* ffn_norm{nullptr};
  const float* shortcut_norm{nullptr};
  DeviceMoe moe;
  /// The shared output head as MXINT8, for the drafts: the trunk's head when
  /// that is MXINT8, otherwise a copy with half the BF16 head's bytes per
  /// draft step (the verify pass judges every draft with the BF16 head).
  DenseMatrix draft_head;
  /// The sign copy of draft_head (rows 0 when it has none: then every draft
  /// step reads the whole head).
  SignMatrix draft_signs;
};

/// Every trunk tensor on the device, in the formats the kernels read: BF16
/// matrices as MXINT8 copies (or as stored with `bf16_weights`; the router
/// always as stored), MXFP8 linears rounded at load as vLLM does (e4m3 +
/// E8M0), MXFP4 experts as stored, vectors widened to FP32 and the
/// connection logits turned into their factors.
class DeviceModel {
public:
  ~DeviceModel();
  DeviceModel(const DeviceModel&) = delete;
  DeviceModel& operator=(const DeviceModel&) = delete;

  /// With `mtp`, the MTP module too (the checkpoint must have it).
  [[nodiscard]] static std::unique_ptr<DeviceModel> Upload(
      const CheckpointWeights& weights, const WeightSource& source,
      const Config& config, bool mtp, bool bf16_weights,
      std::string* error = nullptr);

  /// BF16 or Q8_0 (not packed for products).
  [[nodiscard]] const DenseMatrix& embeddings() const noexcept {
    return embeddings_;
  }
  [[nodiscard]] const DenseMatrix& output() const noexcept { return output_; }
  /// The output head's Q4 screen (rows 0 when the head has none).
  [[nodiscard]] const ScreenMatrix& head_screen() const noexcept {
    return head_screen_;
  }
  [[nodiscard]] const float* final_norm() const noexcept { return final_norm_; }
  [[nodiscard]] const ConnectionFactors& readout() const noexcept {
    return readout_;
  }
  [[nodiscard]] const std::vector<DeviceBlock>& blocks() const noexcept {
    return blocks_;
  }
  /// Null unless uploaded with the MTP module.
  [[nodiscard]] const DeviceMtp* mtp() const noexcept {
    return mtp_ ? &*mtp_ : nullptr;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept { return bytes_; }

private:
  DeviceModel() = default;
  friend struct Uploader;

  DenseMatrix embeddings_;
  DenseMatrix output_;
  ScreenMatrix head_screen_;
  const float* final_norm_{nullptr};
  ConnectionFactors readout_;
  std::vector<DeviceBlock> blocks_;
  std::optional<DeviceMtp> mtp_;
  std::vector<void*> allocations_;
  std::size_t bytes_{0};
};

/// Reduction columns of the patch embedding: 3 * 14 * 14 = 588 values per
/// patch, zero-padded to whole product steps.
inline constexpr int kVisionPatchValues = 588;
inline constexpr int kVisionPatchColumns = static_cast<int>(kPatchRowPitch);
/// RoPE pairs per half of a vision head (rows, then columns): head dim / 4.
inline constexpr int kVisionRopePairs = 32;

struct DeviceVisionLayer {
  const float* attention_norm{nullptr};
  Bf16Matrix qkv;  ///< wq | wk | wv, [3 * hidden][hidden]
  Bf16Matrix wo;   ///< [hidden][hidden]
  const float* ffn_norm{nullptr};
  Bf16Matrix w13;  ///< w1 (gate) | w3 (up), [2 * intermediate][hidden]
  Bf16Matrix w2;   ///< [hidden][intermediate]
};

/// The vision encoder and projector on the device (spec vision.md 2, 4, 5):
/// BF16 matrices as stored (the patch convolution as a [hidden][640]
/// matrix over (c, i, j), zero beyond 588), norms widened to FP32, and the
/// RoPE factors (cos, sin) of vision.md 4.3 per patch row and column.
class DeviceVision {
public:
  ~DeviceVision();
  DeviceVision(const DeviceVision&) = delete;
  DeviceVision& operator=(const DeviceVision&) = delete;

  [[nodiscard]] static std::unique_ptr<DeviceVision> Upload(
      const VisionWeights& weights, const WeightSource& source,
      const Config& config, std::string* error = nullptr);

  [[nodiscard]] const VisionConfig& config() const noexcept { return config_; }
  [[nodiscard]] int model_hidden() const noexcept { return model_hidden_; }
  [[nodiscard]] const Bf16Matrix& patch() const noexcept { return patch_; }
  [[nodiscard]] const float* ln_pre() const noexcept { return ln_pre_; }
  [[nodiscard]] const std::vector<DeviceVisionLayer>& layers() const noexcept {
    return layers_;
  }
  [[nodiscard]] const float* pre_mm_norm() const noexcept {
    return pre_mm_norm_;
  }
  [[nodiscard]] const Bf16Matrix& merge() const noexcept { return merge_; }
  [[nodiscard]] const Bf16Matrix& w_in() const noexcept { return w_in_; }
  [[nodiscard]] const Bf16Matrix& w_out() const noexcept { return w_out_; }
  /// VisionRopeTable's (cos, sin) pairs [side][kVisionRopePairs][2] for
  /// patch rows and patch columns.
  [[nodiscard]] const float* rope_rows() const noexcept { return rope_rows_; }
  [[nodiscard]] const float* rope_cols() const noexcept { return rope_cols_; }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept { return bytes_; }

private:
  DeviceVision() = default;
  friend struct VisionUploader;

  VisionConfig config_;
  int model_hidden_{0};
  Bf16Matrix patch_;
  const float* ln_pre_{nullptr};
  std::vector<DeviceVisionLayer> layers_;
  const float* pre_mm_norm_{nullptr};
  Bf16Matrix merge_;
  Bf16Matrix w_in_;
  Bf16Matrix w_out_;
  const float* rope_rows_{nullptr};
  const float* rope_cols_{nullptr};
  std::vector<void*> allocations_;
  std::size_t bytes_{0};
};

}  // namespace gufo::models::mistral5::rocm

#endif  // GUFO_MODELS_MISTRAL5_KERNELS_ROCM_DEVICE_MODEL_HPP_
