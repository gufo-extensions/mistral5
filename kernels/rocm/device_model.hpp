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
};

/// A matrix the checkpoint stores in BF16, on the device as stored (kBf16:
/// `data` BF16 `[rows][cols]`) or as its MXINT8 copy (kMxint8: `data` int8
/// codes biased by 128 `[rows][cols]`, `exponents` E8M0 `[rows][cols / 32]`;
/// element (r, c) is (code - 128) * 2^(exponent - 127), a BF16 value; see
/// QuantizeMxint8Rows). Rows `pitch` bytes apart.
struct DenseMatrix {
  WeightFormat format{WeightFormat::kBf16};
  const void* data{nullptr};
  const std::uint8_t* exponents{nullptr};
  int rows{0};
  int cols{0};
  int pitch{0};
};

/// MXFP8 matrix: e4m3 codes `[rows][cols]`, rows `pitch` bytes apart (0:
/// cols), and E8M0 exponents `[rows][cols / 32]`; element (r, c) is
/// code * 2^(exponent - 127).
struct Mxfp8Matrix {
  const std::uint8_t* codes{nullptr};
  const std::uint8_t* exponents{nullptr};
  int rows{0};
  int cols{0};
  int pitch{0};
};

/// MXFP4 experts: codes `[experts][rows][cols / 2]` (even element in the low
/// nibble), rows `pitch` bytes apart (0: cols / 2) and experts rows * pitch,
/// and E8M0 scales `[experts][rows][cols / 32]`, as stored per expert.
struct Mxfp4Experts {
  const std::uint8_t* codes{nullptr};
  const std::uint8_t* scales{nullptr};
  int experts{0};
  int rows{0};
  int cols{0};
  int pitch{0};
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
  const float* a_log{nullptr};    ///< [heads]
  const float* dt_bias{nullptr};  ///< [heads]
  const float* o_norm{nullptr};   ///< [heads * v_dim]
  DenseMatrix out;                ///< wo
};

struct DeviceAttention {
  Mxfp8Matrix qkv;       ///< wq | wk | wv, [4096 + 256 + 256][hidden]
  Mxfp8Matrix wo;        ///< [hidden][4096]
  Mxfp8Matrix index_q;   ///< indexer wq_b [heads * dim][hidden]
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
  Mxfp8Matrix shared_w1;  ///< [expert_hidden][hidden]
  Mxfp8Matrix shared_w2;  ///< [hidden][expert_hidden]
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
  Mxfp8Matrix dense_w1;  ///< When block.ffn is kDense.
  Mxfp8Matrix dense_w2;
};

/// The multi-token prediction module (spec model.md 9): one attention + MoE
/// block on a plain residual, all norms variant B.
struct DeviceMtp {
  Mxfp8Matrix linear;  ///< mtp_linear [hidden][2 * hidden]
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

  [[nodiscard]] const Bf16Matrix& embeddings() const noexcept {
    return embeddings_;
  }
  [[nodiscard]] const DenseMatrix& output() const noexcept { return output_; }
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

  Bf16Matrix embeddings_;
  DenseMatrix output_;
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
