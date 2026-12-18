#ifndef GUFO_MODELS_MISTRAL5_KERNELS_ROCM_DEVICE_MODEL_HPP_
#define GUFO_MODELS_MISTRAL5_KERNELS_ROCM_DEVICE_MODEL_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "checkpoint.hpp"
#include "config.hpp"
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
  Bf16Matrix in;
  const float* conv{nullptr};     ///< [q|k|v channels][4], FP32
  const float* a_log{nullptr};    ///< [heads]
  const float* dt_bias{nullptr};  ///< [heads]
  const float* o_norm{nullptr};   ///< [heads * v_dim]
  Bf16Matrix out;                 ///< wo
};

struct DeviceAttention {
  Mxfp8Matrix qkv;      ///< wq | wk | wv, [4096 + 256 + 256][hidden]
  Mxfp8Matrix wo;       ///< [hidden][4096]
  Mxfp8Matrix index_q;  ///< indexer wq_b [heads * dim][hidden]
  Bf16Matrix index_kw;  ///< indexer wk | weights_proj [dim + heads][hidden]
  const float* q_norm_w{nullptr};  ///< indexer q_input_norm [hidden]
  const float* q_norm_b{nullptr};
  const float* k_norm_w{nullptr};  ///< indexer k_norm [dim]
  const float* k_norm_b{nullptr};
};

struct DeviceMoe {
  Bf16Matrix gate;             ///< [experts][hidden]
  const float* bias{nullptr};  ///< router_biases [experts]
  Bf16Matrix down;             ///< routed_expert_down_proj [latent][hidden]
  const float* latent_norm{nullptr};  ///< [latent]
  Bf16Matrix up;          ///< routed_expert_up_proj [hidden][latent]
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

/// Every trunk tensor on the device, in the formats the kernels read: BF16
/// matrices as stored, MXFP8 linears rounded at load as vLLM does (e4m3 +
/// E8M0), MXFP4 experts as stored, vectors widened to FP32 and the
/// connection logits turned into their factors.
class DeviceModel {
public:
  ~DeviceModel();
  DeviceModel(const DeviceModel&) = delete;
  DeviceModel& operator=(const DeviceModel&) = delete;

  [[nodiscard]] static std::unique_ptr<DeviceModel> Upload(
      const CheckpointWeights& weights, const WeightSource& source,
      const Config& config, std::string* error = nullptr);

  [[nodiscard]] const Bf16Matrix& embeddings() const noexcept {
    return embeddings_;
  }
  [[nodiscard]] const Bf16Matrix& output() const noexcept { return output_; }
  [[nodiscard]] const float* final_norm() const noexcept { return final_norm_; }
  [[nodiscard]] const ConnectionFactors& readout() const noexcept {
    return readout_;
  }
  [[nodiscard]] const std::vector<DeviceBlock>& blocks() const noexcept {
    return blocks_;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept { return bytes_; }

private:
  DeviceModel() = default;
  friend struct Uploader;

  Bf16Matrix embeddings_;
  Bf16Matrix output_;
  const float* final_norm_{nullptr};
  ConnectionFactors readout_;
  std::vector<DeviceBlock> blocks_;
  std::vector<void*> allocations_;
  std::size_t bytes_{0};
};

}  // namespace gufo::models::mistral5::rocm

#endif  // GUFO_MODELS_MISTRAL5_KERNELS_ROCM_DEVICE_MODEL_HPP_
