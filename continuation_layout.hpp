// Adapted from the LFM3 Gufo extension's continuation adapter
// (gufo-org/lfm3-gufo-extension, MIT; see licenses/lfm3-gufo-extension.txt).
#ifndef GUFO_MODELS_MISTRAL5_CONTINUATION_LAYOUT_HPP_
#define GUFO_MODELS_MISTRAL5_CONTINUATION_LAYOUT_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/adapter.hpp>
#include <span>
#include <vector>

#include "config.hpp"
#include "engine.hpp"

namespace gufo::models::mistral5 {

/// State inventory shared by the adapter and its checks. IDs refer to this
/// representation, never to an allocation or serving slot.
enum class ContinuationPart : std::uint8_t {
  kMetadata,
  /// Private state, whole at any frontier.
  kLogits,
  kConv,
  kGdpState,
  /// Attention rows are final once written.
  kKv,
  kKvScales,
  kIndex,
  kIndexScales,
  /// The MTP's attention rows (one less than the trunk's) and the
  /// frontier's hidden, its private input.
  kMtpRows,
  kMtpHidden,
};

struct ContinuationComponent {
  cache::ComponentDescriptor descriptor;
  ContinuationPart part;
  /// The tensor's ContinuationTensor and block ordinal of its kind.
  ContinuationTensor tensor{ContinuationTensor::kLogits};
  std::uint32_t layer{0};
};

inline constexpr std::size_t kContinuationMetadataBytes = 16;

class ContinuationLayout {
public:
  /// `mtp`: the sessions keep the MTP module's state too.
  ContinuationLayout(const Config& config, std::uint32_t context, bool mtp);
  [[nodiscard]] std::span<const ContinuationComponent> Components() const {
    return components_;
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      std::uint32_t position) const;
  [[nodiscard]] std::size_t PrivateBytes() const noexcept;
  /// Exact row bytes at a frontier; a checkpoint adds PrivateBytes() to them.
  [[nodiscard]] std::size_t RowBytes(std::uint32_t position) const;
  /// Rows and private state share the same committed pages.
  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram_bytes) const;
  [[nodiscard]] bool Mtp() const noexcept { return mtp_; }

private:
  bool mtp_;
  std::uint32_t context_;
  std::vector<ContinuationComponent> components_;
};

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_CONTINUATION_LAYOUT_HPP_
