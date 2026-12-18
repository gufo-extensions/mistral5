// Adapted from the LFM3 Gufo extension's continuation adapter
// (gufo-org/lfm3-gufo-extension, MIT; see licenses/lfm3-gufo-extension.txt).
#include "continuation_layout.hpp"

#include <stdexcept>

#include "kernels/rocm/kernels.hpp"

namespace gufo::models::mistral5 {

ContinuationLayout::ContinuationLayout(const Config& c, std::uint32_t context,
                                       bool mtp)
    : mtp_(mtp), context_(context) {
  if (context == 0 || c.blocks.empty() || c.vocab_size == 0)
    throw std::invalid_argument("invalid Mistral 5 continuation geometry");
  const auto add = [&](ContinuationPart part, ContinuationTensor tensor,
                       std::size_t row, std::size_t state,
                       std::uint32_t layer = 0) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    components_.push_back({{.id = {id},
                            .layout_version = 1,
                            .kind = row ? cache::ComponentKind::kAppendRows
                                        : cache::ComponentKind::kPrivateState,
                            .row_bytes = row,
                            .rows_per_chunk = row ? cache::Rows{256} : 0,
                            .state_bytes = state},
                           part,
                           tensor,
                           layer});
  };
  add(ContinuationPart::kLogits, ContinuationTensor::kLogits, 0,
      std::size_t{c.vocab_size} * sizeof(float));
  add(ContinuationPart::kMetadata, ContinuationTensor::kLogits, 0,
      kContinuationMetadataBytes);
  std::uint32_t gdp = 0;
  std::uint32_t attention = 0;
  for (const Block& block : c.blocks) {
    if (block.mixer == MixerKind::kGdp) {
      add(ContinuationPart::kConv, ContinuationTensor::kConv, 0,
          std::size_t{rocm::kGdpConv - 1} * rocm::kGdpChannels * 2, gdp);
      add(ContinuationPart::kGdpState, ContinuationTensor::kGdpState, 0,
          std::size_t{rocm::kGdpStateFloats} * sizeof(float), gdp);
      ++gdp;
    } else {
      add(ContinuationPart::kKv, ContinuationTensor::kKv, rocm::kKvRowBytes, 0,
          attention);
      add(ContinuationPart::kKvScales, ContinuationTensor::kKvScales,
          rocm::kKvRowScales * sizeof(float), 0, attention);
      add(ContinuationPart::kIndex, ContinuationTensor::kIndex, rocm::kIndexDim,
          0, attention);
      add(ContinuationPart::kIndexScales, ContinuationTensor::kIndexScales,
          sizeof(float), 0, attention);
      ++attention;
    }
  }
  if (mtp) {
    add(ContinuationPart::kMtpRows, ContinuationTensor::kMtpKv,
        rocm::kKvRowBytes, 0);
    add(ContinuationPart::kMtpRows, ContinuationTensor::kMtpKvScales,
        rocm::kKvRowScales * sizeof(float), 0);
    add(ContinuationPart::kMtpRows, ContinuationTensor::kMtpIndex,
        rocm::kIndexDim, 0);
    add(ContinuationPart::kMtpRows, ContinuationTensor::kMtpIndexScales,
        sizeof(float), 0);
    add(ContinuationPart::kMtpHidden, ContinuationTensor::kMtpHidden, 0,
        std::size_t{c.hidden_size} * 2);
  }
}

std::vector<cache::ComponentPosition> ContinuationLayout::Positions(
    std::uint32_t position) const {
  if (position > context_)
    throw std::invalid_argument("invalid Mistral 5 continuation frontier");
  std::vector<cache::ComponentPosition> positions;
  positions.reserve(components_.size());
  // MTP row i holds the input (h_i, t_{i+1}): one row less.
  for (const auto& component : components_)
    positions.push_back(
        {component.descriptor.id,
         component.part == ContinuationPart::kMtpRows && position > 0
             ? position - 1
             : position});
  return positions;
}

std::size_t ContinuationLayout::PrivateBytes() const noexcept {
  std::size_t bytes = 0;
  for (const auto& component : components_)
    bytes += component.descriptor.state_bytes;
  return bytes;
}

std::size_t ContinuationLayout::RowBytes(std::uint32_t position) const {
  const auto positions = Positions(position);
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < components_.size(); ++i)
    bytes += components_[i].descriptor.row_bytes * positions[i].valid_rows;
  return bytes;
}

std::vector<cache::BackingClass> ContinuationLayout::BackingPlan(
    std::size_t ram) const {
  // Contiguous page groups keep one payload owner and charge all slack.
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header)
    return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks)
    return {};
  return {{page, blocks, header + blocks * per_block}};
}

}  // namespace gufo::models::mistral5
