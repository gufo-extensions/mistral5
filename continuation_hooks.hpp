// Adapted from the LFM3 Gufo extension's continuation adapter
// (gufo-org/lfm3-gufo-extension, MIT; see licenses/lfm3-gufo-extension.txt).
#ifndef GUFO_MODELS_MISTRAL5_CONTINUATION_HOOKS_HPP_
#define GUFO_MODELS_MISTRAL5_CONTINUATION_HOOKS_HPP_

#include <cstdint>

namespace gufo::models::mistral5 {

/// Installed only in sessions owned by the continuation adapter. Every
/// callback runs on the host before the session changes state or submits
/// device work, and may throw to refuse it.
class ContinuationHooks {
public:
  virtual ~ContinuationHooks() = default;
  /// Attention rows [first, end) are about to be written.
  virtual void BeforeWrite(std::uint32_t first, std::uint32_t end) = 0;
  /// MTP cache rows [first, end) are about to be written.
  virtual void BeforeWriteMtp(std::uint32_t first, std::uint32_t end) = 0;
  virtual void BeforeReset() = 0;
};

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_CONTINUATION_HOOKS_HPP_
