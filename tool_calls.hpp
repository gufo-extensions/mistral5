#ifndef GUFO_MODELS_MISTRAL5_TOOL_CALLS_HPP_
#define GUFO_MODELS_MISTRAL5_TOOL_CALLS_HPP_

#include <cstddef>
#include <gufo/ext/text.hpp>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::mistral5 {

/// v15 tool calls are `[TOOL_CALLS]name[ARGS]{json}` per call, special
/// tokens around plain text, and the reply ends after the last call.
///
/// Gufo's reply parsers find call markers by their '<', so the runner's
/// Decode publishes the `[TOOL_CALLS]` token as kToolCallsMarker; `[ARGS]`
/// keeps its name. Ordinary text that spells either marker is not a special
/// token: "[TOOL_CALLS]" in text stays content.
inline constexpr std::string_view kToolCallsMarker = "<[TOOL_CALLS]>";
inline constexpr std::string_view kArgsMarker = "[ARGS]";
inline constexpr std::string_view kToolDialectId = "mistral-v15";

/// Grammars see the tokens in another spelling (the constraint vocabulary's,
/// never published). Gufo's tool grammars close every call with a nonempty
/// literal (JsonConstraint::WithTools), but a v15 call ends where the next
/// `[TOOL_CALLS]` or `</s>` begins. Both tokens therefore start with
/// kGrammarCallEnd there: `[TOOL_CALLS]` is kGrammarToolCalls and `</s>` is
/// kGrammarEnd, ordinary text instead of a stop token. NativeToolSyntax
/// closes each call with kGrammarCallEnd, joins calls with "[TOOL_CALLS]" and
/// ends the block with "</s>". A grammar that is complete and only admits a
/// stop (a finished response_format answer) gets kGrammarStopToken, at which
/// the runner stops as at `</s>`.
inline constexpr std::string_view kGrammarCallEnd = "\x1e";
inline constexpr std::string_view kGrammarToolCalls = "\x1e[TOOL_CALLS]";
inline constexpr std::string_view kGrammarEnd = "\x1e</s>";
inline constexpr std::string_view kGrammarStopToken = "<pad>";

/// The calls in the grammar spelling above.
[[nodiscard]] const sampling::JsonConstraint::ToolSyntax& NativeToolSyntax();

/// The dialect the runner publishes (ToolDialectId), registered by the
/// provider.
[[nodiscard]] ext::ToolDialect MistralToolDialect();

/// Reads published calls (see ext::ToolDialect::scan_tool_calls): each call
/// is a marker, a name, kArgsMarker and one JSON object whose members are the
/// arguments, string members as strings and the others as their JSON text.
/// With `partial`, a call whose object is still open is appended with the
/// members already closed.
void ScanMistralToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_TOOL_CALLS_HPP_
