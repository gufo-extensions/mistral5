#include "tool_calls.hpp"

#include <algorithm>
#include <cstdint>
#include <gufo/ext/json.hpp>
#include <optional>
#include <string>

namespace gufo::models::mistral5 {
namespace {

constexpr std::size_t kNpos = std::string_view::npos;

using Syntax = sampling::JsonConstraint::ToolSyntax;

enum class Scan : std::uint8_t {
  kDone,    ///< the value ends inside the text
  kOpen,    ///< later text could still complete it
  kBroken,  ///< not JSON
};

bool IsSpace(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

std::size_t SkipSpace(std::string_view text, std::size_t i) {
  while (i < text.size() && IsSpace(text[i]))
    ++i;
  return i;
}

/// The end of the JSON string that starts at text[i] == '"'.
Scan StringEnd(std::string_view text, std::size_t i, std::size_t* end) {
  for (std::size_t j = i + 1; j < text.size(); ++j) {
    const char c = text[j];
    if (c == '\\') {
      ++j;
    } else if (c == '"') {
      *end = j + 1;
      return Scan::kDone;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      return Scan::kBroken;
    }
  }
  return Scan::kOpen;
}

/// The end of the JSON value that starts at text[i]. Containers end at their
/// matching bracket; json::parse checks them afterwards.
Scan ValueEnd(std::string_view text, std::size_t i, std::size_t* end) {
  if (i >= text.size())
    return Scan::kOpen;
  const char first = text[i];
  if (first == '"')
    return StringEnd(text, i, end);
  if (first == '{' || first == '[') {
    int depth = 0;
    for (std::size_t j = i; j < text.size(); ++j) {
      const char c = text[j];
      if (c == '"') {
        std::size_t string_end = 0;
        const Scan scan = StringEnd(text, j, &string_end);
        if (scan != Scan::kDone)
          return scan;
        j = string_end - 1;
      } else if (c == '{' || c == '[') {
        ++depth;
      } else if ((c == '}' || c == ']') && --depth == 0) {
        *end = j + 1;
        return Scan::kDone;
      }
    }
    return Scan::kOpen;
  }
  // A number or literal ends at the next delimiter, which may not have
  // arrived yet.
  std::size_t j = i;
  while (j < text.size() && !IsSpace(text[j]) && text[j] != ',' &&
         text[j] != '}' && text[j] != ']')
    ++j;
  if (j == text.size())
    return Scan::kOpen;
  *end = j;
  return j > i ? Scan::kDone : Scan::kBroken;
}

std::optional<json::Value> Parse(std::string_view text) noexcept {
  try {
    return json::parse(text);
  } catch (...) {
    return std::nullopt;
  }
}

/// The members of the object that starts at text[i] == '{', in order. With
/// kOpen, `arguments` holds the members already closed.
Scan ParseObject(std::string_view text, std::size_t i,
                 std::vector<ext::ScannedToolArgument>* arguments, bool* valid,
                 std::size_t* end) {
  std::size_t j = SkipSpace(text, i + 1);
  if (j < text.size() && text[j] == '}') {
    *end = j + 1;
    return Scan::kDone;
  }
  while (true) {
    if (j >= text.size())
      return Scan::kOpen;
    if (text[j] != '"')
      return Scan::kBroken;
    std::size_t key_end = 0;
    Scan scan = StringEnd(text, j, &key_end);
    if (scan != Scan::kDone)
      return scan;
    const auto key = Parse(text.substr(j, key_end - j));
    if (!key || !key->is_string())
      return Scan::kBroken;
    j = SkipSpace(text, key_end);
    if (j >= text.size())
      return Scan::kOpen;
    if (text[j] != ':')
      return Scan::kBroken;
    j = SkipSpace(text, j + 1);
    std::size_t value_end = 0;
    scan = ValueEnd(text, j, &value_end);
    if (scan != Scan::kDone)
      return scan;
    const std::string_view raw = text.substr(j, value_end - j);
    const auto value = Parse(raw);
    if (!value)
      return Scan::kBroken;
    // Strings as their text; other values keep the model's spelling.
    ext::ScannedToolArgument argument{
        .name = key->str(),
        .value = value->is_string() ? value->str() : std::string(raw),
        .is_string = value->is_string()};
    // As for Qwen calls: an identical repeat is dropped, a conflicting one
    // makes the call invalid.
    const auto previous = std::ranges::find(*arguments, argument.name,
                                            &ext::ScannedToolArgument::name);
    if (previous == arguments->end())
      arguments->push_back(std::move(argument));
    else if (previous->value != argument.value ||
             previous->is_string != argument.is_string)
      *valid = false;
    j = SkipSpace(text, value_end);
    if (j >= text.size())
      return Scan::kOpen;
    if (text[j] == '}') {
      *end = j + 1;
      return Scan::kDone;
    }
    if (text[j] != ',')
      return Scan::kBroken;
    j = SkipSpace(text, j + 1);
  }
}

/// mistral-common admits `[a-zA-Z0-9_-]{1,64}`; the parser only needs a
/// name without markup or spaces.
bool PlausibleName(std::string_view name) {
  return !name.empty() && name.size() <= 256 &&
         std::ranges::none_of(name, [](char c) {
           return IsSpace(c) || c == '[' || c == '<' || c == '{' || c == '"';
         });
}

}  // namespace

const Syntax& NativeToolSyntax() {
  static const Syntax syntax = [] {
    Syntax native;
    native.open = std::string(kGrammarToolCalls);
    native.name_suffix = std::string(kArgsMarker);
    native.close = std::string(kGrammarCallEnd);
    native.call_separator =
        std::string(kGrammarToolCalls.substr(kGrammarCallEnd.size()));
    native.block_close =
        std::string(kGrammarEnd.substr(kGrammarCallEnd.size()));
    native.name_delimiters = "[";
    return native;
  }();
  return syntax;
}

ext::ToolDialect MistralToolDialect() {
  // The published text: calls repeat the marker and nothing closes them.
  // Grammars use the runner's NativeToolSyntax instead of this one.
  Syntax published;
  published.open = std::string(kToolCallsMarker);
  published.name_suffix = std::string(kArgsMarker);
  published.call_separator = std::string(kToolCallsMarker);
  published.name_delimiters = "[<";
  return {
      .markers = {kToolCallsMarker},
      .reasoning_markers = {},
      // The reply ends after its calls; nothing closes them.
      .closers = {},
      .scan_tool_calls = &ScanMistralToolCalls,
      .id = std::string(kToolDialectId),
      .syntax = std::move(published),
  };
}

void ScanMistralToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    std::size_t begin = kNpos;
    std::string_view marker;
    for (const std::string_view m : markers) {
      const std::size_t at = text.find(m, cursor);
      if (at < begin) {
        begin = at;
        marker = m;
      }
    }
    if (begin == kNpos)
      break;
    const std::size_t name_begin = begin + marker.size();
    const std::size_t args = text.find(kArgsMarker, name_begin);
    if (args == kNpos)
      break;  // the name is still open, or this is prose
    const std::string_view name = text.substr(name_begin, args - name_begin);
    if (!PlausibleName(name)) {
      cursor = name_begin;  // prose; a later marker may still open a call
      continue;
    }
    ext::ScannedToolCall call;
    call.name = std::string(name);
    bool valid = true;
    std::size_t end = 0;
    const std::size_t open = SkipSpace(text, args + kArgsMarker.size());
    Scan scan = Scan::kOpen;
    if (open < text.size())
      scan = text[open] == '{'
                 ? ParseObject(text, open, &call.arguments, &valid, &end)
                 : Scan::kBroken;
    if (scan == Scan::kDone && valid) {
      call.valid = true;
      call.complete = true;
      calls->push_back(std::move(call));
      if (spans != nullptr)
        spans->emplace_back(begin, end);
      cursor = end;
      continue;
    }
    if (scan == Scan::kOpen && partial && valid)
      calls->push_back(std::move(call));  // complete and valid stay false
    break;
  }
}

}  // namespace gufo::models::mistral5
