// The v15 tool-call dialect: the published markers, the call scanner and
// Gufo's tool grammars in the runner's grammar spelling.

#include "tool_calls.hpp"

#include <cstdint>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace m5 = gufo::models::mistral5;
namespace json = gufo::json;
namespace sampling = gufo::sampling;

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct Result {
  std::vector<gufo::ext::ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
};

Result Scan(const std::string& text, bool partial = false) {
  const std::string_view markers[] = {m5::kToolCallsMarker};
  Result result;
  m5::ScanMistralToolCalls(text, markers, &result.calls, &result.spans,
                           partial);
  return result;
}

std::string Call(std::string_view name, std::string_view arguments) {
  return std::string(m5::kToolCallsMarker) + std::string(name) +
         std::string(m5::kArgsMarker) + std::string(arguments);
}

void TestComplete() {
  const std::string first =
      Call("get_weather", R"({"city": "Paris", "days": 3.0, "units": null})");
  const std::string second =
      Call("run",
           R"({"code": "if (a) { b(\"}\"); }", "opts": {"x": [1, {"y": 2}]}})");
  const auto r = Scan(first + second + "\n");
  Check(r.calls.size() == 2, "two calls");
  const auto& a = r.calls[0];
  Check(a.name == "get_weather" && a.complete && a.valid, "first call");
  Check(a.arguments.size() == 3, "three arguments");
  Check(a.arguments[0].name == "city" && a.arguments[0].value == "Paris" &&
            a.arguments[0].is_string,
        "string argument");
  Check(a.arguments[1].value == "3.0" && !a.arguments[1].is_string,
        "numbers keep the model's spelling");
  Check(a.arguments[2].value == "null" && !a.arguments[2].is_string, "null");
  const auto& b = r.calls[1];
  Check(b.arguments[0].value == "if (a) { b(\"}\"); }",
        "escapes and braces in strings");
  Check(b.arguments[1].value == R"({"x": [1, {"y": 2}]})" &&
            !b.arguments[1].is_string,
        "nested values as JSON text");
  Check(
      r.spans.size() == 2 &&
          r.spans[0] == std::pair<std::size_t, std::size_t>{0, first.size()} &&
          r.spans[1].second == first.size() + second.size(),
      "spans cover each call, not the trailing newline");
  const auto empty = Scan(Call("ping", "{}"));
  Check(empty.calls.size() == 1 && empty.calls[0].arguments.empty() &&
            empty.calls[0].complete,
        "a call without arguments");
}

void TestPartial() {
  const std::string text = Call("write", R"({"path": "a.txt", "text": "hel)");
  Check(Scan(text).calls.empty(), "an open call is not final");
  const auto r = Scan(text, true);
  Check(r.calls.size() == 1 && !r.calls[0].complete &&
            r.calls[0].name == "write" && r.calls[0].arguments.size() == 1 &&
            r.calls[0].arguments[0].value == "a.txt",
        "a partial call lists its closed arguments");
  Check(r.spans.empty(), "no span for an open call");
  Check(Scan(std::string(m5::kToolCallsMarker) + "wri", true).calls.empty(),
        "no call before the name ends");
  Check(Scan(Call("f", R"({"n": 12)"), true).calls[0].arguments.empty(),
        "a number may still grow");
}

void TestMalformed() {
  Check(Scan(Call("f", R"({"a": 1, "a": 2})")).calls.empty(),
        "conflicting repeated keys");
  const auto same = Scan(Call("f", R"({"a": 1, "a": 1})"));
  Check(same.calls.size() == 1 && same.calls[0].arguments.size() == 1,
        "an identical repeat is dropped");
  Check(Scan(Call("f", R"(["a"])")).calls.empty(), "arguments not an object");
  Check(Scan(Call("f", R"({"a": tru})")).calls.empty(), "not JSON");
  const auto later = Scan(std::string(m5::kToolCallsMarker) + "no name here " +
                          Call("g", R"({"k": "v"})"));
  Check(later.calls.size() == 1 && later.calls[0].name == "g",
        "a marker without a call is prose; a later call still counts");
}

void TestSyntax() {
  const auto dialect = m5::MistralToolDialect();
  Check(dialect.id == m5::kToolDialectId, "dialect id");
  Check(dialect.markers.size() == 1 &&
            dialect.markers[0].find('<') != std::string_view::npos,
        "Gufo's parsers need a '<' in the marker");
  Check(dialect.syntax && dialect.syntax->open == m5::kToolCallsMarker &&
            dialect.syntax->name_suffix == m5::kArgsMarker,
        "published syntax");
  const auto& native = m5::NativeToolSyntax();
  Check(native.open == m5::kGrammarToolCalls &&
            native.close == m5::kGrammarCallEnd &&
            native.open == native.close + native.call_separator &&
            m5::kGrammarEnd == native.close + native.block_close &&
            native.name_suffix == "[ARGS]",
        "native syntax: [TOOL_CALLS] and </s> both close a call");
}

// The constraint vocabulary of a few tokens: </s>, [TOOL_CALLS] and <pad> as
// the runner spells them for grammars, [ARGS], and one token per printable
// ASCII byte.
using sampling::ConstraintVocabulary;
using sampling::JsonConstraint;
constexpr std::uint32_t kEos = 0;
constexpr std::uint32_t kToolCalls = 1;
constexpr std::uint32_t kPad = 2;
constexpr std::uint32_t kArgs = 3;
constexpr std::uint32_t kFirstByte = 4;

const ConstraintVocabulary& Vocabulary() {
  static const ConstraintVocabulary vocabulary(
      kFirstByte + 95, [](std::uint32_t id) -> ConstraintVocabulary::Piece {
        switch (id) {
          case kEos:
            return {std::string(m5::kGrammarEnd), false};
          case kToolCalls:
            return {std::string(m5::kGrammarToolCalls), false};
          case kPad:
            return {std::string(), true};
          case kArgs:
            return {"[ARGS]", false};
          default:
            return {std::string(1, static_cast<char>(' ' + id - kFirstByte)),
                    false};
        }
      });
  return vocabulary;
}

// A token sequence: special tokens and text spelled byte by byte.
struct Tokens {
  std::vector<std::uint32_t> ids;
  Tokens(std::initializer_list<Tokens> parts) {
    for (const auto& part : parts)
      ids.insert(ids.end(), part.ids.begin(), part.ids.end());
  }
  Tokens(std::uint32_t id) : ids{id} {}
  Tokens(const char* text) {
    for (const char* c = text; *c != '\0'; ++c)
      ids.push_back(kFirstByte + static_cast<std::uint32_t>(*c - ' '));
  }
};

// Walks `tokens` through `grammar`, each token admitted, and returns the
// state after them.
JsonConstraint::State Walk(const JsonConstraint& grammar, const Tokens& tokens,
                           const std::string& what) {
  auto state = grammar.Start();
  for (std::size_t i = 0; i < tokens.ids.size(); ++i) {
    if (!Vocabulary().Allows(grammar, state, tokens.ids[i]))
      throw std::runtime_error(what + ": token " + std::to_string(i) +
                               " rejected");
    state = Vocabulary().Accept(grammar, state, tokens.ids[i]);
  }
  return state;
}

std::shared_ptr<const JsonConstraint> Tools(
    std::shared_ptr<const JsonConstraint> answer, bool required,
    bool parallel) {
  const auto& syntax = m5::NativeToolSyntax();
  std::vector<JsonConstraint::Tool> tools;
  tools.emplace_back(
      "get_weather",
      JsonConstraint::ToolParameters(
          json::parse(R"({"type":"object","properties":{"city":)"
                      R"({"type":"string"}},"required":["city"],)"
                      R"("additionalProperties":false})"),
          true, syntax));
  tools.emplace_back("get_time",
                     JsonConstraint::ToolParameters(
                         json::parse(R"({"type":"object","properties":{},)"
                                     R"("additionalProperties":false})"),
                         true, syntax));
  return JsonConstraint::WithTools(std::move(answer), std::move(tools),
                                   required, parallel, syntax);
}

void TestGrammar() {
  const Tokens weather{kToolCalls, "get_weather", kArgs,
                       R"({"city": "Paris"})"};
  const Tokens time{kToolCalls, "get_time", kArgs, "{}"};
  const auto& vocabulary = Vocabulary();

  // tool_choice auto with parallel calls: text, then calls joined by
  // [TOOL_CALLS] and ended by </s>; a plain answer ends with </s> too.
  const auto automatic = Tools(nullptr, false, true);
  Walk(*automatic, {"Checking. ", weather, time, kEos}, "parallel calls");
  Walk(*automatic, {"No tool needed.", kEos}, "plain answer");
  const auto after_call = Walk(*automatic, {weather}, "one call");
  Check(!vocabulary.Allows(*automatic, after_call, kFirstByte + ('x' - ' ')),
        "text cannot follow a call's arguments");

  // Without parallel calls the first call is the last.
  const auto single = Tools(nullptr, false, false);
  const auto single_call = Walk(*single, {weather}, "single call");
  Check(!vocabulary.Allows(*single, single_call, kToolCalls) &&
            vocabulary.Allows(*single, single_call, kEos),
        "a single call ends with </s>");

  // tool_choice required: the reply opens with [TOOL_CALLS].
  const auto required = Tools(nullptr, true, false);
  const auto start = required->Start();
  Check(vocabulary.Allows(*required, start, kToolCalls) &&
            !vocabulary.Allows(*required, start, kEos) &&
            !vocabulary.Allows(*required, start, kFirstByte + ('x' - ' ')),
        "a required call starts the reply");
  Walk(*required, {time, kEos}, "required call");

  // A response_format answer, complete, admits only the grammar stop token.
  const auto answer = JsonConstraint::Compile(
      json::parse(R"({"type":"object","properties":{"a":{"type":"integer"}},)"
                  R"("required":["a"],"additionalProperties":false})"),
      true);
  const auto done = Walk(*answer, {R"({"a": 1})"}, "response format");
  Check(answer->Complete(done) && vocabulary.Allows(*answer, done, kPad) &&
            !vocabulary.Allows(*answer, done, kEos),
        "a complete response_format answer stops with <pad>");
  const auto with_tools = Tools(answer, false, false);
  Walk(*with_tools, {weather, kEos}, "a call instead of the answer");

  // tool_choice none after earlier calls: no call, text and </s> remain.
  const auto banned =
      JsonConstraint::WithoutTools(m5::NativeToolSyntax(), std::string_view());
  const auto banned_start = banned->Start();
  Check(!vocabulary.Allows(*banned, banned_start, kToolCalls) &&
            vocabulary.Allows(*banned, banned_start, kEos),
        "a banned call cannot start");
  Walk(*banned, {"Done.", kEos}, "answer without calls");
}

}  // namespace

int main() {
  try {
    TestComplete();
    TestPartial();
    TestMalformed();
    TestSyntax();
    TestGrammar();
    std::cout << "mistral5 tool calls: ok\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << "FAIL: " << failure.what() << "\n";
    return 1;
  }
}
