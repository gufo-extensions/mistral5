// v15 chat encoding against mistral-common (tests/fixtures/chat_golden.json,
// written by tools/reference/chat_golden.py).
//
//   mistral5_chat_template_test json          Python JSON, image grid and
//                                             effort rules, no model
//   mistral5_chat_template_test chat [MODEL]  the golden prompts; MODEL or
//                                             GUFO_MISTRAL5_MODEL holds
//                                             tekken.json
//
// Each golden request is turned into the ext::ChatRequest Gufo's chat
// decoder builds from it (src/protocol/chat_request): text parts appended to
// `content`, images at their content offset, thinking parts and
// `reasoning_content` in `thought`, tool-call arguments as members with
// non-string values in `tojson` spelling, tool parameters spelled from their
// values.

#include "chat_template.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "python_json.hpp"
#include "tekken.hpp"

namespace m5 = gufo::models::mistral5;
namespace ext = gufo::ext;
namespace json = gufo::json;

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

json::Value LoadFixture() {
  std::filesystem::path path = GUFO_MISTRAL5_CHAT_GOLDEN;
  if (!std::filesystem::exists(path)) {
    if (const char* directory = std::getenv("GUFO_FIXTURE_DIR"))
      path = std::filesystem::path(directory) / path.filename();
  }
  std::ifstream input(path, std::ios::binary);
  Check(static_cast<bool>(input), "cannot open " + path.string());
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return json::parse(buffer.str());
}

// ---- json mode --------------------------------------------------------------

void CheckRepr(double value, const std::string& want) {
  const std::string got = m5::PythonFloatRepr(value);
  Check(got == want, "repr: got " + got + ", want " + want);
}

void CheckRoundTrip(const std::string& text, const std::string& want) {
  const auto parsed = m5::ParsePyJson(text);
  Check(parsed.has_value(), "json.loads failed on " + text);
  const std::string got = m5::DumpPyJson(*parsed);
  Check(got == want,
        "json.dumps(json.loads(" + text + ")): got " + got + ", want " + want);
}

int TestJson() {
  CheckRepr(1.0, "1.0");
  CheckRepr(100.0, "100.0");
  CheckRepr(1.5, "1.5");
  CheckRepr(0.1, "0.1");
  CheckRepr(-0.0, "-0.0");
  CheckRepr(1e-7, "1e-07");
  CheckRepr(1e16, "1e+16");
  CheckRepr(1e15, "1000000000000000.0");
  CheckRepr(0.0001, "0.0001");
  CheckRepr(0.00001, "1e-05");
  CheckRepr(123456789012345678.0, "1.2345678901234568e+17");
  CheckRepr(1.5e300, "1.5e+300");
  CheckRepr(2.5e-7, "2.5e-07");
  CheckRepr(5e-324, "5e-324");
  CheckRepr(HUGE_VAL, "Infinity");
  CheckRepr(-HUGE_VAL, "-Infinity");
  CheckRepr(std::nan(""), "NaN");

  CheckRoundTrip(R"({"a":1.50,"b":-0,"c":1e2,"d":1E-7,"e":-1.0})",
                 R"({"a": 1.5, "b": 0, "c": 100.0, "d": 1e-07, "e": -1.0})");
  CheckRoundTrip("123456789012345678901234567890",
                 "123456789012345678901234567890");
  CheckRoundTrip("1e400", "Infinity");
  CheckRoundTrip("-1e400", "-Infinity");
  CheckRoundTrip("1e-400", "0.0");
  CheckRoundTrip("[NaN, Infinity, -Infinity]", "[NaN, Infinity, -Infinity]");
  CheckRoundTrip(R"({"a":1,"b":2,"a":3})", R"({"a": 3, "b": 2})");
  CheckRoundTrip(" [ ] ", "[]");
  CheckRoundTrip("{}", "{}");
  CheckRoundTrip(R"("\u00e9\ud83d\ude00\/\u001B\b\f\n\r\t\"\\")",
                 "\"\xC3\xA9\xF0\x9F\x98\x80/\\u001b\\b\\f\\n\\r\\t\\\"\\\\\"");
  CheckRoundTrip(R"("\ud800x")", "\"\xEF\xBF\xBDx\"");
  CheckRoundTrip(R"("\ud800\u0041")",
                 "\"\xEF\xBF\xBD"
                 "A\"");
  CheckRoundTrip("\"\x7f\xE2\x80\xA8\"", "\"\x7f\xE2\x80\xA8\"");
  for (const char* bad :
       {"", "01", "1.", "1e", "-", "[1,]", "{\"a\":1,}", "{'a':1}", "nul",
        "\"a\x01\"", "\"\\x\"", "\"\\u12\"", "[1] x", "{\"a\" 1}", "+1", ".5",
        "infinity", "[", "\"abc"}) {
    Check(!m5::ParsePyJson(bad).has_value(),
          std::string("json.loads accepted ") + bad);
  }
  Check(m5::ParsePyJson(std::string(4300, '7')).has_value(),
        "4300 digits rejected");
  Check(!m5::ParsePyJson(std::string(4301, '7')).has_value(),
        "4301 digits accepted");
  Check(m5::ParsePyJson("-" + std::string(4300, '7')).has_value(),
        "-4300 digits rejected");
  Check(m5::ParsePyJson(std::string(4301, '7') + ".0").has_value(),
        "a long float rejected");
  Check(!m5::ParsePyJson(std::string(m5::kMaxPyJsonDepth + 1, '[') +
                         std::string(m5::kMaxPyJsonDepth + 1, ']'))
             .has_value(),
        "deep nesting accepted");

  // Spec tokenizer.md 3.6.
  struct Grid {
    std::uint32_t w, h, columns, rows;
  };
  for (const Grid& g : {Grid{1024, 768, 37, 28}, Grid{3000, 2000, 55, 37},
                        Grid{1540, 1540, 55, 55}, Grid{4000, 10, 55, 1},
                        Grid{28, 28, 1, 1}, Grid{29, 1, 2, 1}}) {
    const auto grid = m5::ImageTokenGrid(g.w, g.h);
    Check(grid.columns == g.columns && grid.rows == g.rows,
          "image grid of " + std::to_string(g.w) + "x" + std::to_string(g.h));
  }

  using Effort = m5::ReasoningEffort;
  gufo::ReasoningOptions options;
  Check(m5::SelectReasoningEffort(options, "auto") == Effort::kHigh,
        "default effort");
  Check(m5::SelectReasoningEffort(options, "max") == Effort::kMax,
        "fallback effort");
  options.effort = gufo::ReasoningEffort::kMedium;
  Check(m5::SelectReasoningEffort(options, "low") == Effort::kHigh,
        "medium effort");
  options.effort = gufo::ReasoningEffort::kXHigh;
  Check(m5::SelectReasoningEffort(options, "auto") == Effort::kMax,
        "xhigh effort");
  options.effort = gufo::ReasoningEffort::kMinimal;
  Check(m5::SelectReasoningEffort(options, "auto") == Effort::kLow,
        "minimal effort");
  options.effort.reset();
  options.enabled = false;
  Check(m5::SelectReasoningEffort(options, "max") == Effort::kLow,
        "disabled reasoning");
  std::cout << "mistral5 python json, image grid, effort: ok\n";
  return 0;
}

// ---- chat mode --------------------------------------------------------------

std::vector<std::uint8_t> DecodeBase64(std::string_view text) {
  std::vector<std::uint8_t> out;
  std::uint32_t buffer = 0;
  int bits = 0;
  for (const char c : text) {
    int value = -1;
    if (c >= 'A' && c <= 'Z')
      value = c - 'A';
    else if (c >= 'a' && c <= 'z')
      value = c - 'a' + 26;
    else if (c >= '0' && c <= '9')
      value = c - '0' + 52;
    else if (c == '+')
      value = 62;
    else if (c == '/')
      value = 63;
    if (value < 0)
      continue;
    buffer = (buffer << 6) | static_cast<std::uint32_t>(value);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<std::uint8_t>((buffer >> bits) & 0xFF));
    }
  }
  return out;
}

std::uint32_t BigEndian32(const std::vector<std::uint8_t>& bytes,
                          std::size_t at) {
  return (static_cast<std::uint32_t>(bytes.at(at)) << 24) |
         (static_cast<std::uint32_t>(bytes.at(at + 1)) << 16) |
         (static_cast<std::uint32_t>(bytes.at(at + 2)) << 8) |
         static_cast<std::uint32_t>(bytes.at(at + 3));
}

std::string StringOr(const json::Value* value, const std::string& fallback) {
  return value != nullptr && value->is_string() ? value->str() : fallback;
}

ext::ChatRole RoleOf(const std::string& role) {
  if (role == "system")
    return ext::ChatRole::kSystem;
  if (role == "developer")
    return ext::ChatRole::kDeveloper;
  if (role == "assistant")
    return ext::ChatRole::kAssistant;
  if (role == "tool")
    return ext::ChatRole::kTool;
  return ext::ChatRole::kUser;
}

ext::ChatMessage MessageOf(const json::Value& value) {
  ext::ChatMessage message;
  message.role = RoleOf(value.member_str("role"));
  message.tool_call_id = value.member_str("tool_call_id");
  message.name = value.member_str("name");
  const json::Value* content = value.find("content");
  if (content != nullptr && content->is_string()) {
    message.content = content->str();
  } else if (content != nullptr && content->is_array()) {
    for (const auto& part : content->items()) {
      const std::string kind = part.member_str("type");
      if (kind == "text") {
        message.content += part.member_str("text");
        message.parts.push_back(
            {.thought = false, .end = message.content.size()});
      } else if (kind == "thinking") {
        message.thought += part.member_str("thinking");
        message.parts.push_back(
            {.thought = true, .end = message.thought.size()});
      } else if (kind == "image_url") {
        const std::string url = part.find("image_url")->member_str("url");
        const auto comma = url.find(',');
        Check(comma != std::string::npos, "image URL without data");
        message.images.push_back(
            {.offset = message.content.size(),
             .bytes = std::make_shared<const std::vector<std::uint8_t>>(
                 DecodeBase64(std::string_view(url).substr(comma + 1)))});
      } else {
        throw std::runtime_error("unknown content part " + kind);
      }
    }
  }
  if (const json::Value* reasoning = value.find("reasoning_content");
      reasoning != nullptr && reasoning->is_string()) {
    std::string thought = reasoning->str();
    if (!message.parts.empty() && !thought.empty()) {
      const std::size_t shift = thought.size();
      for (auto& part : message.parts) {
        if (part.thought)
          part.end += shift;
      }
      message.parts.insert(message.parts.begin(),
                           {.thought = true, .end = shift});
      thought += message.thought;
    }
    message.thought = thought;
  }
  // ordered_parts: the legacy shape (a thought before the text, one block
  // each at most) sends no parts.
  const auto& parts = message.parts;
  if (parts.size() <= 1 ||
      (parts.size() == 2 && parts[0].thought && !parts[1].thought))
    message.parts.clear();
  if (const json::Value* calls = value.find("tool_calls");
      calls != nullptr && calls->is_array()) {
    for (const auto& item : calls->items()) {
      ext::ChatMessage::ToolCall call;
      call.id = item.member_str("id");
      const json::Value* function = item.find("function");
      call.name = function->member_str("name");
      const json::Value arguments =
          json::parse(function->member_str("arguments"));
      Check(arguments.is_object(), "arguments are not an object");
      for (const auto& [name, argument] : arguments.members()) {
        if (argument.is_string()) {
          call.arguments.push_back({.name = name, .value = argument.str()});
        } else {
          call.arguments.push_back(
              {.name = name,
               .value = argument.tojson(json::Value::Numbers::kAsParsed),
               .is_string = false});
        }
      }
      message.tool_calls.push_back(std::move(call));
    }
  }
  return message;
}

ext::ChatTool ToolOf(const json::Value& value) {
  const json::Value* function = value.find("function");
  ext::ChatTool tool;
  tool.name = function->member_str("name");
  tool.description = StringOr(function->find("description"), "");
  const json::Value* parameters = function->find("parameters");
  tool.parameters_json = parameters == nullptr || parameters->is_null()
                             ? std::string("{}")
                             : parameters->dump();
  tool.definition_json = value.dump();
  return tool;
}

struct Case {
  ext::ChatRequest request;
  m5::ChatEncodeOptions options;
};

Case CaseOf(const json::Value& body) {
  Case out;
  for (const auto& message : body.find("messages")->items())
    out.request.messages.push_back(MessageOf(message));
  if (const json::Value* tools = body.find("tools"))
    for (const auto& tool : tools->items())
      out.request.tools.push_back(ToolOf(tool));
  const std::string effort = body.member_str("reasoning_effort", "high");
  out.options.effort = effort == "low"   ? m5::ReasoningEffort::kLow
                       : effort == "max" ? m5::ReasoningEffort::kMax
                                         : m5::ReasoningEffort::kHigh;
  if (const json::Value* format = body.find("response_format")) {
    const std::string kind = format->member_str("type");
    if (kind == "json_object") {
      out.options.json_schema = m5::ParsePyJson(
          R"({"anyOf": [{"type": "object"}, {"type": "array"}]})");
    } else if (kind == "json_schema") {
      const json::Value* schema = format->find("json_schema")->find("schema");
      out.options.json_schema =
          m5::ParsePyJson(schema->dump(json::Value::Numbers::kAsParsed));
      Check(out.options.json_schema.has_value(), "schema did not parse");
    }
  }
  if (const json::Value* flag = body.find("continue_final_message"))
    out.options.continue_final = flag->as_bool();
  return out;
}

std::shared_ptr<const m5::Tekken> LoadTokenizer(int argc, char** argv) {
  const char* model = argc > 2 ? argv[2] : std::getenv("GUFO_MISTRAL5_MODEL");
  if (model == nullptr || *model == '\0')
    return nullptr;
  std::string error;
  auto tokenizer = m5::Tekken::Load(
      (std::filesystem::path(model) / "tekken.json").string(), &error);
  Check(tokenizer != nullptr, "tekken.json: " + error);
  return tokenizer;
}

std::string Show(const std::vector<m5::TokenId>& ids, std::size_t from) {
  std::string out;
  for (std::size_t i = from; i < ids.size() && i < from + 16; ++i)
    out += (i == from ? "" : ",") + std::to_string(ids[i]);
  return out;
}

int TestChat(const m5::Tekken& tokenizer) {
  const json::Value fixture = LoadFixture();
  const m5::ImageTokenizer images =
      [&](const ext::ChatMessage::ImagePart& image,
          std::string* error) -> std::optional<std::vector<m5::TokenId>> {
    const auto& bytes = *image.bytes;
    // PNG: the IHDR chunk's width and height follow the 16-byte prefix.
    const auto grid =
        m5::ImageTokenGrid(BigEndian32(bytes, 16), BigEndian32(bytes, 20));
    return m5::ImagePlaceholders(tokenizer, grid, error);
  };
  int passed = 0;
  int rejected = 0;
  for (const auto& c : fixture.find("cases")->items()) {
    const std::string name = c.member_str("name");
    Case input = CaseOf(json::parse(c.member_str("request")));
    input.options.images = images;
    std::string error;
    const auto encoded =
        m5::EncodeChat(tokenizer, input.request, input.options, &error);
    // Deliberate deviations: earlier calls keep names the reference rejects
    // (checked below), and system messages may follow assistant and tool
    // messages.
    if (name == "err_call_name" || name == "err_system_after_assistant" ||
        name == "err_system_after_tool") {
      Check(encoded.has_value(), name + ": rejected: " + error);
      continue;
    }
    if (const json::Value* reference_error = c.find("error")) {
      Check(!encoded.has_value(), name + ": accepted, but the reference says " +
                                      reference_error->str());
      ++rejected;
      continue;
    }
    Check(encoded.has_value(), name + ": rejected: " + error);
    std::vector<m5::TokenId> want;
    for (const auto& id : c.find("tokens")->items())
      want.push_back(static_cast<m5::TokenId>(id.as_double()));
    const auto& got = encoded->tokens;
    std::size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at])
      ++at;
    Check(got == want, name + ": " + std::to_string(got.size()) +
                           " tokens, want " + std::to_string(want.size()) +
                           "; first difference at " + std::to_string(at) +
                           ": got [" + Show(got, at) + "], want [" +
                           Show(want, at) + "]");
    for (const auto& image : encoded->images)
      Check(got.at(image.offset + image.count - 1) == 13,
            name + ": image span does not end in [IMG_END]");
    ++passed;
  }

  // Gufo's response-format and tool instructions arrive as a message's
  // framing suffix and extend its text.
  ext::ChatRequest framed;
  framed.messages.emplace_back(ext::ChatRole::kSystem, "Be brief.");
  framed.messages.back().framing_suffix = "\n\nAnswer in JSON.";
  framed.messages.emplace_back(ext::ChatRole::kUser, "Hi");
  std::string error;
  const auto with_suffix = m5::EncodeChat(tokenizer, framed, {}, &error);
  ext::ChatRequest plain;
  plain.messages.emplace_back(ext::ChatRole::kSystem,
                              "Be brief.\n\nAnswer in JSON.");
  plain.messages.emplace_back(ext::ChatRole::kUser, "Hi");
  const auto joined = m5::EncodeChat(tokenizer, plain, {}, &error);
  Check(with_suffix && joined && with_suffix->tokens == joined->tokens,
        "framing suffix");

  // An empty assistant reply (rejected by mistral-common) is `</s>` alone.
  ext::ChatRequest empty_reply = plain;
  empty_reply.messages.emplace_back(ext::ChatRole::kAssistant, "");
  empty_reply.messages.emplace_back(ext::ChatRole::kUser, "Again");
  const auto with_empty = m5::EncodeChat(tokenizer, empty_reply, {}, &error);
  const auto first = m5::EncodeChat(tokenizer, plain, {}, &error);
  Check(with_empty && first &&
            with_empty->tokens.size() > first->tokens.size() &&
            std::equal(first->tokens.begin(), first->tokens.end(),
                       with_empty->tokens.begin()) &&
            with_empty->tokens[first->tokens.size()] == tokenizer.eos(),
        "an empty assistant reply is </s> after the prompt");

  // Earlier calls keep names mistral-common rejects (tools no longer
  // declared); a declared tool still needs a valid name.
  ext::ChatRequest history = plain;
  ext::ChatMessage::ToolCall old_call;
  old_call.id = "old_0";
  old_call.name = "legacy 工具";
  old_call.arguments.push_back({.name = "value", .value = "historical"});
  history.messages.emplace_back(ext::ChatRole::kAssistant, "");
  history.messages.back().tool_calls.push_back(old_call);
  history.messages.emplace_back(ext::ChatRole::kTool, "Unknown tool.");
  history.messages.back().tool_call_id = "old_0";
  history.messages.back().name = old_call.name;
  history.messages.emplace_back(ext::ChatRole::kUser, "Continue.");
  Check(m5::EncodeChat(tokenizer, history, {}, &error).has_value(),
        "a historical call with an undeclared name: " + error);
  ext::ChatTool bad_tool;
  bad_tool.name = old_call.name;
  bad_tool.parameters_json = "{}";
  history.tools.push_back(bad_tool);
  Check(!m5::EncodeChat(tokenizer, history, {}, &error),
        "a declared tool with an invalid name");

  m5::ChatEncodeOptions continue_options;
  continue_options.continue_final = true;
  Check(!m5::EncodeChat(tokenizer, plain, continue_options, &error),
        "continue_final_message without a final assistant message");

  ext::ChatRequest image_request;
  image_request.messages.emplace_back(ext::ChatRole::kUser, "x");
  image_request.messages.back().images.push_back(
      {.offset = 0,
       .bytes = std::make_shared<const std::vector<std::uint8_t>>()});
  Check(!m5::EncodeChat(tokenizer, image_request, {}, &error),
        "image without an image tokenizer");

  std::cout << "mistral5 chat: " << passed << " prompts and " << rejected
            << " rejections match\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "json")
      return TestJson();
    if (mode == "chat") {
      const auto tokenizer = LoadTokenizer(argc, argv);
      if (tokenizer == nullptr) {
        std::cout << "GUFO_MISTRAL5_MODEL is not set; skipping\n";
        return 77;
      }
      return TestChat(*tokenizer);
    }
    std::cerr << "usage: mistral5_chat_template_test json | chat [MODEL]\n";
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
}
