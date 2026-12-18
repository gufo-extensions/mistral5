#include "chat_template.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <utility>

namespace gufo::models::mistral5 {
namespace {

using ext::ChatMessage;
using ext::ChatRole;
using ImagePart = ChatMessage::ImagePart;
using ToolCall = ChatMessage::ToolCall;

constexpr std::string_view kMessageJoin = "\n\n";  // normalize.py:31

struct Chunk {
  enum class Kind : std::uint8_t { kText, kThink, kImage };
  Kind kind{Kind::kText};
  std::string text;
  const ImagePart* image{nullptr};
};

// A message after InstructRequestNormalizerV15. `list` tells a chunk list
// from a Python string (then `chunks` holds at most one text chunk).
struct Message {
  ChatRole role{ChatRole::kUser};
  std::vector<Chunk> chunks;
  bool list{false};
  std::vector<const ToolCall*> calls;
  std::string tool_call_id;
  std::string name;
  bool prefix{false};

  [[nodiscard]] bool HasContent() const {
    return list ? !chunks.empty()
                : !chunks.empty() && !chunks.front().text.empty();
  }
};

struct SpecialIds {
  TokenId inst, end_inst, tools, end_tools, tool_results, end_tool_results,
      tool_calls, args, system, end_system, think, end_think, settings,
      end_settings;
};

std::optional<SpecialIds> LookUp(const Tekken& tokenizer, std::string* error) {
  SpecialIds ids{};
  const std::pair<TokenId*, std::string_view> names[] = {
      {&ids.inst, "[INST]"},
      {&ids.end_inst, "[/INST]"},
      {&ids.tools, "[AVAILABLE_TOOLS]"},
      {&ids.end_tools, "[/AVAILABLE_TOOLS]"},
      {&ids.tool_results, "[TOOL_RESULTS]"},
      {&ids.end_tool_results, "[/TOOL_RESULTS]"},
      {&ids.tool_calls, "[TOOL_CALLS]"},
      {&ids.args, "[ARGS]"},
      {&ids.system, "[SYSTEM_PROMPT]"},
      {&ids.end_system, "[/SYSTEM_PROMPT]"},
      {&ids.think, "[THINK]"},
      {&ids.end_think, "[/THINK]"},
      {&ids.settings, "[MODEL_SETTINGS]"},
      {&ids.end_settings, "[/MODEL_SETTINGS]"},
  };
  for (const auto& [slot, name] : names) {
    const auto id = tokenizer.SpecialId(name);
    if (!id) {
      *error = "tokenizer has no " + std::string(name) + " token";
      return std::nullopt;
    }
    *slot = *id;
  }
  return ids;
}

bool Fail(std::string* error, std::string message) {
  *error = std::move(message);
  return false;
}

// `^[a-zA-Z0-9_-]{1,64}$` (validator.py).
bool ValidFunctionName(std::string_view name) {
  if (name.empty() || name.size() > 64)
    return false;
  return std::ranges::all_of(name, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '-';
  });
}

bool ValidCallId(std::string_view id) {
  return !id.empty() && id != "null";
}

// The content chunks of one client message, in order: what
// `ChatCompletionRequest.from_openai` makes of it (messages.py:386-454).
std::vector<Chunk> RawChunks(const ChatMessage& message) {
  std::vector<Chunk> out;
  std::size_t next_image = 0;
  const auto images = [&](std::size_t up_to) {
    while (next_image < message.images.size() &&
           message.images[next_image].offset <= up_to) {
      out.push_back({.kind = Chunk::Kind::kImage,
                     .text = {},
                     .image = &message.images[next_image]});
      ++next_image;
    }
  };
  const auto text = [&](std::size_t begin, std::size_t end) {
    std::size_t cursor = begin;
    while (next_image < message.images.size() &&
           message.images[next_image].offset < end) {
      const std::size_t at =
          std::max(message.images[next_image].offset, cursor);
      if (at > cursor)
        out.push_back({.text = message.content.substr(cursor, at - cursor)});
      cursor = at;
      images(at);
    }
    if (end > cursor)
      out.push_back({.text = message.content.substr(cursor, end - cursor)});
  };
  const auto thought = [&](std::size_t begin, std::size_t end) {
    out.push_back({.kind = Chunk::Kind::kThink,
                   .text = message.thought.substr(begin, end - begin)});
  };
  if (message.parts.empty()) {
    if (!message.thought.empty())
      thought(0, message.thought.size());
    text(0, message.content.size());
  } else {
    std::size_t text_end = 0;
    std::size_t thought_end = 0;
    for (const auto& part : message.parts) {
      if (part.thought) {
        thought(thought_end, std::min(part.end, message.thought.size()));
        thought_end = part.end;
      } else {
        text(text_end, std::min(part.end, message.content.size()));
        text_end = part.end;
      }
    }
    if (text_end < message.content.size())
      text(text_end, message.content.size());
  }
  images(std::numeric_limits<std::size_t>::max());
  if (!message.framing_suffix.empty())
    out.push_back({.text = message.framing_suffix});
  return out;
}

// `_aggregate_content_chunks_impl` with msg_join "\n\n" and chunk_join "".
void Aggregate(const std::vector<std::vector<Chunk>>& contents, Message* out) {
  std::string text;
  bool has_text = false;
  const auto flush = [&] {
    if (has_text) {
      out->chunks.push_back({.text = std::move(text)});
      text.clear();
      has_text = false;
    }
  };
  for (const auto& chunks : contents) {
    bool needs_separator = has_text;
    for (const auto& chunk : chunks) {
      if (chunk.kind == Chunk::Kind::kText) {
        if (chunk.text.empty())
          continue;
        if (has_text && needs_separator)
          text += kMessageJoin;
        text += chunk.text;
        has_text = true;
        needs_separator = false;
      } else {
        flush();
        out->chunks.push_back(chunk);
      }
    }
  }
  if (out->chunks.empty()) {
    out->list = false;
    if (has_text)
      out->chunks.push_back({.text = std::move(text)});
    return;
  }
  out->list = true;
  flush();
}

ChatRole Role(ChatRole role) {
  return role == ChatRole::kDeveloper ? ChatRole::kSystem : role;
}

// InstructRequestNormalizerV15._aggregate_messages.
std::vector<Message> Normalize(const ext::ChatRequest& request,
                               bool continue_final) {
  std::vector<Message> out;
  std::vector<std::string> latest_call_ids;
  const auto& messages = request.messages;
  std::size_t begin = 0;
  while (begin < messages.size()) {
    const ChatRole role = Role(messages[begin].role);
    std::size_t end = begin + 1;
    while (end < messages.size() && Role(messages[end].role) == role)
      ++end;
    const bool last_run = end == messages.size();
    if (role == ChatRole::kUser || role == ChatRole::kAssistant) {
      Message merged;
      merged.role = role;
      std::vector<std::vector<Chunk>> contents;
      for (std::size_t i = begin; i < end; ++i) {
        contents.push_back(RawChunks(messages[i]));
        for (const auto& call : messages[i].tool_calls)
          merged.calls.push_back(&call);
      }
      Aggregate(contents, &merged);
      merged.prefix =
          role == ChatRole::kAssistant && continue_final && last_run;
      for (const auto* call : merged.calls)
        latest_call_ids.push_back(call->id);
      out.push_back(std::move(merged));
    } else if (role == ChatRole::kSystem) {
      for (std::size_t i = begin; i < end; ++i) {
        Message system;
        system.role = role;
        Aggregate({RawChunks(messages[i])}, &system);
        out.push_back(std::move(system));
      }
    } else {
      // Tool results stay separate, sorted by the position of their call in
      // the latest assistant turns, then by their own (last) position.
      std::vector<Message> results;
      for (std::size_t i = begin; i < end; ++i) {
        Message result;
        result.role = role;
        result.tool_call_id = messages[i].tool_call_id;
        result.name = messages[i].name;
        Aggregate({RawChunks(messages[i])}, &result);
        results.push_back(std::move(result));
      }
      std::map<std::string, std::size_t> call_index;
      for (std::size_t i = 0; i < latest_call_ids.size(); ++i)
        call_index[latest_call_ids[i]] = i;
      std::map<std::string, std::size_t> result_index;
      for (std::size_t i = 0; i < results.size(); ++i)
        result_index[results[i].tool_call_id] = i;
      const auto key = [&](const Message& message) {
        const auto found = call_index.find(
            message.tool_call_id.empty() ? "null" : message.tool_call_id);
        return std::pair(found == call_index.end()
                             ? std::numeric_limits<std::size_t>::max()
                             : found->second,
                         result_index.at(message.tool_call_id));
      };
      std::ranges::stable_sort(results, [&](const auto& a, const auto& b) {
        return key(a) < key(b);
      });
      for (auto& result : results)
        out.push_back(std::move(result));
      latest_call_ids.clear();
    }
    begin = end;
  }
  return out;
}

std::string_view RoleName(ChatRole role) {
  switch (role) {
    case ChatRole::kSystem:
    case ChatRole::kDeveloper:
      return "system";
    case ChatRole::kUser:
      return "user";
    case ChatRole::kAssistant:
      return "assistant";
    case ChatRole::kTool:
      return "tool";
  }
  return "unknown";
}

// MistralRequestValidatorV15 in test mode.
bool Validate(const std::vector<Message>& messages,
              const ext::ChatRequest& request, std::string* error) {
  if (messages.empty())
    return Fail(error, "Conversation must have at least one message");
  if ((messages.size() == 1 && messages[0].role != ChatRole::kUser &&
       messages[0].role != ChatRole::kSystem) ||
      (messages.size() > 1 && messages[0].role == ChatRole::kTool))
    return Fail(
        error, "Conversation must start with a user message or system message");
  if (messages.size() > 1 && messages.back().role == ChatRole::kAssistant &&
      !messages.back().prefix)
    return Fail(error,
                "Expected last role User or Tool (or Assistant with prefix) "
                "for serving but got assistant");
  // mistral-common also rejects a system message after an assistant or tool
  // message. Agents insert reminders there (Gufo #339), so it is rendered in
  // place, as mistral-common renders one after a user message.
  for (std::size_t i = 1; i < messages.size(); ++i) {
    const ChatRole previous = messages[i - 1].role;
    const ChatRole current = messages[i].role;
    const bool allowed =
        current != ChatRole::kTool ||
        (previous != ChatRole::kSystem && previous != ChatRole::kUser);
    if (!allowed)
      return Fail(error, "Unexpected role '" + std::string(RoleName(current)) +
                             "' after role '" +
                             std::string(RoleName(previous)) + "'");
  }
  std::set<std::string> expected;
  std::set<std::string> observed;
  for (const auto& message : messages) {
    if (message.role == ChatRole::kTool) {
      if (observed.contains(message.tool_call_id))
        return Fail(error, "Duplicate tool call id in tool results");
      if (!expected.contains(message.tool_call_id))
        return Fail(error, "Unexpected tool call id in tool results");
      observed.insert(message.tool_call_id);
    } else if (message.role == ChatRole::kAssistant) {
      if (expected.size() != observed.size())
        return Fail(error,
                    "Not the same number of function calls and responses");
      expected.clear();
      observed.clear();
      for (const auto* call : message.calls) {
        if (!expected.insert(call->id).second)
          return Fail(error, "Duplicate tool call id in assistant message");
      }
    }
  }
  for (const auto& message : messages) {
    for (const auto& chunk : message.chunks) {
      const bool think = chunk.kind == Chunk::Kind::kThink;
      const bool image = chunk.kind == Chunk::Kind::kImage;
      if ((think && message.role != ChatRole::kAssistant) ||
          (image && (message.role == ChatRole::kAssistant ||
                     message.role == ChatRole::kSystem)))
        return Fail(error,
                    "Unexpected " + std::string(think ? "thinking" : "image") +
                        " content in " + std::string(RoleName(message.role)) +
                        " message");
    }
    if (message.role == ChatRole::kAssistant) {
      // mistral-common rejects an assistant message without content and
      // tool calls; Gufo's clients send one for a reply cut before its text
      // (a stop sequence in the thought), so it is encoded as an empty reply.
      // It also checks the names of earlier calls and tool results. Those
      // record what happened, possibly with tools no longer declared, so they
      // are rendered as given; only declared tools must have valid names.
      for (const auto* call : message.calls) {
        if (!ValidCallId(call->id))
          return Fail(error,
                      "Tool call id must be a non-empty string other "
                      "than 'null'");
      }
    } else if (message.role == ChatRole::kTool) {
      if (!ValidCallId(message.tool_call_id))
        return Fail(error,
                    "Tool call id must be a non-empty string other "
                    "than 'null'");
    }
  }
  for (const auto& tool : request.tools) {
    if (!ValidFunctionName(tool.name))
      return Fail(error,
                  "Function name must be a-z, A-Z, 0-9, or contain "
                  "underscores and dashes, with a maximum length of 64.");
  }
  return true;
}

// A call's arguments as `json.dumps(json.loads(arguments))`.
std::optional<std::string> Arguments(const ToolCall& call, std::string* error) {
  if (call.arguments.empty() && call.partial_arguments) {
    const std::string& raw = *call.partial_arguments;
    if (raw.empty())
      return std::string("{}");
    if (auto parsed = ParsePyJson(raw))
      return DumpPyJson(*parsed);
    return DumpPyJson(PyJson::String(raw));  // kept raw, dumped as a string
  }
  PyJson object = PyJson::Object();
  for (const auto& argument : call.arguments) {
    if (argument.is_string) {
      object.Set(argument.name, PyJson::String(argument.value));
      continue;
    }
    auto value = ParsePyJson(argument.value);
    if (!value) {
      *error = "tool call '" + call.name + "' has an argument that is not JSON";
      return std::nullopt;
    }
    object.Set(argument.name, std::move(*value));
  }
  return DumpPyJson(object);
}

// `json.dumps([tool.model_dump(exclude={"function": {"strict": True}})])`.
std::optional<std::string> ToolsJson(const ext::ChatRequest& request,
                                     std::string* error) {
  PyJson tools;
  tools.kind = PyJson::Kind::kArray;
  for (const auto& tool : request.tools) {
    std::optional<PyJson> parameters = tool.parameters_json.empty()
                                           ? ParsePyJson("{}")
                                           : ParsePyJson(tool.parameters_json);
    if (!parameters) {
      *error = "tool '" + tool.name + "' has invalid parameters";
      return std::nullopt;
    }
    if (parameters->kind == PyJson::Kind::kNull)
      parameters = PyJson::Object();
    PyJson function = PyJson::Object();
    function.Set("name", PyJson::String(tool.name));
    function.Set("description", PyJson::String(tool.description));
    function.Set("parameters", std::move(*parameters));
    PyJson entry = PyJson::Object();
    entry.Set("type", PyJson::String("function"));
    entry.Set("function", std::move(function));
    tools.items.push_back(std::move(entry));
  }
  return DumpPyJson(tools);
}

std::string SettingsJson(const ChatEncodeOptions& options) {
  PyJson settings = PyJson::Object();
  if (options.json_schema)
    settings.Set("json_schema", *options.json_schema);
  const char* effort = options.effort == ReasoningEffort::kLow   ? "low"
                       : options.effort == ReasoningEffort::kMax ? "max"
                                                                 : "high";
  settings.Set("reasoning_effort", PyJson::String(effort));
  return DumpPyJson(settings);
}

class Encoder {
public:
  Encoder(const Tekken& tokenizer, const SpecialIds& ids,
          const ChatEncodeOptions& options, EncodedChat* out)
      : tokenizer_(tokenizer), ids_(ids), options_(options), out_(out) {}

  void Special(TokenId id) { out_->tokens.push_back(id); }
  void Text(std::string_view text) {
    const auto tokens = tokenizer_.Encode(text);
    out_->tokens.insert(out_->tokens.end(), tokens.begin(), tokens.end());
  }

  // `_encode_content_chunks(force_img_first=True)` for a list, or the
  // string itself.
  bool Content(const Message& message, std::string* error) {
    if (!message.list) {
      if (!message.chunks.empty()) {
        std::string_view text = message.chunks.front().text;
        if (message.prefix) {
          while (!text.empty() && text.back() == ' ')
            text.remove_suffix(1);
        }
        Text(text);
      }
      return true;
    }
    std::vector<const Chunk*> chunks;
    for (const auto& chunk : message.chunks)
      chunks.push_back(&chunk);
    if (chunks.size() >= 2 && chunks.back()->kind == Chunk::Kind::kImage &&
        std::all_of(chunks.begin(), chunks.end() - 1, [](const Chunk* chunk) {
          return chunk->kind == Chunk::Kind::kText;
        }))
      std::rotate(chunks.begin(), chunks.end() - 1, chunks.end());
    for (const Chunk* chunk : chunks) {
      switch (chunk->kind) {
        case Chunk::Kind::kText:
          Text(chunk->text);
          break;
        case Chunk::Kind::kThink:
          Special(ids_.think);
          Text(chunk->text);
          Special(ids_.end_think);
          break;
        case Chunk::Kind::kImage: {
          if (!options_.images) {
            *error = "this model does not accept image input yet";
            return false;
          }
          auto tokens = options_.images(*chunk->image, error);
          if (!tokens)
            return false;
          out_->images.push_back({.offset = out_->tokens.size(),
                                  .count = tokens->size(),
                                  .part = chunk->image});
          out_->tokens.insert(out_->tokens.end(), tokens->begin(),
                              tokens->end());
          break;
        }
      }
    }
    return true;
  }

private:
  const Tekken& tokenizer_;
  const SpecialIds& ids_;
  const ChatEncodeOptions& options_;
  EncodedChat* out_;
};

}  // namespace

std::optional<EncodedChat> EncodeChat(const Tekken& tokenizer,
                                      const ext::ChatRequest& request,
                                      const ChatEncodeOptions& options,
                                      std::string* error) {
  std::string scratch;
  if (error == nullptr)
    error = &scratch;
  const auto ids = LookUp(tokenizer, error);
  if (!ids)
    return std::nullopt;
  if (options.continue_final &&
      (request.messages.empty() ||
       request.messages.back().role != ChatRole::kAssistant)) {
    *error = "continue_final_message requires a final assistant message";
    return std::nullopt;
  }
  const auto messages = Normalize(request, options.continue_final);
  if (!Validate(messages, request, error))
    return std::nullopt;

  EncodedChat out;
  Encoder encode(tokenizer, *ids, options, &out);
  encode.Special(tokenizer.bos());
  bool first_user = true;
  for (const auto& message : messages) {
    switch (message.role) {
      case ChatRole::kSystem:
      case ChatRole::kDeveloper:
        encode.Special(ids->system);
        if (!encode.Content(message, error))
          return std::nullopt;
        encode.Special(ids->end_system);
        break;
      case ChatRole::kUser:
        if (first_user) {
          first_user = false;
          if (!request.tools.empty()) {
            const auto tools = ToolsJson(request, error);
            if (!tools)
              return std::nullopt;
            encode.Special(ids->tools);
            encode.Text(*tools);
            encode.Special(ids->end_tools);
          }
          encode.Special(ids->settings);
          encode.Text(SettingsJson(options));
          encode.Special(ids->end_settings);
        }
        encode.Special(ids->inst);
        if (!encode.Content(message, error))
          return std::nullopt;
        encode.Special(ids->end_inst);
        break;
      case ChatRole::kAssistant:
        if (message.HasContent() && !encode.Content(message, error))
          return std::nullopt;
        for (const auto* call : message.calls) {
          const auto arguments = Arguments(*call, error);
          if (!arguments)
            return std::nullopt;
          encode.Special(ids->tool_calls);
          encode.Text(call->name);
          encode.Special(ids->args);
          encode.Text(*arguments);
        }
        if (!message.prefix)
          encode.Special(tokenizer.eos());
        break;
      case ChatRole::kTool:
        encode.Special(ids->tool_results);
        if (!encode.Content(message, error))
          return std::nullopt;
        encode.Special(ids->end_tool_results);
        break;
    }
  }
  return out;
}

ImageGrid ImageTokenGrid(std::uint32_t width, std::uint32_t height,
                         const ImageTokenConfig& config) {
  double w = width;
  double h = height;
  const double max_size = config.max_image_size;
  const double ratio = std::max(h / max_size, w / max_size);
  if (ratio > 1.0) {
    // Python's round() is half-to-even, as nearbyint in the default mode.
    w = std::max(std::nearbyint(w / ratio), 1.0);
    h = std::max(std::nearbyint(h / ratio), 1.0);
  }
  const auto cell =
      static_cast<std::uint64_t>(config.patch_size) * config.spatial_merge_size;
  const auto cells = [&](double side) {
    return static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(side) - 1) / cell + 1);
  };
  return {.columns = cells(w), .rows = cells(h)};
}

std::optional<std::vector<TokenId>> ImagePlaceholders(const Tekken& tokenizer,
                                                      ImageGrid grid,
                                                      std::string* error) {
  const auto image = tokenizer.SpecialId("[IMG]");
  const auto image_break = tokenizer.SpecialId("[IMG_BREAK]");
  const auto image_end = tokenizer.SpecialId("[IMG_END]");
  if (!image || !image_break || !image_end) {
    *error = "tokenizer has no image tokens";
    return std::nullopt;
  }
  if (grid.columns == 0 || grid.rows == 0) {
    *error = "empty image grid";
    return std::nullopt;
  }
  std::vector<TokenId> tokens;
  tokens.reserve(static_cast<std::size_t>(grid.columns + 1) * grid.rows);
  for (std::uint32_t row = 0; row < grid.rows; ++row) {
    tokens.insert(tokens.end(), grid.columns, *image);
    tokens.push_back(*image_break);
  }
  tokens.back() = *image_end;
  return tokens;
}

ReasoningEffort SelectReasoningEffort(const ReasoningOptions& reasoning,
                                      std::string_view fallback) {
  if (reasoning.enabled == false)
    return ReasoningEffort::kLow;
  if (reasoning.effort) {
    switch (*reasoning.effort) {
      case gufo::ReasoningEffort::kMinimal:
      case gufo::ReasoningEffort::kLow:
        return ReasoningEffort::kLow;
      case gufo::ReasoningEffort::kMedium:
      case gufo::ReasoningEffort::kHigh:
        return ReasoningEffort::kHigh;
      case gufo::ReasoningEffort::kXHigh:
      case gufo::ReasoningEffort::kMax:
        return ReasoningEffort::kMax;
    }
  }
  if (fallback == "minimal" || fallback == "low" || fallback == "off" ||
      fallback == "none")
    return ReasoningEffort::kLow;
  if (fallback == "xhigh" || fallback == "max")
    return ReasoningEffort::kMax;
  return ReasoningEffort::kHigh;
}

}  // namespace gufo::models::mistral5
