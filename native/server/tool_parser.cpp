// Qwen3.5 reply parser (tool_parser.h). The top level reads as the recipe:
//   1. split off the reasoning (thinking on: everything before </think>)
//   2. content = text before the first <tool_call>
//   3. each <tool_call> block -> name + typed parameters; a malformed or
//      unfinished block makes the whole rest plain content again.
//
// Extending: see tool_parser.h.

#include "server/tool_parser.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "server/text.h"

namespace odana::server {
namespace {

using json::Kind;
using json::Value;

constexpr std::string_view kThinkOpen = "<think>";
constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kCallOpen = "<tool_call>";
constexpr std::string_view kCallClose = "</tool_call>";
constexpr std::string_view kFunctionOpen = "<function=";
constexpr std::string_view kFunctionClose = "</function>";
constexpr std::string_view kParamOpen = "<parameter=";
constexpr std::string_view kParamClose = "</parameter>";

Value String(std::string s) {
  Value v;
  v.kind = Kind::kString;
  v.text = std::move(s);
  return v;
}

/// Advances pos past whitespace (spaces, tabs, newlines).
void SkipSpace(std::string_view s, size_t& pos) {
  while (pos < s.size() &&
         (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t'))
    ++pos;
}

/// Consumes word at pos (after whitespace); false if it is not there.
bool Take(std::string_view s, size_t& pos, std::string_view word) {
  SkipSpace(s, pos);
  if (s.substr(pos, word.size()) != word) return false;
  pos += word.size();
  return true;
}

/// Reads up to the next '>' as a name (function or parameter).
bool TakeName(std::string_view s, size_t& pos, std::string& name) {
  size_t end = s.find('>', pos);
  if (end == std::string_view::npos) return false;
  name = std::string(s.substr(pos, end - pos));
  pos = end + 1;
  return !name.empty();
}

/// The JSON-schema "type" of parameter param of tool name, or "".
std::string SchemaType(const Value& tools, const std::string& name,
                       const std::string& param) {
  if (!tools.IsArray()) return "";
  for (const Value& tool : tools.items) {
    const Value* fn = tool.Find("function");
    const Value* tool_name = fn ? fn->Find("name") : nullptr;
    if (!tool_name || !tool_name->IsString() || tool_name->text != name)
      continue;
    const Value* params = fn->Find("parameters");
    const Value* props = params ? params->Find("properties") : nullptr;
    const Value* prop = props ? props->Find(param) : nullptr;
    const Value* type = prop ? prop->Find("type") : nullptr;
    return (type && type->IsString()) ? type->text : "";
  }
  return "";
}

/// A parameter's value: text for string-typed parameters, else JSON when it
/// parses, else text.
Value TypedValue(std::string raw, const std::string& schema_type) {
  if (schema_type != "string") {
    std::string ignored;
    if (auto parsed = json::Parse(raw, &ignored)) return *parsed;
  }
  return String(std::move(raw));
}

/// One <tool_call> block at pos; nullopt if malformed or unfinished.
std::optional<Value> ParseCall(std::string_view s, size_t& pos,
                               const Value& tools) {
  std::string name;
  if (!Take(s, pos, kCallOpen) || !Take(s, pos, kFunctionOpen) ||
      !TakeName(s, pos, name))
    return std::nullopt;
  Value arguments;
  arguments.kind = Kind::kObject;
  while (true) {
    size_t save = pos;
    if (Take(s, pos, kFunctionClose)) break;
    pos = save;
    std::string param;
    if (!Take(s, pos, kParamOpen) || !TakeName(s, pos, param))
      return std::nullopt;
    size_t end = s.find(kParamClose, pos);
    if (end == std::string_view::npos) return std::nullopt;
    // The template writes "\n" + value + "\n" between the tags.
    std::string raw(s.substr(pos, end - pos));
    if (text::StartsWith(raw, "\n")) raw.erase(0, 1);
    if (text::EndsWith(raw, "\n")) raw.pop_back();
    arguments.members.emplace_back(
        param, TypedValue(std::move(raw), SchemaType(tools, name, param)));
    pos = end + kParamClose.size();
  }
  if (!Take(s, pos, kCallClose)) return std::nullopt;
  Value function;
  function.kind = Kind::kObject;
  function.members.emplace_back("name", String(name));
  function.members.emplace_back("arguments", String(json::Dump(arguments)));
  Value call;
  call.kind = Kind::kObject;
  call.members.emplace_back("type", String("function"));
  call.members.emplace_back("function", std::move(function));
  return call;
}

/// Content and tool calls of the text after the reasoning.
void ParseBody(std::string_view body, const Value& tools, Value& message) {
  size_t first = body.find(kCallOpen);
  Value calls;
  calls.kind = Kind::kArray;
  std::string content(body);
  if (first != std::string_view::npos) {
    size_t pos = first;
    bool ok = true;
    while (true) {
      SkipSpace(body, pos);
      if (pos >= body.size()) break;
      if (body.substr(pos, kCallOpen.size()) != kCallOpen) break;
      auto call = ParseCall(body, pos, tools);
      if (!call) {
        ok = false;
        break;
      }
      calls.items.push_back(std::move(*call));
    }
    if (ok) {
      // Text after the last call (the template asks for none) stays content.
      content = std::string(body.substr(0, first)) +
                std::string(body.substr(std::min(pos, body.size())));
    } else {
      calls.items.clear();
    }
  }
  message.members.emplace_back("content", String(text::Trim(content)));
  if (!calls.items.empty())
    message.members.emplace_back("tool_calls", std::move(calls));
}

}  // namespace

json::Value ParseQwen35Reply(std::string_view text, const json::Value& tools,
                             bool thinking) {
  Value message;
  message.kind = Kind::kObject;
  std::string_view body = text;
  if (thinking) {
    size_t close = text.find(kThinkClose);
    std::string_view reasoning =
        close == std::string_view::npos ? text : text.substr(0, close);
    body = close == std::string_view::npos ? std::string_view()
                                           : text.substr(close + kThinkClose.size());
    std::string r = text::Trim(reasoning);
    if (text::StartsWith(r, kThinkOpen)) r = text::Trim(r.substr(kThinkOpen.size()));
    message.members.emplace_back("reasoning_content", String(std::move(r)));
  }
  ParseBody(body, tools, message);
  return message;
}

json::Value ParseInkling2Reply(std::string_view text, const json::Value& tools,
                               bool thinking) {
  (void)tools;
  constexpr std::string_view kMsgModel = "<|message_model|>";
  constexpr std::string_view kContentThink = "<|content_thinking|>";
  constexpr std::string_view kContentText = "<|content_text|>";
  constexpr std::string_view kContentTool = "<|content_invoke_tool_json|>";
  constexpr std::string_view kEndMsg = "<|end_message|>";
  constexpr std::string_view kEndSampling = "<|content_model_end_sampling|>";

  if (const size_t stop = text.find(kEndSampling); stop != std::string_view::npos) {
    text = text.substr(0, stop);
  }

  std::string reasoning;
  std::string content;
  Value calls;
  calls.kind = Kind::kArray;

  size_t pos = 0;
  SkipSpace(text, pos);
  if (pos < text.size() && text.substr(pos, kMsgModel.size()) != kMsgModel) {
    content = std::string(text.substr(pos));
    pos = text.size();
  }
  while (pos < text.size()) {
    SkipSpace(text, pos);
    if (pos >= text.size()) break;
    if (text.substr(pos, kMsgModel.size()) != kMsgModel) {
      content.append(text.substr(pos));
      break;
    }
    pos += kMsgModel.size();
    const size_t ctag = text.find("<|content_", pos);
    if (ctag == std::string_view::npos) break;  // partial header while streaming
    std::string_view hdr = text.substr(pos, ctag - pos);
    const std::string_view rest = text.substr(ctag);
    const auto take_body = [&](std::string_view tag, bool* complete) {
      const size_t body_start = ctag + tag.size();
      const size_t end = text.find(kEndMsg, body_start);
      if (end == std::string_view::npos) {
        *complete = false;
        pos = text.size();
        return text.substr(body_start);
      }
      *complete = true;
      pos = end + kEndMsg.size();
      return text.substr(body_start, end - body_start);
    };
    bool complete = false;
    if (text::StartsWith(rest, kContentThink)) {
      reasoning.append(take_body(kContentThink, &complete));
    } else if (text::StartsWith(rest, kContentText)) {
      content.append(take_body(kContentText, &complete));
    } else if (text::StartsWith(rest, kContentTool)) {
      std::string_view payload = take_body(kContentTool, &complete);
      if (complete) {
        std::string ignored;
        auto parsed = json::Parse(payload, &ignored);
        if (parsed && parsed->IsObject()) {
          const Value* name = parsed->Find("name");
          const Value* args = parsed->Find("args");
          std::string fn_name = (name && name->IsString()) ? name->text : std::string(hdr);
          Value empty_obj;
          empty_obj.kind = Kind::kObject;
          const Value& args_val = (args && args->IsObject()) ? *args : empty_obj;
          Value function;
          function.kind = Kind::kObject;
          function.members.emplace_back("name", String(std::move(fn_name)));
          function.members.emplace_back("arguments", String(json::Dump(args_val)));
          Value call;
          call.kind = Kind::kObject;
          call.members.emplace_back("type", String("function"));
          call.members.emplace_back("function", std::move(function));
          calls.items.push_back(std::move(call));
        }
      }
    } else {
      break;
    }
  }

  Value message;
  message.kind = Kind::kObject;
  if (thinking || !reasoning.empty()) {
    message.members.emplace_back("reasoning_content", String(text::Trim(reasoning)));
  }
  message.members.emplace_back("content", String(text::Trim(content)));
  if (!calls.items.empty()) {
    message.members.emplace_back("tool_calls", std::move(calls));
  }
  return message;
}

}  // namespace odana::server
