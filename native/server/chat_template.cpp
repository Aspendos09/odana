// Qwen3.5 chat template in C++ (chat_template.h). Each step mirrors one part
// of the GGUF Jinja template (tests/golden/qwen35_chat_template.jinja), in
// the same order, so a reader can check them side by side:
//   1. system turn (with the tool list and calling instructions if tools)
//   2. last real user query (multi-step tool loops skip tool responses)
//   3. one turn per message (assistant: reasoning, content, XML tool calls;
//      consecutive tool results share one user turn)
//   4. generation prompt with an empty or open <think> block.
//
// Extending: see chat_template.h.

#include "server/chat_template.h"

#include <string_view>

#include "server/text.h"

namespace odana::server {
namespace {

using json::Kind;
using json::Value;

// The template's fixed texts (verbatim from the GGUF template).
constexpr std::string_view kToolsHeader =
    "<|im_start|>system\n# Tools\n\nYou have access to the following "
    "functions:\n\n<tools>";
constexpr std::string_view kToolsFooter =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the "
    "following format with NO suffix:\n\n<tool_call>\n<function=example_"
    "function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second "
    "parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n"
    "</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the "
    "specified format: an inner <function=...></function> block must be "
    "nested within <tool_call></tool_call> XML tags\n- Required parameters "
    "MUST be specified\n- You may provide optional reasoning for your function "
    "call in natural language BEFORE the function call, but NOT after\n- If "
    "there is no function call available, answer the question like normal "
    "with your current knowledge and do not tell the user about function "
    "calls\n</IMPORTANT>";
constexpr std::string_view kImStart = "<|im_start|>";
constexpr std::string_view kImEnd = "<|im_end|>\n";
constexpr std::string_view kToolResponseOpen = "<tool_response>";
constexpr std::string_view kToolResponseClose = "</tool_response>";

using text::EndsWith;
using text::StartsWith;
using text::StripChar;
using text::Trim;

const Value* Member(const Value& object, std::string_view key) {
  return object.Find(key);
}

/// The template's render_content macro: a string, a list of text parts, or
/// nothing. Images and video are not supported by this engine.
bool RenderContent(const Value* content, std::string& out, std::string* error) {
  out.clear();
  if (content == nullptr || content->IsNull()) return true;
  if (content->IsString()) {
    out = content->text;
    return true;
  }
  if (!content->IsArray()) {
    *error = "Unexpected content type.";
    return false;
  }
  for (const Value& item : content->items) {
    const Value* type = Member(item, "type");
    auto type_is = [&](std::string_view t) {
      return type && type->IsString() && type->text == t;
    };
    if (!item.IsObject()) {
      *error = "Unexpected item type in content.";
      return false;
    }
    if (Member(item, "image") || Member(item, "image_url") ||
        type_is("image") || Member(item, "video") || type_is("video")) {
      *error = "images and video are not supported";
      return false;
    }
    const Value* text = Member(item, "text");
    if (!text) {
      *error = "Unexpected item type in content.";
      return false;
    }
    out += json::PythonStr(*text);
  }
  return true;
}

/// Message content after render_content and |trim.
bool TrimmedContent(const Value& message, std::string& out, std::string* error) {
  std::string raw;
  if (!RenderContent(Member(message, "content"), raw, error)) return false;
  out = Trim(raw);
  return true;
}

std::string Role(const Value& message) {
  const Value* role = Member(message, "role");
  return (role && role->IsString()) ? role->text : std::string();
}

/// Step 1: the system turn; with tools it lists them and the call format.
bool RenderSystem(const Value& messages, const Value* tools, std::string& out,
                  std::string* error) {
  const Value& first = messages.items.front();
  bool has_system = Role(first) == "system";
  std::string content;
  if (has_system && !TrimmedContent(first, content, error)) return false;
  if (tools && tools->IsArray() && !tools->items.empty()) {
    out += kToolsHeader;
    for (const Value& tool : tools->items) out += "\n" + json::Dump(tool);
    out += kToolsFooter;
    if (has_system && !content.empty()) out += "\n\n" + content;
    out += kImEnd;
  } else if (has_system) {
    out += std::string(kImStart) + "system\n" + content + std::string(kImEnd);
  }
  return true;
}

/// Step 2: index of the last user message that is not only a tool response.
bool LastQueryIndex(const Value& messages, size_t& index, std::string* error) {
  for (size_t i = messages.items.size(); i-- > 0;) {
    const Value& message = messages.items[i];
    if (Role(message) != "user") continue;
    std::string content;
    if (!TrimmedContent(message, content, error)) return false;
    if (!(StartsWith(content, kToolResponseOpen) &&
          EndsWith(content, kToolResponseClose))) {
      index = i;
      return true;
    }
  }
  *error = "No user query found in messages.";
  return false;
}

/// One tool call as <tool_call><function=..><parameter=..>; arguments given
/// as JSON text are parsed first (as llama-server does before rendering).
bool RenderToolCall(const Value& call, bool first, bool has_content,
                    std::string& out, std::string* error) {
  const Value* function = Member(call, "function");
  const Value& fn = function ? *function : call;
  const Value* name = Member(fn, "name");
  if (!name || !name->IsString()) {
    *error = "tool call has no name";
    return false;
  }
  if (first)
    out += has_content ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=";
  else
    out += "\n<tool_call>\n<function=";
  out += name->text + ">\n";
  const Value* arguments = Member(fn, "arguments");
  std::optional<Value> parsed;
  if (arguments && arguments->IsString()) {
    std::string parse_error;
    parsed = json::Parse(arguments->text, &parse_error);
    if (!parsed) {
      *error = "tool call arguments are not JSON: " + parse_error;
      return false;
    }
    arguments = &*parsed;
  }
  if (arguments && arguments->IsObject()) {
    for (const auto& [key, value] : arguments->members) {
      out += "<parameter=" + key + ">\n";
      out += (value.IsObject() || value.IsArray()) ? json::Dump(value)
                                                   : json::PythonStr(value);
      out += "\n</parameter>\n";
    }
  }
  out += "</function>\n</tool_call>";
  return true;
}

/// Step 3, assistant: reasoning (own field or a <think> block in the
/// content), shown only after the last user query; then tool calls.
bool RenderAssistant(const Value& message, std::string content,
                     bool after_last_query, std::string& out,
                     std::string* error) {
  std::string reasoning;
  const Value* field = Member(message, "reasoning_content");
  if (field && field->IsString()) {
    reasoning = field->text;
  } else if (content.find("</think>") != std::string::npos) {
    std::string before = content.substr(0, content.find("</think>"));
    before = StripChar(before, '\n', false, true);
    size_t open = before.rfind("<think>");
    if (open != std::string::npos) before = before.substr(open + 7);
    reasoning = StripChar(before, '\n', true, false);
    content = StripChar(content.substr(content.rfind("</think>") + 8), '\n',
                        true, false);
  }
  reasoning = Trim(reasoning);
  out += std::string(kImStart) + "assistant\n";
  if (after_last_query) out += "<think>\n" + reasoning + "\n</think>\n\n";
  out += content;
  const Value* calls = Member(message, "tool_calls");
  if (calls && calls->IsArray()) {
    bool has_content = !Trim(content).empty();
    for (size_t j = 0; j < calls->items.size(); ++j)
      if (!RenderToolCall(calls->items[j], j == 0, has_content, out, error))
        return false;
  }
  out += kImEnd;
  return true;
}

/// Step 3: every message in order.
bool RenderMessages(const Value& messages, size_t last_query, std::string& out,
                    std::string* error) {
  const auto& items = messages.items;
  for (size_t i = 0; i < items.size(); ++i) {
    std::string content;
    if (!TrimmedContent(items[i], content, error)) return false;
    std::string role = Role(items[i]);
    if (role == "system") {
      if (i != 0) {
        *error = "System message must be at the beginning.";
        return false;
      }
    } else if (role == "user") {
      out += std::string(kImStart) + "user\n" + content + std::string(kImEnd);
    } else if (role == "assistant") {
      if (!RenderAssistant(items[i], content, i > last_query, out, error))
        return false;
    } else if (role == "tool") {
      if (i > 0 && Role(items[i - 1]) != "tool") out += std::string(kImStart) + "user";
      out += "\n<tool_response>\n" + content + "\n</tool_response>";
      bool last = i + 1 == items.size();
      if (last || Role(items[i + 1]) != "tool") out += kImEnd;
    } else {
      *error = "Unexpected message role.";
      return false;
    }
  }
  return true;
}

}  // namespace

std::optional<std::string> RenderQwen35(const json::Value& request,
                                        std::string* error) {
  const Value* messages = request.Find("messages");
  if (!messages || !messages->IsArray()) {
    *error = "request has no messages array";
    return std::nullopt;
  }
  if (messages->items.empty()) {
    *error = "No messages provided.";
    return std::nullopt;
  }
  std::string out;
  size_t last_query = 0;
  if (!RenderSystem(*messages, request.Find("tools"), out, error) ||
      !LastQueryIndex(*messages, last_query, error) ||
      !RenderMessages(*messages, last_query, out, error))
    return std::nullopt;
  const Value* add = request.Find("add_generation_prompt");
  if (!add || !add->IsBool() || add->boolean) {
    const Value* thinking = request.Find("enable_thinking");
    bool open_think = thinking && thinking->IsBool() && thinking->boolean;
    out += std::string(kImStart) + "assistant\n";
    out += open_think ? "<think>\n" : "<think>\n\n</think>\n\n";
  }
  return out;
}

}  // namespace odana::server
