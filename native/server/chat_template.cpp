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

#include <algorithm>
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

// Image URLs of the request being rendered (RenderQwen35's image_urls), or
// null when images are refused.
using ImageUrls = std::vector<std::string>*;

constexpr std::string_view kMarkerInText =
    "text contains the reserved image marker";

/// The template's render_content macro: a string, a list of text parts, or
/// nothing. Image parts become kImageMarker (their URLs appended to
/// image_urls) when image_urls is non-null; video is not supported. Text
/// holding kImageMarker itself is an error.
bool RenderContent(const Value* content, std::string& out, std::string* error,
                   ImageUrls image_urls) {
  out.clear();
  if (content == nullptr || content->IsNull()) return true;
  if (content->IsString()) {
    if (content->text.find(kImageMarker) != std::string::npos) {
      *error = kMarkerInText;
      return false;
    }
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
    const Value* image_url = Member(item, "image_url");
    if (image_urls != nullptr && image_url != nullptr) {
      const Value* url =
          image_url->IsObject() ? Member(*image_url, "url") : image_url;
      if (url == nullptr || !url->IsString()) {
        *error = "image_url needs a url string";
        return false;
      }
      image_urls->push_back(url->text);
      out += "<|vision_start|>";
      out += kImageMarker;
      out += "<|vision_end|>";
      continue;
    }
    if (Member(item, "image") || image_url != nullptr || type_is("image") ||
        Member(item, "video") || type_is("video")) {
      *error = "images and video are not supported";
      return false;
    }
    const Value* text = Member(item, "text");
    if (!text) {
      *error = "Unexpected item type in content.";
      return false;
    }
    const std::string piece = json::PythonStr(*text);
    if (piece.find(kImageMarker) != std::string::npos) {
      *error = kMarkerInText;
      return false;
    }
    out += piece;
  }
  return true;
}

/// Message content after render_content and |trim.
bool TrimmedContent(const Value& message, std::string& out, std::string* error,
                    ImageUrls image_urls) {
  std::string raw;
  if (!RenderContent(Member(message, "content"), raw, error, image_urls)) {
    return false;
  }
  out = Trim(raw);
  return true;
}

std::string Role(const Value& message) {
  const Value* role = Member(message, "role");
  return (role && role->IsString()) ? role->text : std::string();
}

/// Step 1: the system turn; with tools it lists them and the call format.
bool RenderSystem(const Value& messages, const Value* tools, std::string& out,
                  std::string* error, ImageUrls image_urls) {
  const Value& first = messages.items.front();
  bool has_system = Role(first) == "system";
  std::string content;
  if (has_system && !TrimmedContent(first, content, error, image_urls)) {
    return false;
  }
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
/// Images are accepted when image_urls is non-null but not collected here
/// (step 3 collects them in prompt order).
bool LastQueryIndex(const Value& messages, size_t& index, std::string* error,
                    ImageUrls image_urls) {
  std::vector<std::string> ignored;
  const ImageUrls accept = image_urls != nullptr ? &ignored : nullptr;
  for (size_t i = messages.items.size(); i-- > 0;) {
    const Value& message = messages.items[i];
    if (Role(message) != "user") continue;
    std::string content;
    if (!TrimmedContent(message, content, error, accept)) return false;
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
    out +=
        has_content ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=";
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
                    std::string* error, ImageUrls image_urls) {
  const auto& items = messages.items;
  for (size_t i = 0; i < items.size(); ++i) {
    const std::string role = Role(items[i]);
    // A system message was rendered (and its images collected) in step 1.
    std::vector<std::string> ignored;
    const ImageUrls urls =
        role == "system" && image_urls != nullptr ? &ignored : image_urls;
    std::string content;
    if (!TrimmedContent(items[i], content, error, urls)) return false;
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
      if (i > 0 && Role(items[i - 1]) != "tool")
        out += std::string(kImStart) + "user";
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
                                        std::string* error,
                                        size_t* prefix_bytes,
                                        std::vector<std::string>* image_urls,
                                        size_t* history_bytes) {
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
  if (!RenderSystem(*messages, request.Find("tools"), out, error, image_urls))
    return std::nullopt;
  if (prefix_bytes) *prefix_bytes = out.size();
  if (!LastQueryIndex(*messages, last_query, error, image_urls) ||
      !RenderMessages(*messages, last_query, out, error, image_urls))
    return std::nullopt;
  if (history_bytes) *history_bytes = out.size();
  const Value* add = request.Find("add_generation_prompt");
  if (!add || !add->IsBool() || add->boolean) {
    const Value* thinking = request.Find("enable_thinking");
    bool open_think = thinking && thinking->IsBool() && thinking->boolean;
    out += std::string(kImStart) + "assistant\n";
    out += open_think ? "<think>\n" : "<think>\n\n</think>\n\n";
  }
  return out;
}

namespace {

bool IsTruthyString(const Value* v) {
  return v && v->IsString() && !v->text.empty();
}

Value MakeStr(std::string s) {
  Value v;
  v.kind = Kind::kString;
  v.text = std::move(s);
  return v;
}

Value EmptyObj() {
  Value v;
  v.kind = Kind::kObject;
  return v;
}

bool EmitInklingThinkingEffort(const Value& request, std::string& out,
                               std::string* error) {
  const Value* eff = Member(request, "reasoning_effort");
  double num = 0.9;
  if (eff && !eff->IsNull()) {
    if (eff->IsString()) {
      std::string key = Trim(eff->text);
      if (key == "none")
        num = 0.0;
      else if (key == "minimal")
        num = 0.1;
      else if (key == "low")
        num = 0.2;
      else if (key == "medium")
        num = 0.7;
      else if (key == "high")
        num = 0.9;
      else if (key == "xhigh" || key == "max")
        num = 0.99;
      else {
        *error = "Unknown reasoning_effort: " + eff->text;
        return false;
      }
    } else if (eff->kind == Kind::kNumber) {
      num = eff->number;
    } else {
      *error = "reasoning_effort must be a string or number";
      return false;
    }
  }
  if (num < 0.0 || num > 0.99) {
    *error = "reasoning_effort must be in [0.0, 0.99]";
    return false;
  }
  out += "<|message_system|><|content_text|>Thinking effort level: ";
  out += (num == 0.0) ? "0" : json::PythonFloatRepr(num);
  out += "<|end_message|>";
  return true;
}

bool RenderInklingTools(const Value* tools, std::string& out,
                        std::string* error) {
  if (!tools || tools->IsNull() || !tools->IsArray() || tools->items.empty())
    return true;
  Value specs;
  specs.kind = Kind::kArray;
  for (const Value& tool : tools->items) {
    if (!tool.IsObject()) {
      *error = "tool entry must be an object";
      return false;
    }
    const Value* fn = Member(tool, "function");
    if (!fn) fn = &tool;
    const Value* name = Member(*fn, "name");
    if (!name || !name->IsString()) {
      *error = "tool has no name";
      return false;
    }
    const Value* desc = Member(*fn, "description");
    const Value* params = Member(*fn, "parameters");
    const Value* type = Member(tool, "type");
    Value spec = EmptyObj();
    spec.members.emplace_back("description",
                              IsTruthyString(desc) ? *desc : MakeStr(""));
    spec.members.emplace_back("name", *name);
    spec.members.emplace_back(
        "parameters", (params && !params->IsNull()) ? *params : EmptyObj());
    spec.members.emplace_back("type",
                              (type && type->IsString() && !type->text.empty())
                                  ? *type
                                  : MakeStr("function"));
    specs.items.push_back(std::move(spec));
  }
  out += "<|message_system|>tool_declare<|content_xml|>";
  out += json::DumpCompact(specs, /*sort_keys=*/true);
  out += "<|end_message|>";
  return true;
}

std::string InklingRoleToken(std::string_view role) {
  if (role == "user") return "<|message_user|>";
  if (role == "assistant") return "<|message_model|>";
  if (role == "system") return "<|message_system|>";
  if (role == "tool") return "<|message_tool|>";
  return "";
}

std::string LookupToolNameForCallId(const Value& messages,
                                    std::string_view call_id) {
  std::string result;
  for (const Value& prev : messages.items) {
    const Value* role = Member(prev, "role");
    const Value* tcs = Member(prev, "tool_calls");
    if (!role || !role->IsString() || role->text != "assistant" || !tcs ||
        !tcs->IsArray()) {
      continue;
    }
    for (const Value& tc : tcs->items) {
      const Value* id = Member(tc, "id");
      const Value* fn = Member(tc, "function");
      const Value* name = fn ? Member(*fn, "name") : nullptr;
      if (id && id->IsString() && id->text == call_id && name &&
          name->IsString()) {
        result += name->text;
      }
    }
  }
  return result;
}

}  // namespace

std::optional<std::string> RenderInkling2(
    const json::Value& request, std::string* error, size_t* prefix_bytes,
    size_t* history_bytes, std::vector<std::string>* image_urls) {
  const Value* messages = request.Find("messages");
  if (!messages || !messages->IsArray()) {
    *error = "request has no messages array";
    return std::nullopt;
  }
  std::string out;
  if (!RenderInklingTools(request.Find("tools"), out, error))
    return std::nullopt;

  bool effort_emitted = false;
  bool prefix_marked = false;
  for (const Value& message : messages->items) {
    if (!message.IsObject()) {
      *error = "message must be an object";
      return std::nullopt;
    }
    const Value* role_v = Member(message, "role");
    if (!role_v || !role_v->IsString()) {
      *error = "Unknown message role";
      return std::nullopt;
    }
    const std::string& role = role_v->text;
    std::string rtok = InklingRoleToken(role);
    if (rtok.empty()) {
      *error = "Unknown message role: " + role;
      return std::nullopt;
    }
    if (!effort_emitted && role != "system") {
      if (!EmitInklingThinkingEffort(request, out, error)) return std::nullopt;
      effort_emitted = true;
      if (prefix_bytes && !prefix_marked) {
        *prefix_bytes = out.size();
        prefix_marked = true;
      }
    }
    const Value* msg_name = Member(message, "name");
    if (role == "tool") {
      if (IsTruthyString(msg_name)) {
        rtok += msg_name->text;
      } else {
        const Value* tcid = Member(message, "tool_call_id");
        if (IsTruthyString(tcid)) {
          rtok += LookupToolNameForCallId(*messages, tcid->text);
        }
      }
    } else if (role == "assistant" && IsTruthyString(msg_name)) {
      rtok += msg_name->text;
    }

    const Value* rc = Member(message, "reasoning_content");
    const Value* tcs = Member(message, "tool_calls");
    bool has_reasoning = (role == "assistant" && IsTruthyString(rc));
    bool has_tcs =
        (role == "assistant" && tcs && tcs->IsArray() && !tcs->items.empty());

    if (has_reasoning) {
      out += rtok + "<|content_thinking|>" + rc->text + "<|end_message|>";
    }

    const Value* content = Member(message, "content");
    if (content && content->IsString()) {
      if (content->text.find(kImageMarker) != std::string::npos) {
        *error = kMarkerInText;
        return std::nullopt;
      }
      if (!content->text.empty() ||
          !(role == "assistant" && (has_tcs || has_reasoning))) {
        out += rtok + "<|content_text|>" + content->text + "<|end_message|>";
      }
    } else if (content && content->IsArray() && !content->items.empty()) {
      for (const Value& part : content->items) {
        if (part.IsString()) {
          if (part.text.find(kImageMarker) != std::string::npos) {
            *error = kMarkerInText;
            return std::nullopt;
          }
          out += rtok + "<|content_text|>" + part.text + "<|end_message|>";
          continue;
        }
        if (!part.IsObject()) {
          *error = "Unexpected content part";
          return std::nullopt;
        }
        const Value* type = Member(part, "type");
        if (!type || (type->IsString() &&
                      (type->text == "text" || type->text == "input_text"))) {
          const Value* tp = Member(part, "text");
          const std::string piece =
              (tp && tp->IsString() ? tp->text : std::string());
          if (piece.find(kImageMarker) != std::string::npos) {
            *error = kMarkerInText;
            return std::nullopt;
          }
          out += rtok + "<|content_text|>" + piece + "<|end_message|>";
        } else if (Member(part, "image_url") != nullptr ||
                   (type->IsString() &&
                    (type->text == "image" || type->text == "input_image" ||
                     type->text == "image_url"))) {
          if (image_urls == nullptr) {
            *error = "images and video are not supported";
            return std::nullopt;
          }
          const Value* img_val = Member(part, "image_url");
          if (img_val == nullptr) img_val = Member(part, "image");
          const Value* url =
              (img_val && img_val->IsObject()) ? Member(*img_val, "url")
                                               : img_val;
          if (url == nullptr || !url->IsString()) {
            *error = "image_url needs a url string";
            return std::nullopt;
          }
          image_urls->push_back(url->text);
          out += rtok + "<|content_image|>";
          out += kImageMarker;
          out += "<|end_message|>";
        } else if (type->IsString() &&
                   (type->text == "audio" || type->text == "input_audio" ||
                    type->text == "audio_url")) {
          *error = "Inkling 2 does not accept audio input";
          return std::nullopt;
        } else {
          *error = "Unsupported content part type";
          return std::nullopt;
        }
      }
    } else if (!content || content->IsNull()) {
      if (!(role == "assistant" && (has_tcs || has_reasoning))) {
        // Template skips empty/null content when assistant has tool_calls or
        // reasoning_content; non-assistant null content also produces nothing.
      }
    }

    if (has_tcs) {
      for (const Value& tc : tcs->items) {
        const Value* fn = Member(tc, "function");
        const Value* fn_name = fn ? Member(*fn, "name") : nullptr;
        if (!fn_name || !fn_name->IsString()) {
          *error = "tool call function name must be a string";
          return std::nullopt;
        }
        if (IsTruthyString(msg_name) && msg_name->text != fn_name->text) {
          *error = "assistant name " + msg_name->text +
                   " does not match its tool call " + fn_name->text;
          return std::nullopt;
        }
        const Value* args = Member(*fn, "arguments");
        std::optional<Value> parsed;
        Value empty_obj = EmptyObj();
        if (!args || args->IsNull() ||
            (args->IsString() && args->text.empty())) {
          args = &empty_obj;
        } else if (args->IsString()) {
          std::string parse_err;
          parsed = json::Parse(args->text, &parse_err);
          if (!parsed) {
            *error = "tool call arguments are not JSON: " + parse_err;
            return std::nullopt;
          }
          args = &*parsed;
        }
        if (!args->IsObject()) {
          *error = "tool call arguments must be an object";
          return std::nullopt;
        }
        out += "<|message_model|>" + fn_name->text +
               "<|content_invoke_tool_json|>";
        out += "{\"name\":" + json::DumpCompact(*fn_name) + ",\"args\":";
        out += json::DumpCompact(*args, /*sort_keys=*/true);
        out += "}<|end_message|>";
      }
    }
    if (role == "assistant") {
      out += "<|content_model_end_sampling|>";
    }
  }

  if (!effort_emitted) {
    if (!EmitInklingThinkingEffort(request, out, error)) return std::nullopt;
  }
  if (prefix_bytes && !prefix_marked) *prefix_bytes = out.size();
  if (history_bytes) *history_bytes = out.size();
  return out;
}

}  // namespace odana::server
