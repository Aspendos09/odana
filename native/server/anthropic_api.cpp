// Anthropic Messages translation (see anthropic_api.h). The request side
// reads as a recipe: settings -> system -> messages (block by block) ->
// tools; the reply side maps the parsed OpenAI message back to blocks.

#include "server/anthropic_api.h"

#include <utility>
#include <vector>

namespace odana::server {
namespace {

using json::Kind;
using json::Value;

// Separator between text blocks merged into one string (system prompt,
// tool_result text): Anthropic sends them as separate paragraphs.
constexpr std::string_view kBlockSeparator = "\n\n";

Value Str(std::string s) {
  Value v;
  v.kind = Kind::kString;
  v.text = std::move(s);
  return v;
}

Value Int(int64_t i) {
  Value v;
  v.kind = Kind::kNumber;
  v.is_integer = true;
  v.integer = i;
  v.number = double(i);
  v.text = std::to_string(i);
  return v;
}

Value Bool(bool b) {
  Value v;
  v.kind = Kind::kBool;
  v.boolean = b;
  return v;
}

Value Obj(std::vector<std::pair<std::string, Value>> members) {
  Value v;
  v.kind = Kind::kObject;
  v.members = std::move(members);
  return v;
}

Value Arr(std::vector<Value> items = {}) {
  Value v;
  v.kind = Kind::kArray;
  v.items = std::move(items);
  return v;
}

std::string TextOf(const Value* v) {
  return v && v->IsString() ? v->text : std::string();
}

bool TypeIs(const Value& block, std::string_view type) {
  const Value* t = block.Find("type");
  return t && t->IsString() && t->text == type;
}

/// Text of a string or of an array's `text` blocks joined by
/// kBlockSeparator (other block types are skipped).
std::string JoinedText(const Value* content) {
  if (!content) return "";
  if (content->IsString()) return content->text;
  std::string out;
  if (!content->IsArray()) return out;
  for (const Value& block : content->items) {
    if (!TypeIs(block, "text")) continue;
    if (!out.empty()) out += kBlockSeparator;
    out += TextOf(block.Find("text"));
  }
  return out;
}

/// Copies the numeric sampling fields and stop_sequences; "" or the error.
std::string CopySettings(const Value& req, Value* chat) {
  const Value* max_tokens = req.Find("max_tokens");
  if (!max_tokens || max_tokens->kind != Kind::kNumber ||
      max_tokens->number <= 0) {
    return "max_tokens is required (a positive number)";
  }
  if (const Value* model = req.Find("model"); model && model->IsString()) {
    chat->members.emplace_back("model", *model);
  }
  chat->members.emplace_back("max_tokens", *max_tokens);
  for (const char* key : {"temperature", "top_p", "top_k"}) {
    if (const Value* v = req.Find(key); v && v->kind == Kind::kNumber) {
      chat->members.emplace_back(key, *v);
    }
  }
  if (const Value* stops = req.Find("stop_sequences");
      stops && stops->IsArray()) {
    chat->members.emplace_back("stop", *stops);
  }
  if (const Value* stream = req.Find("stream"); stream && stream->IsBool()) {
    chat->members.emplace_back("stream", *stream);
  }
  if (const Value* thinking = req.Find("thinking");
      thinking && thinking->IsObject()) {
    const std::string type = TextOf(thinking->Find("type"));
    if (type == "enabled" || type == "disabled") {
      chat->members.emplace_back(
          "chat_template_kwargs",
          Obj({{"enable_thinking", Bool(type == "enabled")}}));
    }
  }
  return "";
}

/// An Anthropic image block as an OpenAI image_url part; "" or the error.
std::string ImagePart(const Value& block, Value* part) {
  const Value* source = block.Find("source");
  if (!source || TextOf(source->Find("type")) != "base64") {
    return "image blocks need source.type base64";
  }
  const std::string url = "data:" + TextOf(source->Find("media_type")) +
                          ";base64," + TextOf(source->Find("data"));
  *part = Obj(
      {{"type", Str("image_url")}, {"image_url", Obj({{"url", Str(url)}})}});
  return "";
}

/// A user message: tool_result blocks become role "tool" messages (first,
/// as Anthropic requires them first), the rest one user message.
std::string AddUserMessage(const Value& content, std::vector<Value>* out) {
  std::vector<Value> parts;
  bool has_image = false;
  for (const Value& block : content.items) {
    if (TypeIs(block, "text")) {
      parts.push_back(Obj(
          {{"type", Str("text")}, {"text", Str(TextOf(block.Find("text")))}}));
    } else if (TypeIs(block, "image")) {
      Value part;
      if (std::string why = ImagePart(block, &part); !why.empty()) return why;
      parts.push_back(std::move(part));
      has_image = true;
    } else if (TypeIs(block, "tool_result")) {
      out->push_back(
          Obj({{"role", Str("tool")},
               {"tool_call_id", Str(TextOf(block.Find("tool_use_id")))},
               {"content", Str(JoinedText(block.Find("content")))}}));
    } else {
      return "unsupported user content block: " + TextOf(block.Find("type"));
    }
  }
  if (parts.empty()) return "";
  // One text block stays a plain string (as OpenAI clients send it).
  Value user_content = (parts.size() == 1 && !has_image)
                           ? Str(TextOf(parts[0].Find("text")))
                           : Arr(std::move(parts));
  out->push_back(
      Obj({{"role", Str("user")}, {"content", std::move(user_content)}}));
  return "";
}

/// An assistant message: text joined, tool_use blocks as tool_calls,
/// thinking blocks dropped (the templates strip old reasoning anyway).
std::string AddAssistantMessage(const Value& content, std::vector<Value>* out) {
  std::string text;
  Value calls = Arr();
  for (const Value& block : content.items) {
    if (TypeIs(block, "text")) {
      text += TextOf(block.Find("text"));
    } else if (TypeIs(block, "tool_use")) {
      const Value* input = block.Find("input");
      calls.items.push_back(Obj(
          {{"id", Str(TextOf(block.Find("id")))},
           {"type", Str("function")},
           {"function",
            Obj({{"name", Str(TextOf(block.Find("name")))},
                 {"arguments", Str(json::Dump(input ? *input : Obj({})))}})}}));
    } else if (!TypeIs(block, "thinking") &&
               !TypeIs(block, "redacted_thinking")) {
      return "unsupported assistant content block: " +
             TextOf(block.Find("type"));
    }
  }
  Value message = Obj({{"role", Str("assistant")}, {"content", Str(text)}});
  if (!calls.items.empty()) message.members.emplace_back("tool_calls", calls);
  out->push_back(std::move(message));
  return "";
}

/// Anthropic tools as OpenAI function tools; "" or the error.
std::string CopyTools(const Value& req, Value* chat) {
  const Value* tools = req.Find("tools");
  if (!tools || !tools->IsArray() || tools->items.empty()) return "";
  Value out = Arr();
  for (const Value& tool : tools->items) {
    const Value* schema = tool.Find("input_schema");
    if (!schema) {
      return "tool " + TextOf(tool.Find("name")) +
             " has no input_schema (server tools are not supported)";
    }
    Value fn = Obj({{"name", Str(TextOf(tool.Find("name")))}});
    if (const Value* d = tool.Find("description"); d && d->IsString()) {
      fn.members.emplace_back("description", *d);
    }
    fn.members.emplace_back("parameters", *schema);
    out.items.push_back(
        Obj({{"type", Str("function")}, {"function", std::move(fn)}}));
  }
  chat->members.emplace_back("tools", std::move(out));
  return "";
}

}  // namespace

std::optional<Value> AnthropicToChat(const Value& req, std::string* error) {
  const auto fail = [&](std::string why) -> std::optional<Value> {
    *error = std::move(why);
    return std::nullopt;
  };
  if (!req.IsObject()) return fail("the request must be a JSON object");
  Value chat = Obj({});
  if (std::string why = CopySettings(req, &chat); !why.empty())
    return fail(why);
  const Value* messages = req.Find("messages");
  if (!messages || !messages->IsArray()) return fail("messages is required");

  std::vector<Value> out;
  if (std::string system = JoinedText(req.Find("system")); !system.empty()) {
    out.push_back(Obj({{"role", Str("system")}, {"content", Str(system)}}));
  }
  for (const Value& m : messages->items) {
    const std::string role = TextOf(m.Find("role"));
    const Value* content = m.Find("content");
    if ((role != "user" && role != "assistant") || !content) {
      return fail("messages need role user or assistant and content");
    }
    if (content->IsString()) {
      out.push_back(Obj({{"role", Str(role)}, {"content", *content}}));
      continue;
    }
    if (!content->IsArray()) return fail("content must be text or blocks");
    const std::string why = role == "user"
                                ? AddUserMessage(*content, &out)
                                : AddAssistantMessage(*content, &out);
    if (!why.empty()) return fail(why);
  }
  chat.members.emplace_back("messages", Arr(std::move(out)));
  if (std::string why = CopyTools(req, &chat); !why.empty()) return fail(why);
  return chat;
}

std::string_view ReplyIdBase(std::string_view id) {
  const size_t at = id.find_first_of("_-");
  return at == std::string_view::npos ? id : id.substr(at + 1);
}

Value AnthropicContent(const Value& message, std::string_view id_base) {
  Value blocks = Arr();
  if (std::string r = TextOf(message.Find("reasoning_content")); !r.empty()) {
    blocks.items.push_back(Obj({{"type", Str("thinking")},
                                {"thinking", Str(std::move(r))},
                                {"signature", Str("")}}));
  }
  if (std::string t = TextOf(message.Find("content")); !t.empty()) {
    blocks.items.push_back(
        Obj({{"type", Str("text")}, {"text", Str(std::move(t))}}));
  }
  if (const Value* calls = message.Find("tool_calls");
      calls && calls->IsArray()) {
    for (size_t i = 0; i < calls->items.size(); ++i) {
      const Value* fn = calls->items[i].Find("function");
      const Value* args = fn ? fn->Find("arguments") : nullptr;
      Value input = Obj({});
      if (args && args->IsObject()) {
        input = *args;
      } else if (args && args->IsString()) {
        std::string ignored;
        if (auto parsed = json::Parse(args->text, &ignored);
            parsed && parsed->IsObject()) {
          input = std::move(*parsed);
        }
      }
      blocks.items.push_back(
          Obj({{"type", Str("tool_use")},
               {"id",
                Str("toolu_" + std::string(id_base) + "_" + std::to_string(i))},
               {"name", Str(fn ? TextOf(fn->Find("name")) : std::string())},
               {"input", std::move(input)}}));
    }
  }
  return blocks;
}

std::string AnthropicStopReason(std::string_view finish,
                                std::string_view stop_sequence) {
  if (finish == "tool_calls") return "tool_use";
  if (finish == "length") return "max_tokens";
  if (finish == "stop" && !stop_sequence.empty()) return "stop_sequence";
  return "end_turn";
}

Value AnthropicUsageValue(const AnthropicUsage& usage) {
  return Obj({{"input_tokens", Int(usage.prompt - usage.cached)},
              {"cache_creation_input_tokens", Int(0)},
              {"cache_read_input_tokens", Int(usage.cached)},
              {"output_tokens", Int(usage.output)}});
}

Value AnthropicMessage(const std::string& id, const std::string& model,
                       const Value& message, std::string_view finish,
                       std::string_view stop_sequence,
                       const AnthropicUsage& usage) {
  const std::string reason = AnthropicStopReason(finish, stop_sequence);
  return Obj(
      {{"id", Str(id)},
       {"type", Str("message")},
       {"role", Str("assistant")},
       {"model", Str(model)},
       {"content", AnthropicContent(message, ReplyIdBase(id))},
       {"stop_reason", Str(reason)},
       {"stop_sequence",
        reason == "stop_sequence" ? Str(std::string(stop_sequence)) : Value{}},
       {"usage", AnthropicUsageValue(usage)}});
}

std::string AnthropicError(const std::string& message, const char* type) {
  return json::Dump(
      Obj({{"type", Str("error")},
           {"error", Obj({{"type", Str(type)}, {"message", Str(message)}})}}));
}

}  // namespace odana::server
