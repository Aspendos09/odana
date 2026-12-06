// OpenAI-compatible chat API (see chat_api.h). The top level reads as a
// recipe: validate -> render -> tokenize -> prefill -> sample loop -> reply.

#include "server/chat_api.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <optional>
#include <span>

#include "server/chat_template.h"
#include "server/sampler.h"
#include "server/text.h"
#include "server/tool_parser.h"

namespace odana::server {
namespace {

using json::Kind;
using json::Value;

// llama-server's sampling defaults (clients that send nothing get the same
// behaviour as with llama-swap's llama-server profiles).
constexpr float kDefaultTemperature = 0.8f;
constexpr int32_t kDefaultTopK = 40;
constexpr float kDefaultTopP = 0.95f;
constexpr float kDefaultMinP = 0.05f;
// max_tokens when the request gives none: up to the context end.
constexpr int64_t kNoLimit = INT64_MAX;
// Reply markers whose partial prefix must not be streamed yet.
constexpr std::string_view kThinkEnd = "</think>";
constexpr std::string_view kToolCall = "<tool_call>";
// End-of-turn specials of the supported chat formats (stop when generated).
constexpr std::string_view kEndTokens[] = {"<|im_end|>", "<|endoftext|>"};

// Replies are UTF-8; without the charset some clients (PowerShell, older
// HTTP libraries) read them as Latin-1.
constexpr std::string_view kJson = "application/json; charset=utf-8";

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

Value Null() { return Value{}; }

Value Obj(std::vector<std::pair<std::string, Value>> members) {
  Value v;
  v.kind = Kind::kObject;
  v.members = std::move(members);
  return v;
}

Value Arr(std::vector<Value> items) {
  Value v;
  v.kind = Kind::kArray;
  v.items = std::move(items);
  return v;
}

/// {"error": {"message": ..., "type": ...}} as OpenAI sends it.
std::string ErrorBody(const std::string& message, const char* type) {
  return json::Dump(Obj({{"error", Obj({{"message", Str(message)},
                                        {"type", Str(type)}})}}));
}

const std::string* StringField(const Value& v, std::string_view key) {
  const Value* f = v.Find(key);
  return f && f->IsString() ? &f->text : nullptr;
}

std::optional<double> NumberField(const Value& v, std::string_view key) {
  const Value* f = v.Find(key);
  if (!f || f->kind != Kind::kNumber) return std::nullopt;
  return f->number;
}

/// Member `key` of message, or "" when absent or not a string.
std::string Field(const Value& message, std::string_view key) {
  const std::string* s = StringField(message, key);
  return s ? *s : std::string();
}

int64_t UnixTime() { return int64_t(std::time(nullptr)); }

/// Member key of an object for editing, or nullptr.
Value* MutableField(Value& object, std::string_view key) {
  for (auto& [name, value] : object.members) {
    if (name == key) return &value;
  }
  return nullptr;
}

}  // namespace

// The request's generation settings.
struct ChatApi::Options {
  bool stream = false;
  bool include_usage = false;
  bool thinking = true;
  int64_t max_tokens = kNoLimit;
  SamplingParams sampling{kDefaultTemperature, kDefaultTopK, kDefaultTopP,
                          kDefaultMinP};
  uint64_t seed = 0;
  std::vector<std::string> stop;
  Value tools;  // the request's tools array (null when none)
};

namespace {

/// Reads the options; "" or the reason the request is refused (fields whose
/// meaning would silently change are errors, ARCHITECTURE 4.7).
template <class Options>
std::string ReadOptions(const Value& req, Options* o) {
  if (const Value* n = req.Find("n"); n && n->kind == Kind::kNumber &&
                                      n->number != 1) {
    return "n > 1 is not supported";
  }
  if (const Value* lp = req.Find("logprobs"); lp && lp->IsBool() && lp->boolean) {
    return "logprobs is not supported";
  }
  if (const Value* rf = req.Find("response_format"); rf && rf->IsObject()) {
    const std::string* type = StringField(*rf, "type");
    if (!type || *type != "text") return "response_format is not supported";
  }
  for (const char* penalty : {"presence_penalty", "frequency_penalty"}) {
    if (auto p = NumberField(req, penalty); p && *p != 0.0) {
      return std::string(penalty) + " is not supported";
    }
  }
  if (const Value* s = req.Find("stream"); s && s->IsBool()) o->stream = s->boolean;
  if (const Value* so = req.Find("stream_options"); so && so->IsObject()) {
    if (const Value* u = so->Find("include_usage"); u && u->IsBool()) {
      o->include_usage = u->boolean;
    }
  }
  if (const Value* kw = req.Find("chat_template_kwargs"); kw && kw->IsObject()) {
    if (const Value* t = kw->Find("enable_thinking"); t && t->IsBool()) {
      o->thinking = t->boolean;
    }
  }
  for (const char* key : {"max_tokens", "max_completion_tokens"}) {
    if (auto m = NumberField(req, key); m && *m > 0) o->max_tokens = int64_t(*m);
  }
  if (auto t = NumberField(req, "temperature")) o->sampling.temperature = float(*t);
  if (auto k = NumberField(req, "top_k")) o->sampling.top_k = int32_t(*k);
  if (auto p = NumberField(req, "top_p")) o->sampling.top_p = float(*p);
  if (auto p = NumberField(req, "min_p")) o->sampling.min_p = float(*p);
  if (auto s = NumberField(req, "seed")) {
    o->seed = uint64_t(int64_t(*s));
  } else {
    o->seed = uint64_t(
        std::chrono::steady_clock::now().time_since_epoch().count());
  }
  if (const Value* stop = req.Find("stop")) {
    if (stop->IsString() && !stop->text.empty()) o->stop.push_back(stop->text);
    if (stop->IsArray()) {
      for (const Value& s : stop->items) {
        if (s.IsString() && !s.text.empty()) o->stop.push_back(s.text);
      }
    }
  }
  if (const Value* tools = req.Find("tools"); tools && tools->IsArray()) {
    o->tools = *tools;
  }
  return "";
}

/// Bytes at the end of text that could begin one of markers (held back from
/// a stream until the next token decides).
size_t PartialMarkerTail(std::string_view text,
                         std::span<const std::string_view> markers) {
  size_t hold = 0;
  for (std::string_view m : markers) {
    if (m.empty()) continue;
    for (size_t k = std::min(m.size() - 1, text.size()); k > hold; --k) {
      if (text.substr(text.size() - k) == m.substr(0, k)) {
        hold = k;
        break;
      }
    }
  }
  return hold;
}

/// Streams the parts of message's reasoning_content and content beyond what
/// was sent, when they extend it (a field that changed earlier text waits
/// for the final message).
class DeltaTracker {
 public:
  /// The delta object for message (empty members when nothing new).
  Value Next(const Value& message) {
    Value delta = Obj({});
    Add(message, "reasoning_content", &sent_reasoning_, &delta);
    Add(message, "content", &sent_content_, &delta);
    return delta;
  }

 private:
  static void Add(const Value& message, const char* key, std::string* sent,
                  Value* delta) {
    const std::string now = Field(message, key);
    if (now.size() <= sent->size() || !text::StartsWith(now, *sent)) return;
    delta->members.emplace_back(key, Str(now.substr(sent->size())));
    *sent = now;
  }

  std::string sent_reasoning_;
  std::string sent_content_;
};

}  // namespace

ChatApi::ChatApi(engine::Engine& engine, std::string model_id,
                 int64_t max_context)
    : engine_(engine), model_id_(std::move(model_id)), max_context_(max_context) {
  const engine::Tokenizer& tok = engine_.tokenizer();
  if (tok.eos() >= 0) stop_ids_.push_back(tok.eos());
  for (std::string_view special : kEndTokens) {
    const std::vector<int32_t> ids = tok.Encode(special);
    if (ids.size() == 1) stop_ids_.push_back(ids[0]);
  }
}

void ChatApi::Handle(const http::Request& request, http::Responder& out) {
  if (request.path == "/health") {
    out.Send(200, kJson, R"({"status": "ok"})");
  } else if (request.path == "/v1/models" || request.path == "/models") {
    const Value models = Obj(
        {{"object", Str("list")},
         {"data", Arr({Obj({{"id", Str(model_id_)},
                            {"object", Str("model")},
                            {"created", Int(UnixTime())},
                            {"owned_by", Str("odana")}})})}});
    out.Send(200, kJson, json::Dump(models));
  } else if (request.path == "/v1/chat/completions" ||
             request.path == "/chat/completions") {
    if (request.method != "POST") {
      out.Send(405, kJson, ErrorBody("use POST", "invalid_request_error"));
      return;
    }
    Chat(request.body, out);
  } else {
    out.Send(404, kJson,
             ErrorBody("no route " + request.path, "invalid_request_error"));
  }
}

bool ChatApi::Prefill(const std::vector<int32_t>& prompt) {
  // Reuse the consumed tokens when they are a strict prefix of the prompt
  // (the next chat turn); DeltaNet states cannot be rewound, so anything
  // else starts again at position 0 (which resets them).
  size_t start = 0;
  if (consumed_.size() < prompt.size() &&
      std::equal(consumed_.begin(), consumed_.end(), prompt.begin())) {
    start = consumed_.size();
  }
  const std::span<const int32_t> rest(prompt.data() + start,
                                      prompt.size() - start);
  if (engine_.Forward(rest, int32_t(start)) < 0) {
    consumed_.clear();
    return false;
  }
  consumed_ = prompt;
  return true;
}

void ChatApi::Chat(const std::string& body, http::Responder& out) {
  const auto bad = [&](const std::string& why) {
    out.Send(400, kJson, ErrorBody(why, "invalid_request_error"));
  };
  std::string error;
  std::optional<Value> req = json::Parse(body, &error);
  if (!req || !req->IsObject()) return bad("invalid JSON: " + error);
  Options opt;
  if (std::string why = ReadOptions(*req, &opt); !why.empty()) return bad(why);

  // Render with the template's own switch for thinking.
  Value render = *req;
  render.members.emplace_back("enable_thinking", [&] {
    Value b;
    b.kind = Kind::kBool;
    b.boolean = opt.thinking;
    return b;
  }());
  std::optional<std::string> prompt_text = RenderQwen35(render, &error);
  if (!prompt_text) return bad(error);
  const std::vector<int32_t> prompt = engine_.tokenizer().Encode(*prompt_text);
  if (prompt.empty()) return bad("empty prompt");
  if (int64_t(prompt.size()) >= max_context_) {
    return bad("prompt of " + std::to_string(prompt.size()) +
               " tokens does not fit the context of " +
               std::to_string(max_context_));
  }
  const int64_t budget =
      std::min(opt.max_tokens, max_context_ - int64_t(prompt.size()));

  const std::string id = "chatcmpl-" + std::to_string(++request_count_);
  const int64_t created = UnixTime();
  const auto chunk = [&](Value delta, Value finish) {
    return Obj({{"id", Str(id)},
                {"object", Str("chat.completion.chunk")},
                {"created", Int(created)},
                {"model", Str(model_id_)},
                {"choices", Arr({Obj({{"index", Int(0)},
                                      {"delta", std::move(delta)},
                                      {"finish_reason", std::move(finish)}})})}});
  };

  if (!Prefill(prompt)) {
    out.Send(500, kJson, ErrorBody("forward failed", "server_error"));
    return;
  }
  if (opt.stream) {
    out.BeginStream();
    out.Event(json::Dump(chunk(Obj({{"role", Str("assistant")},
                                    {"content", Str("")}}),
                               Null())));
  }

  // Generation loop: sample, check stops, feed the token back.
  Sampler sampler(opt.seed);
  DeltaTracker tracker;
  std::string raw;  // the reply's bytes as generated
  int64_t generated = 0;
  std::string finish = "length";
  std::vector<std::string_view> markers = {kThinkEnd, kToolCall};
  for (const std::string& s : opt.stop) markers.push_back(s);
  const auto logits = [&] { return engine_.Logits(); };
  while (generated < budget) {
    const int32_t token = sampler.Sample(logits(), opt.sampling);
    if (std::ranges::find(stop_ids_, token) != stop_ids_.end()) {
      finish = "stop";
      break;
    }
    ++generated;
    raw += engine_.tokenizer().Decode(token);
    bool stopped = false;
    for (const std::string& s : opt.stop) {
      if (const size_t at = raw.find(s); at != std::string::npos) {
        raw.resize(at);
        stopped = true;
      }
    }
    if (stopped) {
      finish = "stop";
      break;
    }
    if (opt.stream && out.alive()) {
      std::string_view visible(raw.data(), text::CompleteUtf8Prefix(raw));
      visible.remove_suffix(PartialMarkerTail(visible, markers));
      if (const size_t at = visible.find(kToolCall); at != std::string::npos) {
        visible = visible.substr(0, at);
      }
      const Value partial = ParseQwen35Reply(
          text::ReplaceInvalidUtf8(visible), opt.tools, opt.thinking);
      Value delta = tracker.Next(partial);
      if (!delta.members.empty()) out.Event(json::Dump(chunk(std::move(delta), Null())));
    }
    if (generated == budget) break;  // not fed: its logits are not needed
    if (engine_.Step(token, int32_t(consumed_.size())) < 0) {
      finish = "error";
      break;
    }
    consumed_.push_back(token);
  }

  Value message =
      ParseQwen35Reply(text::ReplaceInvalidUtf8(raw), opt.tools, opt.thinking);
  if (const Value* calls = message.Find("tool_calls"); calls && calls->IsArray()) {
    finish = "tool_calls";
  }
  const Value usage =
      Obj({{"prompt_tokens", Int(int64_t(prompt.size()))},
           {"completion_tokens", Int(generated)},
           {"total_tokens", Int(int64_t(prompt.size()) + generated)}});

  if (!opt.stream) {
    message.members.emplace(message.members.begin(), "role", Str("assistant"));
    if (Value* calls = MutableField(message, "tool_calls")) {
      for (size_t i = 0; i < calls->items.size(); ++i) {
        calls->items[i].members.emplace(calls->items[i].members.begin(), "id",
                                        Str("call_" + std::to_string(i)));
      }
    }
    const Value reply =
        Obj({{"id", Str(id)},
             {"object", Str("chat.completion")},
             {"created", Int(created)},
             {"model", Str(model_id_)},
             {"choices", Arr({Obj({{"index", Int(0)},
                                   {"message", std::move(message)},
                                   {"finish_reason", Str(finish)}})})},
             {"usage", usage}});
    out.Send(200, kJson, json::Dump(reply));
    return;
  }

  // Stream tail: what the final parse adds, the tool calls, the finish.
  Value delta = tracker.Next(message);
  if (const Value* calls = message.Find("tool_calls"); calls && calls->IsArray()) {
    Value streamed = Arr({});
    for (size_t i = 0; i < calls->items.size(); ++i) {
      Value call = calls->items[i];
      call.members.emplace(call.members.begin(), "id",
                           Str("call_" + std::to_string(i)));
      call.members.emplace(call.members.begin(), "index", Int(int64_t(i)));
      streamed.items.push_back(std::move(call));
    }
    delta.members.emplace_back("tool_calls", std::move(streamed));
  }
  if (!delta.members.empty()) out.Event(json::Dump(chunk(std::move(delta), Null())));
  out.Event(json::Dump(chunk(Obj({}), Str(finish))));
  if (opt.include_usage) {
    out.Event(json::Dump(Obj({{"id", Str(id)},
                              {"object", Str("chat.completion.chunk")},
                              {"created", Int(created)},
                              {"model", Str(model_id_)},
                              {"choices", Arr({})},
                              {"usage", usage}})));
  }
  out.Event("[DONE]");
  out.EndStream();
}

}  // namespace odana::server
