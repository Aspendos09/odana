// OpenAI-compatible chat API (see chat_api.h). The top level reads as a
// recipe: validate -> render -> tokenize -> prefill -> sample loop -> reply.

#include "server/chat_api.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <ctime>
#include <optional>
#include <span>

#include "base/bytes.h"
#include "engine/image_file.h"
#include "server/anthropic_api.h"
#include "server/chat_template.h"
#include "server/decode_controller.h"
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
// End-of-turn specials per architecture (stop when generated).
constexpr std::string_view kQwenEndTokens[] = {"<|im_end|>", "<|endoftext|>"};
constexpr std::string_view kInklingEndTokens[] = {
    "<|content_model_end_sampling|>"};
constexpr size_t kMaxRollingCheckpoints = 3;
// Parking (ARCHITECTURE 4.7.2): a prompt that keeps at least 1/2 of the
// current sequence continues it (no parking); sequences under 256 tokens
// are not parked (re-prefilling them takes < ~0.5 s even on Inkling at
// ~600 tok/s).
constexpr size_t kContinuationShare = 2;
constexpr size_t kMinParkTokens = 256;
// Prompt tokens fed between two looks at the client's connection (a few
// seconds on the owner's GPU); a multiple of the engine's batch, so the
// batches stay the same as in one go.
constexpr size_t kAbortCheckTokens = 2048;
// Sequences parked at once: an agent's main session, a few subagents and a
// title or summary request. Their memory is bounded by SetParkLimit.
constexpr size_t kMaxParked = 4;
// Resume points kept per set-aside chat: its last request and the one before,
// since the last one may be a background summary (the chat plus a question that
// its next turn does not contain).
constexpr size_t kKeptCheckpoints = 2;
// Rows written to disk per step (ARCHITECTURE 4.7.4): ~18 MB, some tens of
// ms, the longest a new request waits for an idle save.
constexpr int64_t kDiskChunkRows = 1024;
// Tokens of text logged on each side of a divergence point (enough to see
// what changed, short enough for one log line).
constexpr size_t kLogContextTokens = 24;
// Encoded images kept between requests (for prefix reuse). One image is up
// to kMaxImageTokens x hidden floats (~10 MB for a 4B model), so 16 bound the
// cache near 160 MB; a request with more images keeps all of its own.
constexpr size_t kMaxCachedImages = 16;
// Cross-compaction tool-loop tracking: remember the last 64 non-mutating
// assistant tool-call turns for up to 8 active agent sessions.
constexpr size_t kMaxTrackedSessions = 8;
constexpr size_t kMaxSessionToolTurns = 64;
constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

void HashText(uint64_t& h, std::string_view s) {
  for (unsigned char c : s) h = (h ^ c) * kFnvPrime;
  h = (h ^ 0xffu) * kFnvPrime;
}

bool MsgContains(const Value& msg, std::string_view needle) {
  const Value* content = msg.Find("content");
  if (!content) return false;
  if (content->IsString()) {
    return content->text.find(needle) != std::string::npos;
  }
  if (content->IsArray()) {
    for (const Value& part : content->items) {
      if (part.IsString() && part.text.find(needle) != std::string::npos) {
        return true;
      }
      if (part.IsObject()) {
        if (const Value* t = part.Find("text");
            t && t->IsString() && t->text.find(needle) != std::string::npos) {
          return true;
        }
      }
    }
  }
  return false;
}

bool IsCheckpointMsg(const Value& msg) {
  const Value* role = msg.Find("role");
  if (!role || !role->IsString() || role->text != "user") return false;
  return MsgContains(msg, "## Work State") && MsgContains(msg, "## Next Move");
}

bool IsCompactionRequest(const Value& req) {
  const Value* msgs = req.Find("messages");
  if (!msgs || !msgs->IsArray()) return false;
  for (const Value& msg : msgs->items) {
    if (!msg.IsObject()) continue;
    const Value* role = msg.Find("role");
    if (!role || !role->IsString()) continue;
    if (role->text == "system" &&
        (MsgContains(msg, "compacting a session") ||
         MsgContains(msg, "## Work State"))) {
      return true;
    }
    if (role->text == "user" &&
        (MsgContains(msg, "MUST summarize the conversation") ||
         MsgContains(msg, "Update the existing checkpoint"))) {
      return true;
    }
  }
  return false;
}

bool HasCompactionCheckpoint(const Value* msgs) {
  if (!msgs || !msgs->IsArray()) return false;
  for (const Value& msg : msgs->items) {
    if (msg.IsObject() && IsCheckpointMsg(msg)) return true;
  }
  return false;
}

uint64_t CompactionCheckpointHash(const Value* msgs) {
  if (!msgs || !msgs->IsArray()) return 0;
  uint64_t last_hash = 0;
  for (const Value& msg : msgs->items) {
    if (!msg.IsObject() || !IsCheckpointMsg(msg)) continue;
    uint64_t h = kFnvOffset;
    if (const Value* c = msg.Find("content")) {
      if (c->IsString()) HashText(h, c->text);
      else HashText(h, json::DumpCompact(*c));
    }
    last_hash = h;
  }
  return last_hash;
}

bool HasAssistantToolCalls(const Value& msgs) {
  if (!msgs.IsArray()) return false;
  for (const Value& msg : msgs.items) {
    if (!msg.IsObject()) continue;
    const Value* role = msg.Find("role");
    const Value* tcs = msg.Find("tool_calls");
    if (role && role->IsString() && role->text == "assistant" && tcs &&
        tcs->IsArray() && !tcs->items.empty()) {
      return true;
    }
  }
  return false;
}

bool HasMutatingCall(const Value& calls) {
  if (!calls.IsArray()) return false;
  for (const Value& call : calls.items) {
    if (!call.IsObject()) continue;
    const Value* fn = call.Find("function");
    if (!fn || !fn->IsObject()) fn = &call;
    const Value* name = fn->Find("name");
    if (name && name->IsString() && IsMutatingToolName(name->text)) {
      return true;
    }
  }
  return false;
}

uint64_t SessionKey(const Value& req) {
  uint64_t h = kFnvOffset;
  if (const Value* msgs = req.Find("messages"); msgs && msgs->IsArray()) {
    for (const Value& msg : msgs->items) {
      if (!msg.IsObject()) continue;
      const Value* role = msg.Find("role");
      if (!role || !role->IsString() || role->text != "system") continue;
      if (const Value* c = msg.Find("content")) {
        if (c->IsString()) HashText(h, c->text);
        else HashText(h, json::DumpCompact(*c));
      }
    }
  }
  if (const Value* tools = req.Find("tools"); tools && tools->IsArray()) {
    for (const Value& tool : tools->items) {
      if (!tool.IsObject()) continue;
      const Value* fn = tool.Find("function");
      if (!fn || !fn->IsObject()) fn = &tool;
      if (const Value* name = fn->Find("name"); name && name->IsString()) {
        HashText(h, name->text);
      }
    }
  }
  return h;
}

std::pair<uint64_t, uint64_t> NonCheckpointUserHashes(const Value* msgs) {
  if (!msgs || !msgs->IsArray()) return {0, 0};
  uint64_t first = 0;
  uint64_t last = 0;
  for (const Value& msg : msgs->items) {
    if (!msg.IsObject()) continue;
    const Value* role = msg.Find("role");
    if (!role || !role->IsString() || role->text != "user") continue;
    if (IsCheckpointMsg(msg) ||
        MsgContains(msg, "hit the output token limit")) {
      continue;
    }
    if (const Value* c = msg.Find("content")) {
      uint64_t h = kFnvOffset;
      if (c->IsString()) HashText(h, c->text);
      else HashText(h, json::DumpCompact(*c));
      if (first == 0) first = h;
      last = h;
    }
  }
  return {first, last};
}

size_t ComputeMaskWatermark(const Value& msgs, size_t keep_recent) {
  if (!msgs.IsArray()) return 0;
  if (keep_recent == 0) return msgs.items.size();
  size_t seen = 0;
  for (size_t i = msgs.items.size(); i > 0; --i) {
    const Value& msg = msgs.items[i - 1];
    if (!msg.IsObject()) continue;
    const Value* role = msg.Find("role");
    if (role && role->IsString() && role->text == "tool") {
      ++seen;
      if (seen >= keep_recent) return i - 1;
    }
  }
  return 0;
}

// Replies are UTF-8; without the charset some clients (PowerShell, older
// HTTP libraries) read them as Latin-1.
constexpr std::string_view kJson = "application/json; charset=utf-8";
// Prometheus text exposition format, version 0.0.4 (what scrapers expect).
constexpr std::string_view kPrometheusText =
    "text/plain; version=0.0.4; charset=utf-8";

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
  return json::Dump(
      Obj({{"error", Obj({{"message", Str(message)}, {"type", Str(type)}})}}));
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
  if (const Value* n = req.Find("n");
      n && n->kind == Kind::kNumber && n->number != 1) {
    return "n > 1 is not supported";
  }
  if (const Value* lp = req.Find("logprobs");
      lp && lp->IsBool() && lp->boolean) {
    return "logprobs is not supported";
  }
  if (const Value* rf = req.Find("response_format"); rf && rf->IsObject()) {
    const std::string* type = StringField(*rf, "type");
    if (!type || *type != "text") return "response_format is not supported";
  }
  if (const Value* s = req.Find("stream"); s && s->IsBool())
    o->stream = s->boolean;
  if (const Value* so = req.Find("stream_options"); so && so->IsObject()) {
    if (const Value* u = so->Find("include_usage"); u && u->IsBool()) {
      o->include_usage = u->boolean;
    }
  }
  if (const Value* kw = req.Find("chat_template_kwargs");
      kw && kw->IsObject()) {
    if (const Value* t = kw->Find("enable_thinking"); t && t->IsBool()) {
      o->thinking = t->boolean;
    }
  }
  for (const char* key : {"max_tokens", "max_completion_tokens"}) {
    if (auto m = NumberField(req, key); m && *m > 0)
      o->max_tokens = int64_t(*m);
  }
  if (auto t = NumberField(req, "temperature"))
    o->sampling.temperature = float(*t);
  if (auto k = NumberField(req, "top_k")) o->sampling.top_k = int32_t(*k);
  if (auto p = NumberField(req, "top_p")) o->sampling.top_p = float(*p);
  if (auto p = NumberField(req, "min_p")) o->sampling.min_p = float(*p);
  if (auto r = NumberField(req, "repeat_penalty"))
    o->sampling.repeat_penalty = float(*r);
  if (auto f = NumberField(req, "frequency_penalty"))
    o->sampling.frequency_penalty = float(*f);
  if (auto p = NumberField(req, "presence_penalty"))
    o->sampling.presence_penalty = float(*p);
  if (auto n = NumberField(req, "repeat_last_n"))
    o->sampling.repeat_last_n = int32_t(*n);
  if (auto s = NumberField(req, "seed")) {
    o->seed = uint64_t(int64_t(*s));
  } else {
    o->seed =
        uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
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
    : engine_(engine),
      model_id_(std::move(model_id)),
      max_context_(max_context),
      is_inkling_(engine.architecture() == "inkling2_loop"),
      default_sampling_{kDefaultTemperature, kDefaultTopK, kDefaultTopP,
                        kDefaultMinP} {
  const engine::Tokenizer& tok = engine_.tokenizer();
  if (tok.eos() >= 0) stop_ids_.push_back(tok.eos());
  const auto add_stops = [&](std::span<const std::string_view> specials) {
    for (std::string_view special : specials) {
      const std::vector<int32_t> ids = tok.Encode(special);
      if (ids.size() == 1) stop_ids_.push_back(ids[0]);
    }
  };
  if (is_inkling_) {
    add_stops(kInklingEndTokens);
  } else {
    add_stops(kQwenEndTokens);
  }
}

ServerGauges ChatApi::Gauges() const {
  ServerGauges g;
  g.context_tokens = int64_t(consumed_.size());
  g.parked_sequences = int64_t(parked_.size());
  for (const Parked& p : parked_) g.parked_tokens += int64_t(p.tokens.size());
  g.context_max = max_context_;
  if (store_) {
    g.disk_chats = int64_t(store_->chats());
    g.disk_bytes = int64_t(store_->TotalBytes());
  }
  size_t bytes = sticky_cp_.state.size();
  for (const Checkpoint& cp : rolling_cps_) bytes += cp.state.size();
  for (const Parked& p : parked_) bytes += p.Bytes();
  for (const auto& [id, image] : images_) {
    bytes += image.rows.size() * sizeof(float) + image.file.size();
  }
  g.cache_host_bytes = int64_t(bytes);
  g.uptime_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started_)
          .count();
  return g;
}

void ChatApi::Handle(const http::Request& request, http::Responder& out) {
  if (request.path == "/health") {
    out.Send(200, kJson, R"({"status": "ok"})");
  } else if (request.path == "/v1/models" || request.path == "/models") {
    const Value models =
        Obj({{"object", Str("list")},
             {"data", Arr({Obj({{"id", Str(model_id_)},
                                {"object", Str("model")},
                                {"created", Int(UnixTime())},
                                {"owned_by", Str("odana")}})})}});
    out.Send(200, kJson, json::Dump(models));
  } else if (request.path == "/metrics") {
    out.Send(200, kPrometheusText, metrics_.Prometheus(Gauges()));
  } else if (request.path == "/v1/chat/completions" ||
             request.path == "/chat/completions") {
    if (request.method != "POST") {
      out.Send(405, kJson, ErrorBody("use POST", "invalid_request_error"));
      return;
    }
    Chat(request.body, out);
  } else if (request.path == "/v1/messages" ||
             request.path == "/v1/messages/count_tokens") {
    if (request.method != "POST") {
      out.Send(405, kJson, AnthropicError("use POST", "invalid_request_error"));
      return;
    }
    if (request.path == "/v1/messages") {
      Messages(request.body, out);
    } else {
      CountTokens(request.body, out);
    }
  } else {
    out.Send(404, kJson,
             ErrorBody("no route " + request.path, "invalid_request_error"));
  }
}

namespace {

/// Bytes of standard base64 text (padding optional); false on other chars.
bool Base64Decode(std::string_view text, std::vector<uint8_t>* out) {
  uint32_t acc = 0;
  int bits = 0;
  for (const char c : text) {
    int v = -1;
    if (c >= 'A' && c <= 'Z') v = c - 'A';
    if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
    if (c >= '0' && c <= '9') v = c - '0' + 52;
    if (c == '+') v = 62;
    if (c == '/') v = 63;
    if (c == '=') break;
    if (v < 0) return false;
    acc = (acc << 6) | uint32_t(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out->push_back(uint8_t(acc >> bits));
    }
  }
  return true;
}

// Pseudo ids are -1 - (hash & mask): negative, apart from token ids, and
// within int32.
constexpr uint32_t kImageIdMask = 0x3fffffffu;

// Image token budget, as the CLI (native/cli.cpp).
constexpr int64_t kMinImageTokens = 64;
constexpr int64_t kMaxImageTokens = 1024;

}  // namespace

std::string ChatApi::AddImage(const std::string& url, int32_t* id) {
  const size_t comma = url.find(',');
  if (url.rfind("data:", 0) != 0 || comma == std::string::npos ||
      url.substr(0, comma).find(";base64") == std::string::npos) {
    return "image_url must be a data: URL with base64 (PNG, JPEG, or PPM)";
  }
  std::vector<uint8_t> file;
  if (!Base64Decode(std::string_view(url).substr(comma + 1), &file)) {
    return "image_url: bad base64";
  }
  uint32_t hash = 2166136261u;  // FNV-1a: distinct images, distinct ids
  for (const uint8_t b : file) hash = (hash ^ b) * 16777619u;
  *id = -1 - int32_t(hash & kImageIdMask);
  // A different image under the same id (a hash collision) moves on to the
  // next id; the same bytes reuse the encoding.
  for (auto it = images_.find(*id); it != images_.end();
       it = images_.find(*id)) {
    if (it->second.file == file) return "";
    *id = *id == -1 - int32_t(kImageIdMask) ? -1 : *id - 1;
  }
  const ScopedMs timed(&phase_.image_ms);  // decode + encode (cache hits: 0)
  vision::ImageSize size;
  std::vector<uint8_t> rgb;
  if (!engine::DecodeImageFile({file.data(), file.size()}, &size, &rgb)) {
    return "cannot read the image (PNG, JPEG, or PPM)";
  }
  const auto& c = vision_->config();
  const int64_t px = c.factor() * c.factor();
  const int64_t tokens =
      vision_->ImageTokens(size, kMinImageTokens * px, kMaxImageTokens * px);
  if (tokens <= 0) return "image too large or empty";
  Image image;
  image.rows.resize(size_t(tokens * c.projection));
  if (vision_->EncodeImage({rgb.data(), rgb.size()}, size, kMinImageTokens * px,
                           kMaxImageTokens * px,
                           {image.rows.data(), image.rows.size()}) < 0) {
    return "image encoding failed";
  }
  image.grid = vision_->last_grid();
  image.file = std::move(file);
  images_[*id] = std::move(image);
  image_order_.push_back(*id);
  return "";
}

void ChatApi::ForgetImage(int32_t id) {
  const auto holds = [id](const std::vector<int32_t>& tokens) {
    return std::find(tokens.begin(), tokens.end(), id) != tokens.end();
  };
  if (holds(consumed_)) consumed_.clear();
  std::erase_if(parked_, [&](const Parked& p) { return holds(p.tokens); });
  if (holds(sticky_cp_.tokens)) sticky_cp_ = Checkpoint{};
  std::erase_if(rolling_cps_,
                [&](const Checkpoint& cp) { return holds(cp.tokens); });
}

void ChatApi::EvictImages(const std::vector<int32_t>& keep) {
  for (size_t i = 0;
       images_.size() > kMaxCachedImages && i < image_order_.size();) {
    const int32_t id = image_order_[i];
    if (std::find(keep.begin(), keep.end(), id) != keep.end()) {
      ++i;
      continue;
    }
    images_.erase(id);
    ForgetImage(id);
    image_order_.erase(image_order_.begin() + ptrdiff_t(i));
  }
}

size_t ChatApi::PrefixTokens(const std::string& text, size_t bytes,
                             const std::vector<int32_t>& prompt) const {
  if (bytes == 0 || bytes > text.size()) return 0;
  const std::vector<int32_t> head =
      engine_.tokenizer().Encode(std::string_view(text).substr(0, bytes));
  size_t n = 0;
  while (n < head.size() && n < prompt.size() && head[n] == prompt[n]) ++n;
  return n;
}

int32_t ChatApi::FeedRange(const std::vector<int32_t>& prompt, size_t start,
                           size_t end) {
  int32_t next = -1;
  for (size_t at = start; at < end;) {
    size_t stop = at;
    if (prompt[at] >= 0) {
      while (stop < end && prompt[stop] >= 0) ++stop;
      next = engine_.Forward({prompt.data() + at, stop - at}, int32_t(at));
    } else {
      const int32_t id = prompt[at];
      while (stop < end && prompt[stop] == id) ++stop;
      const auto found = images_.find(id);
      const size_t n = found == images_.end()
                           ? 0
                           : size_t(found->second.grid.width) *
                                 size_t(found->second.grid.height);
      // A run must be a whole image (cache points never split one).
      if (n == 0 || stop - at != n || (at > 0 && prompt[at - 1] == id)) {
        return -1;
      }
      const Image& img = found->second;
      std::vector<int32_t> positions;
      positions.reserve(3 * n);
      for (int32_t y = 0; y < img.grid.height; ++y) {
        for (int32_t x = 0; x < img.grid.width; ++x) {
          positions.insert(positions.end(), {0, y, x});
        }
      }
      const models::EmbeddingInput input{
          {img.rows.data(), img.rows.size()},
          int64_t(n),
          {positions.data(), positions.size()},
          std::max(img.grid.width, img.grid.height)};
      next = engine_.ForwardEmbeddings(input, int32_t(at));
    }
    if (next < 0) return -1;
    at = stop;
  }
  return next;
}

bool ChatApi::SaveCheckpoint(std::vector<int32_t> tokens, Checkpoint* out) {
  const ScopedMs timed(&phase_.ckpt_ms);
  const int64_t bytes = engine_.StateBytes();
  if (bytes < 0) return false;
  out->state.resize(size_t(bytes));
  if (bytes > 0 && !engine_.SaveState(out->state)) {
    out->tokens.clear();
    out->state.clear();
    return false;
  }
  out->tokens = std::move(tokens);
  return true;
}

bool ChatApi::CheckpointUsable(const Checkpoint& cp,
                               const std::vector<int32_t>& prompt) const {
  const size_t n = cp.tokens.size();
  // Its tokens must start the prompt, and the attention KV rows [0, n) must
  // still hold them: checkpoints keep only recurrent and sliding states, and
  // another request may have rewritten those rows since (ARCHITECTURE 4.7).
  return n > 0 && n < prompt.size() && n <= consumed_.size() &&
         std::equal(cp.tokens.begin(), cp.tokens.end(), prompt.begin()) &&
         std::equal(cp.tokens.begin(), cp.tokens.end(), consumed_.begin());
}

void ChatApi::SaveRolling(const std::vector<int32_t>& prompt, size_t end) {
  const std::vector<int32_t> tokens(prompt.begin(),
                                    prompt.begin() + ptrdiff_t(end));
  for (const Checkpoint& cp : rolling_cps_) {
    if (cp.tokens == tokens) return;  // already cached at this sequence
  }
  Checkpoint cp;
  if (!SaveCheckpoint(tokens, &cp)) return;
  if (rolling_cps_.size() >= kMaxRollingCheckpoints) {
    rolling_cps_.erase(rolling_cps_.begin());
  }
  rolling_cps_.push_back(std::move(cp));
}

namespace {

/// Length of the common prefix of a and b (tokens).
size_t SharedPrefix(const std::vector<int32_t>& a,
                    const std::vector<int32_t>& b) {
  return size_t(
      std::mismatch(a.begin(),
                    a.begin() + ptrdiff_t(std::min(a.size(), b.size())),
                    b.begin())
          .first -
      a.begin());
}

}  // namespace

bool ChatApi::ShouldPark(size_t current_tokens, size_t shared_tokens) {
  // The next prompt continues this sequence (a later turn of the same chat):
  // its own rows are rewritten by its own continuation, nothing to keep.
  if (shared_tokens * kContinuationShare >= current_tokens) return false;
  // Too short to be worth a copy: prefilling it again costs well under a
  // second.
  return current_tokens >= kMinParkTokens;
}

namespace {

/// Writes one log line to stdout and flushes it (llama-swap shows the
/// upstream's output as it comes).
void LogLine(const char* format, ...) __attribute__((format(printf, 1, 2)));
void LogLine(const char* format, ...) {
  va_list args;
  va_start(args, format);
  std::vfprintf(stdout, format, args);
  va_end(args);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

/// Milliseconds since `start`.
int64_t MsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - start)
      .count();
}

/// Bytes as MB for log lines.
double Mb(size_t bytes) { return double(bytes) / (1024.0 * 1024.0); }

}  // namespace

size_t ChatApi::Parked::Bytes() const {
  size_t bytes = live_state.size();
  for (const Checkpoint& cp : checkpoints) bytes += cp.state.size();
  for (const Rows& part : rows) bytes += part.bytes.size();
  return bytes;
}

bool ChatApi::SaveParkedRows(Parked& parked, size_t first, size_t end) {
  if (end <= first) return true;
  const ScopedMs timed(&phase_.park_ms);
  const int64_t row_bytes = engine_.KvRowBytes();
  uint64_t total_bytes = 0;
  if (row_bytes <= 0 ||
      !CheckedMul(uint64_t(end - first), uint64_t(row_bytes), &total_bytes)) {
    return false;
  }
  Parked::Rows part;
  part.first = int64_t(first);
  part.count = int64_t(end - first);
  part.bytes.resize(size_t(total_bytes));
  if (!engine_.SaveKvRows(part.first, part.count, part.bytes)) return false;
  parked.rows.push_back(std::move(part));
  return true;
}

void ChatApi::ParkCurrent(size_t start) {
  if (park_limit_bytes_ == 0 && !store_) return;
  Parked parked;
  parked.tokens = consumed_;
  parked.lo = start;
  parked.last_used = consumed_at_;
  // Its history checkpoints go along: side requests may push them out of
  // rolling_cps_ (kMaxRollingCheckpoints).
  for (const Checkpoint* cp : CurrentCheckpoints()) {
    parked.checkpoints.push_back(*cp);
  }
  parked.live_state = std::move(live_state_);
  live_state_.clear();
  const auto t0 = std::chrono::steady_clock::now();
  if (!SaveParkedRows(parked, start, consumed_.size())) {
    LogLine("park failed tokens=%zu", consumed_.size());
    return;
  }
  metrics_.RecordPark();
  LogLine("park tokens=%zu rows=%zu..%zu mb=%.1f ms=%lld", consumed_.size(),
          start, consumed_.size(),
          Mb(parked.rows.empty() ? 0 : parked.rows.back().bytes.size()),
          (long long)MsSince(t0));
  // An older turn of the same chat is contained in this one.
  std::erase_if(parked_, [&](const Parked& old) {
    return old.tokens.size() <= consumed_.size() &&
           std::equal(old.tokens.begin(), old.tokens.end(), consumed_.begin());
  });
  parked_.push_back(std::move(parked));
  const auto total = [&] {
    size_t bytes = 0;
    for (const Parked& p : parked_) bytes += p.Bytes();
    return bytes;
  };
  while (!parked_.empty() &&
         (parked_.size() > kMaxParked || total() > park_limit_bytes_)) {
    LogLine("park drop tokens=%zu mb=%.1f", parked_.front().tokens.size(),
            Mb(parked_.front().Bytes()));
    SaveParked(parked_.front());
    parked_.erase(parked_.begin());
  }
}

void ChatApi::SaveLiveState(const std::vector<int32_t>& prompt) {
  live_state_.clear();
  if (park_limit_bytes_ == 0 ||
      !ShouldPark(consumed_.size(), SharedPrefix(consumed_, prompt))) {
    return;
  }
  const ScopedMs timed(&phase_.park_ms);
  live_state_.resize(size_t(engine_.StateBytes()));
  if (!engine_.SaveState(live_state_)) live_state_.clear();
}

void ChatApi::ExtendParked(size_t start) {
  // Device rows [0, lo) hold a parked sequence's tokens; those about to be
  // written are saved first. One that cannot be saved is lost.
  std::erase_if(parked_, [&](Parked& p) {
    if (start >= p.lo) return false;
    if (!SaveParkedRows(p, start, p.lo)) return true;
    LogLine("park extend tokens=%zu rows=%zu..%zu", p.tokens.size(), start,
            p.lo);
    p.lo = start;
    return false;
  });
}

void ChatApi::ProtectRows(const std::vector<int32_t>& prompt, size_t start) {
  ExtendParked(start);
  if (start < consumed_.size() &&
      ShouldPark(consumed_.size(), SharedPrefix(consumed_, prompt))) {
    ParkCurrent(start);
  }
}

bool ChatApi::Unpark(const std::vector<int32_t>& prompt) {
  size_t best = 0, best_shared = 0;
  for (size_t i = 0; i < parked_.size(); ++i) {
    const size_t shared = SharedPrefix(parked_[i].tokens, prompt);
    // Only unpark when prompt is a meaningful continuation of the parked
    // sequence (same threshold as ShouldPark), not an unrelated side request
    // that happens to share a few leading tokens.
    if (shared > best_shared &&
        shared * kContinuationShare >= parked_[i].tokens.size()) {
      best = i;
      best_shared = shared;
    }
  }
  if (best_shared <= SharedPrefix(consumed_, prompt)) return false;
  Parked resumed = std::move(parked_[best]);
  parked_.erase(parked_.begin() + ptrdiff_t(best));
  // Restoring rewrites rows from resumed.lo: the others' rows there are saved
  // first, and the current sequence may be parked.
  ExtendParked(resumed.lo);
  if (resumed.lo < consumed_.size() &&
      ShouldPark(consumed_.size(), SharedPrefix(consumed_, prompt))) {
    ParkCurrent(resumed.lo);
  }
  live_state_.clear();  // not the resumed sequence's
  const auto t0 = std::chrono::steady_clock::now();
  size_t restored = 0;
  for (const Parked::Rows& part : resumed.rows) {
    if (!engine_.RestoreKvRows(part.first, part.count, part.bytes)) {
      consumed_.clear();  // rows unknown
      phase_.restore_ms += MsBetween(t0, std::chrono::steady_clock::now());
      LogLine("resume failed tokens=%zu", resumed.tokens.size());
      return true;
    }
    restored += part.bytes.size();
  }
  phase_.restore_ms += MsBetween(t0, std::chrono::steady_clock::now());
  phase_.resumed = true;
  metrics_.RecordResume();
  LogLine("resume tokens=%zu rows=%zu.. mb=%.1f ms=%lld", resumed.tokens.size(),
          resumed.lo, Mb(restored), (long long)MsSince(t0));
  consumed_ = std::move(resumed.tokens);
  consumed_at_ = resumed.last_used;
  for (Checkpoint& cp : resumed.checkpoints) KeepCheckpoint(std::move(cp));
  if (!resumed.live_state.empty() && consumed_.size() < prompt.size() &&
      std::equal(consumed_.begin(), consumed_.end(), prompt.begin())) {
    KeepCheckpoint({consumed_, std::move(resumed.live_state)});
  }
  return true;
}

void ChatApi::KeepCheckpoint(Checkpoint cp) {
  if (std::ranges::find(rolling_cps_, cp.tokens, &Checkpoint::tokens) !=
      rolling_cps_.end()) {
    return;
  }
  if (rolling_cps_.size() >= kMaxRollingCheckpoints) {
    rolling_cps_.erase(rolling_cps_.begin());
  }
  rolling_cps_.push_back(std::move(cp));
}

std::vector<const ChatApi::Checkpoint*> ChatApi::CurrentCheckpoints() const {
  std::vector<const Checkpoint*> out;
  for (const Checkpoint& cp : rolling_cps_) {
    if (cp.tokens.size() <= consumed_.size() &&
        std::equal(cp.tokens.begin(), cp.tokens.end(), consumed_.begin())) {
      out.push_back(&cp);
    }
  }
  std::ranges::sort(out, {},
                    [](const Checkpoint* cp) { return cp->tokens.size(); });
  if (out.size() > kKeptCheckpoints) {
    out.erase(out.begin(), out.end() - ptrdiff_t(kKeptCheckpoints));
  }
  return out;
}

std::string ChatApi::SetDiskCache(const std::string& dir,
                                  uint64_t limit_bytes) {
  const int64_t row_bytes = engine_.KvRowBytes();
  if (row_bytes <= 0) return "this model's state cannot be saved";
  store_.emplace();
  std::string error =
      store_->Open(dir, limit_bytes,
                   ModelKey(engine_.file_bytes(), engine_.backend_info(),
                            row_bytes, engine_.StateBytes()),
                   row_bytes);
  if (!error.empty()) store_.reset();
  return error;
}

ChatApi::SaveResult ChatApi::SaveStep(const Checkpoint& checkpoint,
                                      const Parked* parked,
                                      ChatStore::Time last_used) {
  const std::vector<int32_t>& tokens = checkpoint.tokens;
  // Image runs are pseudo ids of this process: meaningless in another one.
  if (!store_ || !store_writable_ || tokens.size() < kMinParkTokens ||
      std::ranges::any_of(tokens, [](int32_t t) { return t < 0; }) ||
      store_->Contains(tokens)) {
    return SaveResult::kNothing;
  }
  const int64_t first =
      store_->Begin(tokens, checkpoint.state.size(), last_used);
  if (first < 0) return SaveResult::kNothing;
  const int64_t end = int64_t(tokens.size());
  bool ok = false;
  if (first == end) {
    ok = store_->Commit(checkpoint.state, last_used);
    if (ok) {
      LogLine("save tokens=%zu chats=%zu disk_mb=%.1f", tokens.size(),
              store_->chats(), Mb(store_->TotalBytes()));
    }
  } else {
    // One chunk from one place: the device, or one part of the parked rows.
    int64_t stop = std::min(end, first + kDiskChunkRows);
    const Parked::Rows* part = nullptr;
    if (parked != nullptr && first >= int64_t(parked->lo)) {
      for (const Parked::Rows& r : parked->rows) {
        if (first >= r.first && first < r.first + r.count) part = &r;
      }
      if (part == nullptr) return SaveResult::kNothing;
      stop = std::min(stop, part->first + part->count);
    } else if (parked != nullptr) {
      stop = std::min(stop, int64_t(parked->lo));
    }
    const int64_t count = stop - first;
    const int64_t row_bytes = engine_.KvRowBytes();
    uint64_t total_bytes = 0;
    if (row_bytes <= 0 ||
        !CheckedMul(uint64_t(count), uint64_t(row_bytes), &total_bytes)) {
      LogLine("disk cache: invalid row bytes, skipping chunk");
      return SaveResult::kNothing;
    }
    std::vector<uint8_t> rows(static_cast<size_t>(total_bytes));
    const bool read_ok =
        part ? engine_.SliceKvRows(part->bytes, part->count,
                                   first - part->first, count, rows)
             : engine_.SaveKvRows(first, count, rows);
    if (!read_ok) {
      LogLine("disk cache: read/slice failed, skipping chunk");
      return SaveResult::kNothing;
    }
    ok = store_->Append(count, rows);
  }
  if (!ok) {
    store_writable_ = false;
    LogLine("disk cache: saving stopped, write failed (disk full?)");
    return SaveResult::kNothing;
  }
  return SaveResult::kMore;
}

void ChatApi::SaveParked(const Parked& parked) {
  const ScopedMs timed(&phase_.park_ms);
  for (const Checkpoint& cp : parked.checkpoints) {
    while (SaveStep(cp, &parked, parked.last_used) == SaveResult::kMore) {
    }
  }
}

bool ChatApi::IdleStep() {
  // The current chat first: it is the one most likely to come back.
  for (const Checkpoint* cp : CurrentCheckpoints()) {
    if (SaveStep(*cp, nullptr, consumed_at_) == SaveResult::kMore) return true;
  }
  for (size_t i = parked_.size(); i-- > 0;) {
    const Parked& p = parked_[i];
    for (const Checkpoint& cp : p.checkpoints) {
      if (SaveStep(cp, &p, p.last_used) == SaveResult::kMore) return true;
    }
  }
  return false;
}

size_t ChatApi::LoadFromDisk(const std::vector<int32_t>& prompt, size_t start) {
  if (!store_) return start;
  const StoredChat* found = store_->FindPrefix(prompt);
  if (found == nullptr || found->tokens.size() < start + kMinParkTokens) {
    return start;
  }
  // A copy: protecting the current rows may save and evict stored chats.
  const StoredChat chat = *found;
  store_->Touch(chat.id);
  const auto t0 = std::chrono::steady_clock::now();
  const double parked_before = phase_.park_ms;
  Checkpoint cp;
  cp.tokens = chat.tokens;
  if (!store_->ReadState(chat, &cp.state)) {
    LogLine("disk load failed tokens=%zu (state)", chat.tokens.size());
    store_->Remove(chat.id);
    return start;  // nothing was overwritten yet
  }
  // Rows the current sequence shares with the chat are there already.
  const size_t have = SharedPrefix(consumed_, chat.tokens);
  ProtectRows(prompt, have);
  bool ok = true;
  uint64_t bytes = cp.state.size();
  std::vector<uint8_t> rows;
  for (const StoredPart& part : chat.parts) {
    if (part.first + part.count <= int64_t(have)) continue;
    ok = store_->ReadRows(chat, part, &rows) &&
         engine_.RestoreKvRows(part.first, part.count, rows);
    if (!ok) break;
    bytes += rows.size();
  }
  ok = ok && engine_.RestoreState(cp.state, int32_t(cp.tokens.size()));
  // Parking the current sequence has its own timer (park_ms).
  phase_.restore_ms += MsBetween(t0, std::chrono::steady_clock::now()) -
                       (phase_.park_ms - parked_before);
  if (!ok) {
    LogLine("disk load failed tokens=%zu (rows)", chat.tokens.size());
    store_->Remove(chat.id);
    consumed_.clear();  // rows unknown
    phase_.cache = "none";
    return 0;
  }
  LogLine("disk load tokens=%zu mb=%.1f ms=%lld", chat.tokens.size(), Mb(bytes),
          (long long)MsSince(t0));
  metrics_.RecordDiskLoad();
  phase_.cache = "disk";
  consumed_ = chat.tokens;
  KeepCheckpoint(std::move(cp));
  return consumed_.size();
}

std::string ChatApi::LogText(const std::vector<int32_t>& tokens, size_t first,
                             size_t end) const {
  std::string text;
  for (size_t i = first; i < end && i < tokens.size(); ++i) {
    text += tokens[i] >= 0 ? engine_.tokenizer().Decode(tokens[i])
                           : std::string("[image]");
  }
  // One log line: escape what would break it or the quotes around it.
  std::string escaped;
  for (const char c : text::ReplaceInvalidUtf8(text)) {
    switch (c) {
      case '\n':
        escaped += "\\n";
        break;
      case '\r':
        escaped += "\\r";
        break;
      case '\t':
        escaped += "\\t";
        break;
      case '"':
        escaped += "\\\"";
        break;
      case '\\':
        escaped += "\\\\";
        break;
      default:
        escaped += c;
    }
  }
  return escaped;
}

std::string ChatApi::StartIdPrefix() {
  constexpr char kDigits[] = "0123456789abcdefghijklmnopqrstuvwxyz";
  constexpr uint64_t kBase = 36;
  uint64_t ms =
      uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
                   .count());
  std::string out;
  do {
    out.insert(out.begin(), kDigits[ms % kBase]);
    ms /= kBase;
  } while (ms > 0);
  return out;
}

std::string ChatApi::NextReplyIdBase() {
  return id_prefix_ + "-" + std::to_string(++request_count_);
}

bool ChatApi::Prefill(const std::vector<int32_t>& prompt,
                      size_t sticky_prefix_tokens, size_t history_tokens,
                      const std::function<bool()>& wanted) {
  // A prompt that leaves the cached sequence before its end: log where and
  // the text around it (a client rewriting its prompt shows up here).
  if (const size_t shared = SharedPrefix(consumed_, prompt);
      shared < consumed_.size() && shared < prompt.size()) {
    LogLine("diverge at=%zu of=%zu before=\"%s\" old=\"%s\" new=\"%s\"", shared,
            consumed_.size(),
            LogText(prompt,
                    shared > kLogContextTokens ? shared - kLogContextTokens : 0,
                    shared)
                .c_str(),
            LogText(consumed_, shared, shared + kLogContextTokens).c_str(),
            LogText(prompt, shared, shared + kLogContextTokens).c_str());
  }
  SaveLiveState(prompt);
  // After an unpark the KV rows hold consumed_ but the live recurrent state
  // is the previous request's: only a checkpoint can start this prompt.
  const bool state_follows_consumed = !Unpark(prompt);
  size_t start = 0;
  if (state_follows_consumed && !consumed_.empty() &&
      consumed_.size() < prompt.size() &&
      std::equal(consumed_.begin(), consumed_.end(), prompt.begin())) {
    start = consumed_.size();
    phase_.cache = "prefix";
  } else {
    const Checkpoint* best = nullptr;
    const auto consider = [&](const Checkpoint& cp) {
      if (best && cp.tokens.size() <= best->tokens.size()) return;
      if (CheckpointUsable(cp, prompt)) best = &cp;
    };
    consider(sticky_cp_);
    for (const Checkpoint& cp : rolling_cps_) consider(cp);
    const ScopedMs timed(&phase_.restore_ms);
    if (best &&
        engine_.RestoreState(best->state, int32_t(best->tokens.size()))) {
      start = best->tokens.size();
      phase_.cache = "ckpt";
    }
  }
  start = LoadFromDisk(prompt, start);
  cached_tokens_ = int64_t(start);
  ProtectRows(prompt, start);
  consumed_at_ = ChatStore::Time::clock::now();

  // Feeds prompt[start, end) and records it; false on failure (consumed_
  // cleared: the KV rows are then unknown) or when the reply is no longer
  // wanted (consumed_ holds what was fed: the same prompt can go on there).
  const auto feed_to = [&](size_t end) {
    while (start < end) {
      size_t stop = std::min(end, start + kAbortCheckTokens);
      // Never split an image (a run of one negative pseudo id).
      while (stop < end && prompt[stop] < 0 && prompt[stop] == prompt[stop - 1])
        ++stop;
      {
        const ScopedMs timed(&phase_.forward_ms);
        next_greedy_ = FeedRange(prompt, start, stop);
      }
      if (next_greedy_ < 0) {
        consumed_.clear();
        return false;
      }
      consumed_.assign(prompt.begin(), prompt.begin() + ptrdiff_t(stop));
      start = stop;
      if (start < end && !wanted()) return false;
    }
    return true;
  };
  if (sticky_prefix_tokens > start && sticky_prefix_tokens < prompt.size() &&
      (sticky_cp_.tokens.size() != sticky_prefix_tokens ||
       !std::equal(sticky_cp_.tokens.begin(), sticky_cp_.tokens.end(),
                   prompt.begin()))) {
    if (!feed_to(sticky_prefix_tokens)) return false;
    SaveCheckpoint(consumed_, &sticky_cp_);
  }
  // The rolling checkpoint sits where the history ends (before the
  // generation header): the next turn of this chat shares that prefix. At
  // most one token before the prompt's end: a template with no generation
  // header (Inkling's) ends its history there, and the same prompt again (a
  // retry) needs one token fed for its logits.
  const size_t boundary = std::min(
      history_tokens > 0 && history_tokens <= prompt.size() ? history_tokens
                                                            : prompt.size(),
      prompt.size() - 1);
  if (boundary > start) {
    if (!feed_to(boundary)) return false;
    SaveRolling(prompt, boundary);
  }
  return start == prompt.size() || feed_to(prompt.size());
}

/// Token counts of one request: prompt tokens (cached ones included), how
/// many came from the prefix cache, generated tokens.
struct ReplyUsage {
  int64_t prompt = 0;
  int64_t cached = 0;
  int64_t completion = 0;
};

/// How a reply is written (OpenAI chat.completion[.chunk] or Anthropic
/// message events). Generate calls Begin once the prompt is processed, Delta
/// for each streamed text increment (streaming only), then Finish; or Fail
/// instead when the request is refused.
class ReplyWriter {
 public:
  virtual ~ReplyWriter() = default;
  /// An error reply: HTTP status, message, error type.
  virtual void Fail(int status, const std::string& message,
                    const char* type) = 0;
  /// stream: SSE reply; include_usage: OpenAI's stream_options; usage: the
  /// prompt counts (completion still 0).
  virtual void Begin(bool stream, bool include_usage,
                     const ReplyUsage& usage) = 0;
  /// delta: members reasoning_content and/or content holding new text only.
  virtual void Delta(const Value& delta) = 0;
  /// message: the parsed assistant message; finish: stop, length,
  /// tool_calls or error; stop_sequence: the stop text that ended the reply
  /// ("" otherwise).
  virtual void Finish(Value message, const std::string& finish,
                      const std::string& stop_sequence,
                      const ReplyUsage& usage) = 0;
  /// False once the client has gone (no point preparing deltas).
  [[nodiscard]] virtual bool alive() const = 0;
  /// The reply id and the route name ("chat", "messages") for log lines.
  [[nodiscard]] virtual const std::string& id() const = 0;
  [[nodiscard]] virtual const char* route() const = 0;
  /// When the writer was made: right after the request body was read (the
  /// zero of ttft_ms and total_ms).
  [[nodiscard]] std::chrono::steady_clock::time_point started() const {
    return started_;
  }
  /// Whether Fail was called (the request counts as failed in /metrics).
  [[nodiscard]] bool failed() const { return failed_; }

 protected:
  bool failed_ = false;

 private:
  const std::chrono::steady_clock::time_point started_ =
      std::chrono::steady_clock::now();
};

namespace {

/// OpenAI replies: chat.completion, or chat.completion.chunk events ending
/// with "data: [DONE]".
class OpenAiWriter final : public ReplyWriter {
 public:
  OpenAiWriter(http::Responder& out, std::string id, std::string model)
      : out_(out),
        id_(std::move(id)),
        model_(std::move(model)),
        created_(UnixTime()) {}

  void Fail(int status, const std::string& message, const char* type) override {
    failed_ = true;
    LogLine("request id=%s route=%s status=%d refused=%s", id_.c_str(), route(),
            status, message.c_str());
    out_.Send(status, kJson, ErrorBody(message, type));
  }

  void Begin(bool stream, bool include_usage, const ReplyUsage&) override {
    stream_ = stream;
    include_usage_ = include_usage;
    if (!stream_) return;
    out_.BeginStream();
    out_.Event(json::Dump(Chunk(
        Obj({{"role", Str("assistant")}, {"content", Str("")}}), Null())));
  }

  void Delta(const Value& delta) override {
    if (!delta.members.empty()) out_.Event(json::Dump(Chunk(delta, Null())));
  }

  void Finish(Value message, const std::string& finish, const std::string&,
              const ReplyUsage& u) override {
    const Value usage =
        Obj({{"prompt_tokens", Int(u.prompt)},
             {"prompt_tokens_details", Obj({{"cached_tokens", Int(u.cached)}})},
             {"completion_tokens", Int(u.completion)},
             {"total_tokens", Int(u.prompt + u.completion)}});
    if (!stream_) {
      message.members.emplace(message.members.begin(), "role",
                              Str("assistant"));
      if (Value* calls = MutableField(message, "tool_calls")) {
        for (size_t i = 0; i < calls->items.size(); ++i) {
          calls->items[i].members.emplace(calls->items[i].members.begin(), "id",
                                          Str(ToolCallId(i)));
        }
      }
      const Value reply =
          Obj({{"id", Str(id_)},
               {"object", Str("chat.completion")},
               {"created", Int(created_)},
               {"model", Str(model_)},
               {"choices", Arr({Obj({{"index", Int(0)},
                                     {"message", std::move(message)},
                                     {"finish_reason", Str(finish)}})})},
               {"usage", usage}});
      out_.Send(200, kJson, json::Dump(reply));
      return;
    }
    // Stream tail: the tool calls in one chunk, the finish, usage, [DONE].
    if (const Value* calls = message.Find("tool_calls");
        calls && calls->IsArray()) {
      Value streamed = Arr({});
      for (size_t i = 0; i < calls->items.size(); ++i) {
        Value call = calls->items[i];
        call.members.emplace(call.members.begin(), "id", Str(ToolCallId(i)));
        call.members.emplace(call.members.begin(), "index", Int(int64_t(i)));
        streamed.items.push_back(std::move(call));
      }
      out_.Event(json::Dump(
          Chunk(Obj({{"tool_calls", std::move(streamed)}}), Null())));
    }
    out_.Event(json::Dump(Chunk(Obj({}), Str(finish))));
    if (include_usage_) {
      out_.Event(json::Dump(Obj({{"id", Str(id_)},
                                 {"object", Str("chat.completion.chunk")},
                                 {"created", Int(created_)},
                                 {"model", Str(model_)},
                                 {"choices", Arr({})},
                                 {"usage", usage}})));
    }
    out_.Event("[DONE]");
    out_.EndStream();
  }

  [[nodiscard]] bool alive() const override { return out_.alive(); }
  [[nodiscard]] const std::string& id() const override { return id_; }
  [[nodiscard]] const char* route() const override { return "chat"; }

 private:
  /// call_<reply unique part>_<i>: unique across replies (clients send tool
  /// ids back, and the Inkling template joins every tool matching an id).
  [[nodiscard]] std::string ToolCallId(size_t i) const {
    return "call_" + std::string(ReplyIdBase(id_)) + "_" + std::to_string(i);
  }

 public:
 private:
  Value Chunk(Value delta, Value finish) const {
    return Obj(
        {{"id", Str(id_)},
         {"object", Str("chat.completion.chunk")},
         {"created", Int(created_)},
         {"model", Str(model_)},
         {"choices", Arr({Obj({{"index", Int(0)},
                               {"delta", std::move(delta)},
                               {"finish_reason", std::move(finish)}})})}});
  }

  http::Responder& out_;
  std::string id_;
  std::string model_;
  int64_t created_;
  bool stream_ = false;
  bool include_usage_ = false;
};

/// Anthropic replies (ARCHITECTURE 4.7.1): a message object, or named SSE
/// events message_start, content_block_start / _delta / _stop per block
/// (thinking, text, then tool_use), message_delta, message_stop.
class AnthropicWriter final : public ReplyWriter {
 public:
  AnthropicWriter(http::Responder& out, std::string id, std::string model)
      : out_(out), id_(std::move(id)), model_(std::move(model)) {}

  void Fail(int status, const std::string& message, const char* type) override {
    failed_ = true;
    LogLine("request id=%s route=%s status=%d refused=%s", id_.c_str(), route(),
            status, message.c_str());
    if (stream_) {
      out_.Event("error", AnthropicError(message, type));
      return;
    }
    out_.Send(status, kJson, AnthropicError(message, type));
  }

  void Begin(bool stream, bool, const ReplyUsage& usage) override {
    stream_ = stream;
    if (!stream_) return;
    out_.BeginStream();
    Value start = AnthropicMessage(id_, model_, Obj({}), "", "",
                                   {usage.prompt, usage.cached, 0});
    *MutableField(start, "stop_reason") = Null();  // not known yet
    Send("message_start", Obj({{"message", std::move(start)}}));
  }

  void Delta(const Value& delta) override {
    if (const Value* r = delta.Find("reasoning_content"); r && r->IsString()) {
      Text("thinking", "thinking_delta", "thinking", r->text);
    }
    if (const Value* c = delta.Find("content"); c && c->IsString()) {
      Text("text", "text_delta", "text", c->text);
    }
  }

  void Finish(Value message, const std::string& finish,
              const std::string& stop_sequence, const ReplyUsage& u) override {
    const AnthropicUsage usage{u.prompt, u.cached, u.completion};
    if (!stream_) {
      out_.Send(200, kJson,
                json::Dump(AnthropicMessage(id_, model_, message, finish,
                                            stop_sequence, usage)));
      return;
    }
    Close();
    // Tool calls are known only at the end: one block each, the input JSON
    // in a single input_json_delta.
    const Value blocks = AnthropicContent(message, ReplyIdBase(id_));
    for (const Value& block : blocks.items) {
      const Value* type = block.Find("type");
      if (!type || type->text != "tool_use") continue;
      Value head = block;
      *MutableField(head, "input") = Obj({});
      Open(std::move(head), "tool_use");
      Send("content_block_delta",
           Obj({{"index", Int(index_)},
                {"delta",
                 Obj({{"type", Str("input_json_delta")},
                      {"partial_json",
                       Str(json::DumpCompact(*block.Find("input")))}})}}));
      Close();
    }
    const std::string reason = AnthropicStopReason(finish, stop_sequence);
    Send("message_delta",
         Obj({{"delta", Obj({{"stop_reason", Str(reason)},
                             {"stop_sequence", reason == "stop_sequence"
                                                   ? Str(stop_sequence)
                                                   : Null()}})},
              {"usage", Obj({{"output_tokens", Int(u.completion)}})}}));
    Send("message_stop", Obj({}));
    out_.EndStream();
  }

  [[nodiscard]] bool alive() const override { return out_.alive(); }
  [[nodiscard]] const std::string& id() const override { return id_; }
  [[nodiscard]] const char* route() const override { return "messages"; }

 private:
  /// Sends event `name` with data {"type": name, ...members of body}.
  void Send(const char* name, Value body) {
    body.members.emplace(body.members.begin(), "type", Str(name));
    out_.Event(name, json::Dump(body));
  }

  /// Streams text into a block of `type`, opening it (and closing another)
  /// first when needed.
  void Text(const char* type, const char* delta_type, const char* key,
            const std::string& text) {
    if (text.empty()) return;
    if (open_ != type) {
      Close();
      Value block = Obj({{"type", Str(type)}, {key, Str("")}});
      if (std::string_view(type) == "thinking") {
        block.members.emplace_back("signature", Str(""));
      }
      Open(std::move(block), type);
    }
    Send("content_block_delta",
         Obj({{"index", Int(index_)},
              {"delta", Obj({{"type", Str(delta_type)}, {key, Str(text)}})}}));
  }

  void Open(Value block, std::string type) {
    open_ = std::move(type);
    Send("content_block_start",
         Obj({{"index", Int(index_)}, {"content_block", std::move(block)}}));
  }

  void Close() {
    if (open_.empty()) return;
    Send("content_block_stop", Obj({{"index", Int(index_)}}));
    ++index_;
    open_.clear();
  }

  http::Responder& out_;
  std::string id_;
  std::string model_;
  bool stream_ = false;
  std::string open_;   // type of the open content block ("" = none)
  int64_t index_ = 0;  // index of the open (or next) block
};

}  // namespace

void ChatApi::Chat(const std::string& body, http::Responder& out) {
  OpenAiWriter writer(out, "chatcmpl-" + NextReplyIdBase(), model_id_);
  std::string error;
  std::optional<Value> req = json::Parse(body, &error);
  if (!req || !req->IsObject()) {
    writer.Fail(400, "invalid JSON: " + error, "invalid_request_error");
  } else {
    Generate(*req, writer);
  }
  if (writer.failed()) metrics_.RecordFailure();
}

void ChatApi::Messages(const std::string& body, http::Responder& out) {
  AnthropicWriter writer(out, "msg_" + NextReplyIdBase(), model_id_);
  std::string error;
  std::optional<Value> req = json::Parse(body, &error);
  std::optional<Value> chat;
  if (!req) {
    writer.Fail(400, "invalid JSON: " + error, "invalid_request_error");
  } else if (chat = AnthropicToChat(*req, &error); !chat) {
    writer.Fail(400, error, "invalid_request_error");
  } else {
    Generate(*chat, writer);
  }
  if (writer.failed()) metrics_.RecordFailure();
}

void ChatApi::CountTokens(const std::string& body, http::Responder& out) {
  const auto bad = [&](const std::string& why) {
    out.Send(400, kJson, AnthropicError(why, "invalid_request_error"));
  };
  std::string error;
  std::optional<Value> req = json::Parse(body, &error);
  if (!req || !req->IsObject()) return bad("invalid JSON: " + error);
  // count_tokens bodies carry no max_tokens; the translation needs one.
  if (!req->Find("max_tokens")) req->members.emplace_back("max_tokens", Int(1));
  std::optional<Value> chat = AnthropicToChat(*req, &error);
  if (!chat) return bad(error);
  Options opt;
  opt.thinking = default_thinking_;  // decides the rendered prompt
  if (std::string why = ReadOptions(*chat, &opt); !why.empty()) return bad(why);
  Prepared prepared;
  if (std::string why =
          PreparePrompt(*chat, opt, &prepared, /*update_session=*/false);
      !why.empty()) {
    return bad(why);
  }
  out.Send(200, kJson,
           json::Dump(
               Obj({{"input_tokens", Int(int64_t(prepared.prompt.size()))}})));
}

std::string ChatApi::RenderAndTokenize(const Value& render, Prepared* out) {
  std::string error;
  size_t prefix_bytes = 0, history_bytes = 0;
  std::vector<std::string> image_urls;
  std::optional<std::string> prompt_text =
      is_inkling_
          ? RenderInkling2(render, &error, &prefix_bytes, &history_bytes,
                           &image_urls)
          : RenderQwen35(render, &error, &prefix_bytes, &image_urls,
                         &history_bytes);
  if (!prompt_text) return error;
  if (!image_urls.empty() && vision_ == nullptr) {
    return "images need the server to run with --mmproj";
  }
  // Every marker must be one the template wrote for an image part: text that
  // holds the marker itself (in any field) would point past image_urls.
  size_t marker_count = 0;
  for (size_t at = prompt_text->find(kImageMarker); at != std::string::npos;
       at = prompt_text->find(kImageMarker, at + kImageMarker.size())) {
    ++marker_count;
  }
  if (marker_count != image_urls.size()) {
    return "text contains the reserved image marker";
  }
  // Text pieces between image markers are tokenized one by one; each image
  // becomes a run of its pseudo id (one per image token).
  std::vector<int32_t>& prompt = out->prompt;
  prompt.clear();
  std::vector<int32_t> request_images;
  // Roll back newly cached images if a later image fails in this request.
  struct ImageRollback {
    std::map<int32_t, Image>& images;
    std::vector<int32_t>& order;
    std::vector<int32_t> added;
    bool commit = false;
    ~ImageRollback() {
      if (commit) return;
      for (const int32_t id : added) {
        images.erase(id);
        std::erase(order, id);
      }
    }
  } rollback{images_, image_order_, {}, false};
  {
    size_t from = 0, image = 0;
    for (;;) {
      const size_t at = prompt_text->find(kImageMarker, from);
      const auto piece = engine_.tokenizer().Encode(
          std::string_view(*prompt_text).substr(from, at - from));
      prompt.insert(prompt.end(), piece.begin(), piece.end());
      if (at == std::string::npos) break;
      int32_t id = 0;
      const size_t order_before = image_order_.size();
      if (std::string why = AddImage(image_urls[image++], &id); !why.empty()) {
        return why;
      }
      if (image_order_.size() > order_before) rollback.added.push_back(id);
      request_images.push_back(id);
      const Image& img = images_.at(id);
      prompt.insert(prompt.end(),
                    size_t(img.grid.width) * size_t(img.grid.height), id);
      from = at + kImageMarker.size();
    }
  }
  rollback.commit = true;
  EvictImages(request_images);
  if (prompt.empty()) return "empty prompt";
  out->sticky_tokens = PrefixTokens(*prompt_text, prefix_bytes, prompt);
  out->history_tokens = PrefixTokens(*prompt_text, history_bytes, prompt);
  return "";
}

std::string ChatApi::PreparePrompt(const Value& req, const Options& opt,
                                   Prepared* out, bool update_session) {
  Value render = req;
  if (is_inkling_) {
    if (!render.Find("reasoning_effort")) {
      if (!opt.thinking) {
        render.members.emplace_back("reasoning_effort", Str("none"));
      } else if (!default_reasoning_effort_.empty()) {
        render.members.emplace_back("reasoning_effort",
                                    Str(default_reasoning_effort_));
      }
    }
  } else {
    render.members.emplace_back("enable_thinking", [&] {
      Value b;
      b.kind = Kind::kBool;
      b.boolean = opt.thinking;
      return b;
    }());
  }

  const bool is_compaction = IsCompactionRequest(render);
  size_t entry_mask_wm = 0;
  SessionToolHistory* entry = nullptr;
  Value unmasked_render;
  if (!is_compaction) {
    entry = update_session ? &TouchSession(render) : nullptr;
    const SessionToolHistory* view =
        entry ? entry : FindSession(SessionKey(render));
    if (Value* msgs = MutableField(render, "messages");
        msgs && msgs->IsArray() && entry) {
      if (msgs->items.size() < entry->mask_up_to_msg) {
        entry->mask_up_to_msg = 0;
        entry->nudged_msg_indices.clear();
      }
      entry->nudged_msg_indices.erase(
          std::remove_if(entry->nudged_msg_indices.begin(),
                         entry->nudged_msg_indices.end(),
                         [&](size_t idx) { return idx >= msgs->items.size(); }),
          entry->nudged_msg_indices.end());
    }
    if (view) entry_mask_wm = view->mask_up_to_msg;

    if (Value* render_msgs = MutableField(render, "messages");
        render_msgs && render_msgs->IsArray()) {
      // Re-apply prior stage-1 nudges on unmasked messages so KV prefixes stay
      // identical when clients echo un-annotated tool results back on Turn N+1.
      if (view) {
        for (size_t idx : view->nudged_msg_indices) {
          if (idx >= entry_mask_wm && idx < render_msgs->items.size()) {
            AppendLoopNoticeToToolMessage(render_msgs->items[idx]);
          }
        }
      }
      const bool has_cp = HasCompactionCheckpoint(render_msgs);
      const std::vector<Value>* prior =
          (has_cp && view && !view->pre_compaction_turns.empty())
              ? &view->pre_compaction_turns
              : nullptr;
      if (AnnotateRepeatedTailToolResult(*render_msgs, prior)) {
        LogLine("tool_nudge model=%s", model_id_.c_str());
        if (entry && !render_msgs->items.empty()) {
          const size_t tail_idx = render_msgs->items.size() - 1;
          if (std::find(entry->nudged_msg_indices.begin(),
                        entry->nudged_msg_indices.end(),
                        tail_idx) == entry->nudged_msg_indices.end()) {
            entry->nudged_msg_indices.push_back(tail_idx);
          }
        }
      }
      if (mask_tool_outputs_ && entry_mask_wm > 0) {
        unmasked_render = render;
        MaskResult mr = MaskToolObservations(*render_msgs, entry_mask_wm);
        *render_msgs = std::move(mr.messages);
      }
    }
  }

  if (std::string err = RenderAndTokenize(render, out); !err.empty()) {
    return err;
  }

  if (mask_tool_outputs_ && !is_compaction &&
      int64_t(out->prompt.size()) * 100 >= max_context_ * mask_trigger_pct_) {
    const Value& source_render =
        unmasked_render.IsObject() ? unmasked_render : render;
    if (const Value* unmasked_msgs = source_render.Find("messages");
        unmasked_msgs && unmasked_msgs->IsArray()) {
      const size_t new_wm =
          ComputeMaskWatermark(*unmasked_msgs, mask_keep_recent_);
      if (new_wm > entry_mask_wm) {
        Value masked_render =
            unmasked_render.IsObject() ? std::move(unmasked_render) : render;
        Value* masked_msgs = MutableField(masked_render, "messages");
        MaskResult mr = MaskToolObservations(*masked_msgs, new_wm);
        if (mr.masked_count > 0) {
          *masked_msgs = std::move(mr.messages);
          Prepared masked_out;
          if (std::string err = RenderAndTokenize(masked_render, &masked_out);
              err.empty()) {
            LogLine("obs_mask masked=%zu saved_chars=%zu prompt_before=%zu "
                    "prompt_after=%zu",
                    mr.masked_count, mr.chars_saved, out->prompt.size(),
                    masked_out.prompt.size());
            *out = std::move(masked_out);
            if (entry) {
              entry->mask_up_to_msg = new_wm;
              entry->nudged_msg_indices.erase(
                  std::remove_if(entry->nudged_msg_indices.begin(),
                                 entry->nudged_msg_indices.end(),
                                 [&](size_t idx) { return idx < new_wm; }),
                  entry->nudged_msg_indices.end());
            }
          }
        }
      }
    }
  }

  if (int64_t(out->prompt.size()) >= max_context_) {
    return "prompt of " + std::to_string(out->prompt.size()) +
           " tokens does not fit the context of " +
           std::to_string(max_context_);
  }
  return "";
}

bool ChatApi::RunSpeculativeStep(int32_t token, int64_t budget,
                                 int64_t generated,
                                 std::vector<int32_t>* spec_queue,
                                 std::vector<uint8_t>* spec_saved_state,
                                 int32_t* spec_base_pos,
                                 int32_t* spec_engine_pos) {
  const int32_t pos = int32_t(consumed_.size() - 1);
  const int32_t rem_tokens = int32_t(budget - generated - 1);
  const int32_t rem_ctx = int32_t(max_context_ - pos - 1);
  const int32_t k_cap =
      std::max(0, std::min({spec_config_.max_draft, rem_tokens, rem_ctx}));
  const bool use_mtp = spec_config_.mode == engine::SpecMode::kMtp;
  const int32_t mtp_mark = use_mtp ? engine_.MtpCachePos() : 0;
  std::vector<int32_t> draft;
  if (k_cap > 0 && spec_config_.mode == engine::SpecMode::kNgram) {
    draft = engine::SuffixProposer::Propose(
        consumed_, size_t(k_cap), spec_config_.min_ngram,
        spec_config_.max_ngram);
  } else if (k_cap > 0 && use_mtp) {
    draft.reserve(size_t(k_cap));
    for (int32_t i = 0; i < k_cap; ++i) {
      const int32_t tin = i == 0 ? token : draft[size_t(i - 1)];
      const int32_t d = engine_.MtpDraft(tin, pos + i);
      if (d < 0) break;
      draft.push_back(d);
      if (std::ranges::find(stop_ids_, d) != stop_ids_.end()) break;
    }
  }
  const int64_t sb = engine_.StateBytes();
  if (sb < 0 || draft.empty()) {
    if (use_mtp) engine_.ResetMtpCache(mtp_mark);
    return false;
  }
  if (sb > 0) {
    spec_saved_state->resize(size_t(sb));
    if (!engine_.SaveState(*spec_saved_state)) {
      if (use_mtp) engine_.ResetMtpCache(mtp_mark);
      return false;
    }
  }
  std::vector<int32_t> verify;
  verify.reserve(draft.size() + 1);
  verify.push_back(token);
  for (int32_t d : draft) verify.push_back(d);
  std::vector<int32_t> verified(verify.size(), -1);
  if (!engine_.ForwardGreedyAll(verify, pos, verified)) {
    if (use_mtp) engine_.ResetMtpCache(mtp_mark);
    if (sb > 0) (void)engine_.RestoreState(*spec_saved_state, pos);
    return false;
  }
  size_t acc = 0;
  while (acc < draft.size() && verified[acc] == draft[acc]) {
    spec_queue->push_back(draft[acc]);
    ++acc;
    if (std::ranges::find(stop_ids_, draft[acc - 1]) != stop_ids_.end()) break;
  }
  if (use_mtp) {
    engine_.ResetMtpCache(mtp_mark + int32_t(std::min(draft.size(), acc + 1)));
  }
  if (acc < draft.size() && sb > 0) {
    (void)engine_.RestoreState(*spec_saved_state, pos);
    (void)engine_.ForwardNoHead(
        std::span<const int32_t>(verify).first(acc + 1), pos);
  }
  const bool hit_stop =
      acc > 0 &&
      std::ranges::find(stop_ids_, draft[acc - 1]) != stop_ids_.end();
  if (!hit_stop) spec_queue->push_back(verified[acc]);
  if (spec_queue->empty()) return false;
  *spec_base_pos = pos;
  *spec_engine_pos = pos + int32_t(acc + 1);
  next_greedy_ = spec_queue->front();
  spec_queue->erase(spec_queue->begin());
  return true;
}

void ChatApi::Generate(const Value& req, ReplyWriter& writer) {
  using Clock = std::chrono::steady_clock;
  const auto bad = [&](const std::string& why) {
    writer.Fail(400, why, "invalid_request_error");
  };
  phase_ = PhaseTimes{};
  RequestStats stats;
  const auto prep_start = Clock::now();
  Options opt;
  // Server defaults; the request's own values win.
  opt.max_tokens = default_max_tokens_;
  opt.sampling = default_sampling_;
  opt.thinking = default_thinking_;
  if (std::string why = ReadOptions(req, &opt); !why.empty()) return bad(why);
  Prepared prepared;
  if (std::string why = PreparePrompt(req, opt, &prepared); !why.empty()) {
    return bad(why);
  }
  const std::vector<int32_t>& prompt = prepared.prompt;
  const int64_t budget =
      std::min(opt.max_tokens, max_context_ - int64_t(prompt.size()));

  const auto prefill_start = Clock::now();
  stats.prep_ms = MsBetween(prep_start, prefill_start);
  if (!Prefill(prompt, prepared.sticky_tokens, prepared.history_tokens,
               [&writer] { return writer.alive(); })) {
    if (!writer.alive()) {
      LogLine("abort id=%s prompt=%zu fed=%zu ms=%.0f", writer.id().c_str(),
              prompt.size(), consumed_.size(),
              MsBetween(prefill_start, Clock::now()));
      return;
    }
    writer.Fail(500, "forward failed", "server_error");
    return;
  }
  const auto decode_start = Clock::now();
  stats.prefill_ms = MsBetween(prefill_start, decode_start);
  ReplyUsage usage{int64_t(prompt.size()), cached_tokens_, 0};
  writer.Begin(opt.stream, opt.include_usage, usage);

  // Generation loop: sample, check stops, feed the token back.
  Sampler sampler(opt.seed);
  DecodeConfig decode_cfg{};
  decode_cfg.sampling = opt.sampling;
  DecodeController controller(decode_cfg);
  DeltaTracker tracker;
  std::string raw;  // the reply's bytes as generated
  int64_t generated = 0;
  std::string finish = "length";
  std::string stop_sequence;  // the stop text that ended the reply
  std::vector<std::string_view> markers;
  if (is_inkling_) {
    markers = {"<|message_model|>", "<|content_thinking|>",
               "<|content_text|>",  "<|content_invoke_tool_json|>",
               "<|end_message|>",   "<|content_model_end_sampling|>"};
  } else {
    markers = {kThinkEnd, kToolCall};
  }
  for (const std::string& s : opt.stop) markers.push_back(s);
  const auto parse_reply = [&](std::string_view text) {
    return is_inkling_ ? ParseInkling2Reply(text, opt.tools, opt.thinking)
                       : ParseQwen35Reply(text, opt.tools, opt.thinking);
  };
  const auto logits = [&] { return engine_.Logits(); };
  // Greedy needs no logits on the host: Forward and Step already return the
  // argmax, and reading a vocabulary row back costs a full GPU round trip.
  // Active repetition penalties must inspect and edit the logit row.
  const bool greedy =
      !HasPenalties(opt.sampling) &&
      (opt.sampling.temperature <= 0.0f || opt.sampling.top_k == 1);
  std::vector<int32_t> generated_tokens;
  std::vector<int32_t> spec_queue;
  std::vector<uint8_t> spec_saved_state;
  int32_t spec_base_pos = -1;
  int32_t spec_engine_pos = -1;
  const bool use_spec =
      greedy && opt.sampling.temperature == 0.0f &&
      (spec_config_.mode == engine::SpecMode::kNgram ||
       (spec_config_.mode == engine::SpecMode::kMtp && engine_.HasMtp()));
  if (use_spec && spec_config_.mode == engine::SpecMode::kMtp) {
    engine_.ResetMtpCache(0);
  }
  // Per-token timing (ARCHITECTURE 4.7.3): a few clock reads per token, no
  // allocation beyond token_ms's amortized growth.
  std::vector<float> token_ms;  // time between consecutive sampled tokens
  const bool allow_ngram_loop = !IsCompactionRequest(req);
  bool in_thinking = (!is_inkling_ && opt.thinking);
  int64_t thinking_tokens = 0;
  bool forced_thinking_close = false;
  Clock::time_point mark = Clock::now();  // end of the last Step (or Begin)
  Clock::time_point last_sampled{};
  bool sampled_any = false;
  while (generated < budget) {
    if (!writer.alive()) {  // stopped by the user, or the program died
      finish = "abort";
      break;
    }
    const int32_t token =
        controller.Step(sampler, greedy ? std::span<const float>{} : logits(),
                        greedy ? next_greedy_ : -1, consumed_);
    const Clock::time_point sampled = Clock::now();
    stats.sample_ms += MsBetween(mark, sampled);
    if (sampled_any) {
      token_ms.push_back(float(MsBetween(last_sampled, sampled)));
    } else {
      stats.ttft_ms = MsBetween(writer.started(), sampled);
      sampled_any = true;
    }
    last_sampled = sampled;
    if (std::ranges::find(stop_ids_, token) != stop_ids_.end()) {
      finish = "stop";
      break;
    }
    ++generated;
    generated_tokens.push_back(token);
    raw += engine_.tokenizer().Decode(token);
    if (!forced_thinking_close) {
      if (!is_inkling_) {
        in_thinking =
            opt.thinking && (raw.find(kThinkEnd) == std::string::npos);
      } else {
        const size_t t_pos = raw.rfind("<|content_thinking|>");
        const size_t e_pos = raw.rfind("<|end_message|>");
        in_thinking = opt.thinking && t_pos != std::string::npos &&
                      (e_pos == std::string::npos || t_pos > e_pos);
      }
      if (in_thinking) ++thinking_tokens;
    }
    for (const std::string& s : opt.stop) {
      if (const size_t at = raw.find(s); at != std::string::npos) {
        raw.resize(at);
        stop_sequence = s;
      }
    }
    if (!stop_sequence.empty()) {
      finish = "stop";
      break;
    }
    if (opt.stream && writer.alive()) {
      const ScopedMs timed(&stats.stream_ms);
      std::string_view visible(raw.data(), text::CompleteUtf8Prefix(raw));
      visible.remove_suffix(PartialMarkerTail(visible, markers));
      if (!is_inkling_) {
        if (const size_t at = visible.find(kToolCall);
            at != std::string::npos) {
          visible = visible.substr(0, at);
        }
      }
      const Value partial = parse_reply(text::ReplaceInvalidUtf8(visible));
      writer.Delta(tracker.Next(partial));
    }
    if (const LoopMatch loop =
            DetectRepetitionLoop(generated_tokens, allow_ngram_loop);
        loop.period > 0) {
      finish = "length";
      metrics_.RecordLoop();
      LogLine("loop id=%s kind=%s period=%zu repeats=%zu gen=%lld",
              writer.id().c_str(), loop.ngram ? "ngram" : "exact", loop.period,
              loop.repeats, (long long)generated);
      break;
    }
    if (generated == budget) break;  // not fed: its logits are not needed
    const Clock::time_point step_start = Clock::now();
    if (use_spec && !spec_queue.empty()) {
      consumed_.push_back(token);
      next_greedy_ = spec_queue.front();
      spec_queue.erase(spec_queue.begin());
    } else if (use_spec) {
      consumed_.push_back(token);
      if (!RunSpeculativeStep(token, budget, generated, &spec_queue,
                              &spec_saved_state, &spec_base_pos,
                              &spec_engine_pos)) {
        spec_base_pos = -1;
        spec_engine_pos = -1;
        next_greedy_ = engine_.Step(token, int32_t(consumed_.size() - 1));
      }
    } else {
      next_greedy_ = engine_.Step(token, int32_t(consumed_.size()));
      consumed_.push_back(token);
    }
    mark = Clock::now();
    stats.step_ms += MsBetween(step_start, mark);
    if (next_greedy_ < 0) {
      finish = "error";
      break;
    }
    if (reasoning_budget_ > 0 && in_thinking && !forced_thinking_close &&
        thinking_tokens >= reasoning_budget_ && next_greedy_ >= 0 &&
        generated < budget) {
      const bool spec_ahead =
          !spec_queue.empty() || spec_engine_pos > int32_t(consumed_.size());
      if (spec_ahead) {
        // Drop unconsumed draft lookahead and rewind recurrent state back to
        // consumed_.size() before injecting </think> tokens, keeping the prompt
        // and emitted tokens intact.
        spec_queue.clear();
        if (engine_.StateBytes() > 0 && spec_base_pos >= 0 &&
            !spec_saved_state.empty() &&
            size_t(spec_base_pos) <= consumed_.size()) {
          const std::span<const int32_t> replay =
              std::span<const int32_t>(consumed_).subspan(
                  size_t(spec_base_pos));
          if (!engine_.RestoreState(spec_saved_state, spec_base_pos) ||
              (!replay.empty() &&
               !engine_.ForwardNoHead(replay, spec_base_pos))) {
            finish = "error";
            break;
          }
        }
        spec_base_pos = -1;
        spec_engine_pos = int32_t(consumed_.size());
      }
      if (use_spec && spec_config_.mode == engine::SpecMode::kMtp) {
        engine_.ResetMtpCache(0);
      }
      forced_thinking_close = true;
      in_thinking = false;
      LogLine("reasoning_budget id=%s tokens=%lld", writer.id().c_str(),
              (long long)thinking_tokens);
      const std::vector<int32_t> close_tokens = engine_.tokenizer().Encode(
          is_inkling_ ? "<|end_message|>" : "\n</think>\n\n");
      for (const int32_t ctok : close_tokens) {
        if (generated >= budget) break;
        ++generated;
        generated_tokens.push_back(ctok);
        raw += engine_.tokenizer().Decode(ctok);
        if (generated == budget) break;
        const Clock::time_point close_step = Clock::now();
        next_greedy_ = engine_.Step(ctok, int32_t(consumed_.size()));
        mark = Clock::now();
        stats.step_ms += MsBetween(close_step, mark);
        if (next_greedy_ < 0) {
          finish = "error";
          break;
        }
        consumed_.push_back(ctok);
      }
      if (finish == "error") break;
      if (opt.stream && writer.alive()) {
        const ScopedMs timed(&stats.stream_ms);
        std::string_view visible(raw.data(), text::CompleteUtf8Prefix(raw));
        visible.remove_suffix(PartialMarkerTail(visible, markers));
        const Value partial = parse_reply(text::ReplaceInvalidUtf8(visible));
        writer.Delta(tracker.Next(partial));
      }
    }
  }
  if (!spec_queue.empty() || spec_engine_pos > int32_t(consumed_.size()) ||
      finish == "error") {
    consumed_.clear();  // engine state ran ahead or failed
  }

  const Clock::time_point decode_end = Clock::now();
  stats.decode_ms = MsBetween(decode_start, decode_end);
  if (!sampled_any) stats.ttft_ms = MsBetween(writer.started(), decode_end);

  Value message = parse_reply(text::ReplaceInvalidUtf8(raw));
  if (const Value* calls = message.Find("tool_calls");
      calls && calls->IsArray() && !calls->items.empty() && finish != "abort") {
    const ToolLoopMatch tool_loop = CheckAndRecordToolLoop(req, *calls);
    if (tool_loop.repeats > 0) {
      metrics_.RecordLoop();
      LogLine("tool_loop id=%s name=%s repeats=%zu consecutive=%d",
              writer.id().c_str(), tool_loop.name.c_str(), tool_loop.repeats,
              int(tool_loop.consecutive));
      auto& members = message.members;
      members.erase(
          std::remove_if(members.begin(), members.end(),
                         [](const auto& kv) { return kv.first == "tool_calls"; }),
          members.end());
      const std::string guard_note =
          "[odana loop guard] Stopped repeated identical tool call (" +
          tool_loop.name +
          "). This exact call was already executed earlier with the same "
          "arguments; check previous results or notes, move to a different "
          "target, or summarize what was found so far.";
      if (Value* existing = MutableField(message, "content");
          existing && existing->IsString()) {
        if (!existing->text.empty()) existing->text += "\n\n";
        existing->text += guard_note;
      } else {
        message.members.emplace_back("content", Str(guard_note));
      }
      finish = "stop";
    } else {
      finish = "tool_calls";
    }
  }
  usage.completion = generated;
  // What the final parse adds beyond the streamed text.
  if (opt.stream) writer.Delta(tracker.Next(message));
  writer.Finish(std::move(message), finish, stop_sequence, usage);

  stats.id = writer.id();
  stats.route = writer.route();
  stats.prompt = usage.prompt;
  stats.cached = usage.cached;
  stats.generated = generated;
  stats.finish = finish;
  stats.image_ms = phase_.image_ms;
  stats.restore_ms = phase_.restore_ms;
  stats.park_ms = phase_.park_ms;
  stats.ckpt_ms = phase_.ckpt_ms;
  stats.forward_ms = phase_.forward_ms;
  stats.cache = phase_.cache;
  stats.resumed = phase_.resumed;
  stats.tpot = SummarizeLatencies(token_ms);
  stats.stream = opt.stream;
  stats.greedy = greedy;
  stats.gone = !writer.alive();
  stats.total_ms = MsBetween(writer.started(), Clock::now());
  metrics_.RecordRequest(stats);
  LogLine("%s", FormatRequestLine(stats).c_str());
}

const ChatApi::SessionToolHistory* ChatApi::FindSession(uint64_t key) const {
  for (const auto& entry : session_tool_history_) {
    if (entry.key == key) return &entry;
  }
  return nullptr;
}

ChatApi::SessionToolHistory& ChatApi::TouchSession(const Value& req) {
  const Value* req_messages = req.Find("messages");
  const uint64_t key = SessionKey(req);
  const bool has_checkpoint = HasCompactionCheckpoint(req_messages);
  const auto [root_hash, user_hash] = NonCheckpointUserHashes(req_messages);

  const uint64_t cp_hash = CompactionCheckpointHash(req_messages);

  auto it = std::find_if(session_tool_history_.begin(),
                         session_tool_history_.end(),
                         [key](const SessionToolHistory& s) {
                           return s.key == key;
                         });
  if (it == session_tool_history_.end()) {
    if (session_tool_history_.size() >= kMaxTrackedSessions) {
      session_tool_history_.erase(session_tool_history_.begin());
    }
    session_tool_history_.push_back(SessionToolHistory{key, 0, 0, 0, 0, {}, {}, {}});
  } else if (std::next(it) != session_tool_history_.end()) {
    std::rotate(it, std::next(it), session_tool_history_.end());
  }
  SessionToolHistory& entry = session_tool_history_.back();

  const bool fresh_conversation =
      (root_hash != 0 && entry.root_user_hash != 0 &&
       root_hash != entry.root_user_hash) ||
      (!has_checkpoint &&
       (!req_messages || !HasAssistantToolCalls(*req_messages)));
  if (fresh_conversation) {
    entry.pre_compaction_turns.clear();
    entry.current_turns.clear();
    entry.nudged_msg_indices.clear();
    entry.mask_up_to_msg = 0;
    entry.checkpoint_hash = 0;
  } else if (user_hash != 0 && entry.user_hash != 0 &&
             user_hash != entry.user_hash) {
    entry.pre_compaction_turns.clear();
    entry.current_turns.clear();
  }
  if (!fresh_conversation && cp_hash != 0 && cp_hash != entry.checkpoint_hash) {
    for (Value& turn : entry.current_turns) {
      entry.pre_compaction_turns.push_back(std::move(turn));
    }
    if (entry.pre_compaction_turns.size() > kMaxSessionToolTurns) {
      const size_t extra =
          entry.pre_compaction_turns.size() - kMaxSessionToolTurns;
      entry.pre_compaction_turns.erase(
          entry.pre_compaction_turns.begin(),
          entry.pre_compaction_turns.begin() + ptrdiff_t(extra));
    }
    entry.current_turns.clear();
    entry.nudged_msg_indices.clear();
    entry.mask_up_to_msg = 0;
    entry.checkpoint_hash = cp_hash;
  }
  if (root_hash != 0) entry.root_user_hash = root_hash;
  if (user_hash != 0) entry.user_hash = user_hash;
  return entry;
}

ToolLoopMatch ChatApi::CheckAndRecordToolLoop(const Value& req,
                                              const Value& calls) {
  const Value* req_messages = req.Find("messages");
  if (!req_messages || !req_messages->IsArray()) return {};

  SessionToolHistory& entry = TouchSession(req);
  const bool has_checkpoint = HasCompactionCheckpoint(req_messages);

  const Value* check_messages = req_messages;
  Value merged;
  if (has_checkpoint && !entry.pre_compaction_turns.empty()) {
    size_t after_last_user = 0;
    for (size_t i = 0; i < req_messages->items.size(); ++i) {
      const Value& msg = req_messages->items[i];
      if (!msg.IsObject()) continue;
      const Value* role = msg.Find("role");
      if (role && role->IsString() && role->text == "user") {
        after_last_user = i + 1;
      }
    }
    merged.kind = Kind::kArray;
    merged.items.reserve(req_messages->items.size() +
                         entry.pre_compaction_turns.size());
    for (size_t i = 0; i < after_last_user; ++i) {
      merged.items.push_back(req_messages->items[i]);
    }
    for (const Value& turn : entry.pre_compaction_turns) {
      merged.items.push_back(turn);
    }
    for (size_t i = after_last_user; i < req_messages->items.size(); ++i) {
      merged.items.push_back(req_messages->items[i]);
    }
    check_messages = &merged;
  }

  const ToolLoopMatch match = DetectToolCallLoop(*check_messages, calls);
  if (match.repeats > 0) return match;

  if (HasMutatingCall(calls)) {
    entry.pre_compaction_turns.clear();
    entry.current_turns.clear();
  } else {
    entry.current_turns.push_back(
        Obj({{"role", Str("assistant")}, {"tool_calls", calls}}));
    if (entry.current_turns.size() > kMaxSessionToolTurns) {
      entry.current_turns.erase(entry.current_turns.begin());
    }
  }
  return match;
}

}  // namespace odana::server
