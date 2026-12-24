// odana_eval --session: drives one sequence from another process, for
// experiments that branch, edit and compare contexts (ARCHITECTURE 4.12).
//
// Input: one JSON object per line on stdin, {"op": ..., fields}. Output: one
// JSON object per line on stdout; {"error": reason} when refused, and then
// the sequence is as before. The first line describes the session: backend,
// eos, max_context. Requests:
//   tokenize {text} -> {ids}            decode {ids} -> {text}
//   render {request} -> {text}          the Inkling prompt of a chat request
//   feed {ids, restart} -> {position, ms}
//   generate {max_tokens, temperature, seed, stop_ids, ban_ids, penalty,
//             penalty_ids, break_after, break_on}
//       -> {ids, text, finish, stop_id, position, ms}
//   save {slot} / restore {slot} / forget {slot} -> {position}
//   mark {within} / rewind -> {position}   back to the last mark (they nest)
//       after at most `within` more tokens; much cheaper than save (no
//       full-attention rows, and on the device where the model can)
//   drop {first, count, window_from} -> {position, ms}
//       window_from: "" or a slot saved at `first` (DropPositions' earlier)
//   contrast {mode, omega, sure} -> {position} LoopCD for later single tokens;
//       mode: hidden, logits or off (Model::SetLoopContrast)
//   logits {path} -> {position}         float32 row of the last token
//   read_kv {path, first, count} / write_kv {path, first} -> {position, ms}
//       raw full-attention rows (Model::SaveKvRows layout) to / from a file;
//       write_kv takes the count from the file's size
// Every token in a generate reply has been fed; a stop id has not.
//
// Leaves to others: what to feed and compare (tools/thinking_notes), chat
// parsing, HTTP (native/server).
//
// Extending: a new request is one method and one line in Handle.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "engine/drop_positions.h"
#include "engine/engine.h"
#include "server/chat_template.h"
#include "server/json.h"
#include "server/sampler.h"

namespace odana::eval {

class Session {
 public:
  explicit Session(engine::Engine& engine) : engine_(engine) {}

  /// Answers requests until stdin ends; the process exit code.
  int Run() {
    Value hello = Object();
    Put(hello, "backend", Text(engine_.backend_info()));
    Put(hello, "eos", Number(engine_.tokenizer().eos()));
    Put(hello, "max_context", Number(engine_.max_context()));
    Send(hello);
    std::string line;
    while (std::getline(std::cin, line)) {
      std::string error;
      Value reply = Object();
      if (const auto request = server::json::Parse(line, &error)) {
        error = Handle(*request, reply);
      }
      if (!error.empty()) {
        reply = Object();
        Put(reply, "error", Text(error));
      }
      Send(reply);
    }
    return 0;
  }

 private:
  using Value = server::json::Value;
  using Kind = server::json::Kind;
  using Clock = std::chrono::steady_clock;

  /// Everything a branch needs to continue exactly where it was saved.
  struct Snapshot {
    int32_t position = 0;
    int32_t greedy = -1;
    std::vector<float> logits;
    std::vector<uint8_t> state;
    std::vector<uint8_t> kv;  // full-attention rows [0, position)
    std::vector<int32_t> generated;
  };
  /// A place to come back to while its rows are still in the cache.
  struct Marked {
    Snapshot at;         // without kv; state empty when the model holds it
    int64_t within = 0;  // tokens that may follow
    int device = -1;     // Model::Mark's index, -1: `at` holds the state
  };

  static Value Object() {
    Value v;
    v.kind = Kind::kObject;
    return v;
  }
  static Value Text(std::string text) {
    Value v;
    v.kind = Kind::kString;
    v.text = std::move(text);
    return v;
  }
  static Value Number(int64_t n) {
    Value v;
    v.kind = Kind::kNumber;
    v.is_integer = true;
    v.integer = n;
    v.number = double(n);
    v.text = std::to_string(n);
    return v;
  }
  static Value Ids(const std::vector<int32_t>& ids) {
    Value v;
    v.kind = Kind::kArray;
    for (const int32_t id : ids) v.items.push_back(Number(id));
    return v;
  }
  static void Put(Value& object, const char* key, Value value) {
    object.members.emplace_back(key, std::move(value));
  }
  static void Send(const Value& reply) {
    const std::string text = server::json::Dump(reply) + "\n";
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::fflush(stdout);
  }
  static double NumberOf(const Value& request, const char* key, double none) {
    const Value* v = request.Find(key);
    return v && v->kind == Kind::kNumber ? v->number : none;
  }
  static std::string TextOf(const Value& request, const char* key) {
    const Value* v = request.Find(key);
    return v && v->IsString() ? v->text : std::string();
  }
  static std::vector<int32_t> IdsOf(const Value& request, const char* key) {
    std::vector<int32_t> ids;
    if (const Value* v = request.Find(key); v && v->IsArray()) {
      for (const Value& item : v->items) ids.push_back(int32_t(item.number));
    }
    return ids;
  }
  static int64_t MsSince(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() -
                                                                 start)
        .count();
  }

  /// Runs one request, filling reply; the reason when refused, else "".
  std::string Handle(const Value& request, Value& reply) {
    const std::string op = TextOf(request, "op");
    if (op == "tokenize") {
      Put(reply, "ids",
          Ids(engine_.tokenizer().Encode(TextOf(request, "text"))));
      return "";
    }
    if (op == "decode") {
      Put(reply, "text", Text(Decode(IdsOf(request, "ids"))));
      return "";
    }
    if (op == "render") return Render(request, reply);
    if (op == "generate") return Generate(request, reply);
    std::string error = "unknown op: " + op;
    const Clock::time_point start = Clock::now();
    if (op == "feed") error = Feed(request);
    if (op == "save") error = Save(TextOf(request, "slot"));
    if (op == "mark") error = Mark(int64_t(NumberOf(request, "within", 0)));
    if (op == "rewind") error = Rewind();
    if (op == "restore") error = Restore(TextOf(request, "slot"));
    if (op == "forget") {
      error = slots_.erase(TextOf(request, "slot")) ? "" : "no such slot";
    }
    if (op == "drop") error = Drop(request);
    if (op == "contrast") error = Contrast(request);
    if (op == "logits") error = WriteLogits(TextOf(request, "path"));
    if (op == "read_kv") error = ReadKv(request);
    if (op == "write_kv") error = WriteKv(request);
    if (!error.empty()) return error;
    Put(reply, "position", Number(position_));
    Put(reply, "ms", Number(MsSince(start)));
    return "";
  }

  std::string Decode(const std::vector<int32_t>& ids) const {
    std::string text;
    for (const int32_t id : ids) text += engine_.tokenizer().Decode(id);
    return text;
  }

  static std::string Render(const Value& request, Value& reply) {
    const Value* chat = request.Find("request");
    if (!chat) return "render needs a request";
    std::string error;
    auto prompt = server::RenderInkling2(*chat, &error);
    if (!prompt) return error.empty() ? "render failed" : error;
    Put(reply, "text", Text(*std::move(prompt)));
    return "";
  }

  std::string Feed(const Value& request) {
    const std::vector<int32_t> ids = IdsOf(request, "ids");
    const Value* restart = request.Find("restart");
    const int32_t at = restart && restart->boolean ? 0 : position_;
    const auto valid = [&](int32_t id) {
      return id >= 0 && id < engine_.vocab();
    };
    if (ids.empty() || !std::ranges::all_of(ids, valid)) return "bad ids";
    if (int64_t(at) + int64_t(ids.size()) > engine_.max_context()) {
      return "context full";
    }
    if (at == 0) generated_.clear();
    ForgetMarks(at);
    return Advance(ids, at) ? "" : "forward failed";
  }

  /// Feeds ids at position `at` and keeps the resulting logits.
  bool Advance(std::span<const int32_t> ids, int32_t at) {
    greedy_ = engine_.Forward(ids, at);
    if (greedy_ < 0) return false;
    position_ = at + int32_t(ids.size());
    std::erase_if(marks_, [this](const Marked& m) {
      return position_ - m.at.position > m.within;
    });
    const auto row = engine_.Logits();
    logits_.assign(row.begin(), row.end());
    return true;
  }

  /// The next token from the current logits; ban_ids are never chosen and
  /// `penalty` (logits) is taken off penalty_ids (the kept logits stay as
  /// computed).
  int32_t Choose(server::Sampler& sampler, const server::SamplingParams& params,
                 const std::vector<int32_t>& ban_ids,
                 const std::vector<int32_t>& penalty_ids, float penalty) const {
    const bool greedy = params.temperature <= 0;
    if (ban_ids.empty() && penalty_ids.empty()) {
      return greedy ? greedy_ : sampler.Sample(logits_, params);
    }
    std::vector<float> row = logits_;
    for (const int32_t id : penalty_ids) row[size_t(id)] -= penalty;
    for (const int32_t id : ban_ids) {
      row[size_t(id)] = -std::numeric_limits<float>::infinity();
    }
    return greedy ? int32_t(std::ranges::max_element(row) - row.begin())
                  : sampler.Sample(row, params);
  }

  std::string Generate(const Value& request, Value& reply) {
    if (position_ == 0) return "nothing fed yet";
    const Clock::time_point start = Clock::now();
    const int64_t max_tokens = int64_t(NumberOf(request, "max_tokens", 1));
    const int64_t break_after = int64_t(NumberOf(request, "break_after", 0));
    const std::vector<int32_t> stop_ids = IdsOf(request, "stop_ids");
    const std::vector<int32_t> ban_ids = IdsOf(request, "ban_ids");
    const std::vector<int32_t> penalty_ids = IdsOf(request, "penalty_ids");
    const float penalty = float(NumberOf(request, "penalty", 0));
    const auto known = [this](int32_t id) {
      return id >= 0 && size_t(id) < logits_.size();
    };
    if (!std::ranges::all_of(ban_ids, known)) return "bad ban_ids";
    if (!std::ranges::all_of(penalty_ids, known)) return "bad penalty_ids";
    std::string break_on = TextOf(request, "break_on");
    if (break_on.empty()) break_on = "\n\n";
    server::SamplingParams params;
    params.temperature = float(NumberOf(request, "temperature", 1));
    server::Sampler sampler(uint64_t(NumberOf(request, "seed", 0)));

    std::vector<int32_t> ids;
    std::string finish = "max";
    int32_t stop_id = -1;
    while (int64_t(ids.size()) < max_tokens) {
      if (position_ >= engine_.max_context()) {
        finish = "context";
        break;
      }
      const int32_t token = Choose(sampler, params, ban_ids, penalty_ids, penalty);
      if (std::ranges::find(stop_ids, token) != stop_ids.end()) {
        finish = "stop";
        stop_id = token;
        break;
      }
      if (!Advance({&token, 1}, position_)) return "forward failed";
      ids.push_back(token);
      generated_.push_back(token);
      if (server::DetectRepetitionLoop(generated_).period > 0) {
        finish = "loop";
        break;
      }
      if (break_after > 0 && int64_t(ids.size()) >= break_after &&
          engine_.tokenizer().Decode(token).find(break_on) !=
              std::string::npos) {
        finish = "break";
        break;
      }
    }
    Put(reply, "ids", Ids(ids));
    Put(reply, "text", Text(Decode(ids)));
    Put(reply, "finish", Text(finish));
    Put(reply, "stop_id", Number(stop_id));
    Put(reply, "position", Number(position_));
    Put(reply, "ms", Number(MsSince(start)));
    return "";
  }

  /// Drops the marks that rely on cached rows from position `from` on: those
  /// rows are about to be replaced.
  void ForgetMarks(int32_t from) {
    std::erase_if(marks_,
                  [&](const Marked& m) { return m.at.position > from; });
  }

  std::string Mark(int64_t within) {
    if (position_ == 0) return "nothing fed yet";
    Marked m{{position_, greedy_, logits_, {}, {}, generated_}, within};
    for (int i = 0; i < engine::Engine::kMarks; ++i) {
      const bool taken =
          std::ranges::find(marks_, i, &Marked::device) != marks_.end();
      if (m.device >= 0 || taken || within > engine_.MaxRewind()) continue;
      if (engine_.Mark(i)) m.device = i;
    }
    if (m.device < 0) {
      m.at.state.resize(size_t(engine_.StateBytes()));
      if (!engine_.SaveState(m.at.state)) return "mark failed";
    }
    marks_.push_back(std::move(m));
    return "";
  }

  std::string Rewind() {
    if (marks_.empty()) return "no mark";
    Marked m = std::move(marks_.back());
    marks_.pop_back();
    if (m.device >= 0 ? !engine_.Rewind(m.device, m.at.position)
                      : !engine_.RestoreState(m.at.state, m.at.position)) {
      return "rewind failed";
    }
    Return(m.at);
    return "";
  }

  /// The session's own part of going back to a snapshot.
  void Return(const Snapshot& s) {
    position_ = s.position;
    greedy_ = s.greedy;
    logits_ = s.logits;
    generated_ = s.generated;
  }

  std::string Save(const std::string& slot) {
    Snapshot s{position_, greedy_, logits_, {}, {}, generated_};
    s.state.resize(size_t(engine_.StateBytes()));
    s.kv.resize(size_t(position_ * engine_.KvRowBytes()));
    if (!engine_.SaveState(s.state) ||
        !engine_.SaveKvRows(0, position_, s.kv)) {
      return "save failed";
    }
    slots_[slot] = std::move(s);
    return "";
  }

  std::string Restore(const std::string& slot) {
    const auto it = slots_.find(slot);
    if (it == slots_.end()) return "no such slot";
    const Snapshot& s = it->second;
    ForgetMarks(0);
    if (!engine_.RestoreKvRows(0, s.position, s.kv) ||
        !engine_.RestoreState(s.state, s.position)) {
      return "restore failed";
    }
    Return(s);
    return "";
  }

  std::string Drop(const Value& request) {
    const int32_t count = int32_t(NumberOf(request, "count", 0));
    const int32_t first = int32_t(NumberOf(request, "first", -1));
    std::span<const uint8_t> earlier;
    if (const std::string slot = TextOf(request, "window_from");
        !slot.empty()) {
      const auto it = slots_.find(slot);
      if (it == slots_.end() || it->second.position != first) {
        return "window_from is not a slot saved at first";
      }
      earlier = it->second.state;
    }
    ForgetMarks(first);
    if (!engine::DropPositions(engine_, first, count, position_, earlier)) {
      return "drop refused";
    }
    position_ -= count;
    return "";
  }

  std::string Contrast(const Value& request) {
    using models::LoopContrast;
    const std::string mode = TextOf(request, "mode");
    LoopContrast contrast = LoopContrast::kOff;
    if (mode == "hidden") {
      contrast = LoopContrast::kHidden;
    } else if (mode == "logits") {
      contrast = LoopContrast::kLogits;
    } else if (mode != "off") {
      return "unknown contrast mode";
    }
    const float omega = float(NumberOf(request, "omega", 0));
    const float sure = float(NumberOf(request, "sure", 1));
    return engine_.SetLoopContrast(contrast, omega, sure)
               ? ""
               : "no loop to contrast, or a bad omega or sure";
  }

  std::string WriteLogits(const std::string& path) const {
    return WriteFile(path, {reinterpret_cast<const uint8_t*>(logits_.data()),
                            logits_.size() * sizeof(float)});
  }

  /// Replaces the file at `path` with bytes; the reason on failure, else "".
  static std::string WriteFile(const std::string& path,
                               std::span<const uint8_t> bytes) {
    FILE* out = std::fopen(path.c_str(), "wb");
    if (out == nullptr) return "cannot write " + path;
    const size_t written = std::fwrite(bytes.data(), 1, bytes.size(), out);
    return std::fclose(out) == 0 && written == bytes.size() ? ""
                                                            : "write failed";
  }

  /// Whether [first, first + count) are positions the sequence holds.
  bool Holds(int64_t first, int64_t count) const {
    return first >= 0 && count > 0 && first + count <= position_;
  }

  std::string ReadKv(const Value& request) {
    const int64_t first = int64_t(NumberOf(request, "first", -1));
    const int64_t count = int64_t(NumberOf(request, "count", 0));
    if (!Holds(first, count)) return "no such rows";
    std::vector<uint8_t> rows(size_t(count * engine_.KvRowBytes()));
    if (rows.empty()) return "this model has no full-attention rows";
    if (!engine_.SaveKvRows(first, count, rows)) return "read_kv failed";
    return WriteFile(TextOf(request, "path"), rows);
  }

  /// Overwrites rows in place: an experiment's edit, nothing checks that the
  /// new contents belong to the tokens at those positions.
  std::string WriteKv(const Value& request) {
    const std::string path = TextOf(request, "path");
    std::ifstream in(path, std::ios::binary);
    if (!in) return "cannot read " + path;
    const std::vector<char> raw{std::istreambuf_iterator<char>(in), {}};
    const std::span<const uint8_t> rows{
        reinterpret_cast<const uint8_t*>(raw.data()), raw.size()};
    const int64_t row = engine_.KvRowBytes();
    if (row == 0 || int64_t(rows.size()) % row != 0) return "bad row bytes";
    const int64_t first = int64_t(NumberOf(request, "first", -1));
    const int64_t count = int64_t(rows.size()) / row;
    if (!Holds(first, count)) return "no such rows";
    ForgetMarks(int32_t(first));
    return engine_.RestoreKvRows(first, count, rows) ? "" : "write_kv failed";
  }

  engine::Engine& engine_;
  int32_t position_ = 0;            // tokens the sequence holds
  int32_t greedy_ = -1;             // argmax after the last token
  std::vector<float> logits_;       // row after the last token
  std::vector<int32_t> generated_;  // for loop detection
  std::map<std::string, Snapshot> slots_;
  std::vector<Marked> marks_;  // the innermost last
};

}  // namespace odana::eval
