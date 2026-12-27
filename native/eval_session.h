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
//             penalty_ids, break_after, break_on, min_p, target_ent, ent_kp,
//             ent_ki, ent_hysteresis, temp_min, temp_max, repel_low,
//             repel_after, repel_pen, gate_ent, gate_streak, cool_ent,
//             cool_after, dry_multiplier, dry_base, dry_allowed_length}
//       -> {ids, text, finish, stop_id, position, ms}
//   save {slot} / restore {slot} / forget {slot} -> {position}
//   mark {within} / rewind -> {position}   back to the last mark (they nest)
//   drop {first, count, window_from} -> {position, ms}
//   contrast {mode, omega, sure} -> {position}
//   logits {path} / early_logits {path} / mid_logits {path} -> {position}
//   topk_logits {k} -> {ids, values, probs, position, ms}
//   choice_probs {ids} -> {probs, logprobs, position, ms}
//   token_stats {ids, restart, score_from} -> {position, ms, lp, ent, top1,
//                                              margin, early_lp, delta_p,
//                                              jsd, flip}
//   read_kv {path, first, count} / write_kv {path, first} -> {position, ms}
// Every token in a generate reply has been fed; a stop id has not.
//
// Leaves to others: what to feed and compare (tools/thinking_notes), chat
// parsing, HTTP (native/server).
//
// Extending: a new request is one method and one line in Handle.

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "engine/drop_positions.h"
#include "engine/engine.h"
#include "models/debug_probe.h"
#include "server/chat_template.h"
#include "server/decode_controller.h"
#include "server/json.h"
#include "server/sampler.h"

namespace odana::eval {

class Session {
 public:
  explicit Session(engine::Engine& engine) : engine_(engine) {}
  ~Session() {
    if (dbg_attached_) engine_.SetDebugProbe(nullptr);
  }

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

  static constexpr size_t kLanes = 16;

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
  static Value Double(double x) {
    Value v;
    v.kind = Kind::kNumber;
    v.is_integer = false;
    v.number = x;
    return v;
  }
  static Value Doubles(const std::vector<double>& xs) {
    Value v;
    v.kind = Kind::kArray;
    v.items.reserve(xs.size());
    for (const double x : xs) v.items.push_back(Double(x));
    return v;
  }
  static Value Ids(const std::vector<int32_t>& ids) {
    Value v;
    v.kind = Kind::kArray;
    v.items.reserve(ids.size());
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
    return v && v->kind == Kind::kNumber && std::isfinite(v->number)
               ? v->number
               : none;
  }
  static bool ToInt64(const Value& v, int64_t* out) {
    if (v.kind != Kind::kNumber) return false;
    if (v.is_integer) {
      *out = v.integer;
      return true;
    }
    if (!std::isfinite(v.number) ||
        v.number < double(std::numeric_limits<int64_t>::min()) ||
        v.number >= 9223372036854775808.0) {
      return false;
    }
    *out = int64_t(v.number);
    return true;
  }
  static int64_t IntOf(const Value& request, const char* key, int64_t none) {
    const Value* v = request.Find(key);
    int64_t out = none;
    return v && ToInt64(*v, &out) ? out : none;
  }
  static std::string TextOf(const Value& request, const char* key) {
    const Value* v = request.Find(key);
    return v && v->IsString() ? v->text : std::string();
  }
  static bool ParseIds(const Value& request, const char* key,
                       std::vector<int32_t>* out, bool required = false) {
    out->clear();
    const Value* v = request.Find(key);
    if (!v) return !required;
    if (!v->IsArray()) return false;
    out->reserve(v->items.size());
    for (const Value& item : v->items) {
      int64_t id = 0;
      if (!ToInt64(item, &id) ||
          id < std::numeric_limits<int32_t>::min() ||
          id > std::numeric_limits<int32_t>::max()) {
        out->clear();
        return false;
      }
      out->push_back(int32_t(id));
    }
    return true;
  }
  static int64_t MsSince(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() -
                                                                 start)
        .count();
  }

  /// Drops cached logits so callers cannot observe stale probabilities after
  /// state edits (Drop, WriteKv, failed Restore).
  void InvalidateLogits() {
    greedy_ = -1;
    logits_.clear();
    early_logits_.clear();
    mid_logits_.clear();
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
      std::vector<int32_t> ids;
      if (!ParseIds(request, "ids", &ids)) return "bad ids";
      Put(reply, "text", Text(Decode(ids)));
      return "";
    }
    if (op == "render") return Render(request, reply);
    if (op == "generate") return Generate(request, reply);
    if (op == "token_stats") return TokenStats(request, reply);
    if (op == "topk_logits") return TopKLogits(request, reply);
    if (op == "choice_probs") return ChoiceProbs(request, reply);
    if (op == "dbg_topology") return DbgTopology(reply);
    if (op == "dbg_clear") return DbgClear(request);
    if (op == "dbg_rule") return DbgRule(request);
    if (op == "dbg_watch") return DbgWatch(request);
    if (op == "dbg_dump") return DbgDump(request);
    if (op == "dbg_report") return DbgReport(reply);
    if (op == "dbg_saliency") return DbgSaliency(reply);
    std::string error = "unknown op: " + op;
    const Clock::time_point start = Clock::now();
    if (op == "feed") error = Feed(request);
    if (op == "save") error = Save(TextOf(request, "slot"));
    if (op == "mark") error = Mark(IntOf(request, "within", 0));
    if (op == "rewind") error = Rewind();
    if (op == "restore") error = Restore(TextOf(request, "slot"));
    if (op == "forget") {
      error = slots_.erase(TextOf(request, "slot")) ? "" : "no such slot";
    }
    if (op == "drop") error = Drop(request);
    if (op == "contrast") error = Contrast(request);
    if (op == "logits") error = WriteLogits(TextOf(request, "path"));
    if (op == "early_logits") error = WriteEarlyLogits(TextOf(request, "path"));
    if (op == "mid_logits") error = WriteMidLogits(TextOf(request, "path"));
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
    std::vector<int32_t> ids;
    if (!ParseIds(request, "ids", &ids, true)) return "bad ids";
    const Value* restart = request.Find("restart");
    const int32_t at = restart && restart->boolean ? 0 : position_;
    const auto valid = [&](int32_t id) {
      return id >= 0 && id < engine_.vocab();
    };
    if (ids.empty() || !std::ranges::all_of(ids, valid)) return "bad ids";
    if (int64_t(at) + int64_t(ids.size()) > engine_.max_context()) {
      return "context full";
    }
    if (!Advance(ids, at)) return "forward failed";
    if (at == 0) generated_.clear();
    ForgetMarks(at);
    return "";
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
    const auto early = engine_.EarlyLogits();
    if (early.empty()) {
      early_logits_.clear();
    } else {
      early_logits_.assign(early.begin(), early.end());
    }
    const auto mid = engine_.MidLogits();
    if (mid.empty()) {
      mid_logits_.clear();
    } else {
      mid_logits_.assign(mid.begin(), mid.end());
    }
    return true;
  }

  std::string Generate(const Value& request, Value& reply) {
    if (position_ == 0 || logits_.empty()) return "nothing fed yet";
    const Clock::time_point start = Clock::now();
    const int64_t max_tokens = IntOf(request, "max_tokens", 1);
    const int64_t break_after = IntOf(request, "break_after", 0);
    std::vector<int32_t> stop_ids, ban_ids, penalty_ids;
    if (!ParseIds(request, "stop_ids", &stop_ids)) return "bad stop_ids";
    if (!ParseIds(request, "ban_ids", &ban_ids)) return "bad ban_ids";
    if (!ParseIds(request, "penalty_ids", &penalty_ids)) {
      return "bad penalty_ids";
    }
    const float penalty = float(NumberOf(request, "penalty", 0));
    const auto known = [this](int32_t id) {
      return id >= 0 && size_t(id) < logits_.size();
    };
    if (!std::ranges::all_of(ban_ids, known)) return "bad ban_ids";
    if (!std::ranges::all_of(penalty_ids, known)) return "bad penalty_ids";
    std::string break_on = TextOf(request, "break_on");
    if (break_on.empty()) break_on = "\n\n";

    server::DecodeConfig cfg{};
    cfg.sampling.temperature = float(NumberOf(request, "temperature", 1));
    cfg.sampling.top_k = int32_t(IntOf(request, "top_k", 0));
    cfg.sampling.top_p = float(NumberOf(request, "top_p", 1));
    cfg.sampling.min_p = float(NumberOf(request, "min_p", 0));
    cfg.target_ent = float(NumberOf(request, "target_ent", 0));
    cfg.ent_kp = float(NumberOf(request, "ent_kp", 0.6));
    cfg.ent_ki = float(NumberOf(request, "ent_ki", 0.0));
    cfg.ent_hysteresis = float(NumberOf(request, "ent_hysteresis", 0.0));
    cfg.temp_min = float(NumberOf(request, "temp_min", 0.3));
    cfg.temp_max = float(NumberOf(request, "temp_max", 1.35));
    cfg.repel_low = float(NumberOf(request, "repel_low", 0));
    cfg.repel_after = IntOf(request, "repel_after", 32);
    cfg.repel_pen = float(NumberOf(request, "repel_pen", 1.5));
    cfg.gate_ent = float(NumberOf(request, "gate_ent", 0.0));
    cfg.gate_streak = IntOf(request, "gate_streak", 24);
    cfg.cool_ent = float(NumberOf(request, "cool_ent", 0.75));
    cfg.cool_after = IntOf(request, "cool_after", 16);
    cfg.dry_multiplier = float(NumberOf(request, "dry_multiplier", 0.0));
    cfg.dry_base = float(NumberOf(request, "dry_base", 1.75));
    cfg.dry_allowed_length = int32_t(IntOf(request, "dry_allowed_length", 2));
    server::DecodeController controller(cfg);
    server::Sampler sampler(uint64_t(IntOf(request, "seed", 0)));

    std::vector<int32_t> ids;
    std::string tail;  // rolling tail for multi-token break_on matching
    std::string finish = "max";
    int32_t stop_id = -1;
    while (int64_t(ids.size()) < max_tokens) {
      if (position_ >= engine_.max_context()) {
        finish = "context";
        break;
      }
      const int32_t token = controller.Step(
          sampler, logits_, greedy_, generated_, ban_ids, penalty_ids, penalty);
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
      if (break_after > 0) {
        tail += engine_.tokenizer().Decode(token);
        if (int64_t(ids.size()) >= break_after &&
            tail.find(break_on) != std::string::npos) {
          finish = "break";
          break;
        }
        const size_t keep = break_on.size() > 1 ? break_on.size() - 1 : 0;
        if (tail.size() > keep * 4 + 64) {
          tail.erase(0, tail.size() - keep);
        }
      }
    }
    Put(reply, "ids", Ids(ids));
    Put(reply, "text", Text(Decode(ids)));
    Put(reply, "finish", Text(finish));
    Put(reply, "stop_id", Number(stop_id));
    Put(reply, "position", Number(position_));
    Put(reply, "ms", Number(MsSince(start)));
    if (controller.tracks_entropy() && controller.stats().ent_count > 0) {
      Put(reply, "ent_mean", Double(controller.stats().ent_mean()));
      Put(reply, "temp_mean", Double(controller.stats().temp_mean()));
      Put(reply, "repel_steps", Number(controller.stats().repel_steps));
      if (controller.uses_gate()) {
        Put(reply, "gate_trips", Number(controller.stats().gate_trips));
        Put(reply, "gated_steps", Number(controller.stats().gated_steps));
      }
    }
    return "";
  }

  /// Drops the marks that rely on cached rows from position `from` on.
  void ForgetMarks(int32_t from) {
    std::erase_if(marks_,
                  [&](const Marked& m) { return m.at.position > from; });
  }

  std::string Mark(int64_t within) {
    if (position_ == 0) return "nothing fed yet";
    if (within < 0) return "negative within";
    Marked m{{position_, greedy_, logits_, {}, {}, generated_}, within};
    for (int i = 0; i < engine::Engine::kMarks; ++i) {
      const bool taken =
          std::ranges::find(marks_, i, &Marked::device) != marks_.end();
      if (m.device >= 0 || taken || within > engine_.MaxRewind()) continue;
      if (engine_.Mark(i)) m.device = i;
    }
    if (m.device < 0) {
      const int64_t sb = engine_.StateBytes();
      if (sb < 0) return "mark failed";
      m.at.state.resize(size_t(sb));
      if (!engine_.SaveState(m.at.state)) return "mark failed";
    }
    marks_.push_back(std::move(m));
    return "";
  }

  std::string Rewind() {
    if (marks_.empty()) return "no mark";
    const Marked& m = marks_.back();
    if (m.device >= 0 ? !engine_.Rewind(m.device, m.at.position)
                      : !engine_.RestoreState(m.at.state, m.at.position)) {
      return "rewind failed";
    }
    Snapshot target = std::move(marks_.back().at);
    marks_.pop_back();
    Return(target);
    return "";
  }

  void Return(const Snapshot& s) {
    position_ = s.position;
    greedy_ = s.greedy;
    logits_ = s.logits;
    early_logits_.clear();
    mid_logits_.clear();
    generated_ = s.generated;
  }

  std::string Save(const std::string& slot) {
    const int64_t sb = engine_.StateBytes();
    const int64_t rb = engine_.KvRowBytes();
    uint64_t kv_bytes = 0;
    if (sb < 0 || rb < 0 ||
        !CheckedMul(uint64_t(position_), uint64_t(rb), &kv_bytes)) {
      return "save failed";
    }
    Snapshot s{position_, greedy_, logits_, {}, {}, generated_};
    s.state.resize(size_t(sb));
    s.kv.resize(size_t(kv_bytes));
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
    if (!engine_.RestoreKvRows(0, s.position, s.kv) ||
        !engine_.RestoreState(s.state, s.position)) {
      InvalidateLogits();
      return "restore failed";
    }
    ForgetMarks(0);
    Return(s);
    return "";
  }

  std::string Drop(const Value& request) {
    const int32_t count = int32_t(IntOf(request, "count", 0));
    const int32_t first = int32_t(IntOf(request, "first", -1));
    std::span<const uint8_t> earlier;
    if (const std::string slot = TextOf(request, "window_from");
        !slot.empty()) {
      const auto it = slots_.find(slot);
      if (it == slots_.end() || it->second.position != first) {
        return "window_from is not a slot saved at first";
      }
      earlier = it->second.state;
    }
    if (!engine::DropPositions(engine_, first, count, position_, earlier)) {
      return "drop refused";
    }
    ForgetMarks(first);
    position_ -= count;
    InvalidateLogits();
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
    } else if (mode == "aitken") {
      contrast = LoopContrast::kAitken;
    } else if (mode != "off") {
      return "unknown contrast mode";
    }
    const float omega = float(NumberOf(request, "omega", 0));
    const float sure = float(NumberOf(request, "sure", 1));
    return engine_.SetLoopContrast(contrast, omega, sure)
               ? ""
               : "no loop to contrast, or a bad omega or sure";
  }

  static std::string WriteFloatFile(const std::string& path,
                                    const std::vector<float>& values) {
    return WriteFile(path, std::as_bytes(std::span<const float>(values)));
  }

  std::string WriteLogits(const std::string& path) const {
    return WriteFloatFile(path, logits_);
  }

  std::string WriteEarlyLogits(const std::string& path) const {
    if (early_logits_.empty()) return "no early logits";
    return WriteFloatFile(path, early_logits_);
  }

  std::string WriteMidLogits(const std::string& path) const {
    if (mid_logits_.empty()) return "no mid logits";
    return WriteFloatFile(path, mid_logits_);
  }

  /// In-process top-k logits (avoids writing full-vocab rows to disk).
  std::string TopKLogits(const Value& request, Value& reply) const {
    if (logits_.empty()) return "nothing fed yet";
    const Clock::time_point start = Clock::now();
    const int64_t k_req = IntOf(request, "k", 16);
    if (k_req <= 0) return "bad k";
    const size_t k = std::min(size_t(k_req), logits_.size());
    std::vector<int32_t> order(logits_.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + ptrdiff_t(k), order.end(),
                      [&](int32_t a, int32_t b) {
                        return logits_[size_t(a)] > logits_[size_t(b)] ||
                               (logits_[size_t(a)] == logits_[size_t(b)] &&
                                a < b);
                      });
    order.resize(k);
    const double lse = LogSumExp16(logits_);
    if (!std::isfinite(lse)) return "non-finite logits";
    std::vector<double> values;
    std::vector<double> probs;
    values.reserve(k);
    probs.reserve(k);
    for (const int32_t id : order) {
      const double v = double(logits_[size_t(id)]);
      values.push_back(v);
      probs.push_back(std::exp(v - lse));
    }
    Put(reply, "ids", Ids(order));
    Put(reply, "values", Doubles(values));
    Put(reply, "probs", Doubles(probs));
    Put(reply, "position", Number(position_));
    Put(reply, "ms", Number(MsSince(start)));
    return "";
  }

  /// In-process softmax probabilities & logprobs for candidate token ids.
  std::string ChoiceProbs(const Value& request, Value& reply) const {
    if (logits_.empty()) return "nothing fed yet";
    const Clock::time_point start = Clock::now();
    std::vector<int32_t> ids;
    if (!ParseIds(request, "ids", &ids, true) || ids.empty()) return "bad ids";
    for (const int32_t id : ids) {
      if (id < 0 || size_t(id) >= logits_.size()) return "bad ids";
    }
    const double lse = LogSumExp16(logits_);
    if (!std::isfinite(lse)) return "non-finite logits";
    std::vector<double> probs, logprobs;
    probs.reserve(ids.size());
    logprobs.reserve(ids.size());
    for (const int32_t id : ids) {
      const double lp = double(logits_[size_t(id)]) - lse;
      logprobs.push_back(lp);
      probs.push_back(std::exp(lp));
    }
    Put(reply, "probs", Doubles(probs));
    Put(reply, "logprobs", Doubles(logprobs));
    Put(reply, "position", Number(position_));
    Put(reply, "ms", Number(MsSince(start)));
    return "";
  }

  /// 16-lane SIMD-friendly log-sum-exp over a logit row.
  static double LogSumExp16(std::span<const float> z) {
    std::array<float, kLanes> max_lanes;
    max_lanes.fill(-std::numeric_limits<float>::infinity());
    size_t i = 0;
    for (; i + kLanes <= z.size(); i += kLanes) {
      for (size_t j = 0; j < kLanes; ++j) {
        if (z[i + j] > max_lanes[j]) max_lanes[j] = z[i + j];
      }
    }
    float mx = *std::max_element(max_lanes.begin(), max_lanes.end());
    for (; i < z.size(); ++i) {
      if (z[i] > mx) mx = z[i];
    }
    if (!std::isfinite(mx)) return std::numeric_limits<double>::quiet_NaN();
    std::array<double, kLanes> sum_lanes{};
    i = 0;
    for (; i + kLanes <= z.size(); i += kLanes) {
      for (size_t j = 0; j < kLanes; ++j) {
        sum_lanes[j] += std::exp(double(z[i + j] - mx));
      }
    }
    double sum = std::accumulate(sum_lanes.begin(), sum_lanes.end(), 0.0);
    for (; i < z.size(); ++i) sum += std::exp(double(z[i] - mx));
    return (sum > 0.0 && std::isfinite(sum))
               ? double(mx) + std::log(sum)
               : std::numeric_limits<double>::quiet_NaN();
  }

  /// Softmax summary of logits row `z` and optional first-pass row `z1`.
  static void ComputeRowStats(const std::vector<float>& z,
                              const std::vector<float>& z1, int32_t target,
                              std::vector<double>& lp, std::vector<double>& ent,
                              std::vector<double>& top1,
                              std::vector<double>& margin,
                              std::vector<double>& early_lp,
                              std::vector<double>& delta_p,
                              std::vector<double>& jsd,
                              std::vector<int32_t>& flip) {
    const size_t n = z.size();
    float max3 = z[0], second3 = -std::numeric_limits<float>::infinity();
    size_t argmax3 = 0;
    for (size_t v = 1; v < n; ++v) {
      if (z[v] > max3) {
        second3 = max3;
        max3 = z[v];
        argmax3 = v;
      } else if (z[v] > second3) {
        second3 = z[v];
      }
    }
    const double lse_abs3 = LogSumExp16(z);
    const double h3 = server::EntropyOf(z);
    const double lp3 = double(z[size_t(target)]) - lse_abs3;
    const double p3_top = std::exp(double(max3) - lse_abs3);
    const double p3_sec = std::exp(double(second3) - lse_abs3);
    lp.push_back(lp3);
    ent.push_back(h3);
    top1.push_back(p3_top);
    margin.push_back(p3_top - p3_sec);

    if (z1.size() == n) {
      float max1 = z1[0];
      size_t argmax1 = 0;
      for (size_t v = 1; v < n; ++v) {
        if (z1[v] > max1) {
          max1 = z1[v];
          argmax1 = v;
        }
      }
      const double lse_abs1 = LogSumExp16(z1);
      const double lp1 = double(z1[size_t(target)]) - lse_abs1;
      std::array<double, kLanes> div_lanes{};
      size_t v = 0;
      const auto acc_jsd = [&](size_t idx, double& acc) {
        const double p1 = std::exp(double(z1[idx]) - lse_abs1);
        const double p3 = std::exp(double(z[idx]) - lse_abs3);
        const double m = 0.5 * (p1 + p3);
        if (p1 > 0.0) acc += p1 * std::log(p1 / m);
        if (p3 > 0.0) acc += p3 * std::log(p3 / m);
      };
      for (; v + kLanes <= n; v += kLanes) {
        for (size_t j = 0; j < kLanes; ++j) acc_jsd(v + j, div_lanes[j]);
      }
      double div = std::accumulate(div_lanes.begin(), div_lanes.end(), 0.0);
      for (; v < n; ++v) acc_jsd(v, div);
      early_lp.push_back(lp1);
      delta_p.push_back(std::exp(lp3) - std::exp(lp1));
      jsd.push_back(0.5 * div);
      flip.push_back(argmax1 != argmax3 ? 1 : 0);
    }
  }

  std::string TokenStats(const Value& request, Value& reply) {
    const Clock::time_point start = Clock::now();
    std::vector<int32_t> ids;
    if (!ParseIds(request, "ids", &ids, true)) return "bad ids";
    const Value* restart = request.Find("restart");
    const int32_t start_at = restart && restart->boolean ? 0 : position_;
    const auto valid = [&](int32_t id) {
      return id >= 0 && id < engine_.vocab();
    };
    if (ids.empty() || !std::ranges::all_of(ids, valid)) return "bad ids";
    if (int64_t(start_at) + int64_t(ids.size()) > engine_.max_context()) {
      return "context full";
    }
    const int64_t score_from =
        std::clamp<int64_t>(IntOf(request, "score_from", 0), 0,
                            int64_t(ids.size()));
    std::vector<double> lp, ent, top1, margin, early_lp, delta_p, jsd;
    std::vector<int32_t> flip;
    bool did_reset = false;
    int32_t at = start_at;
    size_t i = 0;
    // Batch-prefill prefix tokens before score_from in one forward call.
    if (score_from > 0) {
      const std::span<const int32_t> prefix(ids.data(), size_t(score_from));
      if (!Advance(prefix, at)) return "forward failed";
      if (at == 0) {
        generated_.clear();
        ForgetMarks(0);
        did_reset = true;
      }
      at = position_;
      i = size_t(score_from);
    }
    for (; i < ids.size(); ++i) {
      if (at > 0 && !logits_.empty()) {
        ComputeRowStats(logits_, early_logits_, ids[i], lp, ent, top1, margin,
                        early_lp, delta_p, jsd, flip);
      }
      if (!Advance({&ids[i], 1}, at)) return "forward failed";
      if (!did_reset && at == 0) {
        generated_.clear();
        ForgetMarks(0);
        did_reset = true;
      }
      at = position_;
    }
    Put(reply, "position", Number(position_));
    Put(reply, "ms", Number(MsSince(start)));
    Put(reply, "lp", Doubles(lp));
    Put(reply, "ent", Doubles(ent));
    Put(reply, "top1", Doubles(top1));
    Put(reply, "margin", Doubles(margin));
    Put(reply, "early_lp", Doubles(early_lp));
    Put(reply, "delta_p", Doubles(delta_p));
    Put(reply, "jsd", Doubles(jsd));
    Put(reply, "flip", Ids(flip));
    return "";
  }

  /// Replaces the file at `path` with bytes; the reason on failure, else "".
  static std::string WriteFile(const std::string& path,
                               std::span<const std::byte> bytes) {
    FILE* out = std::fopen(path.c_str(), "wb");
    if (out == nullptr) return "cannot write " + path;
    const size_t written = std::fwrite(bytes.data(), 1, bytes.size(), out);
    return std::fclose(out) == 0 && written == bytes.size() ? ""
                                                            : "write failed";
  }

  /// Reads an entire binary file using a single sized allocation and fread.
  static bool ReadBinaryFile(const std::string& path,
                             std::vector<uint8_t>* out) {
    FILE* in = std::fopen(path.c_str(), "rb");
    if (in == nullptr) return false;
    const bool ok_seek = std::fseek(in, 0, SEEK_END) == 0;
    const long size = ok_seek ? std::ftell(in) : -1;
    if (size < 0 || std::fseek(in, 0, SEEK_SET) != 0) {
      std::fclose(in);
      return false;
    }
    out->resize(size_t(size));
    const size_t got =
        size == 0 ? 0 : std::fread(out->data(), 1, size_t(size), in);
    const bool closed = std::fclose(in) == 0;
    return closed && got == size_t(size);
  }

  /// Whether [first, first + count) are positions the sequence holds.
  bool Holds(int64_t first, int64_t count) const {
    return first >= 0 && count > 0 && first <= position_ &&
           count <= position_ - first;
  }

  std::string ReadKv(const Value& request) {
    const int64_t first = IntOf(request, "first", -1);
    const int64_t count = IntOf(request, "count", 0);
    if (!Holds(first, count)) return "no such rows";
    uint64_t bytes = 0;
    const int64_t rb = engine_.KvRowBytes();
    if (rb <= 0 || !CheckedMul(uint64_t(count), uint64_t(rb), &bytes)) {
      return "this model has no full-attention rows";
    }
    std::vector<uint8_t> rows(static_cast<size_t>(bytes));
    if (!engine_.SaveKvRows(first, count, rows)) return "read_kv failed";
    return WriteFile(TextOf(request, "path"),
                     std::as_bytes(std::span<const uint8_t>(rows)));
  }

  /// Overwrites rows in place: an experiment's edit, nothing checks that the
  /// new contents belong to the tokens at those positions.
  std::string WriteKv(const Value& request) {
    const std::string path = TextOf(request, "path");
    std::vector<uint8_t> rows;
    if (!ReadBinaryFile(path, &rows)) return "cannot read " + path;
    const int64_t row = engine_.KvRowBytes();
    if (row == 0 || int64_t(rows.size()) % row != 0) return "bad row bytes";
    const int64_t first = IntOf(request, "first", -1);
    const int64_t count = int64_t(rows.size()) / row;
    if (!Holds(first, count)) return "no such rows";
    if (!engine_.RestoreKvRows(first, count, rows)) return "write_kv failed";
    ForgetMarks(int32_t(first));
    InvalidateLogits();
    return "";
  }

  static bool ParseDebugSub(const std::string& name,
                            models::DebugSubOp* out) {
    using models::DebugSubOp;
    if (name.empty() || name == "all") {
      *out = DebugSubOp::kAll;
      return true;
    }
    if (name == "attn") {
      *out = DebugSubOp::kAttn;
      return true;
    }
    if (name == "ffn") {
      *out = DebugSubOp::kFfn;
      return true;
    }
    if (name == "gdp") {
      *out = DebugSubOp::kGdp;
      return true;
    }
    if (name == "adapter") {
      *out = DebugSubOp::kAdapter;
      return true;
    }
    if (name == "loop_ctrl") {
      *out = DebugSubOp::kLoopCtrl;
      return true;
    }
    return false;
  }

  std::string EnsureDebugProbe() {
    if (dbg_attached_) return "";
    dbg_topo_ = engine_.DescribeTopology();
    if (dbg_topo_.layer_count <= 0 || dbg_topo_.dim <= 0) {
      return "model does not support debug probe";
    }
    const int64_t vocab = engine_.vocab();
    if (vocab <= 0) return "invalid vocab size";
    const size_t dim = size_t(dbg_topo_.dim);
    dbg_x_before_.assign(dim, 0.0f);
    dbg_x_after_.assign(dim, 0.0f);
    dbg_dx_prev_.assign(size_t(models::kMaxDebugLayers) * dim, 0.0f);
    dbg_patch_tmp_.assign(dim, 0.0f);
    dbg_dump_buf_.assign(size_t(models::kMaxDumpSlots) * dim, 0.0f);
    dbg_lens_logits_.assign(size_t(vocab), 0.0f);
    if (dbg_topo_.experts > 0) {
      dbg_saliency_.assign(
          size_t(dbg_topo_.layer_count) * size_t(dbg_topo_.experts), 0.0);
    } else {
      dbg_saliency_.clear();
    }
    probe_ = {};
    probe_.x_before = {dbg_x_before_.data(), dbg_x_before_.size()};
    probe_.x_after = {dbg_x_after_.data(), dbg_x_after_.size()};
    probe_.dx_prev = {dbg_dx_prev_.data(), dbg_dx_prev_.size()};
    probe_.patch_tmp = {dbg_patch_tmp_.data(), dbg_patch_tmp_.size()};
    probe_.dump_buf = {dbg_dump_buf_.data(), dbg_dump_buf_.size()};
    probe_.lens_logits = {dbg_lens_logits_.data(), dbg_lens_logits_.size()};
    probe_.saliency = {dbg_saliency_.data(), dbg_saliency_.size()};
    probe_.dim = dbg_topo_.dim;
    probe_.vocab = int32_t(vocab);
    probe_.saliency_layers = dbg_topo_.layer_count;
    probe_.saliency_experts = dbg_topo_.experts;
    probe_.collect_saliency = (dbg_topo_.experts > 0);
    for (int32_t i = 0; i < dbg_topo_.layer_count; ++i) {
      probe_.saliency_layer_has_moe[i] = dbg_topo_.layers[i].moe;
    }
    engine_.SetDebugProbe(&probe_);
    dbg_attached_ = true;
    return "";
  }

  std::string DbgTopology(Value& reply) {
    const std::string err = EnsureDebugProbe();
    if (!err.empty()) return err;
    Put(reply, "arch", Text(dbg_topo_.arch));
    Put(reply, "dim", Number(dbg_topo_.dim));
    Put(reply, "n_loops", Number(dbg_topo_.n_loops));
    Put(reply, "experts", Number(dbg_topo_.experts));
    Put(reply, "used", Number(dbg_topo_.used));
    Value layers;
    layers.kind = Kind::kArray;
    layers.items.reserve(size_t(dbg_topo_.layer_count));
    for (int32_t i = 0; i < dbg_topo_.layer_count; ++i) {
      const models::DebugLayerInfo& info = dbg_topo_.layers[i];
      Value row = Object();
      Put(row, "layer", Number(info.layer));
      Put(row, "region", Text(models::DebugRegionName(info.region)));
      Value subs;
      subs.kind = Kind::kArray;
      for (uint8_t s = 0; s < info.sub_count; ++s) {
        subs.items.push_back(Text(models::DebugSubName(info.subs[s])));
      }
      Put(row, "subs", std::move(subs));
      Value moe;
      moe.kind = Kind::kBool;
      moe.boolean = info.moe;
      Put(row, "moe", std::move(moe));
      layers.items.push_back(std::move(row));
    }
    Put(reply, "layers", std::move(layers));
    return "";
  }

  std::string DbgClear(const Value& request) {
    const std::string err = EnsureDebugProbe();
    if (!err.empty()) return err;
    const Value* what_val = request.Find("what");
    const std::string what =
        what_val && what_val->IsString() ? what_val->text : "all";
    if (what == "rules") {
      probe_.ClearRules();
    } else if (what == "watches") {
      probe_.ClearWatches();
    } else if (what == "saliency") {
      probe_.ClearSaliency();
    } else if (what == "dumps") {
      probe_.ClearDumps();
      dbg_slots_.clear();
    } else if (what == "all") {
      probe_.ClearAll();
      dbg_slots_.clear();
    } else {
      return "unknown dbg_clear target: " + what;
    }
    return "";
  }

  std::string DbgRule(const Value& request) {
    const std::string err = EnsureDebugProbe();
    if (!err.empty()) return err;
    const std::string kind = TextOf(request, "kind");
    const int64_t pass = IntOf(request, "pass", -1);
    const int64_t layer = IntOf(request, "layer", -1);
    if (pass < -1 || pass >= dbg_topo_.n_loops) return "bad pass";
    if (layer < -1 || layer >= dbg_topo_.layer_count) return "bad layer";
    models::DebugSubOp sub = models::DebugSubOp::kAll;
    if (!ParseDebugSub(TextOf(request, "sub"), &sub)) return "bad sub";

    if (kind == "mask_experts") {
      if (dbg_topo_.experts <= 0) return "model has no experts";
      if (layer < 0) return "mask_experts requires a layer";
      std::vector<int32_t> off;
      if (!ParseIds(request, "off", &off, true)) return "bad off";
      uint32_t words[8] = {};
      for (const int32_t id : off) {
        if (id < 0 || id >= dbg_topo_.experts ||
            id >= models::kMaxDebugExperts) {
          return "expert id out of range";
        }
        words[size_t(id >> 5)] |= (1u << (id & 31));
      }
      probe_.SetExpertMask(int32_t(layer), words);
      return "";
    }

    if (probe_.rule_count >= models::kMaxDebugRules) {
      return "too many rules";
    }
    models::DebugRule rule{};
    rule.pass = int32_t(pass);
    rule.layer = int32_t(layer);
    rule.sub = sub;
    if (kind == "scale") {
      const double alpha = NumberOf(request, "alpha", 1.0);
      if (!std::isfinite(alpha)) return "bad alpha";
      rule.kind = models::DebugRuleKind::kScale;
      rule.alpha = float(alpha);
    } else if (kind == "patch") {
      const std::string slot = TextOf(request, "slot");
      const auto it = dbg_slots_.find(slot);
      if (it == dbg_slots_.end() || !probe_.slot_valid[it->second]) {
        return "unknown or empty slot: " + slot;
      }
      const double mix = NumberOf(request, "mix", 1.0);
      if (!std::isfinite(mix) || mix < 0.0 || mix > 1.0) return "bad mix";
      rule.kind = models::DebugRuleKind::kPatchAct;
      rule.slot = it->second;
      rule.mix = float(mix);
    } else {
      return "unknown rule kind: " + kind;
    }
    probe_.rules[probe_.rule_count++] = rule;
    return "";
  }

  std::string DbgWatch(const Value& request) {
    const std::string err = EnsureDebugProbe();
    if (!err.empty()) return err;
    if (probe_.watch_count >= models::kMaxDebugWatches) {
      return "too many watches";
    }
    const int64_t pass = IntOf(request, "pass", -1);
    const int64_t layer = IntOf(request, "layer", -1);
    if (pass < -1 || pass >= dbg_topo_.n_loops) return "bad pass";
    if (layer < -1 || layer >= dbg_topo_.layer_count) return "bad layer";
    models::DebugSubOp sub = models::DebugSubOp::kAll;
    if (!ParseDebugSub(TextOf(request, "sub"), &sub)) return "bad sub";
    const Value* lens_v = request.Find("logit_lens");
    const Value* exp_v = request.Find("experts");
    models::DebugWatch w{};
    w.pass = int32_t(pass);
    w.layer = int32_t(layer);
    w.sub = sub;
    w.logit_lens = (lens_v && lens_v->kind == Kind::kBool && lens_v->boolean);
    w.experts = (exp_v && exp_v->kind == Kind::kBool && exp_v->boolean);
    probe_.watches[probe_.watch_count++] = w;
    return "";
  }

  std::string DbgDump(const Value& request) {
    const std::string err = EnsureDebugProbe();
    if (!err.empty()) return err;
    const int64_t pass = IntOf(request, "pass", 0);
    const int64_t layer = IntOf(request, "layer", 0);
    if (pass < 0 || pass >= dbg_topo_.n_loops) return "bad pass";
    if (layer < 0 || layer >= dbg_topo_.layer_count) return "bad layer";
    models::DebugSubOp sub = models::DebugSubOp::kAll;
    if (!ParseDebugSub(TextOf(request, "sub"), &sub)) return "bad sub";
    const std::string slot_name = TextOf(request, "slot");
    if (slot_name.empty()) return "slot name required";
    int32_t slot_idx = -1;
    const auto it = dbg_slots_.find(slot_name);
    if (it != dbg_slots_.end()) {
      slot_idx = it->second;
    } else {
      if (int32_t(dbg_slots_.size()) >= models::kMaxDumpSlots) {
        return "too many dump slots";
      }
      slot_idx = int32_t(dbg_slots_.size());
      dbg_slots_[slot_name] = slot_idx;
    }
    models::DebugDumpReq req{};
    req.armed = true;
    req.pass = int32_t(pass);
    req.layer = int32_t(layer);
    req.sub = sub;
    req.slot = slot_idx;
    for (int32_t i = 0; i < probe_.dump_count; ++i) {
      if (probe_.dumps[i].slot == slot_idx) {
        probe_.dumps[i] = req;
        return "";
      }
    }
    probe_.dumps[probe_.dump_count++] = req;
    return "";
  }

  std::string DbgReport(Value& reply) {
    const std::string err = EnsureDebugProbe();
    if (!err.empty()) return err;
    Value entries;
    entries.kind = Kind::kArray;
    entries.items.reserve(size_t(probe_.entry_count));
    for (int32_t i = 0; i < probe_.entry_count; ++i) {
      const models::DebugWatchEntry& e = probe_.entries[i];
      Value row = Object();
      Put(row, "pass", Number(e.pass));
      Put(row, "layer", Number(e.layer));
      Put(row, "sub", Text(models::DebugSubName(e.sub)));
      Put(row, "norm_x", Double(double(e.norm_x)));
      Put(row, "norm_dx", Double(double(e.norm_dx)));
      Put(row, "block_influence", Double(double(e.block_influence)));
      if (e.has_cos_pass_delta) {
        Put(row, "cos_pass_delta", Double(double(e.cos_pass_delta)));
      } else {
        Value nul;
        nul.kind = Kind::kNull;
        Put(row, "cos_pass_delta", std::move(nul));
      }
      if (e.has_lens) {
        Value lens = Object();
        Put(lens, "entropy", Double(double(e.lens_entropy)));
        Value top;
        top.kind = Kind::kArray;
        for (int32_t k = 0; k < e.lens_count; ++k) {
          Value item = Object();
          Put(item, "id", Number(e.lens_top[k].id));
          Put(item, "prob", Double(double(e.lens_top[k].prob)));
          Put(item, "text", Text(Decode({e.lens_top[k].id})));
          top.items.push_back(std::move(item));
        }
        Put(lens, "top", std::move(top));
        Put(row, "lens", std::move(lens));
      }
      if (e.has_experts) {
        Value ex = Object();
        Value ids, wts;
        ids.kind = Kind::kArray;
        wts.kind = Kind::kArray;
        for (int32_t k = 0; k < e.expert_count; ++k) {
          ids.items.push_back(Number(e.expert_ids[k]));
          wts.items.push_back(Double(double(e.expert_weights[k])));
        }
        Put(ex, "ids", std::move(ids));
        Put(ex, "weights", std::move(wts));
        Put(row, "experts", std::move(ex));
      }
      entries.items.push_back(std::move(row));
    }
    Put(reply, "entries", std::move(entries));
    Put(reply, "position", Number(position_));
    return "";
  }

  std::string DbgSaliency(Value& reply) {
    const std::string err = EnsureDebugProbe();
    if (!err.empty()) return err;
    Put(reply, "expert_count", Number(dbg_topo_.experts));
    Value scores;
    scores.kind = Kind::kArray;
    scores.items.reserve(size_t(dbg_topo_.layer_count));
    for (int32_t layer = 0; layer < dbg_topo_.layer_count; ++layer) {
      if (dbg_topo_.experts <= 0 || !probe_.saliency_layer_has_moe[layer]) {
        Value nul;
        nul.kind = Kind::kNull;
        scores.items.push_back(std::move(nul));
        continue;
      }
      Value row;
      row.kind = Kind::kArray;
      const size_t base = size_t(layer) * size_t(dbg_topo_.experts);
      row.items.reserve(size_t(dbg_topo_.experts));
      for (int32_t e = 0; e < dbg_topo_.experts; ++e) {
        row.items.push_back(Double(dbg_saliency_[base + size_t(e)]));
      }
      scores.items.push_back(std::move(row));
    }
    Put(reply, "scores", std::move(scores));
    return "";
  }

  engine::Engine& engine_;
  int32_t position_ = 0;             // tokens the sequence holds
  int32_t greedy_ = -1;              // argmax after the last token
  std::vector<float> logits_;        // row after the last token
  std::vector<float> early_logits_;  // first-pass row when LoopCD ran EarlyExit
  std::vector<float> mid_logits_;    // second-pass row when Aitken ran EarlyExit
  std::vector<int32_t> generated_;   // for loop detection
  std::map<std::string, Snapshot> slots_;
  std::vector<Marked> marks_;  // the innermost last
  models::DebugProbe probe_{};
  models::DebugTopology dbg_topo_{};
  std::vector<float> dbg_x_before_;
  std::vector<float> dbg_x_after_;
  std::vector<float> dbg_dx_prev_;
  std::vector<float> dbg_patch_tmp_;
  std::vector<float> dbg_dump_buf_;
  std::vector<float> dbg_lens_logits_;
  std::vector<double> dbg_saliency_;
  std::map<std::string, int32_t> dbg_slots_;
  bool dbg_attached_ = false;
};

}  // namespace odana::eval
