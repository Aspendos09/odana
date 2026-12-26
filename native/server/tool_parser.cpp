// Qwen3.5 reply parser (tool_parser.h). The top level reads as the recipe:
//   1. split off the reasoning (thinking on: everything before </think>)
//   2. content = text before the first <tool_call>
//   3. each <tool_call> block -> name + typed parameters; a malformed or
//      unfinished block makes the whole rest plain content again.
//
// Extending: see tool_parser.h.

#include "server/tool_parser.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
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

// Consecutive identical non-mutating tool calls allowed before stopping (1 =
// the 2nd back-to-back identical call triggers the loop guard).
constexpr size_t kConsecutiveToolRepeatLimit = 1;
// Consecutive identical mutating calls allowed before stopping (2 = Stage 1
// soft nudge on 2nd attempt, Stage 2 hard stop on 3rd identical attempt).
constexpr size_t kConsecutiveMutatingRepeatLimit = 2;
// Identical non-mutating tool calls allowed since the last user message or
// mutating tool when other calls appear in between (2 = the 3rd triggers).
constexpr size_t kHistoryToolRepeatLimit = 2;
// Jaccard (intersection / union) overlap threshold for shifted line/offset
// ranges targeting the same file (catches near-duplicate reads).
constexpr double kRangeOverlapThreshold = 0.70;
// Observation masking constants: keep a short single-line head preview.
constexpr size_t kMaskHeadChars = 160;
constexpr std::string_view kMaskPrefix = "[observation masked: ";
constexpr std::string_view kLoopNotice =
    "[odana loop notice: this exact or overlapping tool call was already "
    "executed earlier. Do NOT repeat it; use existing findings, inspect a "
    "different target/offset, or write your answer.]";
// Mutating tools change workspace state, so re-reading after them is valid
// and resets the duplicate-tracking window.
constexpr std::string_view kMutatingToolNames[] = {
    "edit",     "edit_file",  "write",        "write_file",
    "create",   "create_file","delete",       "delete_file",
    "patch",    "apply_patch","notebook_edit","multiedit",
};

struct RangeSpec {
  std::string target;
  int64_t start = 0;
  int64_t end = 0;
};

struct CallInfo {
  std::string name;
  std::string key;
  std::optional<RangeSpec> range;
};

bool EqualsIgnoreCaseAscii(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

bool IsMutatingTool(std::string_view name) {
  for (std::string_view candidate : kMutatingToolNames) {
    if (EqualsIgnoreCaseAscii(name, candidate)) return true;
  }
  return false;
}

bool ParseInt64(std::string_view s, int64_t& out) {
  if (s.empty()) return false;
  const char* begin = s.data();
  const char* end = begin + s.size();
  auto [ptr, ec] = std::from_chars(begin, end, out);
  return ec == std::errc() && ptr == end;
}

std::optional<RangeSpec> ParseSedRange(std::string_view cmd) {
  size_t pos = 0;
  while (pos < cmd.size()) {
    const size_t at = cmd.find("sed", pos);
    if (at == std::string_view::npos) return std::nullopt;
    const bool boundary_before =
        (at == 0 || cmd[at - 1] == ' ' || cmd[at - 1] == '\t' ||
         cmd[at - 1] == ';' || cmd[at - 1] == '&' || cmd[at - 1] == '|');
    const size_t after = at + 3;
    const bool boundary_after =
        (after < cmd.size() && (cmd[after] == ' ' || cmd[after] == '\t'));
    if (!boundary_before || !boundary_after) {
      pos = after;
      continue;
    }
    size_t p = after;
    while (p < cmd.size() && (cmd[p] == ' ' || cmd[p] == '\t')) ++p;
    if (cmd.substr(p, 2) != "-n" ||
        (p + 2 < cmd.size() && cmd[p + 2] != ' ' && cmd[p + 2] != '\t')) {
      pos = after;
      continue;
    }
    p += 2;
    while (p < cmd.size() && (cmd[p] == ' ' || cmd[p] == '\t')) ++p;
    char quote = '\0';
    if (p < cmd.size() && (cmd[p] == '\'' || cmd[p] == '"')) quote = cmd[p++];
    const size_t expr_start = p;
    while (p < cmd.size() &&
           (quote ? cmd[p] != quote : (cmd[p] != ' ' && cmd[p] != '\t'))) {
      ++p;
    }
    const std::string_view expr = cmd.substr(expr_start, p - expr_start);
    if (quote) {
      if (p >= cmd.size() || cmd[p] != quote) {
        pos = after;
        continue;
      }
      ++p;
    }
    if (expr.size() < 4 || expr.back() != 'p') {
      pos = after;
      continue;
    }
    const size_t comma = expr.find(',');
    if (comma == std::string_view::npos) {
      pos = after;
      continue;
    }
    int64_t start = 0;
    int64_t end = 0;
    if (!ParseInt64(expr.substr(0, comma), start) ||
        !ParseInt64(expr.substr(comma + 1, expr.size() - comma - 2), end) ||
        start <= 0 || end < start) {
      pos = after;
      continue;
    }
    while (p < cmd.size() && (cmd[p] == ' ' || cmd[p] == '\t')) ++p;
    if (p >= cmd.size()) return std::nullopt;
    char tquote = '\0';
    if (cmd[p] == '\'' || cmd[p] == '"') tquote = cmd[p++];
    const size_t tstart = p;
    while (p < cmd.size() &&
           (tquote ? cmd[p] != tquote
                   : (cmd[p] != ' ' && cmd[p] != '\t' && cmd[p] != ';' &&
                      cmd[p] != '&' && cmd[p] != '|' && cmd[p] != '>'))) {
      ++p;
    }
    const std::string_view file_tok = cmd.substr(tstart, p - tstart);
    if (file_tok.empty()) return std::nullopt;
    std::string target(file_tok);
    if (tquote && p < cmd.size() && cmd[p] == tquote) ++p;
    while (p < cmd.size() && (cmd[p] == ' ' || cmd[p] == '\t')) ++p;
    if (p < cmd.size() && cmd[p] == '|' && cmd.substr(p, 2) != "||") {
      target.append(text::Trim(cmd.substr(p)));
    }
    return RangeSpec{std::move(target), start, end};
  }
  return std::nullopt;
}

std::optional<int64_t> NumberField(const Value& obj, std::string_view key) {
  const Value* v = obj.Find(key);
  if (!v || v->kind != Kind::kNumber) return std::nullopt;
  if (v->is_integer) return v->integer;
  if (!std::isfinite(v->number) ||
      v->number < double(std::numeric_limits<int64_t>::min()) ||
      v->number >= 9223372036854775808.0) {
    return std::nullopt;
  }
  return int64_t(v->number);
}

std::optional<RangeSpec> ExtractRangeSpec(std::string_view name,
                                          const Value* args) {
  if (!args || args->IsNull()) return std::nullopt;
  std::optional<Value> parsed;
  const Value* obj = nullptr;
  if (args->IsObject()) {
    obj = args;
  } else if (args->IsString()) {
    std::string ignored;
    parsed = json::Parse(text::Trim(args->text), &ignored);
    if (parsed && parsed->IsObject()) obj = &*parsed;
  }
  if (EqualsIgnoreCaseAscii(name, "shell") ||
      EqualsIgnoreCaseAscii(name, "bash")) {
    if (obj) {
      if (const Value* cmd = obj->Find("command"); cmd && cmd->IsString()) {
        return ParseSedRange(cmd->text);
      }
    } else if (args->IsString()) {
      return ParseSedRange(args->text);
    }
    return std::nullopt;
  }
  if (EqualsIgnoreCaseAscii(name, "read") ||
      EqualsIgnoreCaseAscii(name, "read_file")) {
    if (!obj) return std::nullopt;
    const Value* target = obj->Find("filePath");
    if (!target || !target->IsString()) target = obj->Find("path");
    if (!target || !target->IsString() || target->text.empty()) {
      return std::nullopt;
    }
    if (auto off = NumberField(*obj, "offset")) {
      if (auto lim = NumberField(*obj, "limit"); lim && *lim > 0) {
        return RangeSpec{target->text, *off, *off + *lim - 1};
      }
    }
    if (auto start = NumberField(*obj, "start_line")) {
      if (auto end = NumberField(*obj, "end_line"); end && *end >= *start) {
        return RangeSpec{target->text, *start, *end};
      }
    }
  }
  return std::nullopt;
}

bool RangesOverlap(const RangeSpec& a, const RangeSpec& b) {
  if (a.target != b.target) return false;
  const int64_t inter_start = std::max(a.start, b.start);
  const int64_t inter_end = std::min(a.end, b.end);
  if (inter_end < inter_start) return false;
  const double inter = double(inter_end) - double(inter_start) + 1.0;
  const double len_a = double(a.end) - double(a.start) + 1.0;
  const double len_b = double(b.end) - double(b.start) + 1.0;
  const double uni = len_a + len_b - inter;
  return uni > 0.0 && (inter / uni) >= kRangeOverlapThreshold;
}

bool CallsMatch(const CallInfo& a, const CallInfo& b) {
  if (a.key == b.key) return true;
  return a.range && b.range && EqualsIgnoreCaseAscii(a.name, b.name) &&
         RangesOverlap(*a.range, *b.range);
}

bool TurnsMatch(const std::vector<CallInfo>& a,
                const std::vector<CallInfo>& b) {
  if (a.size() != b.size() || a.empty()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!CallsMatch(a[i], b[i])) return false;
  }
  return true;
}

bool TurnsMatchExact(const std::vector<CallInfo>& a,
                     const std::vector<CallInfo>& b) {
  if (a.size() != b.size() || a.empty()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].key != b[i].key) return false;
  }
  return true;
}

std::string StripSeparatorsLower(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '_' || c == '-') continue;
    out.push_back(char(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

std::string NormalizeToolName(std::string_view raw_name, const Value& tools) {
  if (!tools.IsArray() || raw_name.empty()) return std::string(raw_name);
  std::string ci_match;
  std::string norm_match;
  const std::string raw_norm = StripSeparatorsLower(raw_name);
  for (const Value& tool : tools.items) {
    const Value* fn = tool.Find("function");
    if (!fn || !fn->IsObject()) fn = &tool;
    const Value* name = fn->Find("name");
    if (!name || !name->IsString() || name->text.empty()) continue;
    if (name->text == raw_name) return name->text;
    if (ci_match.empty() && EqualsIgnoreCaseAscii(name->text, raw_name)) {
      ci_match = name->text;
    } else if (norm_match.empty() &&
               StripSeparatorsLower(name->text) == raw_norm) {
      norm_match = name->text;
    }
  }
  if (!ci_match.empty()) return ci_match;
  if (!norm_match.empty()) return norm_match;
  return std::string(raw_name);
}

std::string CanonicalCallArgs(const Value* args) {
  if (!args || args->IsNull()) return "{}";
  if (args->IsString()) {
    const std::string trimmed = text::Trim(args->text);
    if (trimmed.empty()) return "{}";
    std::string ignored;
    if (auto parsed = json::Parse(trimmed, &ignored)) {
      return json::DumpCompact(*parsed, /*sort_keys=*/true);
    }
    return trimmed;
  }
  return json::DumpCompact(*args, /*sort_keys=*/true);
}

std::optional<CallInfo> ParseCallInfo(const Value& call) {
  if (!call.IsObject()) return std::nullopt;
  const Value* fn = call.Find("function");
  if (!fn || !fn->IsObject()) fn = &call;
  const Value* name = fn->Find("name");
  if (!name || !name->IsString() || name->text.empty()) return std::nullopt;
  const Value* args = fn->Find("arguments");
  std::string key = name->text;
  key.push_back('\n');
  key += CanonicalCallArgs(args);
  return CallInfo{name->text, std::move(key),
                  ExtractRangeSpec(name->text, args)};
}

std::vector<CallInfo> ExtractTurnCalls(const Value& calls) {
  std::vector<CallInfo> out;
  if (!calls.IsArray()) return out;
  out.reserve(calls.items.size());
  for (const Value& call : calls.items) {
    if (auto info = ParseCallInfo(call)) out.push_back(std::move(*info));
  }
  return out;
}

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

void CoerceArgsToSchema(Value& args_obj, const std::string& tool_name,
                        const Value& tools) {
  if (!args_obj.IsObject() || !tools.IsArray()) return;
  for (auto& [key, val] : args_obj.members) {
    if (!val.IsString()) continue;
    const std::string st = SchemaType(tools, tool_name, key);
    if (st.empty() || st == "string") continue;
    const std::string trimmed = text::Trim(val.text);
    if (trimmed.empty()) continue;
    std::string ignored;
    if (st == "boolean") {
      if (EqualsIgnoreCaseAscii(trimmed, "true")) {
        if (auto p = json::Parse("true", &ignored)) val = std::move(*p);
      } else if (EqualsIgnoreCaseAscii(trimmed, "false")) {
        if (auto p = json::Parse("false", &ignored)) val = std::move(*p);
      }
      continue;
    }
    if (auto p = json::Parse(trimmed, &ignored)) {
      const bool ok =
          ((st == "integer" || st == "number") && p->kind == Kind::kNumber) ||
          (st == "array" && p->kind == Kind::kArray) ||
          (st == "object" && p->kind == Kind::kObject);
      if (ok) val = std::move(*p);
    }
  }
}

std::optional<Value> RepairAndParseJsonObject(std::string_view payload) {
  std::string ignored;
  if (auto p = json::Parse(payload, &ignored); p && p->IsObject()) return p;

  std::string s = text::Trim(payload);
  if (text::StartsWith(s, "```")) {
    const size_t nl = s.find('\n');
    if (nl != std::string::npos) s = text::Trim(std::string_view(s).substr(nl + 1));
    if (text::EndsWith(s, "```")) {
      s.resize(s.size() - 3);
      s = text::Trim(s);
    }
  }
  if (s.empty()) return std::nullopt;

  // Strip trailing commas before '}' or ']' and track unclosed openers.
  std::string cleaned;
  cleaned.reserve(s.size() + 8);
  std::vector<char> stack;
  bool in_str = false;
  bool escape = false;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (in_str) {
      cleaned.push_back(c);
      if (escape) {
        escape = false;
      } else if (c == '\\') {
        escape = true;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') {
      in_str = true;
      cleaned.push_back(c);
      continue;
    }
    if (c == ',') {
      size_t j = i + 1;
      while (j < s.size() &&
             (s[j] == ' ' || s[j] == '\n' || s[j] == '\r' || s[j] == '\t')) {
        ++j;
      }
      if (j == s.size() || s[j] == '}' || s[j] == ']') continue;
    }
    cleaned.push_back(c);
    if (c == '{') {
      stack.push_back('}');
    } else if (c == '[') {
      stack.push_back(']');
    } else if ((c == '}' || c == ']') && !stack.empty() && stack.back() == c) {
      stack.pop_back();
    }
  }
  if (in_str) cleaned.push_back('"');
  while (!stack.empty()) {
    cleaned.push_back(stack.back());
    stack.pop_back();
  }
  if (auto p = json::Parse(cleaned, &ignored); p && p->IsObject()) return p;
  return std::nullopt;
}

/// One <tool_call> block at pos; nullopt if malformed or unfinished.
std::optional<Value> ParseCall(std::string_view s, size_t& pos,
                               const Value& tools) {
  std::string name;
  if (!Take(s, pos, kCallOpen) || !Take(s, pos, kFunctionOpen) ||
      !TakeName(s, pos, name))
    return std::nullopt;
  name = NormalizeToolName(name, tools);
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

struct ActiveHistory {
  std::vector<CallInfo> calls;
  std::vector<CallInfo> last_turn;
};

/// Scans messages[0, end_idx) from after the last user message (resetting on
/// mutating tools) to collect active non-mutating tool calls.
ActiveHistory CollectActiveHistory(const Value& messages, size_t end_idx) {
  ActiveHistory out;
  if (!messages.IsArray()) return out;
  const size_t limit = std::min(end_idx, messages.items.size());
  size_t scan_from = 0;
  for (size_t i = 0; i < limit; ++i) {
    const Value& msg = messages.items[i];
    if (!msg.IsObject()) continue;
    const Value* role = msg.Find("role");
    if (role && role->IsString() && role->text == "user") {
      scan_from = i + 1;
    }
  }
  for (size_t i = scan_from; i < limit; ++i) {
    const Value& msg = messages.items[i];
    if (!msg.IsObject()) continue;
    const Value* role = msg.Find("role");
    if (!role || !role->IsString() || role->text != "assistant") continue;
    const Value* tcs = msg.Find("tool_calls");
    if (!tcs || !tcs->IsArray() || tcs->items.empty()) continue;
    const auto turn = ExtractTurnCalls(*tcs);
    if (turn.empty()) continue;

    bool has_mutating = false;
    for (const CallInfo& call : turn) {
      if (IsMutatingTool(call.name)) {
        has_mutating = true;
        break;
      }
    }
    if (has_mutating) {
      out.calls.clear();
      out.last_turn.clear();
      continue;
    }
    for (const CallInfo& call : turn) out.calls.push_back(call);
    out.last_turn = turn;
  }
  return out;
}

std::string MaskSummaryText(std::string_view orig) {
  if (text::StartsWith(orig, kMaskPrefix)) return std::string(orig);
  const size_t raw_cap = std::min(orig.size(), kMaskHeadChars);
  const size_t head_len = text::CompleteUtf8Prefix(orig.substr(0, raw_cap));
  std::string head(orig.substr(0, head_len));
  for (char& ch : head) {
    if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
  }
  return std::string(kMaskPrefix) + std::to_string(orig.size()) +
         " chars omitted; head: " + head + "...]";
}

Value* FindMutableField(Value& obj, std::string_view key) {
  for (auto& [name, val] : obj.members) {
    if (name == key) return &val;
  }
  return nullptr;
}

bool IsRole(const Value& msg, std::string_view expected) {
  if (!msg.IsObject()) return false;
  const Value* role = msg.Find("role");
  return role && role->IsString() && role->text == expected;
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
        if (auto parsed = RepairAndParseJsonObject(payload)) {
          const Value* name = parsed->Find("name");
          const Value* args = parsed->Find("args");
          std::string raw_name =
              (name && name->IsString()) ? name->text : std::string(hdr);
          std::string fn_name = NormalizeToolName(raw_name, tools);
          Value args_obj;
          if (args && args->IsObject()) {
            args_obj = *args;
          } else {
            args_obj.kind = Kind::kObject;
          }
          CoerceArgsToSchema(args_obj, fn_name, tools);
          Value function;
          function.kind = Kind::kObject;
          function.members.emplace_back("name", String(std::move(fn_name)));
          function.members.emplace_back("arguments", String(json::Dump(args_obj)));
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

bool IsMutatingToolName(std::string_view name) { return IsMutatingTool(name); }

size_t CountTrailingIdenticalMutatingTurns(
    const Value& messages, size_t end_idx, const std::vector<CallInfo>& target) {
  if (!messages.IsArray() || target.empty()) return 0;
  size_t count = 0;
  const size_t limit = std::min(end_idx, messages.items.size());
  for (size_t i = limit; i > 0; --i) {
    const Value& msg = messages.items[i - 1];
    if (!msg.IsObject()) continue;
    const Value* role = msg.Find("role");
    if (!role || !role->IsString()) continue;
    if (role->text == "user") break;
    if (role->text != "assistant") continue;
    const Value* tcs = msg.Find("tool_calls");
    if (!tcs || !tcs->IsArray() || tcs->items.empty()) break;
    const auto turn = ExtractTurnCalls(*tcs);
    if (!TurnsMatchExact(turn, target)) break;
    ++count;
  }
  return count;
}

ToolLoopMatch DetectToolCallLoop(const json::Value& messages,
                                 const json::Value& new_calls) {
  if (!messages.IsArray() || !new_calls.IsArray() || new_calls.items.empty()) {
    return {};
  }
  const auto current = ExtractTurnCalls(new_calls);
  if (current.empty()) return {};
  for (const CallInfo& call : current) {
    if (IsMutatingTool(call.name)) {
      const size_t seen = CountTrailingIdenticalMutatingTurns(
          messages, messages.items.size(), current);
      if (seen >= kConsecutiveMutatingRepeatLimit) {
        return {current[0].name, seen + 1, /*consecutive=*/true};
      }
      return {};
    }
  }

  const ActiveHistory hist =
      CollectActiveHistory(messages, messages.items.size());

  const auto count_matches = [&](const CallInfo& target) {
    size_t count = 0;
    for (const CallInfo& prev : hist.calls) {
      if (CallsMatch(prev, target)) ++count;
    }
    return count;
  };

  if (TurnsMatch(current, hist.last_turn)) {
    const size_t seen = count_matches(current[0]);
    if (seen >= kConsecutiveToolRepeatLimit) {
      return {current[0].name, seen + 1, /*consecutive=*/true};
    }
  }

  size_t max_seen = 0;
  for (const CallInfo& call : current) {
    const size_t seen = count_matches(call);
    if (seen < kHistoryToolRepeatLimit) return {};
    max_seen = std::max(max_seen, seen);
  }
  return {current[0].name, max_seen + 1, /*consecutive=*/false};
}

bool AnnotateRepeatedTailToolResult(
    json::Value& messages, const std::vector<json::Value>* prior_turns) {
  if (!messages.IsArray() || messages.items.empty()) return false;
  const size_t last_tool_idx = messages.items.size() - 1;
  if (!IsRole(messages.items[last_tool_idx], "tool")) return false;

  size_t scan = last_tool_idx;
  while (scan > 0 && IsRole(messages.items[scan - 1], "tool")) --scan;
  if (scan == 0 || !IsRole(messages.items[scan - 1], "assistant")) return false;
  const size_t last_asst_idx = scan - 1;
  const Value* last_tcs = messages.items[last_asst_idx].Find("tool_calls");
  if (!last_tcs || !last_tcs->IsArray() || last_tcs->items.empty()) {
    return false;
  }
  const auto current = ExtractTurnCalls(*last_tcs);
  if (current.empty()) return false;
  bool has_mutating = false;
  for (const CallInfo& call : current) {
    if (IsMutatingTool(call.name)) {
      has_mutating = true;
      break;
    }
  }

  Value hist_msgs;
  hist_msgs.kind = Kind::kArray;
  if (prior_turns && !prior_turns->empty()) {
    size_t after_last_user = 0;
    for (size_t i = 0; i < last_asst_idx; ++i) {
      if (IsRole(messages.items[i], "user")) after_last_user = i + 1;
    }
    for (size_t i = 0; i < after_last_user; ++i) {
      hist_msgs.items.push_back(messages.items[i]);
    }
    for (const Value& turn : *prior_turns) {
      hist_msgs.items.push_back(turn);
    }
    for (size_t i = after_last_user; i < last_asst_idx; ++i) {
      hist_msgs.items.push_back(messages.items[i]);
    }
  } else {
    hist_msgs.items.assign(
        messages.items.begin(),
        messages.items.begin() + ptrdiff_t(last_asst_idx));
  }

  if (has_mutating) {
    if (CountTrailingIdenticalMutatingTurns(hist_msgs, hist_msgs.items.size(),
                                            current) >= 1) {
      return AppendLoopNoticeToToolMessage(messages.items[last_tool_idx]);
    }
    return false;
  }

  const ActiveHistory hist =
      CollectActiveHistory(hist_msgs, hist_msgs.items.size());
  bool repeated = false;
  for (const CallInfo& call : current) {
    for (const CallInfo& prev : hist.calls) {
      if (CallsMatch(prev, call)) {
        repeated = true;
        break;
      }
    }
    if (repeated) break;
  }
  if (!repeated) return false;

  return AppendLoopNoticeToToolMessage(messages.items[last_tool_idx]);
}

bool AppendLoopNoticeToToolMessage(json::Value& msg) {
  if (!IsRole(msg, "tool")) return false;
  Value* content = FindMutableField(msg, "content");
  if (content && content->IsString()) {
    if (content->text.find("[odana loop notice:") != std::string::npos) {
      return false;
    }
    if (!content->text.empty()) content->text += "\n\n";
    content->text += kLoopNotice;
    return true;
  }
  if (content && content->IsArray()) {
    for (const Value& part : content->items) {
      const Value* txt = part.IsObject() ? part.Find("text") : nullptr;
      if (txt && txt->IsString() &&
          txt->text.find("[odana loop notice:") != std::string::npos) {
        return false;
      }
    }
    Value part;
    part.kind = Kind::kObject;
    part.members.emplace_back("type", String("text"));
    part.members.emplace_back("text", String(std::string(kLoopNotice)));
    content->items.push_back(std::move(part));
    return true;
  }
  msg.members.emplace_back("content", String(std::string(kLoopNotice)));
  return true;
}

MaskResult MaskToolObservations(const json::Value& messages, size_t mask_up_to,
                                size_t min_chars) {
  MaskResult result;
  result.messages = messages;
  if (!result.messages.IsArray()) return result;
  const size_t limit = std::min(mask_up_to, result.messages.items.size());
  for (size_t i = 0; i < limit; ++i) {
    Value& msg = result.messages.items[i];
    if (!IsRole(msg, "tool")) continue;
    Value* content = FindMutableField(msg, "content");
    if (!content) continue;
    if (content->IsString()) {
      if (content->text.size() <= min_chars ||
          text::StartsWith(content->text, kMaskPrefix)) {
        continue;
      }
      std::string masked = MaskSummaryText(content->text);
      if (masked.size() < content->text.size()) {
        result.chars_saved += content->text.size() - masked.size();
        content->text = std::move(masked);
        ++result.masked_count;
      }
    } else if (content->IsArray()) {
      std::string joined;
      for (const Value& part : content->items) {
        if (part.IsString()) joined += part.text;
        else if (part.IsObject()) {
          if (const Value* t = part.Find("text"); t && t->IsString()) {
            joined += t->text;
          }
        }
      }
      if (joined.size() <= min_chars || text::StartsWith(joined, kMaskPrefix)) {
        continue;
      }
      std::string masked = MaskSummaryText(joined);
      if (masked.size() < joined.size()) {
        result.chars_saved += joined.size() - masked.size();
        *content = String(std::move(masked));
        ++result.masked_count;
      }
    }
  }
  return result;
}

}  // namespace odana::server
