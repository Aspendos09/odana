// Byte-level BPE tokenizer (see tokenizer.h).

#include "engine/tokenizer.h"

#include <algorithm>
#include <climits>

#include "engine/unicode_cat.h"
#include "server/json.h"

namespace odana::engine {
namespace {

constexpr uint32_t kTokenTypeControl = 3;      // llama_token_type CONTROL
constexpr uint32_t kTokenTypeUserDefined = 4;  // USER_DEFINED (e.g. <think>)
constexpr uint32_t kTokenTypeUnused = 5;       // padding / unused slot
constexpr uint32_t kReplacementCp = 0xFFFDu;

/// UTF-8 encoding of a code point.
std::string Utf8(uint32_t cp) {
  std::string s;
  if (cp < 0x80) {
    s += char(cp);
  } else if (cp < 0x800) {
    s += char(0xC0 | (cp >> 6));
    s += char(0x80 | (cp & 0x3F));
  } else {
    s += char(0xE0 | (cp >> 12));
    s += char(0x80 | ((cp >> 6) & 0x3F));
    s += char(0x80 | (cp & 0x3F));
  }
  return s;
}

/// Byte length of the UTF-8 sequence starting with byte b (1 for invalid).
size_t Utf8Length(uint8_t b) {
  if (b >= 0xF0) return 4;
  if (b >= 0xE0) return 3;
  if (b >= 0xC0) return 2;
  return 1;
}

/// Decodes one UTF-8 code point at s[i], returning its byte length (>= 1).
/// Invalid or truncated sequences consume 1 byte and yield kReplacementCp so
/// pre-tokenization always advances cleanly.
size_t DecodeCodePoint(std::string_view s, size_t i, uint32_t* cp) {
  const size_t n = s.size();
  const uint8_t b0 = uint8_t(s[i]);
  if (b0 < 0x80u) {
    *cp = b0;
    return 1;
  }
  auto is_cont = [&](size_t k) {
    return k < n && (uint8_t(s[k]) & 0xC0u) == 0x80u;
  };
  if (b0 >= 0xC2u && b0 <= 0xDFu && is_cont(i + 1)) {
    *cp = (uint32_t(b0 & 0x1Fu) << 6) | uint32_t(uint8_t(s[i + 1]) & 0x3Fu);
    return 2;
  }
  if (b0 >= 0xE0u && b0 <= 0xEFu && is_cont(i + 1) && is_cont(i + 2)) {
    const uint8_t b1 = uint8_t(s[i + 1]);
    if ((b0 != 0xE0u || b1 >= 0xA0u) && (b0 != 0xEDu || b1 < 0xA0u)) {
      *cp = (uint32_t(b0 & 0x0Fu) << 12) | (uint32_t(b1 & 0x3Fu) << 6) |
            uint32_t(uint8_t(s[i + 2]) & 0x3Fu);
      return 3;
    }
  }
  if (b0 >= 0xF0u && b0 <= 0xF4u && is_cont(i + 1) && is_cont(i + 2) &&
      is_cont(i + 3)) {
    const uint8_t b1 = uint8_t(s[i + 1]);
    if ((b0 != 0xF0u || b1 >= 0x90u) && (b0 != 0xF4u || b1 <= 0x8Fu)) {
      *cp = (uint32_t(b0 & 0x07u) << 18) | (uint32_t(b1 & 0x3Fu) << 12) |
            (uint32_t(uint8_t(s[i + 2]) & 0x3Fu) << 6) |
            uint32_t(uint8_t(s[i + 3]) & 0x3Fu);
      return 4;
    }
  }
  *cp = kReplacementCp;
  return 1;
}

uint8_t AsciiLower(uint8_t c) {
  return (c >= 'A' && c <= 'Z') ? uint8_t(c + ('a' - 'A')) : c;
}

/// Length of (?i:'s|'t|'re|'ve|'m|'ll|'d) at s[i], or 0.
size_t MatchContraction(std::string_view s, size_t i) {
  const size_t n = s.size();
  if (i >= n || s[i] != '\'') return 0;
  for (std::string_view tail : {"re", "ve", "ll", "s", "t", "m", "d"}) {
    if (i + tail.size() >= n) continue;
    bool ok = true;
    for (size_t k = 0; ok && k < tail.size(); ++k) {
      ok = AsciiLower(uint8_t(s[i + 1 + k])) == uint8_t(tail[k]);
    }
    if (ok) return 1 + tail.size();
  }
  return 0;
}

/// Matches \s*[\r\n]+ | \s+(?!\S) | \s+ at s[i] (s[i] must be whitespace).
size_t MatchWhitespace(std::string_view s, size_t i) {
  const size_t n = s.size();
  size_t end = i;
  size_t nl_end = 0;
  size_t last_ws_start = i;
  while (end < n) {
    uint32_t cp = 0;
    const size_t len = DecodeCodePoint(s, end, &cp);
    if (!IsSpace(ClassifyCodePoint(cp))) break;
    if (cp == '\r' || cp == '\n') nl_end = end + len;
    last_ws_start = end;
    end += len;
  }
  if (nl_end > i) return nl_end - i;
  if (end == n || last_ws_start == i) return end - i;
  return last_ws_start - i;  // \s+(?!\S): leave the final whitespace char
}

/// Qwen2 pre-tokenizer match length at s[i] (> 0). Rules in regex order:
/// contractions | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} |
///  ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
size_t MatchLengthQwen2(std::string_view s, size_t i) {
  const size_t n = s.size();
  if (const size_t c = MatchContraction(s, i); c > 0) return c;

  uint32_t cp0 = 0;
  const size_t len0 = DecodeCodePoint(s, i, &cp0);
  const CharClass c0 = ClassifyCodePoint(cp0);

  size_t j = i;
  if (cp0 != '\r' && cp0 != '\n' && !IsLetter(c0) && !IsNumber(c0)) {
    j += len0;
  }
  if (j < n) {
    uint32_t cp = 0;
    size_t len = DecodeCodePoint(s, j, &cp);
    if (IsLetter(ClassifyCodePoint(cp))) {
      j += len;
      while (j < n) {
        len = DecodeCodePoint(s, j, &cp);
        if (!IsLetter(ClassifyCodePoint(cp))) break;
        j += len;
      }
      return j - i;
    }
  }
  if (IsNumber(c0)) return len0;

  j = i + (s[i] == ' ' ? 1 : 0);
  if (j < n) {
    uint32_t cp = 0;
    size_t len = DecodeCodePoint(s, j, &cp);
    const CharClass cj = ClassifyCodePoint(cp);
    if (!IsSpace(cj) && !IsLetter(cj) && !IsNumber(cj)) {
      size_t k = j + len;
      while (k < n) {
        len = DecodeCodePoint(s, k, &cp);
        const CharClass ck = ClassifyCodePoint(cp);
        if (IsSpace(ck) || IsLetter(ck) || IsNumber(ck)) break;
        k += len;
      }
      while (k < n && (s[k] == '\r' || s[k] == '\n')) ++k;
      return k - i;
    }
  }
  return MatchWhitespace(s, i);
}

/// Matches o200k_base alternative 1 body at s[j]:
/// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
/// Returns end offset (> j) or 0 on mismatch.
size_t MatchGpt4oAlt1Body(std::string_view s, size_t j) {
  const size_t n = s.size();
  size_t k = j;
  // Caseless letters (Lm, Lo) and marks (M) match both Upper and Lower sets:
  // track last_lower_end so greedy Upper* backtracks if no strict Ll follows.
  size_t last_lower_end = 0;
  while (k < n) {
    uint32_t cp = 0;
    const size_t len = DecodeCodePoint(s, k, &cp);
    const CharClass c = ClassifyCodePoint(cp);
    if (!IsUpperOrMark(c)) break;
    if (IsLowerOrMark(c)) last_lower_end = k + len;
    k += len;
  }
  if (k < n) {
    uint32_t cp = 0;
    size_t len = DecodeCodePoint(s, k, &cp);
    if (IsLowerOrMark(ClassifyCodePoint(cp))) {
      k += len;
      while (k < n) {
        len = DecodeCodePoint(s, k, &cp);
        if (!IsLowerOrMark(ClassifyCodePoint(cp))) break;
        k += len;
      }
      return k + MatchContraction(s, k);
    }
  }
  if (last_lower_end > j) {
    return last_lower_end + MatchContraction(s, last_lower_end);
  }
  return 0;
}

/// Matches o200k_base alternative 2 body at s[j]:
/// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
/// Returns end offset (> j) or 0 on mismatch.
size_t MatchGpt4oAlt2Body(std::string_view s, size_t j) {
  const size_t n = s.size();
  if (j >= n) return 0;
  uint32_t cp = 0;
  size_t len = DecodeCodePoint(s, j, &cp);
  if (!IsUpperOrMark(ClassifyCodePoint(cp))) return 0;
  size_t k = j + len;
  while (k < n) {
    len = DecodeCodePoint(s, k, &cp);
    if (!IsUpperOrMark(ClassifyCodePoint(cp))) break;
    k += len;
  }
  while (k < n) {
    len = DecodeCodePoint(s, k, &cp);
    if (!IsLowerOrMark(ClassifyCodePoint(cp))) break;
    k += len;
  }
  return k + MatchContraction(s, k);
}

/// GPT-4o / o200k_base pre-tokenizer match length at s[i] (> 0), used by
/// Inkling 2 Mini (tokenizer.ggml.pre = "inkling2").
size_t MatchLengthGpt4o(std::string_view s, size_t i) {
  const size_t n = s.size();
  uint32_t cp0 = 0;
  const size_t len0 = DecodeCodePoint(s, i, &cp0);
  const CharClass c0 = ClassifyCodePoint(cp0);
  const bool can_prefix =
      cp0 != '\r' && cp0 != '\n' && !IsLetter(c0) && !IsNumber(c0);

  size_t end = 0;
  if (can_prefix && i + len0 < n) end = MatchGpt4oAlt1Body(s, i + len0);
  if (end == 0) end = MatchGpt4oAlt1Body(s, i);
  if (end == 0 && can_prefix && i + len0 < n) {
    end = MatchGpt4oAlt2Body(s, i + len0);
  }
  if (end == 0) end = MatchGpt4oAlt2Body(s, i);
  if (end > i) return end - i;

  if (IsNumber(c0)) {  // \p{N}{1,3}
    size_t k = i + len0;
    for (int digits = 1; digits < 3 && k < n; ++digits) {
      uint32_t cp = 0;
      const size_t len = DecodeCodePoint(s, k, &cp);
      if (!IsNumber(ClassifyCodePoint(cp))) break;
      k += len;
    }
    return k - i;
  }

  const size_t j = i + (s[i] == ' ' ? 1 : 0);
  if (j < n) {  //  ?[^\s\p{L}\p{N}]+[\r\n/]*
    uint32_t cp = 0;
    size_t len = DecodeCodePoint(s, j, &cp);
    const CharClass cj = ClassifyCodePoint(cp);
    if (!IsSpace(cj) && !IsLetter(cj) && !IsNumber(cj)) {
      size_t k = j + len;
      while (k < n) {
        len = DecodeCodePoint(s, k, &cp);
        const CharClass ck = ClassifyCodePoint(cp);
        if (IsSpace(ck) || IsLetter(ck) || IsNumber(ck)) break;
        k += len;
      }
      while (k < n && (s[k] == '\r' || s[k] == '\n' || s[k] == '/')) ++k;
      return k - i;
    }
  }
  return MatchWhitespace(s, i);
}

size_t MatchLength(PreTokenizer pre, std::string_view s, size_t i) {
  return pre == PreTokenizer::kGpt4o ? MatchLengthGpt4o(s, i)
                                     : MatchLengthQwen2(s, i);
}

/// Reads a scalar string KV from the GGUF header, or "" if absent/non-string.
std::string_view ReadStringKv(const gguf::File& file, Str key) {
  const gguf::Kv* kv = gguf::FindKey(file, key);
  if (kv == nullptr || kv->type != gguf::ValueType::kString) return {};
  const uint64_t size = LoadLe<uint64_t>(file.bytes.data + kv->value_offset);
  return {reinterpret_cast<const char*>(file.bytes.data + kv->value_offset + 8),
          size};
}

/// A string array value of the file.
std::vector<std::string> Strings(const gguf::File& file, const gguf::Kv& kv) {
  std::vector<std::string> out;
  out.reserve(kv.count);
  uint64_t offset = kv.value_offset;
  for (uint64_t i = 0; i < kv.count; ++i) {
    const uint64_t size = LoadLe<uint64_t>(file.bytes.data + offset);
    out.emplace_back(
        reinterpret_cast<const char*>(file.bytes.data + offset + 8), size);
    offset += 8 + size;
  }
  return out;
}

}  // namespace

std::vector<size_t> Pretokenize(PreTokenizer pre, std::string_view text) {
  std::vector<size_t> ends;
  for (size_t i = 0; i < text.size();) {
    const size_t length = MatchLength(pre, text, i);
    i += length;
    ends.push_back(i);
  }
  return ends;
}

bool Tokenizer::Load(const gguf::File& file) {
  tokens_.clear();
  special_.clear();
  ids_.clear();
  merge_rank_.clear();
  specials_.clear();
  special_first_.fill(false);
  pre_ = PreTokenizer::kQwen2;
  ignore_merges_ = false;
  eos_ = -1;

  const gguf::Kv* tokens = gguf::FindKey(file, "tokenizer.ggml.tokens"_str);
  const gguf::Kv* merges = gguf::FindKey(file, "tokenizer.ggml.merges"_str);
  const gguf::Kv* types = gguf::FindKey(file, "tokenizer.ggml.token_type"_str);
  const gguf::Kv* eos = gguf::FindKey(file, "tokenizer.ggml.eos_token_id"_str);
  if (tokens == nullptr || merges == nullptr) return false;

  const std::string_view pre_sv = ReadStringKv(file, "tokenizer.ggml.pre"_str);
  const std::string_view arch_sv =
      ReadStringKv(file, "general.architecture"_str);
  const std::string pre(pre_sv);
  const std::string arch(arch_sv);
  const bool is_inkling =
      pre == "inkling2" ||
      (pre.empty() && (arch == "inkling2_loop" || arch == "inkling2"));
  if (is_inkling || pre == "gpt-4o" || pre == "o200k") {
    pre_ = PreTokenizer::kGpt4o;
  }
  // llama.cpp PR #32799: inkling2 sets ignore_merges = true; allow an explicit
  // GGUF boolean override when present.
  ignore_merges_ = is_inkling;
  if (const gguf::Kv* im =
          gguf::FindKey(file, "tokenizer.ggml.ignore_merges"_str);
      im != nullptr && im->type == gguf::ValueType::kBool) {
    ignore_merges_ = file.bytes.data[im->value_offset] != 0;
  }

  tokens_ = Strings(file, *tokens);
  special_.assign(tokens_.size(), false);
  std::vector<uint8_t> unused(tokens_.size(), false);
  if (types != nullptr) {
    for (uint64_t i = 0; i < types->count && i < tokens_.size(); ++i) {
      const uint32_t type =
          LoadLe<uint32_t>(file.bytes.data + gguf::ElementOffset(*types, i));
      if (type == kTokenTypeUnused) {
        unused[i] = true;
      } else if ((type == kTokenTypeControl || type == kTokenTypeUserDefined) &&
                 !tokens_[i].empty()) {
        special_[i] = true;
        specials_.push_back(int32_t(i));
        special_first_[uint8_t(tokens_[i][0])] = true;
      }
    }
  }
  for (size_t i = 0; i < tokens_.size(); ++i) {
    if (!unused[i]) ids_.emplace(tokens_[i], int32_t(i));
  }
  const std::vector<std::string> merge_list = Strings(file, *merges);
  for (size_t i = 0; i < merge_list.size(); ++i) {
    merge_rank_.emplace(merge_list[i], int32_t(i));
  }
  std::sort(specials_.begin(), specials_.end(), [&](int32_t a, int32_t b) {
    return tokens_[a].size() > tokens_[b].size();
  });
  uint64_t eos_id = 0;
  if (eos != nullptr &&
      gguf::ReadUint(file.bytes, eos->type, eos->value_offset, &eos_id)) {
    eos_ = int32_t(eos_id);
  }
  // GPT-2 bytes_to_unicode: printable bytes map to themselves, others to 256+.
  uint32_t next = 256;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable =
        (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    byte_symbol_[b] = Utf8(printable ? b : next++);
    symbol_byte_[byte_symbol_[b]] = uint8_t(b);
  }
  return true;
}

bool Tokenizer::LoadHfJson(std::string_view tokenizer_json,
                           std::string_view tokenizer_config_json) {
  tokens_.clear();
  special_.clear();
  ids_.clear();
  merge_rank_.clear();
  specials_.clear();
  special_first_.fill(false);
  pre_ = PreTokenizer::kQwen2;
  ignore_merges_ = false;
  eos_ = -1;

  std::string err;
  const auto root = server::json::Parse(tokenizer_json, &err);
  if (!root || !root->IsObject()) return false;
  const auto* model = root->Find("model");
  if (!model || !model->IsObject()) return false;
  const auto* vocab = model->Find("vocab");
  const auto* merges = model->Find("merges");
  if (!vocab || !vocab->IsObject() || !merges || !merges->IsArray()) {
    return false;
  }

  int64_t max_id = -1;
  for (const auto& [tok, id_v] : vocab->members) {
    if (id_v.kind == server::json::Kind::kNumber && int64_t(id_v.number) > max_id) {
      max_id = int64_t(id_v.number);
    }
  }
  if (const auto* added = root->Find("added_tokens"); added && added->IsArray()) {
    for (const auto& item : added->items) {
      if (!item.IsObject()) continue;
      if (const auto* id_v = item.Find("id");
          id_v && id_v->kind == server::json::Kind::kNumber &&
          int64_t(id_v->number) > max_id) {
        max_id = int64_t(id_v->number);
      }
    }
  }
  if (max_id < 0) return false;
  tokens_.assign(size_t(max_id + 1), {});
  special_.assign(tokens_.size(), false);
  for (const auto& [tok, id_v] : vocab->members) {
    if (id_v.kind != server::json::Kind::kNumber) continue;
    const int64_t id = int64_t(id_v.number);
    if (id >= 0 && size_t(id) < tokens_.size()) {
      tokens_[size_t(id)] = tok;
      ids_[tok] = int32_t(id);
    }
  }
  if (const auto* added = root->Find("added_tokens"); added && added->IsArray()) {
    for (const auto& item : added->items) {
      if (!item.IsObject()) continue;
      const auto* id_v = item.Find("id");
      const auto* content_v = item.Find("content");
      const auto* special_v = item.Find("special");
      if (!id_v || id_v->kind != server::json::Kind::kNumber || !content_v ||
          !content_v->IsString()) {
        continue;
      }
      const int64_t id = int64_t(id_v->number);
      if (id < 0 || size_t(id) >= tokens_.size()) continue;
      tokens_[size_t(id)] = content_v->text;
      ids_[content_v->text] = int32_t(id);
      if (special_v && special_v->IsBool() && special_v->boolean &&
          !content_v->text.empty()) {
        special_[size_t(id)] = true;
        specials_.push_back(int32_t(id));
        special_first_[uint8_t(content_v->text[0])] = true;
      }
    }
  }
  for (size_t i = 0; i < merges->items.size(); ++i) {
    const auto& m = merges->items[i];
    if (m.IsString()) {
      merge_rank_.emplace(m.text, int32_t(i));
    } else if (m.IsArray() && m.items.size() == 2 && m.items[0].IsString() &&
               m.items[1].IsString()) {
      merge_rank_.emplace(m.items[0].text + " " + m.items[1].text, int32_t(i));
    }
  }
  if (const auto* im = model->Find("ignore_merges"); im && im->IsBool()) {
    ignore_merges_ = im->boolean;
  }
  if (!tokenizer_config_json.empty()) {
    std::string cerr;
    if (const auto cfg = server::json::Parse(tokenizer_config_json, &cerr);
        cfg && cfg->IsObject()) {
      if (const auto* eos_v = cfg->Find("eos_token"); eos_v && eos_v->IsString()) {
        const auto it = ids_.find(eos_v->text);
        if (it != ids_.end()) eos_ = it->second;
      }
    }
  }
  std::sort(specials_.begin(), specials_.end(), [&](int32_t a, int32_t b) {
    return tokens_[a].size() > tokens_[b].size();
  });
  uint32_t next = 256;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable =
        (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    byte_symbol_[b] = Utf8(printable ? b : next++);
    symbol_byte_[byte_symbol_[b]] = uint8_t(b);
  }
  return true;
}

void Tokenizer::EncodePiece(std::string_view piece,
                            std::vector<int32_t>& out) const {
  if (ignore_merges_) {
    std::string whole;
    whole.reserve(piece.size() * 2);
    for (uint8_t b : piece) whole += byte_symbol_[b];
    const auto it = ids_.find(whole);
    if (it != ids_.end() && !special_[size_t(it->second)]) {
      out.push_back(it->second);
      return;
    }
  }
  std::vector<std::string> symbols;
  symbols.reserve(piece.size());
  for (uint8_t b : piece) symbols.push_back(byte_symbol_[b]);
  while (symbols.size() > 1) {
    int32_t best_rank = INT32_MAX;
    size_t best = 0;
    for (size_t i = 0; i + 1 < symbols.size(); ++i) {
      const auto it = merge_rank_.find(symbols[i] + " " + symbols[i + 1]);
      if (it != merge_rank_.end() && it->second < best_rank) {
        best_rank = it->second;
        best = i;
      }
    }
    if (best_rank == INT32_MAX) break;
    symbols[best] += symbols[best + 1];
    symbols.erase(symbols.begin() + long(best) + 1);
  }
  for (const std::string& symbol : symbols) {
    const auto it = ids_.find(symbol);
    if (it != ids_.end()) out.push_back(it->second);
  }
}

void Tokenizer::EncodeText(std::string_view text,
                           std::vector<int32_t>& out) const {
  for (size_t i = 0; i < text.size();) {
    const size_t length = MatchLength(pre_, text, i);
    EncodePiece(text.substr(i, length), out);
    i += length;
  }
}

std::vector<int32_t> Tokenizer::Encode(std::string_view text) const {
  std::vector<int32_t> out;
  size_t plain = 0;
  for (size_t i = 0; i < text.size();) {
    int32_t found = -1;
    if (special_first_[uint8_t(text[i])]) {
      for (int32_t id : specials_) {
        if (text.substr(i).starts_with(tokens_[id])) {
          found = id;
          break;
        }
      }
    }
    if (found < 0) {
      i += Utf8Length(uint8_t(text[i]));
      continue;
    }
    EncodeText(text.substr(plain, i - plain), out);
    out.push_back(found);
    i += tokens_[found].size();
    plain = i;
  }
  EncodeText(text.substr(plain), out);
  return out;
}

std::string Tokenizer::Decode(int32_t id) const {
  if (id < 0 || size_t(id) >= tokens_.size()) return {};
  const std::string& token = tokens_[id];
  if (special_[id]) return token;
  std::string bytes;
  for (size_t i = 0; i < token.size();) {
    const size_t length = Utf8Length(uint8_t(token[i]));
    const auto it = symbol_byte_.find(token.substr(i, length));
    if (it != symbol_byte_.end()) bytes += char(it->second);
    i += length;
  }
  return bytes;
}

}  // namespace odana::engine
