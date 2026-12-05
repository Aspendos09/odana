// Byte-level BPE tokenizer (see tokenizer.h).

#include "engine/tokenizer.h"

#include <algorithm>
#include <climits>

namespace odana::engine {
namespace {

constexpr uint32_t kTokenTypeControl = 3;      // llama_token_type CONTROL
constexpr uint32_t kTokenTypeUserDefined = 4;  // USER_DEFINED (e.g. <think>)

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

/// Length of the UTF-8 sequence starting with byte b (1 for invalid bytes).
size_t Utf8Length(uint8_t b) {
  if (b >= 0xF0) return 4;
  if (b >= 0xE0) return 3;
  if (b >= 0xC0) return 2;
  return 1;
}

bool IsLetter(uint8_t c) {
  return ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') || c >= 0x80;
}
bool IsDigit(uint8_t c) { return c >= '0' && c <= '9'; }
bool IsNewline(uint8_t c) { return c == '\r' || c == '\n'; }
bool IsSpace(uint8_t c) {
  return c == ' ' || c == '\t' || c == '\f' || c == '\v' || IsNewline(c);
}
bool IsOther(uint8_t c) { return !IsSpace(c) && !IsLetter(c) && !IsDigit(c); }

/// Length of the qwen2 pre-tokenizer match at s[i] (> 0). Rules in regex order:
/// contractions | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* |
/// \s*[\r\n]+ | \s+(?!\S) | \s+
size_t MatchLength(std::string_view s, size_t i) {
  const size_t n = s.size();
  auto at = [&](size_t k) -> uint8_t { return k < n ? uint8_t(s[k]) : 0; };
  if (at(i) == '\'') {
    for (std::string_view tail : {"re", "ve", "ll", "s", "t", "m", "d"}) {
      bool ok = i + tail.size() < n;  // the tail fits after the quote
      for (size_t k = 0; ok && k < tail.size(); ++k)
        ok = (at(i + 1 + k) | 0x20) == tail[k];
      if (ok) return 1 + tail.size();
    }
  }
  size_t j = i;
  if (!IsNewline(at(j)) && !IsLetter(at(j)) && !IsDigit(at(j)) && j < n) ++j;
  if (IsLetter(at(j)) && j < n) {
    while (j < n && IsLetter(at(j))) ++j;
    return j - i;
  }
  if (IsDigit(at(i))) return 1;
  j = i + (at(i) == ' ' ? 1 : 0);
  if (j < n && IsOther(at(j))) {
    while (j < n && IsOther(at(j))) ++j;
    while (j < n && IsNewline(at(j))) ++j;
    return j - i;
  }
  size_t end = i;
  while (end < n && IsSpace(at(end))) ++end;  // whitespace run [i, end)
  for (size_t k = end; k > i; --k) {
    if (IsNewline(at(k - 1))) return k - i;  // \s*[\r\n]+
  }
  if (end == n || end - i == 1) return end - i;  // \s+(?!\S) at end, or \s+
  return end - i - 1;                            // \s+(?!\S): leave one space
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

bool Tokenizer::Load(const gguf::File& file) {
  const gguf::Kv* tokens = gguf::FindKey(file, "tokenizer.ggml.tokens"_str);
  const gguf::Kv* merges = gguf::FindKey(file, "tokenizer.ggml.merges"_str);
  const gguf::Kv* types = gguf::FindKey(file, "tokenizer.ggml.token_type"_str);
  const gguf::Kv* eos = gguf::FindKey(file, "tokenizer.ggml.eos_token_id"_str);
  if (tokens == nullptr || merges == nullptr) return false;
  tokens_ = Strings(file, *tokens);
  special_.assign(tokens_.size(), false);
  for (size_t i = 0; i < tokens_.size(); ++i)
    ids_.emplace(tokens_[i], int32_t(i));
  const std::vector<std::string> merge_list = Strings(file, *merges);
  for (size_t i = 0; i < merge_list.size(); ++i)
    merge_rank_.emplace(merge_list[i], int32_t(i));
  if (types != nullptr) {
    for (uint64_t i = 0; i < types->count && i < tokens_.size(); ++i) {
      const uint32_t type =
          LoadLe<uint32_t>(file.bytes.data + gguf::ElementOffset(*types, i));
      if (type == kTokenTypeControl || type == kTokenTypeUserDefined) {
        special_[i] = true;
        specials_.push_back(int32_t(i));
      }
    }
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

void Tokenizer::EncodePiece(std::string_view piece,
                            std::vector<int32_t>& out) const {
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
    const size_t length = MatchLength(text, i);
    EncodePiece(text.substr(i, length), out);
    i += length;
  }
}

std::vector<int32_t> Tokenizer::Encode(std::string_view text) const {
  std::vector<int32_t> out;
  size_t plain = 0;
  for (size_t i = 0; i < text.size();) {
    int32_t found = -1;
    for (int32_t id : specials_) {
      if (text.substr(i).starts_with(tokens_[id])) {
        found = id;
        break;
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
