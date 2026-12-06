// Python-compatible strip helpers (text.h).
//
// Extending: see text.h.

#include "server/text.h"

#include <cstdint>

namespace odana::server::text {
namespace {

/// Python's str.isspace() for one code point (what str.strip() removes).
bool IsPythonSpace(uint32_t cp) {
  return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) ||
         cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
         cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

/// Byte length of the UTF-8 sequence starting with lead byte b (1 if
/// malformed, so trimming never stalls).
size_t Utf8Length(unsigned char b) {
  return b < 0x80 ? 1 : (b >> 5) == 0x6 ? 2 : (b >> 4) == 0xE ? 3
                    : (b >> 3) == 0x1E ? 4 : 1;
}

/// The code point of the n-byte sequence at s.
uint32_t DecodeUtf8(const unsigned char* s, size_t n) {
  if (n == 1) return s[0];
  uint32_t cp = s[0] & (0x7F >> n);
  for (size_t i = 1; i < n; ++i) cp = (cp << 6) | (s[i] & 0x3F);
  return cp;
}

}  // namespace

std::string Trim(std::string_view s) {
  auto bytes = reinterpret_cast<const unsigned char*>(s.data());
  size_t begin = 0;
  while (begin < s.size()) {
    size_t n = Utf8Length(bytes[begin]);
    if (begin + n > s.size() || !IsPythonSpace(DecodeUtf8(bytes + begin, n)))
      break;
    begin += n;
  }
  size_t end = s.size();
  while (end > begin) {
    size_t start = end - 1;  // back up to the lead byte of the last char
    while (start > begin && (bytes[start] & 0xC0) == 0x80) --start;
    if (!IsPythonSpace(DecodeUtf8(bytes + start, end - start))) break;
    end = start;
  }
  return std::string(s.substr(begin, end - begin));
}

std::string StripChar(std::string_view s, char c, bool left, bool right) {
  size_t b = 0, e = s.size();
  while (left && b < e && s[b] == c) ++b;
  while (right && e > b && s[e - 1] == c) --e;
  return std::string(s.substr(b, e - b));
}

namespace {

/// Bytes a sequence starting with lead byte b has (0 = b cannot start one).
size_t SequenceLength(uint8_t b) {
  if (b < 0x80) return 1;
  if (b >= 0xC2 && b <= 0xDF) return 2;
  if (b >= 0xE0 && b <= 0xEF) return 3;
  if (b >= 0xF0 && b <= 0xF4) return 4;
  return 0;
}

/// Whether c may follow lead byte b as its first continuation byte (the
/// ranges that exclude overlongs, surrogates and code points past U+10FFFF).
bool ValidSecond(uint8_t b, uint8_t c) {
  if (b == 0xE0) return c >= 0xA0 && c <= 0xBF;
  if (b == 0xED) return c >= 0x80 && c <= 0x9F;
  if (b == 0xF0) return c >= 0x90 && c <= 0xBF;
  if (b == 0xF4) return c >= 0x80 && c <= 0x8F;
  return c >= 0x80 && c <= 0xBF;
}

/// Valid bytes of the sequence at s[i] (its maximal subpart): the full
/// length when complete, fewer when it breaks off or s ends.
size_t ValidRun(std::string_view s, size_t i, size_t length) {
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  size_t run = 1;
  while (run < length && i + run < s.size()) {
    const uint8_t c = p[i + run];
    const bool ok = run == 1 ? ValidSecond(p[i], c) : (c & 0xC0) == 0x80;
    if (!ok) break;
    ++run;
  }
  return run;
}

constexpr std::string_view kReplacement = "\xEF\xBF\xBD";  // U+FFFD

}  // namespace

size_t CompleteUtf8Prefix(std::string_view s) {
  // Only the last (at most 3) bytes can start an unfinished sequence.
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  const size_t from = s.size() > 3 ? s.size() - 3 : 0;
  for (size_t i = from; i < s.size(); ++i) {
    const size_t length = SequenceLength(p[i]);
    if (length <= 1) continue;
    const size_t run = ValidRun(s, i, length);
    if (run < length && i + run == s.size()) return i;  // cut off by the end
  }
  return s.size();
}

std::string ReplaceInvalidUtf8(std::string_view s) {
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    const size_t length = SequenceLength(p[i]);
    if (length == 1) {
      out += char(p[i++]);
      continue;
    }
    if (length == 0) {
      out += kReplacement;
      ++i;
      continue;
    }
    const size_t run = ValidRun(s, i, length);
    if (run == length) {
      out.append(s.substr(i, length));
    } else {
      out += kReplacement;
    }
    i += run;
  }
  return out;
}

}  // namespace odana::server::text
