// JSON parser and Python-compatible writer (json.h). Recursive descent with a
// depth limit; strings are decoded to UTF-8 (\u escapes with surrogate
// pairs); numbers keep integer-ness so they print as Python prints them.
//
// Extending: see json.h.

#include "server/json.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace odana::server::json {
namespace {

// Nesting limit: deeper input is rejected instead of overflowing the stack.
// Tool schemas nest a few levels; 256 is far above any real request.
constexpr int kMaxDepth = 256;
// Python repr() switches to exponent form outside these decimal exponents
// (value = d.ddd * 10^e): fixed for -4 <= e <= 15 (CPython float_repr 'r').
constexpr int kReprMinFixedExponent = -4;
constexpr int kReprMaxFixedExponent = 15;
// Significant digits that always round-trip a double.
constexpr int kMaxDoubleDigits = 17;

class Parser {
 public:
  explicit Parser(std::string_view text) : text_(text) {}

  /// The whole text as one value (only whitespace may follow it).
  std::optional<Value> Document(std::string* error) {
    Value value;
    if (!ParseValue(value, 0)) return Fail(error);
    SkipSpace();
    if (pos_ != text_.size()) {
      error_ = "trailing characters";
      return Fail(error);
    }
    return value;
  }

 private:
  std::optional<Value> Fail(std::string* error) {
    if (error)
      *error = "invalid JSON at byte " + std::to_string(pos_) + ": " + error_;
    return std::nullopt;
  }

  void SkipSpace() {
    while (pos_ < text_.size() &&
           (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\n' ||
            text_[pos_] == '\r'))
      ++pos_;
  }

  bool Expect(std::string_view word) {
    if (text_.substr(pos_, word.size()) != word) {
      error_ = "expected " + std::string(word);
      return false;
    }
    pos_ += word.size();
    return true;
  }

  bool ParseValue(Value& out, int depth) {
    if (depth > kMaxDepth) {
      error_ = "nesting too deep";
      return false;
    }
    SkipSpace();
    if (pos_ >= text_.size()) {
      error_ = "unexpected end";
      return false;
    }
    switch (text_[pos_]) {
      case '{': return ParseObject(out, depth);
      case '[': return ParseArray(out, depth);
      case '"': out.kind = Kind::kString; return ParseString(out.text);
      case 't': out.kind = Kind::kBool; out.boolean = true; return Expect("true");
      case 'f': out.kind = Kind::kBool; out.boolean = false; return Expect("false");
      case 'n': out.kind = Kind::kNull; return Expect("null");
      default: return ParseNumber(out);
    }
  }

  bool ParseObject(Value& out, int depth) {
    out.kind = Kind::kObject;
    ++pos_;  // '{'
    SkipSpace();
    if (pos_ < text_.size() && text_[pos_] == '}') {
      ++pos_;
      return true;
    }
    while (true) {
      SkipSpace();
      std::string key;
      if (pos_ >= text_.size() || text_[pos_] != '"') {
        error_ = "expected object key";
        return false;
      }
      if (!ParseString(key)) return false;
      SkipSpace();
      if (!Expect(":")) return false;
      Value member;
      if (!ParseValue(member, depth + 1)) return false;
      out.members.emplace_back(std::move(key), std::move(member));
      SkipSpace();
      if (pos_ < text_.size() && text_[pos_] == ',') {
        ++pos_;
        continue;
      }
      return Expect("}");
    }
  }

  bool ParseArray(Value& out, int depth) {
    out.kind = Kind::kArray;
    ++pos_;  // '['
    SkipSpace();
    if (pos_ < text_.size() && text_[pos_] == ']') {
      ++pos_;
      return true;
    }
    while (true) {
      Value item;
      if (!ParseValue(item, depth + 1)) return false;
      out.items.push_back(std::move(item));
      SkipSpace();
      if (pos_ < text_.size() && text_[pos_] == ',') {
        ++pos_;
        continue;
      }
      return Expect("]");
    }
  }

  /// Four hex digits at pos_ as a code unit, or -1.
  int32_t Hex4() {
    if (pos_ + 4 > text_.size()) return -1;
    int32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = text_[pos_ + i];
      int d = (c >= '0' && c <= '9')   ? c - '0'
              : (c >= 'a' && c <= 'f') ? c - 'a' + 10
              : (c >= 'A' && c <= 'F') ? c - 'A' + 10
                                       : -1;
      if (d < 0) return -1;
      v = v * 16 + d;
    }
    pos_ += 4;
    return v;
  }

  static void AppendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
      out += char(cp);
    } else if (cp < 0x800) {
      out += char(0xC0 | (cp >> 6));
      out += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += char(0xE0 | (cp >> 12));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    } else {
      out += char(0xF0 | (cp >> 18));
      out += char(0x80 | ((cp >> 12) & 0x3F));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    }
  }

  /// A string at pos_ (opening quote) into out, escapes decoded.
  bool ParseString(std::string& out) {
    ++pos_;  // '"'
    while (pos_ < text_.size()) {
      char c = text_[pos_++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) {
        error_ = "control character in string";
        return false;
      }
      if (c != '\\') {
        out += c;
        continue;
      }
      if (pos_ >= text_.size()) break;
      char e = text_[pos_++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          int32_t unit = Hex4();
          if (unit < 0) {
            error_ = "bad \\u escape";
            return false;
          }
          uint32_t cp = uint32_t(unit);
          // A high surrogate followed by \u low surrogate is one code point;
          // a lone surrogate is kept as is (Python accepts it too).
          if (cp >= 0xD800 && cp < 0xDC00 && text_.substr(pos_, 2) == "\\u") {
            size_t save = pos_;
            pos_ += 2;
            int32_t low = Hex4();
            if (low >= 0xDC00 && low < 0xE000) {
              cp = 0x10000 + ((cp - 0xD800) << 10) + (uint32_t(low) - 0xDC00);
            } else {
              pos_ = save;
            }
          }
          // Replace lone surrogates with U+FFFD to always emit valid UTF-8.
          if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;
          AppendUtf8(out, cp);
          break;
        }
        default:
          error_ = "bad escape";
          return false;
      }
    }
    error_ = "unterminated string";
    return false;
  }

  bool ParseNumber(Value& out) {
    size_t start = pos_;
    if (pos_ < text_.size() && text_[pos_] == '-') ++pos_;
    auto digits = [&] {
      size_t s = pos_;
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9')
        ++pos_;
      return pos_ > s;
    };
    if (!digits()) {
      error_ = "unexpected character";
      return false;
    }
    bool integer = true;
    if (pos_ < text_.size() && text_[pos_] == '.') {
      ++pos_;
      integer = false;
      if (!digits()) {
        error_ = "bad number";
        return false;
      }
    }
    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      ++pos_;
      integer = false;
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-'))
        ++pos_;
      if (!digits()) {
        error_ = "bad exponent";
        return false;
      }
    }
    std::string lexeme(text_.substr(start, pos_ - start));
    out.kind = Kind::kNumber;
    out.is_integer = integer;
    errno = 0;
    char* num_end = nullptr;
    const double parsed = std::strtod(lexeme.c_str(), &num_end);
    if (errno == ERANGE || !std::isfinite(parsed) ||
        num_end != lexeme.c_str() + lexeme.size()) {
      error_ = "number out of range";
      return false;
    }
    out.number = parsed;
    if (integer) {
      // Python ints are exact at any size: keep the digits ("-0" is 0).
      out.text = (lexeme == "-0") ? "0" : lexeme;
      errno = 0;
      char* int_end = nullptr;
      const long long iv = std::strtoll(lexeme.c_str(), &int_end, 10);
      out.integer = (errno == ERANGE || int_end != lexeme.c_str() + lexeme.size())
                        ? 0
                        : int64_t(iv);
    }
    return true;
  }

  std::string_view text_;
  size_t pos_ = 0;
  std::string error_;
};

void DumpString(const std::string& s, std::string& out) {
  out += '"';
  for (char c : s) {
    unsigned char u = static_cast<unsigned char>(c);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (u < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", u);
          out += buf;
        } else {
          out += c;  // non-ASCII stays UTF-8 (ensure_ascii=False)
        }
    }
  }
  out += '"';
}

void DumpValue(const Value& v, std::string& out, bool compact, bool sort_keys,
               int depth = 0) {
  if (depth > kMaxDepth) {
    out += "null";
    return;
  }
  switch (v.kind) {
    case Kind::kNull: out += "null"; return;
    case Kind::kBool: out += v.boolean ? "true" : "false"; return;
    case Kind::kNumber:
      out += v.is_integer ? v.text : PythonFloatRepr(v.number);
      return;
    case Kind::kString: DumpString(v.text, out); return;
    case Kind::kArray:
      out += '[';
      for (size_t i = 0; i < v.items.size(); ++i) {
        if (i) out += compact ? "," : ", ";
        DumpValue(v.items[i], out, compact, sort_keys, depth + 1);
      }
      out += ']';
      return;
    case Kind::kObject: {
      std::vector<size_t> order(v.members.size());
      for (size_t i = 0; i < order.size(); ++i) order[i] = i;
      if (sort_keys) {
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
          return v.members[a].first < v.members[b].first;
        });
      }
      out += '{';
      for (size_t i = 0; i < order.size(); ++i) {
        if (i) out += compact ? "," : ", ";
        const auto& [key, val] = v.members[order[i]];
        DumpString(key, out);
        out += compact ? ":" : ": ";
        DumpValue(val, out, compact, sort_keys, depth + 1);
      }
      out += '}';
      return;
    }
  }
}

/// Shortest "d.ddde±X" form of value that reads back as the same double:
/// (digits without the point, decimal exponent of the first digit).
std::pair<std::string, int> ShortestDigits(double value) {
  char buf[64];
  for (int precision = 1; precision <= kMaxDoubleDigits; ++precision) {
    std::snprintf(buf, sizeof buf, "%.*e", precision - 1, value);
    if (std::strtod(buf, nullptr) == value) break;
  }
  std::string s(buf);
  size_t e = s.find('e');
  std::string mantissa = s.substr(0, e);
  int exponent = std::atoi(s.c_str() + e + 1);
  std::string digits;
  for (char c : mantissa)
    if (c >= '0' && c <= '9') digits += c;
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  return {digits, exponent};
}

}  // namespace

const Value* Value::Find(std::string_view key) const {
  if (kind != Kind::kObject) return nullptr;
  for (size_t i = members.size(); i-- > 0;)
    if (members[i].first == key) return &members[i].second;
  return nullptr;
}

std::optional<Value> Parse(std::string_view text, std::string* error) {
  return Parser(text).Document(error);
}

std::string Dump(const Value& value) {
  std::string out;
  DumpValue(value, out, false, false);
  return out;
}

std::string DumpCompact(const Value& value, bool sort_keys) {
  std::string out;
  DumpValue(value, out, true, sort_keys);
  return out;
}

std::string PythonFloatRepr(double value) {
  if (std::isnan(value)) return "NaN";
  if (std::isinf(value)) return value > 0 ? "Infinity" : "-Infinity";
  std::string sign = std::signbit(value) ? "-" : "";
  if (value == 0.0) return sign + "0.0";
  auto [digits, exponent] = ShortestDigits(std::fabs(value));
  if (exponent < kReprMinFixedExponent || exponent > kReprMaxFixedExponent) {
    std::string out = sign + digits.substr(0, 1);
    if (digits.size() > 1) out += "." + digits.substr(1);
    char buf[16];
    std::snprintf(buf, sizeof buf, "e%c%02d", exponent < 0 ? '-' : '+',
                  std::abs(exponent));
    return out + buf;
  }
  if (exponent < 0)
    return sign + "0." + std::string(size_t(-exponent - 1), '0') + digits;
  size_t point = size_t(exponent) + 1;
  if (digits.size() <= point)
    return sign + digits + std::string(point - digits.size(), '0') + ".0";
  return sign + digits.substr(0, point) + "." + digits.substr(point);
}

std::string PythonStr(const Value& value) {
  switch (value.kind) {
    case Kind::kString: return value.text;
    case Kind::kNull: return "None";
    case Kind::kBool: return value.boolean ? "True" : "False";
    case Kind::kNumber:
      return value.is_integer ? value.text : PythonFloatRepr(value.number);
    default: return Dump(value);
  }
}

}  // namespace odana::server::json
