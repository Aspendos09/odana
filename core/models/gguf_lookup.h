// GGUF lookups shared by model graphs: tensor names built from parts, weights
// found by name, and numeric metadata values.
//
// Also the llama.cpp-style `override-kv` parser (ARCHITECTURE 4.1), so every
// architecture's key table can apply overrides the same way.
//
// Inputs: a parsed gguf::File; override text "KEY=TYPE:VALUE,...". Outputs:
// backend::Weight handles (tensor index, type, cols = ne[0], rows = the other
// dims multiplied), doubles, and parsed KvOverrides. Models decide which names
// and keys they need and which overrides they accept; this file knows no
// architecture.
//
// Extending: the declarative key tables of ARCHITECTURE 4.1 read through
// Number() and FindOverride(); a new value type (arrays) gets its own reader
// and OverrideType here.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "gguf/gguf.h"

namespace odana::models {

inline constexpr uint64_t kNameCapacity = 64;  // GGUF tensor names are < 64 B

/// A tensor or key name built from parts ("blk." + layer + ".attn_q.weight").
class Name {
 public:
  constexpr Name& Add(Str part) {
    for (uint64_t i = 0; i < part.size && size_ < kNameCapacity; ++i) {
      text_[size_++] = part.data[i];
    }
    return *this;
  }
  constexpr Name& Add(int64_t number) {
    uint64_t mag = 0;
    if (number < 0) {
      if (size_ < kNameCapacity) text_[size_++] = '-';
      mag = uint64_t(-(number + 1)) + 1u;
    } else {
      mag = uint64_t(number);
    }
    char digits[20] = {};
    int count = 0;
    do {
      digits[count++] = char('0' + mag % 10u);
      mag /= 10u;
    } while (mag > 0);
    while (count > 0 && size_ < kNameCapacity) text_[size_++] = digits[--count];
    return *this;
  }
  [[nodiscard]] constexpr Str view() const { return {text_, size_}; }

 private:
  char text_[kNameCapacity] = {};
  uint64_t size_ = 0;
};

/// Equal character slices (constexpr, unlike the byte comparison).
constexpr bool SameText(Str a, Str b) {
  if (a.size != b.size) return false;
  for (uint64_t i = 0; i < a.size; ++i) {
    if (a.data[i] != b.data[i]) return false;
  }
  return true;
}

static_assert([] {
  Name name;
  name.Add("blk."_str).Add(int64_t{27}).Add(".attn_q.weight"_str);
  return SameText(name.view(), "blk.27.attn_q.weight"_str);
}());

/// The tensor called name; found is set to false when it is absent (and left
/// alone otherwise, so one flag can collect many lookups).
inline backend::Weight FindWeight(const gguf::File& file, Str name,
                                  bool& found) {
  for (uint64_t i = 0; i < file.tensors.size; ++i) {
    const gguf::TensorInfo& t = file.tensors[i];
    const uint8_t* p =
        t.alias != nullptr ? t.alias : file.bytes.data + t.name_offset;
    if (BytesEqual(p, t.name_size, name)) {
      return {uint32_t(i), t.type, t.dims[0],
              t.dims[1] * t.dims[2] * t.dims[3]};
    }
  }
  found = false;
  return {};
}

/// Whether a tensor called name exists.
inline bool HasWeight(const gguf::File& file, Str name) {
  bool found = true;
  (void)FindWeight(file, name, found);
  return found;
}

/// The numeric value of key (any integer or float type) as double; false when
/// the key is missing or not numeric.
inline bool Number(const gguf::File& file, Str key, double* out) {
  const gguf::Kv* kv = gguf::FindKey(file, key);
  if (kv == nullptr) return false;
  uint64_t u = 0;
  int64_t i = 0;
  double f = 0;
  if (gguf::ReadUint(file.bytes, kv->type, kv->value_offset, &u)) {
    *out = double(u);
  } else if (gguf::ReadInt(file.bytes, kv->type, kv->value_offset, &i)) {
    *out = double(i);
  } else if (gguf::ReadFloat(file.bytes, kv->type, kv->value_offset, &f)) {
    *out = f;
  } else {
    return false;
  }
  return true;
}

/// Element `index` of a numeric or bool array key as double (a scalar key
/// answers for every index, as llama.cpp's get_key_or_arr does); false when
/// the key is missing, not numeric, or index is out of range.
inline bool ArrayNumber(const gguf::File& file, Str key, uint64_t index,
                        double* out) {
  const gguf::Kv* kv = gguf::FindKey(file, key);
  if (kv == nullptr) return false;
  if (kv->type != gguf::ValueType::kArray) return Number(file, key, out);
  const uint64_t size = gguf::ScalarBytes(kv->element_type);
  if (size == 0 || index >= kv->count) return false;
  const uint64_t at = kv->value_offset + index * size;
  if (kv->element_type == gguf::ValueType::kBool) {
    *out = file.bytes.data[at] != 0 ? 1.0 : 0.0;
    return true;
  }
  uint64_t u = 0;
  int64_t i = 0;
  double f = 0;
  if (gguf::ReadUint(file.bytes, kv->element_type, at, &u)) {
    *out = double(u);
  } else if (gguf::ReadInt(file.bytes, kv->element_type, at, &i)) {
    *out = double(i);
  } else if (gguf::ReadFloat(file.bytes, kv->element_type, at, &f)) {
    *out = f;
  } else {
    return false;
  }
  return true;
}

/// Element `index` of an unsigned or non-negative integer array key, exact
/// (u64 values past 2^53 lose digits as double, e.g. hash multipliers); false
/// when the key is missing, not an integer array, negative or index is out
/// of range.
inline bool ArrayUint(const gguf::File& file, Str key, uint64_t index,
                      uint64_t* out) {
  const gguf::Kv* kv = gguf::FindKey(file, key);
  if (kv == nullptr || kv->type != gguf::ValueType::kArray) return false;
  const uint64_t size = gguf::ScalarBytes(kv->element_type);
  if (size == 0 || index >= kv->count) return false;
  const uint64_t at = kv->value_offset + index * size;
  int64_t i = 0;
  if (gguf::ReadUint(file.bytes, kv->element_type, at, out)) return true;
  if (!gguf::ReadInt(file.bytes, kv->element_type, at, &i) || i < 0)
    return false;
  *out = uint64_t(i);
  return true;
}

/// Number of elements of an array key (0 when missing or not an array).
inline uint64_t ArrayLength(const gguf::File& file, Str key) {
  const gguf::Kv* kv = gguf::FindKey(file, key);
  return kv != nullptr && kv->type == gguf::ValueType::kArray ? kv->count : 0;
}

// ---------------------------------------------------------------------------
// override-kv (ARCHITECTURE 4.1): "KEY=TYPE:VALUE[,KEY=TYPE:VALUE...]", the
// llama.cpp --override-kv format. TYPE is int, float, bool or str. Parsing
// copies nothing: keys and string values are views into the input text, which
// must outlive the overrides.

/// The most override lines one load accepts (llama.cpp has no limit; a profile
/// needs a handful, and a fixed array keeps this allocation-free).
inline constexpr uint64_t kMaxKvOverrides = 32;

enum class OverrideType : uint8_t { kInt, kFloat, kBool, kStr };

/// One parsed override line; only the member named by type is meaningful.
struct KvOverride {
  Str key;
  OverrideType type = OverrideType::kInt;
  int64_t int_value = 0;
  double float_value = 0;
  bool bool_value = false;
  Str str_value;
};

struct KvOverrides {
  KvOverride items[kMaxKvOverrides] = {};
  uint64_t size = 0;
  [[nodiscard]] constexpr Span<const KvOverride> view() const {
    return {items, size};
  }
};

enum class OverrideParse : uint8_t {
  kOk,
  kFormat,   // a line is not KEY=TYPE:VALUE (or the key is empty)
  kType,     // TYPE is not int, float, bool or str
  kValue,    // VALUE does not parse as TYPE
  kTooMany,  // more than kMaxKvOverrides lines
};

namespace override_detail {

constexpr bool IsDigit(char c) { return c >= '0' && c <= '9'; }

/// Index of the first c in text at or after from; text.size when absent.
constexpr uint64_t Find(Str text, char c, uint64_t from = 0) {
  while (from < text.size && text.data[from] != c) ++from;
  return from;
}

constexpr Str Slice(Str text, uint64_t begin, uint64_t end) {
  return {text.data + begin, end - begin};
}

/// Decimal integer with an optional sign; false on anything else or overflow
/// past 18 digits (block counts and sizes are far smaller).
constexpr bool ParseInt(Str text, int64_t* out) {
  constexpr uint64_t kMaxDigits = 18;  // always fits int64
  uint64_t i = 0;
  const bool negative = text.size > 0 && text.data[0] == '-';
  if (text.size > 0 && (text.data[0] == '-' || text.data[0] == '+')) i = 1;
  if (i == text.size || text.size - i > kMaxDigits) return false;
  int64_t value = 0;
  for (; i < text.size; ++i) {
    if (!IsDigit(text.data[i])) return false;
    value = value * 10 + (text.data[i] - '0');
  }
  *out = negative ? -value : value;
  return true;
}

/// Decimal float: [sign] digits [. digits] [e|E [sign] digits]. Computed as
/// mantissa * 10^exponent in double: within a few ulps of strtod, enough for
/// configuration values (rope bases, epsilons), and constexpr.
constexpr bool ParseFloat(Str text, double* out) {
  uint64_t i = 0;
  const bool negative = text.size > 0 && text.data[0] == '-';
  if (text.size > 0 && (text.data[0] == '-' || text.data[0] == '+')) i = 1;
  double mantissa = 0;
  int64_t exponent = 0;
  bool any_digit = false;
  for (; i < text.size && IsDigit(text.data[i]); ++i, any_digit = true)
    mantissa = mantissa * 10 + (text.data[i] - '0');
  if (i < text.size && text.data[i] == '.') {
    for (++i; i < text.size && IsDigit(text.data[i]); ++i, any_digit = true) {
      mantissa = mantissa * 10 + (text.data[i] - '0');
      --exponent;
    }
  }
  if (!any_digit) return false;
  if (i < text.size && (text.data[i] == 'e' || text.data[i] == 'E')) {
    int64_t e = 0;
    if (!ParseInt(Slice(text, i + 1, text.size), &e)) return false;
    exponent += e;
    i = text.size;
  }
  if (i != text.size) return false;
  constexpr int64_t kMaxExponent = 308;  // beyond double's range
  if (exponent > kMaxExponent || exponent < -kMaxExponent) return false;
  double scale = 1;
  for (int64_t k = 0; k < (exponent < 0 ? -exponent : exponent); ++k) scale *= 10;
  *out = (negative ? -1 : 1) * (exponent < 0 ? mantissa / scale : mantissa * scale);
  return true;
}

/// One "KEY=TYPE:VALUE" line into out.
constexpr OverrideParse ParseLine(Str line, KvOverride* out) {
  const uint64_t equals = Find(line, '=');
  if (equals == 0 || equals == line.size) return OverrideParse::kFormat;
  const uint64_t colon = Find(line, ':', equals + 1);
  if (colon == line.size) return OverrideParse::kFormat;
  out->key = Slice(line, 0, equals);
  const Str type = Slice(line, equals + 1, colon);
  const Str value = Slice(line, colon + 1, line.size);
  if (SameText(type, "int"_str)) {
    out->type = OverrideType::kInt;
    return ParseInt(value, &out->int_value) ? OverrideParse::kOk
                                            : OverrideParse::kValue;
  }
  if (SameText(type, "float"_str)) {
    out->type = OverrideType::kFloat;
    return ParseFloat(value, &out->float_value) ? OverrideParse::kOk
                                                : OverrideParse::kValue;
  }
  if (SameText(type, "bool"_str)) {
    out->type = OverrideType::kBool;
    out->bool_value = SameText(value, "true"_str);
    return out->bool_value || SameText(value, "false"_str)
               ? OverrideParse::kOk
               : OverrideParse::kValue;
  }
  if (SameText(type, "str"_str)) {
    out->type = OverrideType::kStr;
    out->str_value = value;
    return OverrideParse::kOk;
  }
  return OverrideParse::kType;
}

}  // namespace override_detail

/// Parses comma-separated override lines from text into out (empty text: no
/// overrides). On an error, *bad is the offending line (for the message).
constexpr OverrideParse ParseKvOverrides(Str text, KvOverrides* out, Str* bad) {
  using override_detail::Find;
  using override_detail::Slice;
  out->size = 0;
  uint64_t begin = 0;
  while (begin < text.size) {
    const uint64_t end = Find(text, ',', begin);
    const Str line = Slice(text, begin, end);
    *bad = line;
    if (out->size == kMaxKvOverrides) return OverrideParse::kTooMany;
    const OverrideParse status =
        override_detail::ParseLine(line, &out->items[out->size]);
    if (status != OverrideParse::kOk) return status;
    ++out->size;
    begin = end + 1;
  }
  return OverrideParse::kOk;
}

/// The override for key, or nullptr.
constexpr const KvOverride* FindOverride(Span<const KvOverride> overrides,
                                         Str key) {
  for (uint64_t i = 0; i < overrides.size; ++i) {
    if (SameText(overrides.data[i].key, key)) return &overrides.data[i];
  }
  return nullptr;
}

// Compile-time tests of the parser.
static_assert([] {
  KvOverrides o;
  Str bad;
  return ParseKvOverrides(
             "qwen35.block_count=int:4,qwen35.rope.freq_base=float:1e7,"
             "a=bool:true,b=str:x:y"_str,
             &o, &bad) == OverrideParse::kOk &&
         o.size == 4 && SameText(o.items[0].key, "qwen35.block_count"_str) &&
         o.items[0].int_value == 4 && o.items[1].float_value == 1e7 &&
         o.items[2].bool_value && SameText(o.items[3].str_value, "x:y"_str);
}());
static_assert([] {
  double v = 0;
  return override_detail::ParseFloat("-2.5e-3"_str, &v) && v == -2.5e-3 &&
         override_detail::ParseFloat("1e-6"_str, &v) && v == 1e-6 &&
         !override_detail::ParseFloat("1.0x"_str, &v) &&
         !override_detail::ParseFloat("."_str, &v);
}());
static_assert([] {
  KvOverrides o;
  Str bad;
  return ParseKvOverrides(""_str, &o, &bad) == OverrideParse::kOk &&
         o.size == 0 &&
         ParseKvOverrides("k"_str, &o, &bad) == OverrideParse::kFormat &&
         ParseKvOverrides("=int:1"_str, &o, &bad) == OverrideParse::kFormat &&
         ParseKvOverrides("k=int1"_str, &o, &bad) == OverrideParse::kFormat &&
         ParseKvOverrides("k=long:1"_str, &o, &bad) == OverrideParse::kType &&
         ParseKvOverrides("k=int:x"_str, &o, &bad) == OverrideParse::kValue &&
         ParseKvOverrides("k=bool:yes"_str, &o, &bad) == OverrideParse::kValue &&
         SameText(bad, "k=bool:yes"_str);
}());

}  // namespace odana::models
