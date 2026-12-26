// Strict, locale-independent runtime parsing and GGUF/safetensors helper
// utilities shared by engine placement and quality-policy code.
//
// Inputs: environment variable names, decimal/integer text, GGUF TensorInfo.
// Outputs: parsed finite doubles, clamped/validated int64_t values, canonical
// tensor names honoring TensorInfo::alias.
// Leaves to others: applying parsed policy values in Engine::Load and backends.
//
// Extending: add new environment-parsed runtime settings here rather than
// scattering std::atoi / std::strtod / std::getenv across translation units.

#ifndef ODANA_NATIVE_ENGINE_RUNTIME_CONFIG_H_
#define ODANA_NATIVE_ENGINE_RUNTIME_CONFIG_H_

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string_view>

#include "gguf/gguf.h"

namespace odana::engine {

/// Returns the canonical tensor name, honoring TensorInfo::alias set by
/// safetensors loading and layout normalization.
inline std::string_view TensorName(const gguf::File& file,
                                   const gguf::TensorInfo& t) {
  if (t.alias != nullptr) {
    return {reinterpret_cast<const char*>(t.alias), size_t(t.name_size)};
  }
  if (file.bytes.data == nullptr || t.name_offset > file.bytes.size ||
      t.name_size > file.bytes.size - t.name_offset) {
    return {};
  }
  return {reinterpret_cast<const char*>(file.bytes.data + t.name_offset),
          size_t(t.name_size)};
}

/// Parses a non-negative block index from "blk.<i>.<rest>" without signed
/// integer overflow. Returns -1 for any other name or malformed index.
inline int64_t ParseBlockIndex(std::string_view name, std::string_view* rest) {
  constexpr std::string_view kPrefix = "blk.";
  if (!name.starts_with(kPrefix)) return -1;
  int64_t idx = 0;
  size_t at = kPrefix.size();
  for (; at < name.size() && name[at] >= '0' && name[at] <= '9'; ++at) {
    const int64_t digit = name[at] - '0';
    if (idx > (std::numeric_limits<int64_t>::max() - digit) / 10) return -1;
    idx = idx * 10 + digit;
  }
  if (at == kPrefix.size() || at >= name.size() || name[at] != '.') return -1;
  if (rest != nullptr) *rest = name.substr(at + 1);
  return idx;
}

/// Locale-independent decimal parser accepting '.' or ',' as decimal separator
/// (docs/quality.md uses Turkish decimal comma) and rejecting NaN, Inf, empty
/// input, and trailing garbage.
inline bool ParseDecimalC(std::string_view s, double* out) {
  if (out == nullptr) return false;
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                        s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                        s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  if (s.empty()) return false;
  size_t i = 0;
  double sign = 1.0;
  if (s[i] == '-') {
    sign = -1.0;
    ++i;
  } else if (s[i] == '+') {
    ++i;
  }
  if (i >= s.size()) return false;

  bool has_digit = false;
  double int_part = 0.0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
    has_digit = true;
    int_part = int_part * 10.0 + double(s[i] - '0');
    ++i;
  }
  double frac_part = 0.0;
  double frac_scale = 1.0;
  if (i < s.size() && (s[i] == '.' || s[i] == ',')) {
    ++i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
      has_digit = true;
      frac_scale *= 0.1;
      frac_part += double(s[i] - '0') * frac_scale;
      ++i;
    }
  }
  if (!has_digit) return false;
  double val = sign * (int_part + frac_part);
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    int exp_sign = 1;
    if (i < s.size() && s[i] == '-') {
      exp_sign = -1;
      ++i;
    } else if (i < s.size() && s[i] == '+') {
      ++i;
    }
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
    int exp_val = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
      if (exp_val < 1000) exp_val = exp_val * 10 + (s[i] - '0');
      ++i;
    }
    val *= std::pow(10.0, double(exp_sign * exp_val));
  }
  if (i != s.size() || !std::isfinite(val)) return false;
  *out = val;
  return true;
}

/// Strictly parses a base-10 int64_t consuming the entire string view.
inline std::optional<int64_t> ParseInt64Strict(std::string_view s) {
  if (s.empty()) return std::nullopt;
  int64_t val = 0;
  const char* begin = s.data();
  const char* end = s.data() + s.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val, 10);
  if (ec != std::errc{} || ptr != end) return std::nullopt;
  return val;
}

/// Reads an optional integer environment variable strictly; returns fallback
/// when unset, malformed, or outside [lo, hi].
inline int64_t EnvIntStrict(const char* name, int64_t fallback, int64_t lo,
                            int64_t hi) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return fallback;
  const auto parsed = ParseInt64Strict(raw);
  if (!parsed || *parsed < lo || *parsed > hi) return fallback;
  return *parsed;
}

/// Reads an optional boolean env var ("1" -> true).
inline bool EnvFlag(const char* name) {
  const char* raw = std::getenv(name);
  return raw != nullptr && std::strcmp(raw, "1") == 0;
}

}  // namespace odana::engine

#endif  // ODANA_NATIVE_ENGINE_RUNTIME_CONFIG_H_
