// JSON for the local server (ARCHITECTURE 4.7): parses request bodies and
// writes values the way Python's json.dumps(ensure_ascii=False) does, because
// chat templates embed tool definitions with Python's `tojson` and the model
// was trained on that exact text.
//
// Input: UTF-8 JSON text. Output: a Value tree that keeps object key order
// and each number's value; Dump() writes ", " and ": " separators, escapes
// like Python (\" \\ \b \f \n \r \t, other controls as \u00xx, non-ASCII
// as is) and numbers like Python (ints as ints, floats by repr()).
// Leaves to others: HTTP framing, schema checks of requests (api layer).
//
// Extending: a compact writer (no spaces) for responses is one more flag of
// Dump; streaming parsing is not needed (bodies are small).

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace odana::server::json {

enum class Kind : uint8_t { kNull, kBool, kNumber, kString, kArray, kObject };

/// One JSON value. Numbers keep whether they were written as integers
/// (Python reads "3" as int and "3.0" as float, and prints them differently).
struct Value {
  Kind kind = Kind::kNull;
  bool boolean = false;
  bool is_integer = false;  // number written without '.', 'e' or 'E'
  int64_t integer = 0;      // when is_integer and it fits
  double number = 0.0;      // the number's value (also set for integers)
  std::string text;         // string contents (UTF-8) or integer digits
  std::vector<Value> items;                            // kArray
  std::vector<std::pair<std::string, Value>> members;  // kObject, in order

  bool IsNull() const { return kind == Kind::kNull; }
  bool IsString() const { return kind == Kind::kString; }
  bool IsArray() const { return kind == Kind::kArray; }
  bool IsObject() const { return kind == Kind::kObject; }
  bool IsBool() const { return kind == Kind::kBool; }

  /// The member named key of an object (the last one if repeated, like
  /// Python), or nullptr when absent or this is not an object.
  const Value* Find(std::string_view key) const;
};

/// Parses text as one JSON value. On failure returns nullopt and sets
/// *error to a short reason with the byte offset.
std::optional<Value> Parse(std::string_view text, std::string* error);

/// Python json.dumps(value, ensure_ascii=False) of value.
std::string Dump(const Value& value);

/// Compact JSON: separators=(",", ":"), optionally sorting object keys
/// (as Jinja's `tojson(sort_keys=true, separators=(",", ":"))`).
std::string DumpCompact(const Value& value, bool sort_keys = false);

/// Python repr() of a float: shortest round-trip digits, fixed notation for
/// decimal exponents -4..15 (always with a '.'), else d.ddde+XX.
std::string PythonFloatRepr(double value);

/// Jinja's `|string` filter in Python for scalars: strings as is, numbers as
/// Python prints them, true/false as True/False, null as None. Arrays and
/// objects come back as Dump() (templates send those through tojson).
std::string PythonStr(const Value& value);

}  // namespace odana::server::json
