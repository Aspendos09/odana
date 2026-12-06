// Small text helpers shared by the server's template and reply parser
// (ARCHITECTURE 4.7), matching Python's str methods the Jinja templates use.
//
// Input/output: UTF-8 std::string_view / std::string.
// Leaves to others: everything about JSON (json.h).
//
// Extending: add Python string methods here as templates need them.

#pragma once

#include <string>
#include <string_view>

namespace odana::server::text {

/// Python str.strip(): Unicode whitespace off both ends (Jinja `|trim`).
std::string Trim(std::string_view s);

/// Python str.lstrip(c) / rstrip(c) for one ASCII character c.
std::string StripChar(std::string_view s, char c, bool left, bool right);

inline bool StartsWith(std::string_view s, std::string_view p) {
  return s.substr(0, p.size()) == p;
}
inline bool EndsWith(std::string_view s, std::string_view p) {
  return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}

/// Length of the longest prefix of s that does not end inside an incomplete
/// UTF-8 sequence (bytes of a model's reply arrive token by token; a
/// streamed delta must not split a character).
size_t CompleteUtf8Prefix(std::string_view s);

/// s with every ill-formed UTF-8 subsequence replaced by U+FFFD, exactly as
/// Python's bytes.decode("utf-8", errors="replace") does (one U+FFFD per
/// maximal subpart, Unicode 3.9 / W3C practice).
std::string ReplaceInvalidUtf8(std::string_view s);

}  // namespace odana::server::text
