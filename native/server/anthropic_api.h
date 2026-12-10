// Anthropic Messages API <-> the server's OpenAI chat form (ARCHITECTURE
// 4.7.1), so Claude Code and Anthropic SDK clients use the same templates,
// tool parsing, prefix cache and sampling as /v1/chat/completions.
//
// Input: a /v1/messages request body (JSON Value). Output: the equivalent
// OpenAI chat request Value; and from a parsed OpenAI assistant message
// (reasoning_content, content, tool_calls) the Anthropic content blocks,
// stop_reason and the whole non-streamed message.
// Leaves to others: HTTP and SSE framing, generation (chat_api), templates.
//
// Extending: a new content block type is one case in the request
// translation (and one in AnthropicContent if models can produce it).

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "server/json.h"

namespace odana::server {

/// The OpenAI chat request for an Anthropic Messages request, or nullopt
/// with *error set (missing max_tokens or messages, malformed blocks).
std::optional<json::Value> AnthropicToChat(const json::Value& request,
                                           std::string* error);

/// Content blocks of an OpenAI assistant message, in Anthropic's order:
/// thinking (reasoning_content), text (content), tool_use (tool_calls, input
/// parsed from the arguments JSON; ids toolu_<id_base>_<n>). Empty fields
/// give no block. id_base: the reply's unique part (see ReplyIdBase): tool
/// ids come back in a client's history, and templates look tools up by id.
json::Value AnthropicContent(const json::Value& message,
                             std::string_view id_base);

/// The unique part of a reply id: what follows its first '_' or '-'
/// ("msg_x1-3" -> "x1-3"); the whole id if it has neither.
std::string_view ReplyIdBase(std::string_view id);

/// stop_reason for the server's finish ("stop", "length", "tool_calls",
/// "error"); a non-empty stop_sequence (the stop text that ended the reply)
/// makes "stop" into "stop_sequence".
std::string AnthropicStopReason(std::string_view finish,
                                std::string_view stop_sequence);

/// Token counts of one request: prompt tokens (cached ones included), how
/// many came from the prefix cache, generated tokens.
struct AnthropicUsage {
  int64_t prompt = 0;
  int64_t cached = 0;
  int64_t output = 0;
};

/// The usage object: input_tokens (uncached prompt), cache_read_input_tokens,
/// output_tokens.
json::Value AnthropicUsageValue(const AnthropicUsage& usage);

/// The whole non-streamed reply (type "message").
json::Value AnthropicMessage(const std::string& id, const std::string& model,
                             const json::Value& message,
                             std::string_view finish,
                             std::string_view stop_sequence,
                             const AnthropicUsage& usage);

/// {"type": "error", "error": {"type": type, "message": message}}.
std::string AnthropicError(const std::string& message, const char* type);

}  // namespace odana::server
