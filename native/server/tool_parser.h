// Reply parsing for the local server (ARCHITECTURE 4.7): turns the text a
// model generated into an OpenAI assistant message.
//
// Input: the generated UTF-8 text (what follows the generation prompt), the
// request's "tools" array (for parameter types; may be empty) and whether
// thinking was on. Output: a json::Value object with "reasoning_content"
// (thinking only), "content" and, when the reply calls tools, "tool_calls"
// ([{type: "function", function: {name, arguments: JSON text}}]).
// Format (Qwen3.5 template): reasoning ends at "</think>"; tool calls are
// <tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...
// </function>\n</tool_call>. A value whose schema type is "string" stays
// text; others are read as JSON when they parse, else kept as text.
// An incomplete or malformed block leaves the whole reply as content.
// Leaves to others: call ids and streaming deltas (api layer).
//
// Extending: another architecture's format is another Parse function.

#pragma once

#include <string_view>

#include "server/json.h"

namespace odana::server {

/// The assistant message for a Qwen3.5 reply (see the file comment).
json::Value ParseQwen35Reply(std::string_view text, const json::Value& tools,
                             bool thinking);

/// The assistant message for an Inkling-2-Mini reply
/// (<|message_model|><|content_thinking|>/<|content_text|>/
/// <|content_invoke_tool_json|>...<|end_message|>).
json::Value ParseInkling2Reply(std::string_view text, const json::Value& tools,
                               bool thinking);

}  // namespace odana::server
