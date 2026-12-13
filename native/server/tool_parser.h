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
// Extending: another architecture's format is another Parse function;
// cross-turn repeated tool-call detection (DetectToolCallLoop) lives here too.

#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "server/json.h"

namespace odana::server {

/// Result of DetectToolCallLoop: repeats > 0 when new_calls repeats an
/// earlier non-mutating tool call in the current user turn.
struct ToolLoopMatch {
  std::string name;
  size_t repeats = 0;
  bool consecutive = false;
};

/// Result of MaskToolObservations: updated messages plus summary counts.
struct MaskResult {
  json::Value messages;
  size_t masked_count = 0;
  size_t chars_saved = 0;
};

/// The assistant message for a Qwen3.5 reply (see the file comment).
json::Value ParseQwen35Reply(std::string_view text, const json::Value& tools,
                             bool thinking);

/// The assistant message for an Inkling-2-Mini reply
/// (<|message_model|><|content_thinking|>/<|content_text|>/
/// <|content_invoke_tool_json|>...<|end_message|>).
json::Value ParseInkling2Reply(std::string_view text, const json::Value& tools,
                               bool thinking);

/// Detects a model-independent cross-turn tool-call loop against request
/// messages (after the last user message and resetting on mutating tools).
[[nodiscard]] ToolLoopMatch DetectToolCallLoop(const json::Value& messages,
                                               const json::Value& new_calls);

/// Appends the inline loop-notice marker to a single `"tool"` message if not
/// already present. Returns true if the message was modified.
bool AppendLoopNoticeToToolMessage(json::Value& msg);

/// Stage-1 soft nudge: if the trailing tool result answers a repeated
/// non-mutating tool call (exact or IoU >= 0.70), appends an inline notice to
/// that newest tool message (preserving earlier KV prefix). True if annotated.
bool AnnotateRepeatedTailToolResult(
    json::Value& messages,
    const std::vector<json::Value>* prior_turns = nullptr);

/// Masks `role == "tool"` outputs at index < mask_up_to whose character length
/// exceeds min_chars, keeping short/recent tool results and all other roles.
[[nodiscard]] MaskResult MaskToolObservations(const json::Value& messages,
                                              size_t mask_up_to,
                                              size_t min_chars = 1024);

/// True if tool `name` mutates files/state and resets read-loop tracking.
[[nodiscard]] bool IsMutatingToolName(std::string_view name);

}  // namespace odana::server
