// Chat templates for the local server (ARCHITECTURE 4.7): turns an OpenAI
// chat request (messages, tools) into the prompt text the model was trained
// on, without a Jinja engine.
//
// Input: the request as a json::Value with "messages" (OpenAI roles system,
// user, assistant with optional tool_calls / reasoning_content, tool),
// optional "tools", "enable_thinking" and "add_generation_prompt" (default
// true). Tool-call "arguments" may be JSON text (as OpenAI clients send) or
// an object. Output: UTF-8 prompt text, byte-identical to the model's GGUF
// Jinja template (tests/test_server_chat.py), or an error with the
// template's own message.
// Leaves to others: tokenization (engine), parsing the model's reply
// (tool_parser), images and video (rejected here).
//
// Extending: another architecture is one more Render function with its own
// golden-template test; the server picks it by general.architecture.

#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "server/json.h"

namespace odana::server {

/// Qwen3.5's template (qwen35 GGUF chat_template). nullopt on error, with
/// the reason in *error. When prefix_bytes is non-null, sets it to the byte
/// length of the static system+tools prefix.
/// Marker RenderQwen35 writes for each image part (between
/// <|vision_start|> and <|vision_end|>) when image_urls is non-null; the
/// caller replaces it by the image's tokens. Text containing it is refused.
inline constexpr std::string_view kImageMarker = "\x1dodana-image\x1d";

/// image_urls: when non-null, image_url parts are accepted and their URLs
/// appended in prompt order (ARCHITECTURE 4.9 A); otherwise they are an
/// error. history_bytes: when non-null, the byte length before the
/// generation prompt (where the last message ends; ARCHITECTURE 4.7
/// "Geçmiş sınırı"): the server's rolling checkpoint goes there because the
/// next turn renders this turn's reply without the generation header.
std::optional<std::string> RenderQwen35(
    const json::Value& request, std::string* error,
    size_t* prefix_bytes = nullptr,
    std::vector<std::string>* image_urls = nullptr,
    size_t* history_bytes = nullptr);

/// Inkling-2-Mini's template (inkling2_loop GGUF chat_template). nullopt on
/// error, with the reason in *error. When prefix_bytes is non-null, sets it to
/// the byte length of the static tools+system+effort prefix. history_bytes as
/// for RenderQwen35: Inkling has no generation header, so it is the whole
/// prompt.
std::optional<std::string> RenderInkling2(const json::Value& request,
                                          std::string* error,
                                          size_t* prefix_bytes = nullptr,
                                          size_t* history_bytes = nullptr);

}  // namespace odana::server
