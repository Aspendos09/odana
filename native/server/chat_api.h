// OpenAI-compatible chat API over the engine (ARCHITECTURE 4.7).
//
// Input: HTTP requests (http::Request): GET /health, GET /v1/models,
// POST /v1/chat/completions with an OpenAI chat body. Output: JSON replies or
// an SSE stream of chat.completion.chunk objects ending with "data: [DONE]".
// One request at a time: the engine holds one sequence, and the tokens it
// has consumed are kept so a request that extends them (the next chat turn)
// only processes the new tokens (prefix reuse).
// Generation: Qwen3.5 template (chat_template) -> tokenizer -> engine
// Forward/Step -> Sampler -> reply text -> ParseQwen35Reply. Text is cleaned
// to valid UTF-8 the way Python's errors="replace" does.
// Leaves to others: sockets (http), the model math (engine), tokenization.
//
// Extending: another architecture picks its template and reply parser by
// general.architecture here; /v1/messages (Anthropic) is a second route.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "server/http.h"
#include "server/json.h"

namespace odana::server {

class ChatApi {
 public:
  /// engine: loaded model; model_id: the name /v1/models reports;
  /// max_context: the engine's context length in tokens.
  ChatApi(engine::Engine& engine, std::string model_id, int64_t max_context);

  /// Routes one request and writes its reply.
  void Handle(const http::Request& request, http::Responder& out);

 private:
  struct Options;  // the request's generation settings (chat_api.cpp)
  struct Checkpoint {
    std::vector<int32_t> tokens;
    std::vector<uint8_t> state;
  };

  void Chat(const std::string& body, http::Responder& out);
  /// Feeds prompt tokens, reusing the consumed prefix or a saved state
  /// checkpoint; saves a sticky checkpoint at sticky_prefix_tokens (when > 0)
  /// and a rolling checkpoint at prompt.size().
  bool Prefill(const std::vector<int32_t>& prompt, size_t sticky_prefix_tokens);
  bool SaveCheckpoint(std::vector<int32_t> tokens, Checkpoint* out);

  engine::Engine& engine_;
  std::string model_id_;
  int64_t max_context_;
  bool is_inkling_ = false;
  std::vector<int32_t> consumed_;  // tokens whose effect the model holds
  Checkpoint sticky_cp_;           // system+tools prefix checkpoint
  std::vector<Checkpoint> rolling_cps_;  // recent pre-generation checkpoints
  std::vector<int32_t> stop_ids_;  // EOS and end-of-turn specials
  uint64_t request_count_ = 0;
};

}  // namespace odana::server
