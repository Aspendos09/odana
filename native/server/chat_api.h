// OpenAI-compatible chat API over the engine (ARCHITECTURE 4.7).
//
// Input: HTTP requests (http::Request): GET /health, GET /v1/models,
// GET /metrics (Prometheus text, ARCHITECTURE 4.7.3),
// POST /v1/chat/completions with an OpenAI chat body. Output: JSON replies or
// an SSE stream of chat.completion.chunk objects ending with "data: [DONE]".
// Each finished request writes one "request ..." line with its phase times
// to stdout (metrics.h FormatRequestLine).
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
#include <map>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "engine/vision.h"
#include "server/http.h"
#include "server/json.h"
#include "server/metrics.h"
#include "server/sampler.h"
#include "vision/image_decode.h"

namespace odana::server {

class ReplyWriter;  // a reply format: OpenAI or Anthropic (chat_api.cpp)

class ChatApi {
 public:
  /// engine: loaded model; model_id: the name /v1/models reports;
  /// max_context: the engine's context length in tokens.
  ChatApi(engine::Engine& engine, std::string model_id, int64_t max_context);

  /// Accepts image_url parts, encoded by vision (non-owning; it must
  /// project to the model's width). ARCHITECTURE 4.9 A.
  void SetVision(engine::VisionEngine* vision) { vision_ = vision; }
  /// Cap for requests that give no max_tokens (odana_server --max-tokens);
  /// tokens, > 0. Default: up to the context end.
  void SetDefaultMaxTokens(int64_t tokens) { default_max_tokens_ = tokens; }
  /// Sampling settings for requests that send none of their own (server
  /// flags --temp, --top-p, --top-k, --min-p).
  void SetDefaultSampling(const SamplingParams& sampling) {
    default_sampling_ = sampling;
  }
  /// Whether requests without chat_template_kwargs.enable_thinking (or an
  /// Anthropic thinking field) think (--no-thinking sets false).
  void SetDefaultThinking(bool thinking) { default_thinking_ = thinking; }
  /// The sampling defaults in effect (for main.cpp to change one field).
  [[nodiscard]] const SamplingParams& default_sampling() const {
    return default_sampling_;
  }

  /// Routes one request and writes its reply.
  void Handle(const http::Request& request, http::Responder& out);

 private:
  struct Options;  // the request's generation settings (chat_api.cpp)
  struct Checkpoint {
    std::vector<int32_t> tokens;
    std::vector<uint8_t> state;
  };

  /// A tokenized request: prompt tokens (images as pseudo-id runs), and the
  /// token counts of the sticky (system + tools) and history boundaries.
  struct Prepared {
    std::vector<int32_t> prompt;
    size_t sticky_tokens = 0;
    size_t history_tokens = 0;
  };

  /// POST /v1/chat/completions (OpenAI body).
  void Chat(const std::string& body, http::Responder& out);
  /// POST /v1/messages (Anthropic body, ARCHITECTURE 4.7.1).
  void Messages(const std::string& body, http::Responder& out);
  /// POST /v1/messages/count_tokens: the prompt's token count.
  void CountTokens(const std::string& body, http::Responder& out);
  /// Generates the reply to an OpenAI-form request and writes it through
  /// writer (both routes end here).
  void Generate(const json::Value& request, ReplyWriter& writer);
  /// Renders and tokenizes request (encoding its images); "" or the reason
  /// it is refused.
  std::string PreparePrompt(const json::Value& request, const Options& opt,
                            Prepared* out);
  /// Feeds prompt tokens, reusing the consumed prefix or a usable state
  /// checkpoint; saves a sticky checkpoint at sticky_prefix_tokens (when > 0)
  /// and a rolling checkpoint at history_tokens (where the last message
  /// ends; 0 = prompt.size()). Token counts, not bytes.
  bool Prefill(const std::vector<int32_t>& prompt, size_t sticky_prefix_tokens,
               size_t history_tokens);
  /// A sequence set aside while other requests run (ARCHITECTURE 4.7.2): its
  /// tokens, the KV rows other requests would overwrite (device rows
  /// [0, lo) still hold its tokens), and its longest history checkpoint.
  struct Parked {
    struct Rows {
      int64_t first = 0, count = 0;
      std::vector<uint8_t> bytes;  // Engine::SaveKvRows layout
    };
    std::vector<int32_t> tokens;
    size_t lo = 0;
    std::vector<Rows> rows;
    Checkpoint checkpoint;
  };
  /// Before Prefill writes KV rows from `start` on for prompt: parks the
  /// current sequence (ShouldPark), or else extends the parked rows down to
  /// start.
  void ProtectRows(const std::vector<int32_t>& prompt, size_t start);
  /// Parks consumed_ with its rows [start, size) and its longest history
  /// checkpoint, replacing whatever was parked.
  void ParkCurrent(size_t start);
  /// Swaps the parked sequence back in when prompt continues it further than
  /// it continues consumed_ (the current sequence may be parked in turn);
  /// true when it did (the live recurrent state is then not consumed_'s).
  bool Unpark(const std::vector<int32_t>& prompt);
  /// The unique part of the next reply id (id_prefix_-<n>).
  std::string NextReplyIdBase();
  /// This run's id prefix: unix time in ms at start, base 36.
  static std::string StartIdPrefix();
  /// tokens[first, end) as text for one log line (images as [image];
  /// newlines, tabs, quotes and backslashes escaped).
  [[nodiscard]] std::string LogText(const std::vector<int32_t>& tokens,
                                    size_t first, size_t end) const;
  /// Copies device rows [first, end) into a new part of parked_.rows.
  bool SaveParkedRows(size_t first, size_t end);
  /// Policy: whether to park the current sequence (current_tokens long, of
  /// which the next prompt keeps the first shared_tokens), dropping the
  /// parked one (parked_tokens long; 0 = nothing parked).
  [[nodiscard]] static bool ShouldPark(size_t current_tokens,
                                       size_t shared_tokens,
                                       size_t parked_tokens);
  /// Whether cp can be restored for prompt: its tokens start the prompt and
  /// the KV rows still hold them (they are a prefix of consumed_).
  [[nodiscard]] bool CheckpointUsable(const Checkpoint& cp,
                                      const std::vector<int32_t>& prompt) const;
  /// Saves a rolling checkpoint of prompt[0, end) (the model's current
  /// state) unless one exists; drops the oldest beyond kMaxRollingCheckpoints.
  void SaveRolling(const std::vector<int32_t>& prompt, size_t end);
  /// How many leading tokens of prompt the first `bytes` of text encode to
  /// (0 when bytes is 0): turns a template boundary into a token count.
  [[nodiscard]] size_t PrefixTokens(const std::string& text, size_t bytes,
                                    const std::vector<int32_t>& prompt) const;
  bool SaveCheckpoint(std::vector<int32_t> tokens, Checkpoint* out);
  /// One encoded image: rows (tokens x hidden), its merged-token grid, and
  /// the file bytes it came from (to tell hash collisions apart).
  struct Image {
    std::vector<float> rows;
    vision::ImageSize grid;
    std::vector<uint8_t> file;
  };
  /// Decodes a data: URL and encodes it into images_ under a pseudo id
  /// (negative, from the bytes' hash; the next free id on a collision);
  /// "" or the reason.
  std::string AddImage(const std::string& url, int32_t* id);
  /// Drops the oldest images beyond kMaxCachedImages, except those in keep
  /// (the current request's), and every cached state that contains them.
  void EvictImages(const std::vector<int32_t>& keep);
  /// Forgets consumed_ and the checkpoints whose tokens hold pseudo id `id`:
  /// the id may later name a different image.
  void ForgetImage(int32_t id);
  /// Feeds prompt[start, end) at position start: token runs through
  /// Forward, pseudo-id runs (whole images) through ForwardEmbeddings.
  /// The greedy token after the last one, or -1.
  int32_t FeedRange(const std::vector<int32_t>& prompt, size_t start,
                    size_t end);

  engine::Engine& engine_;
  std::string model_id_;
  int64_t max_context_;
  bool is_inkling_ = false;
  // Tokens whose effect the model holds; also the tokens in the attention KV
  // rows [0, size) (cleared when unknown), which decides CheckpointUsable.
  std::vector<int32_t> consumed_;
  Checkpoint sticky_cp_;                 // system+tools prefix checkpoint
  std::vector<Checkpoint> rolling_cps_;  // recent history-boundary checkpoints
  Parked parked_;                        // tokens empty = nothing parked
  std::vector<int32_t> stop_ids_;        // EOS and end-of-turn specials
  uint64_t request_count_ = 0;
  // Start of this server run (unix ms, base 36): reply and tool call ids are
  // <id_prefix_>-<request number>, unique across runs (llama-swap restarts
  // servers, and clients keep old tool ids in their history).
  std::string id_prefix_ = StartIdPrefix();
  engine::VisionEngine* vision_ = nullptr;
  std::map<int32_t, Image> images_;         // by pseudo id (kept for the cache)
  std::vector<int32_t> image_order_;        // images_ ids, oldest first
  int64_t default_max_tokens_ = INT64_MAX;  // SetDefaultMaxTokens
  SamplingParams default_sampling_;         // SetDefaultSampling
  bool default_thinking_ = true;            // SetDefaultThinking
  int64_t cached_tokens_ = 0;  // prompt tokens the last Prefill reused
  // Phase times of the current request (ARCHITECTURE 4.7.3), reset by
  // Generate; Prefill, AddImage and SaveParkedRows add to them.
  struct PhaseTimes {
    double image_ms = 0.0, restore_ms = 0.0, park_ms = 0.0, ckpt_ms = 0.0,
           forward_ms = 0.0;
    const char* cache = "none";  // prefix, ckpt, none
    bool resumed = false;
  };
  PhaseTimes phase_;
  ServerMetrics metrics_;  // GET /metrics totals
  std::chrono::steady_clock::time_point started_ =
      std::chrono::steady_clock::now();
  /// Instant values for /metrics (cache memory summed on demand).
  [[nodiscard]] ServerGauges Gauges() const;
  // The greedy token after the last fed one (what Forward / Step returned),
  // used instead of host sampling when the request is greedy; -1 = none.
  int32_t next_greedy_ = -1;
};

}  // namespace odana::server
