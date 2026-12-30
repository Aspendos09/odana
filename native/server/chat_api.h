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
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "engine/speculative.h"
#include "engine/vision.h"
#include "server/chat_store.h"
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
  /// Default Inkling reasoning_effort when requests send none (e.g. "low").
  void SetDefaultReasoningEffort(std::string effort) {
    default_reasoning_effort_ = std::move(effort);
  }
  /// Maximum thinking tokens before closing the thinking block (0 = unlimited).
  void SetReasoningBudget(int64_t tokens) { reasoning_budget_ = tokens; }
  /// Enables pinned-watermark masking of old large tool outputs once prompts
  /// reach trigger_pct% of max_context_ (keeping keep_recent tail outputs).
  void SetMaskToolOutputs(bool enable, size_t keep_recent = 4,
                          int64_t trigger_pct = 70) {
    mask_tool_outputs_ = enable;
    mask_keep_recent_ = keep_recent;
    mask_trigger_pct_ = trigger_pct;
  }
  /// Speculative decoding configuration (greedy requests only).
  void SetSpecConfig(const engine::SpecConfig& cfg) { spec_config_ = cfg; }
  /// Host memory for parked sequences, bytes (--cache-ram); 0 parks nothing.
  void SetParkLimit(size_t bytes) { park_limit_bytes_ = bytes; }
  /// Keeps conversations in folder dir, up to limit_bytes (--cache-disk,
  /// ARCHITECTURE 4.7.4); "" or the reason it stays off.
  std::string SetDiskCache(const std::string& dir, uint64_t limit_bytes);
  /// One step (tens of ms) of saving conversations to disk, for the time
  /// between requests; false when everything is saved.
  bool IdleStep();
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
  /// Checks calls against both the request history and cross-compaction
  /// session memory, and updates the session's tool-call LRU when allowed.
  [[nodiscard]] struct ToolLoopMatch CheckAndRecordToolLoop(
      const json::Value& req, const json::Value& calls);
  /// Renders and tokenizes request (encoding its images); "" or the reason
  /// it is refused.
  std::string PreparePrompt(const json::Value& request, const Options& opt,
                            Prepared* out, bool update_session = true);
  /// Template-renders and tokenizes `render` into `out` (shared helper for
  /// initial pass and post-masking pass).
  std::string RenderAndTokenize(const json::Value& render, Prepared* out);
  /// Feeds prompt tokens, reusing the consumed prefix or a usable state
  /// checkpoint; saves a sticky checkpoint at sticky_prefix_tokens (when > 0)
  /// and a rolling checkpoint at history_tokens (where the last message
  /// ends; 0 = prompt.size()). Token counts, not bytes. wanted is asked
  /// every kAbortCheckTokens; when it says no, Prefill returns false and
  /// consumed_ holds the part that was fed.
  bool Prefill(const std::vector<int32_t>& prompt, size_t sticky_prefix_tokens,
               size_t history_tokens,
               const std::function<bool()>& wanted);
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
    std::vector<Checkpoint> checkpoints;  // CurrentCheckpoints when parked
    // The state after the last of tokens: continues the sequence right after
    // its reply when the next prompt repeats it. Empty = not saved.
    std::vector<uint8_t> live_state;
    ChatStore::Time last_used;  // when its last request was processed
    /// Host bytes held: rows and states.
    [[nodiscard]] size_t Bytes() const;
  };
  /// Before Prefill writes KV rows from `start` on for prompt: extends every
  /// parked sequence down to start, and parks the current one (ShouldPark).
  void ProtectRows(const std::vector<int32_t>& prompt, size_t start);
  /// Parks consumed_ with its rows [start, size) and its longest history
  /// checkpoint; drops parked older turns of the same chat, then the least
  /// recently used ones beyond kMaxParked or the memory limit.
  void ParkCurrent(size_t start);
  /// Fills live_state_ when prompt will push the current sequence aside.
  void SaveLiveState(const std::vector<int32_t>& prompt);
  /// Saves device rows [start, lo) of every parked sequence that still
  /// relies on them (they are about to be overwritten).
  void ExtendParked(size_t start);
  /// Swaps the parked sequence that prompt continues furthest back in, when
  /// that is further than it continues consumed_ (the current sequence may
  /// be parked in turn); true when it did (the live recurrent state is then
  /// not consumed_'s).
  bool Unpark(const std::vector<int32_t>& prompt);
  /// The unique part of the next reply id (id_prefix_-<n>).
  std::string NextReplyIdBase();
  /// This run's id prefix: unix time in ms at start, base 36.
  static std::string StartIdPrefix();
  /// tokens[first, end) as text for one log line (images as [image];
  /// newlines, tabs, quotes and backslashes escaped).
  [[nodiscard]] std::string LogText(const std::vector<int32_t>& tokens,
                                    size_t first, size_t end) const;
  /// The kKeptCheckpoints longest checkpoints of the current sequence,
  /// shortest first. Valid until rolling_cps_ changes.
  [[nodiscard]] std::vector<const Checkpoint*> CurrentCheckpoints() const;
  enum class SaveResult { kNothing, kMore };
  /// One step of storing a checkpoint's sequence on disk: up to
  /// kDiskChunkRows rows, or the final commit. parked: where its rows are,
  /// null = the device. kNothing: stored already, not storable, or the disk
  /// cache is off.
  SaveResult SaveStep(const Checkpoint& checkpoint, const Parked* parked,
                      ChatStore::Time last_used);
  /// Stores a parked sequence that is about to be dropped.
  void SaveParked(const Parked& parked);
  /// Continues prompt from disk when a stored chat reaches at least
  /// kMinParkTokens past start (what memory offers). Returns the new start;
  /// 0 with consumed_ cleared when a file turned out damaged.
  size_t LoadFromDisk(const std::vector<int32_t>& prompt, size_t start);
  /// Adds cp to rolling_cps_ unless one with its tokens exists; drops the
  /// oldest beyond kMaxRollingCheckpoints.
  void KeepCheckpoint(Checkpoint cp);
  /// Copies device rows [first, end) into a new part of parked.rows.
  bool SaveParkedRows(Parked& parked, size_t first, size_t end);
  /// Policy: whether the current sequence (current_tokens long, of which the
  /// next prompt keeps the first shared_tokens) is worth parking.
  [[nodiscard]] static bool ShouldPark(size_t current_tokens,
                                       size_t shared_tokens);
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
  /// Runs one speculative decode step (n-gram or MTP), filling spec_queue.
  /// Returns false if speculative decoding fell back to normal Engine::Step.
  bool RunSpeculativeStep(int32_t token, int64_t budget, int64_t generated,
                          std::vector<int32_t>* spec_queue,
                          std::vector<uint8_t>* spec_saved_state,
                          int32_t* spec_base_pos, int32_t* spec_engine_pos);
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
  std::vector<Parked> parked_;           // least recently used first
  size_t park_limit_bytes_ = size_t{4096} << 20;  // SetParkLimit
  std::optional<ChatStore> store_;                // SetDiskCache; empty = off
  // The state after consumed_, saved by Prefill before it restores another
  // one, for ParkCurrent. Empty when consumed_ will not be parked.
  std::vector<uint8_t> live_state_;
  bool store_writable_ = true;     // false after a write error
  ChatStore::Time consumed_at_;    // when consumed_ was last extended
  std::vector<int32_t> stop_ids_;  // EOS and end-of-turn specials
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
  std::string default_reasoning_effort_;    // SetDefaultReasoningEffort
  int64_t reasoning_budget_ = 0;            // SetReasoningBudget (0 = off)
  bool mask_tool_outputs_ = false;          // SetMaskToolOutputs
  size_t mask_keep_recent_ = 4;             // SetMaskToolOutputs
  int64_t mask_trigger_pct_ = 70;           // SetMaskToolOutputs (% of ctx)
  engine::SpecConfig spec_config_{};        // SetSpecConfig
  int64_t cached_tokens_ = 0;  // prompt tokens the last Prefill reused
  // Phase times of the current request (ARCHITECTURE 4.7.3), reset by
  // Generate; Prefill, AddImage and SaveParkedRows add to them.
  struct PhaseTimes {
    double image_ms = 0.0, restore_ms = 0.0, park_ms = 0.0, ckpt_ms = 0.0,
           forward_ms = 0.0;
    const char* cache = "none";  // prefix, ckpt, disk, none
    bool resumed = false;
  };
  PhaseTimes phase_;
  ServerMetrics metrics_;  // GET /metrics totals
  std::chrono::steady_clock::time_point started_ =
      std::chrono::steady_clock::now();
  /// Instant values for /metrics (cache memory summed on demand).
  [[nodiscard]] ServerGauges Gauges() const;
  // Per-session non-mutating tool-call history (MRU last), so repeated calls
  // are still caught after OpenCode compacts and trims older messages.
  struct SessionToolHistory {
    uint64_t key = 0;
    uint64_t root_user_hash = 0;
    uint64_t user_hash = 0;
    uint64_t checkpoint_hash = 0;
    size_t mask_up_to_msg = 0;
    std::vector<size_t> nudged_msg_indices;
    std::vector<json::Value> pre_compaction_turns;
    std::vector<json::Value> current_turns;
  };
  [[nodiscard]] const SessionToolHistory* FindSession(uint64_t key) const;
  SessionToolHistory& TouchSession(const json::Value& req);
  std::vector<SessionToolHistory> session_tool_history_;
  // The greedy token after the last fed one (what Forward / Step returned),
  // used instead of host sampling when the request is greedy; -1 = none.
  int32_t next_greedy_ = -1;
};

}  // namespace odana::server
