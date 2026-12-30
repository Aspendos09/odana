// What an engine asks of any model graph (ARCHITECTURE 4.6): run tokens,
// read the last logits, know the vocabulary size. Each architecture
// (core/models/<arch>) implements it; native/engine picks one by
// general.architecture.
//
// Forward(tokens, first_position) processes tokens at positions
// first_position, first_position + 1, ... and returns the greedy next token
// after the last one, or kInvalidInput. Logits() reads the last token's vocab
// floats from the backend.
//
// Extending: sampling, sessions and prefix snapshots (ARCHITECTURE 6) build on
// this interface; a new architecture adds a class, not a branch here.

#pragma once

#include <stdint.h>

#include "base/bytes.h"
#include "models/debug_probe.h"

namespace odana::models {

enum class InitStatus : int32_t {
  kOk,
  kMissingKey,     // a required size key is missing or not positive
  kMissingTensor,  // a weight is not in the file
  kOutOfMemory,
  kUnsupportedBackend,  // the backend lacks an operation group (Feature)
  kShapeMismatch,       // a weight's shape disagrees with the metadata
};

/// Forward's error result: positions or tokens out of range.
inline constexpr int32_t kInvalidInput = -1;

/// True when tokens are non-empty, in [0, vocab), and fit in [0, max_context).
constexpr bool ValidTokenBatch(Span<const int32_t> tokens,
                               int32_t first_position, int64_t vocab,
                               int64_t max_context) {
  if (tokens.empty() || first_position < 0 || vocab <= 0 || max_context <= 0) {
    return false;
  }
  const int64_t pos = int64_t(first_position);
  if (pos >= max_context || uint64_t(max_context - pos) < tokens.size) {
    return false;
  }
  for (const int32_t id : tokens) {
    if (id < 0 || int64_t(id) >= vocab) return false;
  }
  return true;
}

/// Non-token input rows (e.g. an image's encoder output, ARCHITECTURE 4.8):
/// n rows of the model's hidden width (host floats, row-major), each with a
/// (t, h, w) RoPE position offset from the segment's start position
/// (positions: 3 n values; text-like input uses (i, i, i)); afterwards the
/// text position advances by advance (Qwen M-RoPE: max(grid_h, grid_w)).
struct EmbeddingInput {
  Span<const float> rows;
  int64_t n = 0;
  Span<const int32_t> positions;
  int32_t advance = 0;
  bool bidirectional = false;
};

/// What a looped model contrasts while it decodes (LoopCD, ARCHITECTURE 4.12):
/// the stream after the last loop pass, the logits, or 3-pass sign-aware
/// Aitken acceleration/damping against passes 1 and 2.
enum class LoopContrast : uint8_t { kOff, kHidden, kLogits, kAitken };

class Model {
 public:
  [[nodiscard]] virtual int32_t Forward(Span<const int32_t> tokens,
                                        int32_t first_position) = 0;
  [[nodiscard]] virtual Span<const float> Logits() = 0;
  /// First-pass (early-exit) logits from the last single-token Forward when
  /// LoopCD kLogits/kAitken ran EarlyExit; empty otherwise.
  [[nodiscard]] virtual Span<const float> EarlyLogits() const { return {}; }
  /// Second-pass (mid-exit) logits from the last single-token Forward when
  /// LoopCD kAitken ran EarlyExit; empty otherwise.
  [[nodiscard]] virtual Span<const float> MidLogits() const { return {}; }
  [[nodiscard]] virtual int64_t vocab() const = 0;
  /// Positions the model can hold (the smaller of the engine's limit and the
  /// trained context); Forward refuses positions at or past it.
  [[nodiscard]] virtual int64_t max_context() const = 0;
  /// Bytes needed to snapshot recurrent/ring state (excluding full KV caches).
  [[nodiscard]] virtual int64_t StateBytes() const { return 0; }
  /// Copies recurrent/ring state into `dst` (dst.size == StateBytes()).
  [[nodiscard]] virtual bool SaveState(Span<uint8_t> dst) {
    return dst.empty();
  }
  /// Restores recurrent/ring state from `src` and sets next position.
  [[nodiscard]] virtual bool RestoreState(Span<const uint8_t> src,
                                          int32_t position) {
    (void)position;
    return src.empty();
  }
  /// Marks are places to come back to without leaving the device: Mark(i) keeps
  /// what later tokens would overwrite, Rewind(i, p) returns to position p, the
  /// one Mark(i) was called at. In between at most MaxRewind() tokens, and no
  /// row before p replaced. i < kMarks; false when unsupported (MaxRewind 0).
  static constexpr int kMarks = 2;
  [[nodiscard]] virtual int64_t MaxRewind() const { return 0; }
  [[nodiscard]] virtual bool Mark(int index) {
    (void)index;
    return false;
  }
  [[nodiscard]] virtual bool Rewind(int index, int32_t position) {
    (void)index, (void)position;
    return false;
  }
  /// Rewrites a SaveState snapshot in place so that every position p becomes
  /// p - count (count >= 0): what DropPositions needs after rows moved back
  /// (ARCHITECTURE 4.12). Host only. False (snapshot untouched) when the
  /// model's caches depend on absolute positions, e.g. RoPE keys.
  [[nodiscard]] virtual bool ShiftState(Span<uint8_t> state,
                                        int64_t count) const {
    (void)state;
    (void)count;
    return false;
  }
  /// Replaces positions before `first` in the sliding caches of a snapshot
  /// whose sequence has `end` tokens with those of `earlier`, a snapshot taken
  /// when the sequence had exactly `first` tokens. Host only; false (snapshot
  /// untouched) when unsupported.
  [[nodiscard]] virtual bool SpliceState(Span<uint8_t> state,
                                         Span<const uint8_t> earlier,
                                         int64_t first, int64_t end) const {
    (void)state;
    (void)earlier;
    (void)first;
    (void)end;
    return false;
  }
  /// Contrasts loop passes in every later Forward of a single token; longer
  /// inputs (prompts) run as always. omega >= 0: the strength, for kLogits its
  /// upper bound. sure (kLogits, >= 0): a token whose two best probabilities
  /// are further apart stays as it is and costs nothing extra; 1 contrasts
  /// every token. False (nothing changed) when the model has no loop.
  [[nodiscard]] virtual bool SetLoopContrast(LoopContrast mode, float omega,
                                             float sure) {
    (void)omega, (void)sure;
    return mode == LoopContrast::kOff;
  }
  /// Bytes one position takes across the full-attention KV caches (those
  /// StateBytes leaves out); 0 when the model has none.
  [[nodiscard]] virtual int64_t KvRowBytes() const { return 0; }
  /// Copies KV positions [first, first + count) of every full-attention
  /// cache into `dst` (dst.size == count * KvRowBytes()): what a parked
  /// sequence keeps while another request rewrites those rows
  /// (ARCHITECTURE 4.7.2).
  [[nodiscard]] virtual bool SaveKvRows(int64_t first, int64_t count,
                                        Span<uint8_t> dst) {
    (void)first;
    return count == 0 && dst.empty();
  }
  /// Copies rows [first, first + count) of `src`, which holds src_count rows
  /// in SaveKvRows' layout, into `dst` in the same layout (host only).
  [[nodiscard]] virtual bool SliceKvRows(Span<const uint8_t> src,
                                         int64_t src_count, int64_t first,
                                         int64_t count,
                                         Span<uint8_t> dst) const {
    (void)src_count;
    (void)first;
    return count == 0 && src.empty() && dst.empty();
  }
  /// Writes positions [first, first + count) back from `src` (SaveKvRows'
  /// layout). Does not move the next position (RestoreState does).
  [[nodiscard]] virtual bool RestoreKvRows(int64_t first, int64_t count,
                                           Span<const uint8_t> src) {
    (void)first;
    return count == 0 && src.empty();
  }
  /// Forward of input rows at cache rows first_position .. first_position +
  /// n - 1 (same rules for first_position as Forward); returns the greedy
  /// next token after the last row, or kInvalidInput (also when the model
  /// takes no embedding input).
  [[nodiscard]] virtual int32_t ForwardEmbeddings(const EmbeddingInput& input,
                                                  int32_t first_position) {
    (void)input;
    (void)first_position;
    return kInvalidInput;
  }
  /// Forward of one token.
  [[nodiscard]] int32_t Step(int32_t token, int32_t position) {
    return Forward({&token, 1}, position);
  }

  // Speculative decoding hooks (ARCHITECTURE 4.11).
  /// Runs `tokens` (at most max_batch_) at positions first_position .. and
  /// writes the greedy next token after EVERY row into out_tokens.
  [[nodiscard]] virtual bool ForwardGreedyAll(Span<const int32_t> tokens,
                                              int32_t first_position,
                                              Span<int32_t> out_tokens) {
    (void)tokens;
    (void)first_position;
    (void)out_tokens;
    return false;
  }
  /// Runs `tokens` to advance KV/recurrent caches without computing logits.
  [[nodiscard]] virtual bool ForwardNoHead(Span<const int32_t> tokens,
                                           int32_t first_position) {
    return Forward(tokens, first_position) != kInvalidInput;
  }
  /// Whether this model loaded an MTP (nextn_predict_layers >= 1) draft head.
  [[nodiscard]] virtual bool HasMtp() const { return false; }
  /// Drafts one next token from the MTP head given `next_token` at `position`
  /// (uses trunk hidden state saved by the preceding Forward / ForwardGreedyAll).
  [[nodiscard]] virtual int32_t MtpDraft(int32_t next_token, int32_t position) {
    (void)next_token;
    (void)position;
    return kInvalidInput;
  }
  /// Current number of cached KV positions in the MTP block.
  [[nodiscard]] virtual int32_t MtpCachePos() const { return 0; }
  /// Resets/rewinds MTP cache state to `position`.
  virtual void ResetMtpCache(int32_t position) { (void)position; }

  // Chained greedy decode (ARCHITECTURE 5.3.10): the token Forward or the
  // last ChainStep picked stays on the device and feeds the next step, so the
  // host queues step i + 1 before it waits for step i. A queued step writes
  // its position's caches and states even if its token is not used.
  /// Whether ChainStep / ChainWait work on this model and backend.
  [[nodiscard]] virtual bool CanChain() const { return false; }
  /// Queues one greedy step at `position` (the next position) whose input is
  /// the last picked token; false when unsupported, out of range or full.
  [[nodiscard]] virtual bool ChainStep(int32_t position) {
    (void)position;
    return false;
  }
  /// Waits for the oldest queued step; its token, or kInvalidInput.
  [[nodiscard]] virtual int32_t ChainWait() { return kInvalidInput; }

  /// Optional neural debugger probe (ARCHITECTURE 19.2). When nullptr, models
  /// run with zero extra buffers or readbacks.
  virtual void SetDebugProbe(DebugProbe* probe) { (void)probe; }
  /// Static layer/loop/MoE structure of the model for debug tooling.
  [[nodiscard]] virtual DebugTopology DescribeTopology() const { return {}; }

 protected:
  ~Model() = default;
};

}  // namespace odana::models
