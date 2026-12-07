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

class Model {
 public:
  [[nodiscard]] virtual int32_t Forward(Span<const int32_t> tokens,
                                        int32_t first_position) = 0;
  [[nodiscard]] virtual Span<const float> Logits() = 0;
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
  /// Forward of one token.
  [[nodiscard]] int32_t Step(int32_t token, int32_t position) {
    return Forward({&token, 1}, position);
  }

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

 protected:
  ~Model() = default;
};

}  // namespace odana::models
