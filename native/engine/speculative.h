// Speculative decoding for greedy generation (ARCHITECTURE 4.11):
//   - SuffixProposer: zero-RAM longest-suffix n-gram matcher over token history.
//   - DecodeSpeculative: exact verification via ForwardGreedyAll, zero-cost KV
//     rewind (StateBytes == 0), snapshot + ForwardNoHead replay (StateBytes > 0),
//     supporting both SpecMode::kNgram and SpecMode::kMtp.
//
// Leaves to others: model forward math (core/models), CLI/server flags.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "engine/engine.h"

namespace odana::engine {

enum class SpecMode : uint8_t {
  kNone = 0,
  kNgram = 1,
  kMtp = 2,
};

struct SpecConfig {
  SpecMode mode = SpecMode::kNone;
  int32_t max_draft = 4;
  size_t min_ngram = 3;
  size_t max_ngram = 16;
};

struct SpecStats {
  int64_t steps = 0;
  int64_t drafted = 0;
  int64_t accepted = 0;
  int64_t verify_calls = 0;
};

class SuffixProposer {
 public:
  /// Finds the longest suffix match (length in [min_ngram, max_ngram], bounded
  /// to the last 32768 tokens, preferring the most recent match on tie) and
  /// returns up to `max_draft` tokens following that match.
  [[nodiscard]] static std::vector<int32_t> Propose(
      std::span<const int32_t> history, size_t max_draft,
      size_t min_ngram = 3, size_t max_ngram = 16);
};

/// Runs greedy speculative decoding starting with `first_token` (the token
/// already predicted by the prompt Forward). `position` is the cache position
/// where `first_token` will be consumed. Emits every generated token in order
/// through `on_token` (stops early if it returns false or eos_id is emitted).
/// Returns total tokens emitted.
int32_t DecodeSpeculative(Engine& engine, std::vector<int32_t>& history,
                          int32_t first_token, int32_t position,
                          int32_t max_new_tokens, int32_t eos_id,
                          const SpecConfig& cfg, SpecStats* stats,
                          const std::function<bool(int32_t)>& on_token);

}  // namespace odana::engine
