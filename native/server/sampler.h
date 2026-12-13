// Token sampling for the local server (ARCHITECTURE 4.7): picks the next
// token from a step's logits with llama-server's default chain
// penalties -> top_k -> top_p -> min_p -> temperature -> draw, and detects
// degenerate token repetition loops in generated output.
//
// Input: logits (vocab floats), SamplingParams, optional token history.
// Output: a token id.
// temperature <= 0 or top_k == 1 (when no penalties are active) is argmax;
// when penalties are active, penalties edit a scratch logit buffer first.
// The generator is xoshiro256** seeded by splitmix64: fully specified, so a
// seed gives the same tokens on every platform.
// Leaves to others: grammars (not implemented).
//
// Extending: keep the NumPy reference in tests/test_server_sampler.py in step.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace odana::server {

struct SamplingParams {
  float temperature = 1.0f;
  int32_t top_k = 0;               // 0 = off
  float top_p = 1.0f;              // 1 = off
  float min_p = 0.0f;              // 0 = off
  float repeat_penalty = 1.0f;     // 1 = off (llama.cpp semantics)
  float frequency_penalty = 0.0f;  // 0 = off
  float presence_penalty = 0.0f;   // 0 = off
  int32_t repeat_last_n = 64;      // 0 = off, -1 = full history
};

/// Result of DetectRepetitionLoop: non-zero when a trailing cycle or
/// low-diversity n-gram window repeats.
struct LoopMatch {
  size_t period = 0;  // tokens in one cycle (or unique n-grams when ngram=true)
  size_t repeats = 0;  // consecutive repetitions (or total/unique ratio)
  bool ngram = false;  // true when matched by sliding-window n-gram check
};

/// True if any repetition/frequency/presence penalty in params can fire.
[[nodiscard]] bool HasPenalties(const SamplingParams& params);

/// Detects a degenerate repetition loop at the tail of generated tokens:
/// (1) an exact repeating suffix (period in [1, 256], >= 4 repeats covering
/// >= 128 tokens), or (2) when allow_ngram is true, a 512-token trailing window
/// where unique 4-grams are at most 1/3 of total 4-grams (disabled during
/// compaction so structured file/address summaries are not cut short).
[[nodiscard]] LoopMatch DetectRepetitionLoop(std::span<const int32_t> tokens,
                                             bool allow_ngram = true);

class Sampler {
 public:
  explicit Sampler(uint64_t seed);

  /// The next token for these logits (no penalty history).
  int32_t Sample(std::span<const float> logits, const SamplingParams& params);

  /// The next token after applying repetition/frequency/presence penalties
  /// over the trailing repeat_last_n tokens of history.
  int32_t Sample(std::span<const float> logits, const SamplingParams& params,
                 std::span<const int32_t> history);

 private:
  /// Applies llama.cpp repetition/frequency/presence penalties into
  /// penalized_ and returns it, or returns logits directly when inactive.
  std::span<const float> ApplyPenalties(std::span<const float> logits,
                                        const SamplingParams& params,
                                        std::span<const int32_t> history);
  /// Fills ids_ with the candidates the chain can keep, best first (ties by
  /// id), and returns the softmax sum at temperature 1 over all candidates
  /// (top_k's, or the whole logit window) relative to best: probabilities
  /// are exp(logit - best) / sum. best: the row's largest logit.
  double Candidates(std::span<const float> logits, const SamplingParams& params,
                    float best);
  /// Whether a filter in params depends on the candidates' order (top_p's
  /// prefix, min_p's cut against the best).
  static bool NeedsOrder(const SamplingParams& params) {
    return params.top_p < 1.0f || params.min_p > 0.0f;
  }
  /// The draw when no filter is set (no top_k, top_p, min_p): weights
  /// exp((logit - best) / T) over the whole row in id order, one pass, no
  /// candidate list and no sort.
  int32_t DrawRow(std::span<const float> logits, const SamplingParams& params,
                  float best);
  uint64_t Next();
  double Uniform();  // [0, 1) with 53 random bits

  uint64_t state_[4];
  std::vector<int32_t> ids_;      // candidate ids, best first
  std::vector<double> probs_;     // their probabilities
  std::vector<float> weights_;    // DrawRow's per-token weights
  std::vector<double> block_sums_;  // DrawRow: weight per block of tokens
  std::vector<float> penalized_;  // scratch logits when penalties are active
  std::vector<int32_t> window_;  // sorted valid token ids in the penalty window
};

}  // namespace odana::server
