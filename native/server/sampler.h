// Token sampling for the local server (ARCHITECTURE 4.7): picks the next
// token from a step's logits with llama-server's default chain
// top_k -> top_p -> min_p -> temperature -> draw.
//
// Input: logits (vocab floats), SamplingParams. Output: a token id.
// temperature <= 0 or top_k == 1 is argmax (the engine's greedy path).
// The generator is xoshiro256** seeded by splitmix64: fully specified, so a
// seed gives the same tokens on every platform.
// Leaves to others: repetition penalties, grammars (not implemented).
//
// Extending: a penalty stage goes before top_k (it edits logits); keep the
// NumPy reference in tests/test_server_sampler.py in step.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace odana::server {

struct SamplingParams {
  float temperature = 1.0f;
  int32_t top_k = 0;   // 0 = off
  float top_p = 1.0f;  // 1 = off
  float min_p = 0.0f;  // 0 = off
};

class Sampler {
 public:
  explicit Sampler(uint64_t seed);

  /// The next token for these logits.
  int32_t Sample(std::span<const float> logits, const SamplingParams& params);

 private:
  /// Fills ids_ with the candidates the chain can keep, best first (ties by
  /// id), and returns the softmax sum at temperature 1 over all candidates
  /// (top_k's, or the whole logit window) relative to best: probabilities
  /// are exp(logit - best) / sum. best: the row's largest logit.
  double Candidates(std::span<const float> logits, const SamplingParams& params,
                    float best);
  uint64_t Next();
  double Uniform();  // [0, 1) with 53 random bits

  uint64_t state_[4];
  std::vector<int32_t> ids_;   // candidate ids, best first
  std::vector<double> probs_;  // their probabilities
};

}  // namespace odana::server
