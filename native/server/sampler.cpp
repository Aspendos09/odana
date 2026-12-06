// Sampler (sampler.h). Sample() reads as the chain: candidates (top_k or a
// logit window), softmax, top_p, min_p, temperature, draw.
//
// Extending: see sampler.h.

#include "server/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace odana::server {
namespace {

// Without top_k, tokens more than this far below the best logit are
// dropped before sorting: their probability is below e^-40 each (~1e-12 for
// a 250k vocabulary in total), and sorting 250k logits per token would cost
// ~10 ms. Units: logit (natural log of probability ratio).
constexpr float kLogitWindow = 40.0f;
// 2^-53: turns 53 random bits into a double in [0, 1).
constexpr double kTwoToMinus53 = 1.0 / 9007199254740992.0;

uint64_t SplitMix64(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

uint64_t Rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

int32_t Argmax(std::span<const float> logits) {
  return int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

/// Normalizes probs[0..n) to sum 1.
void Normalize(std::vector<double>& probs) {
  double sum = std::accumulate(probs.begin(), probs.end(), 0.0);
  for (double& p : probs) p /= sum;
}

}  // namespace

Sampler::Sampler(uint64_t seed) {
  for (uint64_t& s : state_) s = SplitMix64(seed);
}

uint64_t Sampler::Next() {  // xoshiro256**
  const uint64_t result = Rotl(state_[1] * 5, 7) * 9;
  const uint64_t t = state_[1] << 17;
  state_[2] ^= state_[0];
  state_[3] ^= state_[1];
  state_[1] ^= state_[2];
  state_[0] ^= state_[3];
  state_[2] ^= t;
  state_[3] = Rotl(state_[3], 45);
  return result;
}

double Sampler::Uniform() { return double(Next() >> 11) * kTwoToMinus53; }

int32_t Sampler::Sample(std::span<const float> logits,
                        const SamplingParams& params) {
  if (params.temperature <= 0.0f || params.top_k == 1) return Argmax(logits);
  // Candidates, best first (ties by id, like a stable sort).
  const float best = logits[size_t(Argmax(logits))];
  ids_.clear();
  for (int32_t i = 0; i < int32_t(logits.size()); ++i)
    if (params.top_k > 0 || logits[size_t(i)] >= best - kLogitWindow)
      ids_.push_back(i);
  auto better = [&](int32_t a, int32_t b) {
    return logits[size_t(a)] > logits[size_t(b)] ||
           (logits[size_t(a)] == logits[size_t(b)] && a < b);
  };
  if (params.top_k > 0 && size_t(params.top_k) < ids_.size()) {
    std::partial_sort(ids_.begin(), ids_.begin() + params.top_k, ids_.end(), better);
    ids_.resize(size_t(params.top_k));
  } else {
    std::sort(ids_.begin(), ids_.end(), better);
  }
  // Softmax at temperature 1 for the top_p / min_p filters.
  probs_.resize(ids_.size());
  for (size_t i = 0; i < ids_.size(); ++i)
    probs_[i] = std::exp(double(logits[size_t(ids_[i])]) - double(best));
  Normalize(probs_);
  size_t n = ids_.size();
  if (params.top_p < 1.0f) {  // smallest prefix whose mass reaches top_p
    double mass = 0.0;
    for (size_t i = 0; i < n; ++i) {
      mass += probs_[i];
      if (mass >= double(params.top_p)) {
        n = i + 1;
        break;
      }
    }
  }
  if (params.min_p > 0.0f) {  // probs are sorted: cut at the first too small
    const double floor = double(params.min_p) * probs_[0];
    size_t keep = 1;
    while (keep < n && probs_[keep] >= floor) ++keep;
    n = keep;
  }
  // Temperature over the survivors, then the draw.
  probs_.resize(n);
  const double top = double(logits[size_t(ids_[0])]);
  for (size_t i = 0; i < n; ++i)
    probs_[i] = std::exp((double(logits[size_t(ids_[i])]) - top) /
                         double(params.temperature));
  Normalize(probs_);
  double u = Uniform();
  for (size_t i = 0; i < n; ++i) {
    u -= probs_[i];
    if (u < 0.0) return ids_[i];
  }
  return ids_[n - 1];  // rounding left a sliver: the last survivor
}

}  // namespace odana::server
