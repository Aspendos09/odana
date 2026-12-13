// Sampler (sampler.h). Sample() reads as the chain: candidates (top_k or a
// logit window), softmax, top_p, min_p, temperature, draw.
//
// Speed: a model's logit row is ~150k-250k floats and nearly all of it lies
// within the logit window, so sorting the window costs ~20 ms per token (more
// than the GPU's whole decode step). Only the tokens the chain can keep are
// sorted: with min_p, those at most -ln(min_p) logits below the best; with
// top_p, the best-first prefix that reaches top_p (grown until it does). The
// softmax sum for top_p still runs over the whole window in one linear pass,
// so the result is the same as sorting everything.
//
// Extending: see sampler.h.

#include "server/sampler.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>

namespace odana::server {
namespace {

// Without top_k, tokens more than this far below the best logit are
// dropped before sorting: their probability is below e^-40 each (~1e-12 for
// a 250k vocabulary in total), and sorting 250k logits per token would cost
// ~10 ms. Units: logit (natural log of probability ratio).
constexpr float kLogitWindow = 40.0f;
// Slack on the min_p cut in logits: the cut is applied exactly afterwards on
// the probabilities, so this only has to cover float rounding.
constexpr double kMinPCutSlack = 1e-3;
// First best-first prefix sorted for top_p; grown by kTopPGrowth until its
// mass reaches top_p (most rows need only the first few dozen tokens).
constexpr size_t kTopPFirstPrefix = 64;
constexpr size_t kTopPGrowth = 4;
// 2^-53: turns 53 random bits into a double in [0, 1).
constexpr double kTwoToMinus53 = 1.0 / 9007199254740992.0;
// Exact suffix repetition loop bounds (ARCHITECTURE 4.7): catches
// single-token stalls and multi-token exact cycles (>= 128 tokens).
constexpr size_t kLoopMaxPeriod = 256;       // tokens per cycle
constexpr size_t kLoopMinRepeats = 4;        // consecutive repetitions
constexpr size_t kLoopMinTotalTokens = 128;  // period * repeats threshold
// Sliding-window n-gram loop bounds (ARCHITECTURE 4.7): catches noisy loops
// with slight wording variations across iterations (~512 tokens ~= 8s).
constexpr size_t kLoopWindowTokens = 512;
constexpr size_t kLoopNgramLen = 4;
constexpr size_t kLoopNgramMaxUniqueDivisor = 3;  // unique <= total / 3
constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

uint64_t SplitMix64(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

uint64_t Rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

// Loops over a whole logit row work on kLanes values side by side, so the
// compiler turns them into vector code on every target (a plain running max or
// sum has to stay in order and does not vectorize without -ffast-math).
constexpr size_t kLanes = 16;
// Tokens per partial sum of the unfiltered draw: small enough that a float sum
// stays exact to ~1e-6, large enough that the walk over the blocks is short.
constexpr size_t kDrawBlock = 512;
static_assert(kDrawBlock % kLanes == 0);

/// First index of the largest logit.
int32_t Argmax(std::span<const float> logits) {
  std::array<float, kLanes> lanes;
  lanes.fill(logits.empty() ? 0.0f : logits[0]);
  size_t i = 0;
  for (; i + kLanes <= logits.size(); i += kLanes) {
    for (size_t j = 0; j < kLanes; ++j) {
      const float l = logits[i + j];
      lanes[j] = l > lanes[j] ? l : lanes[j];
    }
  }
  float best = *std::max_element(lanes.begin(), lanes.end());
  for (; i < logits.size(); ++i) best = std::max(best, logits[i]);
  const auto at = std::find(logits.begin(), logits.end(), best);
  return at == logits.end() ? 0 : int32_t(at - logits.begin());
}

/// e^x for x <= 0, relative error < 1e-6; below kExpMin it returns
/// e^kExpMin (~1e-38). Branch-free, unlike std::exp, so a loop of it becomes
/// vector code: x = n ln2 + r with |r| <= ln2 / 2, e^x = 2^n * e^r.
constexpr float ExpNonPositive(float x) {
  constexpr float kExpMin = -87.0f;          // 2^n stays a normal float
  constexpr float kLog2E = 1.44269504f;      // 1 / ln2
  constexpr float kLn2High = 0.693359375f;   // ln2 in two parts: n * kLn2High
  constexpr float kLn2Low = -2.12194440e-4f;  // is exact, the rest is small
  constexpr float kRound = 12582912.0f;  // 1.5 * 2^23: adding it rounds to int
  constexpr int32_t kExponentBias = 127;
  constexpr int32_t kMantissaBits = 23;
  x = x < kExpMin ? kExpMin : x;
  const float shifted = x * kLog2E + kRound;
  const float n = shifted - kRound;
  const float r = (x - n * kLn2High) - n * kLn2Low;
  // Taylor series of e^r to r^6: the next term is below 2e-7 at ln2 / 2.
  float p = 1.0f / 720.0f;
  p = p * r + 1.0f / 120.0f;
  p = p * r + 1.0f / 24.0f;
  p = p * r + 1.0f / 6.0f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const int32_t exponent = std::bit_cast<int32_t>(shifted) -
                           std::bit_cast<int32_t>(kRound) + kExponentBias;
  return p * std::bit_cast<float>(exponent << kMantissaBits);
}
static_assert(ExpNonPositive(0.0f) == 1.0f);
static_assert(ExpNonPositive(-1.0f) > 0.3678790f &&
              ExpNonPositive(-1.0f) < 0.3678799f);
static_assert(ExpNonPositive(-40.0f) > 4.24834e-18f &&
              ExpNonPositive(-40.0f) < 4.24836e-18f);

/// Normalizes probs[0..n) to sum 1.
void Normalize(std::vector<double>& probs) {
  double sum = std::accumulate(probs.begin(), probs.end(), 0.0);
  for (double& p : probs) p /= sum;
}

}  // namespace

Sampler::Sampler(uint64_t seed) {
  for (uint64_t& s : state_) s = SplitMix64(seed);
}

bool HasPenalties(const SamplingParams& params) {
  return params.repeat_last_n != 0 &&
         (params.repeat_penalty != 1.0f || params.frequency_penalty != 0.0f ||
          params.presence_penalty != 0.0f);
}

LoopMatch DetectRepetitionLoop(std::span<const int32_t> tokens,
                               bool allow_ngram) {
  const size_t n = tokens.size();
  if (n >= kLoopMinTotalTokens) {
    const size_t max_period = std::min(kLoopMaxPeriod, n / kLoopMinRepeats);
    for (size_t p = 1; p <= max_period; ++p) {
      if (tokens[n - 1] != tokens[n - 1 - p]) continue;
      size_t match = 0;
      while (match + p < n &&
             tokens[n - 1 - match] == tokens[n - 1 - p - match]) {
        ++match;
      }
      const size_t repeats = (match + p) / p;
      if (repeats >= kLoopMinRepeats && repeats * p >= kLoopMinTotalTokens) {
        return {p, repeats, false};
      }
    }
  }
  if (!allow_ngram || n < kLoopWindowTokens) return {};
  constexpr size_t kTotalNgrams = kLoopWindowTokens - kLoopNgramLen + 1;
  const auto window = tokens.subspan(n - kLoopWindowTokens);
  std::array<uint64_t, kTotalNgrams> hashes{};
  for (size_t i = 0; i < kTotalNgrams; ++i) {
    uint64_t h = kFnvOffsetBasis;
    for (size_t k = 0; k < kLoopNgramLen; ++k) {
      h = (h ^ uint64_t(uint32_t(window[i + k]))) * kFnvPrime;
    }
    hashes[i] = h;
  }
  std::sort(hashes.begin(), hashes.end());
  const size_t unique =
      size_t(std::unique(hashes.begin(), hashes.end()) - hashes.begin());
  if (unique * kLoopNgramMaxUniqueDivisor <= kTotalNgrams) {
    return {unique, kTotalNgrams / std::max<size_t>(1, unique), true};
  }
  return {};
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

double Sampler::Candidates(std::span<const float> logits,
                           const SamplingParams& params, float best) {
  const auto better = [&](int32_t a, int32_t b) {
    return logits[size_t(a)] > logits[size_t(b)] ||
           (logits[size_t(a)] == logits[size_t(b)] && a < b);
  };
  ids_.clear();
  if (params.top_k > 0) {  // the top_k best of the whole row
    ids_.resize(logits.size());
    std::iota(ids_.begin(), ids_.end(), 0);
    const size_t k = std::min(size_t(params.top_k), ids_.size());
    std::partial_sort(ids_.begin(), ids_.begin() + ptrdiff_t(k), ids_.end(),
                      better);
    ids_.resize(k);
    double sum = 0.0;
    for (const int32_t id : ids_)
      sum += std::exp(double(logits[size_t(id)]) - best);
    return sum;
  }
  // The logit window: the softmax sum over all of it, and the ids the chain
  // can keep (min_p's cut, else the whole window).
  const double window_floor = double(best) - kLogitWindow;
  const double keep_floor =
      params.min_p > 0.0f
          ? std::max(
                window_floor,
                double(best) + std::log(double(params.min_p)) - kMinPCutSlack)
          : window_floor;
  // Without top_p no step needs the window's sum (min_p compares to the best
  // token, temperature renormalizes): the candidates' own sum will do.
  const bool need_window_sum = params.top_p < 1.0f;
  double sum = 0.0;
  for (int32_t i = 0; i < int32_t(logits.size()); ++i) {
    const double l = double(logits[size_t(i)]);
    if (l < window_floor) continue;
    if (need_window_sum) sum += std::exp(l - double(best));
    if (l >= keep_floor) ids_.push_back(i);
  }
  if (!need_window_sum) {
    for (const int32_t id : ids_)
      sum += std::exp(double(logits[size_t(id)]) - best);
  }
  if (!need_window_sum || ids_.size() <= kTopPFirstPrefix) {
    std::sort(ids_.begin(), ids_.end(), better);
    return sum;
  }
  // top_p: sort a best-first prefix, grow it until its mass reaches top_p.
  for (size_t k = kTopPFirstPrefix;; k *= kTopPGrowth) {
    k = std::min(k, ids_.size());
    std::partial_sort(ids_.begin(), ids_.begin() + ptrdiff_t(k), ids_.end(),
                      better);
    double mass = 0.0;
    for (size_t i = 0; i < k; ++i) {
      mass += std::exp(double(logits[size_t(ids_[i])]) - double(best)) / sum;
    }
    if (mass >= double(params.top_p) || k == ids_.size()) {
      ids_.resize(k);
      return sum;
    }
  }
}

int32_t Sampler::DrawRow(std::span<const float> logits,
                         const SamplingParams& params, float best) {
  // Weights at the request's temperature (relative to the best logit, so the
  // largest is 1; the window's outside weighs 0 as in Candidates) with one
  // partial sum per block; the draw walks the blocks, then one block's tokens.
  const float floor = best - kLogitWindow;
  const float inv_temperature = 1.0f / params.temperature;
  weights_.resize(logits.size());
  block_sums_.clear();
  // Weights and a block's sum in float, the sum over blocks in double (2e5
  // float additions could drift by up to ~1%).
  double total = 0.0;
  for (size_t begin = 0; begin < logits.size(); begin += kDrawBlock) {
    const size_t end = std::min(begin + kDrawBlock, logits.size());
    for (size_t i = begin; i < end; ++i) {
      const float l = logits[i];
      const float w = ExpNonPositive((l - best) * inv_temperature);
      weights_[i] = l < floor ? 0.0f : w;
    }
    std::array<float, kLanes> lanes{};
    size_t i = begin;
    for (; i + kLanes <= end; i += kLanes) {
      for (size_t j = 0; j < kLanes; ++j) lanes[j] += weights_[i + j];
    }
    double sum = std::accumulate(lanes.begin(), lanes.end(), 0.0);
    for (; i < end; ++i) sum += double(weights_[i]);
    block_sums_.push_back(sum);
    total += sum;
  }
  double u = Uniform() * total;
  for (size_t b = 0; b < block_sums_.size(); ++b) {
    if (u >= block_sums_[b]) {
      u -= block_sums_[b];
      continue;
    }
    const size_t begin = b * kDrawBlock;
    const size_t end = std::min(begin + kDrawBlock, logits.size());
    size_t last = begin;  // rounding can leave a sliver: the last token drawn
    for (size_t i = begin; i < end; ++i) {
      if (weights_[i] <= 0.0f) continue;
      last = i;
      u -= double(weights_[i]);
      if (u < 0.0) break;
    }
    return int32_t(last);
  }
  return Argmax(logits);  // the same sliver past the last block
}

std::span<const float> Sampler::ApplyPenalties(
    std::span<const float> logits, const SamplingParams& params,
    std::span<const int32_t> history) {
  if (!HasPenalties(params) || history.empty()) return logits;
  const size_t take =
      params.repeat_last_n < 0
          ? history.size()
          : std::min(history.size(), size_t(params.repeat_last_n));
  const auto window = history.subspan(history.size() - take);
  window_.clear();
  for (const int32_t id : window) {
    if (id >= 0 && size_t(id) < logits.size()) window_.push_back(id);
  }
  if (window_.empty()) return logits;
  // Sort the small penalty window instead of allocating a vocab-sized count
  // table: O(W log W) with W <= ~64 keeps 200K-vocab sampling well under 1 ms.
  std::sort(window_.begin(), window_.end());
  penalized_.assign(logits.begin(), logits.end());
  for (size_t i = 0; i < window_.size();) {
    const int32_t id = window_[i];
    size_t j = i + 1;
    while (j < window_.size() && window_[j] == id) ++j;
    const float count = float(j - i);
    float& l = penalized_[size_t(id)];
    if (params.repeat_penalty != 1.0f) {
      l = l <= 0.0f ? l * params.repeat_penalty : l / params.repeat_penalty;
    }
    l -= count * params.frequency_penalty + params.presence_penalty;
    i = j;
  }
  return penalized_;
}

int32_t Sampler::Sample(std::span<const float> logits,
                        const SamplingParams& params) {
  return Sample(logits, params, {});
}

int32_t Sampler::Sample(std::span<const float> raw_logits,
                        const SamplingParams& params,
                        std::span<const int32_t> history) {
  const std::span<const float> logits =
      ApplyPenalties(raw_logits, params, history);
  if (params.temperature <= 0.0f || params.top_k == 1) return Argmax(logits);
  const float best = logits[size_t(Argmax(logits))];
  // No filter at all: the draw needs no candidate list and no order (sorting
  // a ~200K window cost ~23 ms per token).
  if (params.top_k <= 0 && !NeedsOrder(params)) {
    return DrawRow(logits, params, best);
  }
  // Candidates, best first (ties by id, like a stable sort), and the softmax
  // sum at temperature 1 they are normalized by.
  const double sum = Candidates(logits, params, best);
  // Softmax at temperature 1 for the top_p / min_p filters.
  probs_.resize(ids_.size());
  for (size_t i = 0; i < ids_.size(); ++i)
    probs_[i] = std::exp(double(logits[size_t(ids_[i])]) - double(best)) / sum;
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
