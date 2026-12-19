"""Faster unfiltered draw (block sums, vectorizable exp). usage: ... test|code"""

import sys
from pathlib import Path

ROOT = Path("/home/aspendos/claude_zone/odana")


def edit(name, pairs):
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {text.count(old)} matches for {old[:70]!r}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


if sys.argv[1] == "test":
    edit("tests/test_server_sampler.py", [(
        "def _bind_penalized(lib):",
        '''# The unfiltered draw weighs every token of the row (exp is its cost): it has
# its own, tighter budget, because agents run it on every token (it was 0.87 ms
# of a ~19 ms token in the 2026-12-12 agent runs).
UNFILTERED_BUDGET_S = 0.4e-3


def test_unfiltered_draw_is_fast(lib):
    import time

    logits = big_logits()
    count, best = 200, float("inf")
    for seed in range(5):  # best of 5: other load on the machine only adds time
        t = time.perf_counter()
        sample(lib, logits, seed=seed, count=count)
        best = min(best, (time.perf_counter() - t) / count)
    assert best < UNFILTERED_BUDGET_S, f"{best * 1e3:.2f} ms per sample"


@pytest.mark.parametrize("size", [1, 7, 513, 1031, 4096])
def test_unfiltered_draw_reaches_every_token_equally(lib, size):
    """A flat row of any length: each eighth of it gets its share, ends included."""
    drawn = sample(lib, np.full(size, 2.5), seed=9, count=DRAWS)
    assert drawn.min() == 0 and drawn.max() == size - 1
    parts = min(size, 8)
    share = np.bincount(drawn * parts // size, minlength=parts) / DRAWS
    expected = np.bincount(np.arange(size) * parts // size, minlength=parts) / size
    assert np.abs(share - expected).max() < FREQUENCY_TOLERANCE, share


@pytest.mark.parametrize("temperature", [0.3, 1.0, 2.0])
def test_unfiltered_weights_are_exact_over_the_whole_range(lib, temperature):
    """Two tokens `gap` logits apart, for gaps up to where the rarer one is still seen."""
    for gap in (0.0, 0.1, 0.5, 1.0, 1.7, 2.9):
        drawn = sample(lib, [3.0, 3.0 - gap * temperature], temperature=temperature, seed=4, count=DRAWS)
        assert abs((drawn == 1).mean() - 1 / (1 + np.exp(gap))) < FREQUENCY_TOLERANCE


def _bind_penalized(lib):''')])
else:
    edit("native/server/sampler.cpp", [
        ("#include <array>\n#include <cmath>\n", "#include <array>\n#include <bit>\n#include <cmath>\n"),
        ('''int32_t Argmax(std::span<const float> logits) {
  return int32_t(std::max_element(logits.begin(), logits.end()) -
                 logits.begin());
}
''', '''// Loops over a whole logit row work on kLanes values side by side, so the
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
'''),
        ('''  // One pass of weights at the request's temperature (relative to the best
  // logit, so the largest is 1; the window's outside weighs 0 as in
  // Candidates), then the draw over their running sum.
''', '''  // Weights at the request's temperature (relative to the best logit, so the
  // largest is 1; the window's outside weighs 0 as in Candidates) with one
  // partial sum per block; the draw walks the blocks, then one block's tokens.
'''),
        ('''  // Weights in float (exp is the cost), running sums in double (2e5 float
  // additions could drift by up to ~1%).
  double total = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const float l = logits[i];
    const float w = l < floor ? 0.0f : std::exp((l - best) * inv_temperature);
    weights_[i] = w;
    total += double(w);
  }
  double u = Uniform() * total;
  for (size_t i = 0; i < logits.size(); ++i) {
    u -= double(weights_[i]);
    if (u < 0.0) return int32_t(i);
  }
  return Argmax(logits);  // rounding left a sliver: the best token
''', '''  block_sums_.clear();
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
'''),
    ])
    header = (ROOT / "native/server/sampler.h").read_text(encoding="utf-8").splitlines(keepends=True)
    at = [i for i, line in enumerate(header) if "weights_;" in line]
    if len(at) != 1:
        raise SystemExit(f"sampler.h: weights_ declared {len(at)} times")
    header.insert(at[0] + 1, "  std::vector<double> block_sums_;  // DrawRow: weight per block of tokens\n")
    (ROOT / "native/server/sampler.h").write_text("".join(header), encoding="utf-8")
print("ok", sys.argv[1])
