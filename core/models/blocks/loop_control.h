// Method-oriented looped Transformer schedule, sinusoidal conditioning, and
// 3-pass Aitken acceleration helpers (ARCHITECTURE 18.4). Zero model names,
// zero libc/STL headers (wasm32-freestanding safe).

#pragma once

#include <stdint.h>

#include "base/bytes.h"
#include "base/math.h"

namespace odana::models::blocks {

struct LoopSchedule {
  int64_t prelude = 0;
  int64_t loop_start = 0;
  int64_t loop_end = 0;
  int64_t loop_count = 1;
  int64_t total_physical = 0;

  [[nodiscard]] constexpr bool IsLooped() const {
    return loop_count > 1 && loop_end > loop_start;
  }
  [[nodiscard]] constexpr int64_t VirtualLayers() const {
    return total_physical + (loop_count - 1) * (loop_end - loop_start);
  }
};

static_assert(LoopSchedule{0, 6, 18, 3, 24}.VirtualLayers() == 48);
static_assert(LoopSchedule{14, 14, 38, 4, 52}.VirtualLayers() == 124);
static_assert(!LoopSchedule{0, 0, 0, 1, 12}.IsLooped());

/// One scalar sign-aware 3-pass Aitken delta-squared step (falls back to p3
/// when the denominator is near zero).
constexpr float AitkenStep(float p1, float p2, float p3) {
  const float d1 = p2 - p1;
  const float d2 = p3 - p2;
  const float denom = d2 - d1;
  if (denom > -1e-6f && denom < 1e-6f) return p3;
  return p3 - (d2 * d2) / denom;
}

/// Fills sinusoidal embedding `[cos(...), sin(...)]` of `2 * half_dim` floats
/// for a normalized scalar `value` in [0, 1].
inline void FillSinusoidalValue(double value, int64_t half_dim,
                                Span<float> out) {
  const float log_100 = float(Log(100.0));
  for (int64_t i = 0; i < half_dim; ++i) {
    const float freq =
        float(Exp(double(-float(i) * log_100 / float(half_dim))));
    const float arg = 100.0f * float(value) * freq;
    out[uint64_t(i)] = float(Cos(double(arg)));
    out[uint64_t(half_dim + i)] = float(Sin(double(arg)));
  }
}

/// Fills `[embed(progress), embed(budget)]` of `4 * half_dim` floats.
inline void FillSinusoidalProgressBudget(double progress, double budget,
                                         int64_t half_dim, Span<float> out) {
  const uint64_t span = uint64_t(2 * half_dim);
  FillSinusoidalValue(progress, half_dim, out.Sub(0, span));
  FillSinusoidalValue(budget, half_dim, out.Sub(span, span));
}

}  // namespace odana::models::blocks
