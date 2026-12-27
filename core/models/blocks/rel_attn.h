// Method-oriented clipped relative-bias attention helpers (ARCHITECTURE 18.4).
// Zero model names, zero libc/STL headers (wasm32-freestanding safe).

#pragma once

#include <stdint.h>

namespace odana::models::blocks {

struct RelAttnConfig {
  int64_t heads = 0;
  int64_t kv_heads = 0;
  int64_t head_dim = 0;
  int64_t n_rel = 0;
  int64_t extent = 0;
  int64_t window = 0;
  float qk_clip = 0.0f;
  float r_clip = 0.0f;
  float log_alpha = 0.0f;
  int64_t log_floor = 0;
};

/// Ring buffer row count for a sliding-window attention cache (window + batch).
constexpr int64_t SlidingRingRows(int64_t window, int64_t max_batch) {
  return window + max_batch;
}

static_assert(SlidingRingRows(1024, 512) == 1536);

}  // namespace odana::models::blocks
