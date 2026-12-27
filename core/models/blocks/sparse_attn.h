// Method-oriented block-sparse indexed attention helpers (ARCHITECTURE 18.4).
// Zero model names, zero libc/STL headers (wasm32-freestanding safe).

#pragma once

#include <stdint.h>

namespace odana::models::blocks {

struct SparseIndexLayerSpec {
  int64_t kv_heads = 0;
  int64_t head_dim = 0;
  int64_t index_dim = 0;
  double compress_ratio = 0.0;
};

/// Estimated device bytes for one sparse-attention layer's KV cache plus raw
/// and pooled indexer keys over `context` positions.
constexpr int64_t EstimateSparseLayerContextBytes(const SparseIndexLayerSpec& s,
                                                  int64_t context,
                                                  double kv_value_bytes) {
  constexpr double kFloatBytes = 4.0;
  double per_position = 2.0 * double(s.kv_heads * s.head_dim) * kv_value_bytes;
  if (s.compress_ratio > 0.0) {
    per_position +=
        double(s.index_dim) * kFloatBytes * (1.0 + 1.0 / s.compress_ratio);
  }
  return int64_t(per_position * double(context));
}

static_assert(EstimateSparseLayerContextBytes({2, 128, 128, 8.0}, 1024, 2.0) ==
              int64_t((2.0 * 256 * 2.0 + 128 * 4.0 * 1.125) * 1024.0));

}  // namespace odana::models::blocks
