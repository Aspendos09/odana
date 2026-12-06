// NEOX RoPE angle table shared by model graphs (backend.h NormRope,
// HeadNormRope read it).
//
// Output: rows = positions, each `dims` floats: cos(p f_i) for i < dims / 2,
// then sin(p f_i), with f_i = base^(-2i / dims). `dims` is the number of
// rotated dimensions (the head size for full RoPE, rope.dimension_count for
// partial RoPE as in Qwen3.5). Computed in double with core math (no libc, so
// WASM and native agree), rounded to float.
//
// Extending: frequency scaling (YaRN, per-dimension factors) changes f_i here.

#pragma once

#include <stdint.h>

#include "base/bytes.h"
#include "base/math.h"

namespace odana::models {

/// Fills table (positions x dims floats) as described above.
inline void FillRopeTable(double base, int64_t dims, Span<float> table) {
  const int64_t half = dims / 2;
  const int64_t positions = int64_t(table.size) / dims;
  for (int64_t i = 0; i < half; ++i) {
    const double frequency = Pow(base, -2.0 * double(i) / double(dims));
    for (int64_t p = 0; p < positions; ++p) {
      const double angle = double(p) * frequency;
      table[uint64_t(p * dims + i)] = float(Cos(angle));
      table[uint64_t(p * dims + half + i)] = float(Sin(angle));
    }
  }
}

}  // namespace odana::models
