// Normalized Fast Walsh-Hadamard Transform (see hadamard.h).

#include "quants/hadamard.h"

#include "base/math.h"

namespace odana::quants {
namespace {

constexpr bool IsPowerOfTwo(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

}  // namespace

bool HadamardTransformRows(const float* x, int64_t n, int64_t cols,
                           int64_t block_size, const float* signs, float* out) {
  if (x == nullptr || out == nullptr || n < 0 || cols <= 0 ||
      !IsPowerOfTwo(block_size) || cols % block_size != 0) {
    return false;
  }
  const float scale = float(1.0 / Sqrt(double(block_size)));
  for (int64_t r = 0; r < n; ++r) {
    const float* src = x + r * cols;
    float* dst = out + r * cols;
    if (dst != src) {
      for (int64_t c = 0; c < cols; ++c) dst[c] = src[c];
    }
    for (int64_t off = 0; off < cols; off += block_size) {
      float* blk = dst + off;
      // Iterative butterfly stages (normalized at the end).
      for (int64_t step = 1; step < block_size; step <<= 1) {
        for (int64_t i = 0; i < block_size; i += step << 1) {
          for (int64_t j = 0; j < step; ++j) {
            const float a = blk[i + j];
            const float b = blk[i + j + step];
            blk[i + j] = a + b;
            blk[i + j + step] = a - b;
          }
        }
      }
      // Normalize FIRST, then apply sign (Hadamard FIRST, then sign!).
      if (signs != nullptr) {
        for (int64_t i = 0; i < block_size; ++i) {
          blk[i] *= scale * signs[off + i];
        }
      } else {
        for (int64_t i = 0; i < block_size; ++i) {
          blk[i] *= scale;
        }
      }
    }
  }
  return true;
}

}  // namespace odana::quants
