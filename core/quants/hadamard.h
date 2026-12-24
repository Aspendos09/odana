// Normalized Fast Walsh-Hadamard Transform (FWHT) for Bonsai (block 128)
// and LoyalAI Pack of Pups (block 512, followed by elementwise sign).
// Math (RESEARCH 38): W*x = T' * (sign_n (x) (H_512 * x)) -- Hadamard FIRST,
// then sign multiply! Libc-free so it builds for WASM and native.
//
// Inputs: x (n * cols floats), block_size (power of 2, e.g. 128 or 512),
// optional signs (cols floats, nullptr = none).
// Outputs: out (n * cols floats; may alias x for in-place transform).

#pragma once

#include <stdint.h>

namespace odana::quants {

/// Applies normalized FWHT in blocks of `block_size` along each of `n` rows of
/// `cols` floats, then multiplies by `signs[c]` when `signs != nullptr`.
/// Returns false if block_size is invalid (not power of 2 or cols % block_size != 0).
bool HadamardTransformRows(const float* x, int64_t n, int64_t cols,
                           int64_t block_size, const float* signs, float* out);

}  // namespace odana::quants
