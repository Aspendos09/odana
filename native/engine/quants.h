// Dequantization of ggml tensor rows to float32 (native engine, scalar).
//
// Dequantize(type, src, n, dst): n values (a multiple of the type's block
// size) from packed blocks at src into dst. Supported: F32, F16, Q8_0, Q4_K,
// Q6_K. Block layouts and formulas are those of llama.cpp ggml-common.h and
// ggml-quants.c (dequantize_row_*). Returns false for other types.
//
// Extending: a new type is one Dequantize<Type> function and a switch case,
// with a test against gguf-py's dequantize (tests/test_inference.py).

#pragma once

#include <cstdint>

namespace odana::engine {

/// IEEE half to float (exact, including subnormals, inf and NaN).
float HalfToFloat(uint16_t half);

bool Dequantize(uint32_t type, const uint8_t* src, int64_t n, float* dst);

/// Bytes of n values of type (n a multiple of the block size); 0 if unknown.
int64_t RowBytes(uint32_t type, int64_t n);

}  // namespace odana::engine
