// Dequantization of ggml tensor rows to float32, shared by every backend
// that needs values on the CPU (native CpuBackend; embedding rows in the
// browser). No libc, so it builds for WASM too.
//
// Dequantize(type, src, n, dst): n values (a multiple of the type's block
// size) from packed blocks at src into dst. Supported: F32, F16, BF16, Q8_0,
// Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL and the grid i-quants IQ2_XXS, IQ2_XS,
// IQ2_S, IQ1_S, IQ1_M, IQ3_XXS, IQ3_S (Inkling, Qwen4 UD files); formulas
// follow llama.cpp ggml-quants.c dequantize_row_* line by line. Returns false for other types. RowBytes(type, n) gives the bytes of n
// values. HalfToFloat converts IEEE fp16 exactly.
//
// Extending: a new type is one Dequantize<Type> function and a switch case,
// with a test against gguf-py's dequantize (tests/test_inference.py).

#pragma once

#include <stdint.h>

#include "base/bytes.h"

namespace odana::quants {

float HalfToFloat(uint16_t half);

bool Dequantize(uint32_t type, const uint8_t* src, int64_t n, float* dst);

int64_t RowBytes(uint32_t type, int64_t n);

/// Span form: dst.size values from src (which must hold RowBytes(type,
/// dst.size) bytes).
inline bool Dequantize(uint32_t type, Span<const uint8_t> src,
                       Span<float> dst) {
  return Dequantize(type, src.data, int64_t(dst.size), dst.data);
}

}  // namespace odana::quants
