// x86-64 AVX2+FMA+F16C SIMD kernels for native/cpu/ (ARCHITECTURE 5.1.1).
// Built as a separate PIC static library `odana_x86_kernels` in build.zig on
// x86_64 targets only; every entry point is gated at runtime by
// CpuFacts::{has_avx2, has_fma}.

#pragma once

#include <cstdint>

namespace odana::cpu::x86 {

float DotF32_Avx2(const float* a, const float* b, int64_t cols);
void RmsNormF32_Avx2(const float* x, const float* w, int64_t cols, float eps,
                     float* y);
void SiluMul_Avx2(float* gate, const float* up, int64_t cols);
float DotF16_F32_Avx2(const uint16_t* wrow, const float* x, int64_t cols);
void AccumF16_F32_Avx2(float w, const uint16_t* vp, int64_t cols, float* out);
float DotQ4K_F32_Avx2(const uint8_t* wrow, const float* x, int64_t cols);
float DotQ5K_F32_Avx2(const uint8_t* wrow, const float* x, int64_t cols);
float DotQ6K_F32_Avx2(const uint8_t* wrow, const float* x, int64_t cols);
float DotQ8_0_F32_Avx2(const uint8_t* wrow, const float* x, int64_t cols);

}  // namespace odana::cpu::x86
