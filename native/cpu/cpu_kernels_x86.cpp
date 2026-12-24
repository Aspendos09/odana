// x86-64 AVX2+FMA+F16C SIMD kernel implementations (see cpu_kernels_x86.h).

#include "cpu/cpu_kernels_x86.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

#include "quants/dequant.h"

namespace odana::cpu::x86 {
namespace {

inline float Hsum256(__m256 v) {
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

inline void GetScaleMinK4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63u;
    *m = q[j + 4] & 63u;
  } else {
    *d = uint8_t((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    *m = uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

inline float HalfToF32(const uint8_t* p) {
  uint16_t h = 0;
  std::memcpy(&h, p, sizeof(h));
  return _cvtsh_ss(h);
}

}  // namespace

float DotF32_Avx2(const float* a, const float* b, int64_t cols) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 16 <= cols; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),
                           _mm256_loadu_ps(b + i + 8), acc1);
  }
  for (; i + 8 <= cols; i += 8) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
  }
  float sum = Hsum256(_mm256_add_ps(acc0, acc1));
  for (; i < cols; ++i) sum += a[i] * b[i];
  return sum;
}

void RmsNormF32_Avx2(const float* x, const float* w, int64_t cols, float eps,
                     float* y) {
  __m256 acc = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 8 <= cols; i += 8) {
    const __m256 v = _mm256_loadu_ps(x + i);
    acc = _mm256_fmadd_ps(v, v, acc);
  }
  double sum = double(Hsum256(acc));
  for (; i < cols; ++i) sum += double(x[i]) * double(x[i]);
  const float scale = float(1.0 / std::sqrt(sum / double(cols) + double(eps)));
  const __m256 sv = _mm256_set1_ps(scale);
  i = 0;
  if (w != nullptr) {
    for (; i + 8 <= cols; i += 8) {
      const __m256 xv = _mm256_loadu_ps(x + i);
      const __m256 wv = _mm256_loadu_ps(w + i);
      _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(xv, sv), wv));
    }
    for (; i < cols; ++i) y[i] = x[i] * scale * w[i];
  } else {
    for (; i + 8 <= cols; i += 8) {
      _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), sv));
    }
    for (; i < cols; ++i) y[i] = x[i] * scale;
  }
}

void SiluMul_Avx2(float* gate, const float* up, int64_t cols) {
  for (int64_t i = 0; i < cols; ++i) {
    const float g = gate[i];
    gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
  }
}

float DotF16_F32_Avx2(const uint16_t* wrow, const float* x, int64_t cols) {
  __m256 acc = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 8 <= cols; i += 8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + i));
    const __m256 w = _mm256_cvtph_ps(h);
    const __m256 xv = _mm256_loadu_ps(x + i);
    acc = _mm256_fmadd_ps(w, xv, acc);
  }
  float sum = Hsum256(acc);
  for (; i < cols; ++i) sum += _cvtsh_ss(wrow[i]) * x[i];
  return sum;
}

void AccumF16_F32_Avx2(float w, const uint16_t* vp, int64_t cols, float* out) {
  const __m256 wv = _mm256_set1_ps(w);
  int64_t i = 0;
  for (; i + 8 <= cols; i += 8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vp + i));
    const __m256 v = _mm256_cvtph_ps(h);
    const __m256 o = _mm256_loadu_ps(out + i);
    _mm256_storeu_ps(out + i, _mm256_fmadd_ps(wv, v, o));
  }
  for (; i < cols; ++i) out[i] += w * _cvtsh_ss(vp[i]);
}

float DotQ8_0_F32_Avx2(const uint8_t* wrow, const float* x, int64_t cols) {
  const int64_t blocks = cols / 32;
  float total = 0.0f;
  for (int64_t b = 0; b < blocks; ++b) {
    const uint8_t* blk = wrow + b * 34;
    const float d = HalfToF32(blk);
    const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
    const float* xb = x + b * 32;
    __m256 acc = _mm256_setzero_ps();
    for (int k = 0; k < 32; k += 8) {
      const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + k));
      const __m256i q32 = _mm256_cvtepi8_epi32(q8);
      acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q32), _mm256_loadu_ps(xb + k),
                            acc);
    }
    total += d * Hsum256(acc);
  }
  return total;
}

float DotQ4K_F32_Avx2(const uint8_t* wrow, const float* x, int64_t cols) {
  const int64_t blocks = cols / 256;
  float total = 0.0f;
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  for (int64_t b = 0; b < blocks; ++b) {
    const uint8_t* blk = wrow + b * 144;
    const float d = HalfToF32(blk);
    const float dmin = HalfToF32(blk + 2);
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    const float* xb = x + b * 256;
    float bsum = 0.0f;
    for (int j = 0; j < 4; ++j) {
      uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      GetScaleMinK4(2 * j, scales, &sc1, &m1);
      GetScaleMinK4(2 * j + 1, scales, &sc2, &m2);
      const float d1 = d * float(sc1), dm1 = dmin * float(m1);
      const float d2 = d * float(sc2), dm2 = dmin * float(m2);
      const uint8_t* qp = qs + 32 * j;
      const float* xp1 = xb + 64 * j;
      const float* xp2 = xp1 + 32;
      __m256 a1 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
      __m256 a2 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps();
      for (int l = 0; l < 32; l += 8) {
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp + l));
        const __m128i lo = _mm_and_si128(raw, mask_lo);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        const __m256 xv1 = _mm256_loadu_ps(xp1 + l);
        const __m256 xv2 = _mm256_loadu_ps(xp2 + l);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), xv1, a1);
        s1 = _mm256_add_ps(s1, xv1);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), xv2, a2);
        s2 = _mm256_add_ps(s2, xv2);
      }
      bsum += d1 * Hsum256(a1) - dm1 * Hsum256(s1) +
              d2 * Hsum256(a2) - dm2 * Hsum256(s2);
    }
    total += bsum;
  }
  return total;
}

float DotQ5K_F32_Avx2(const uint8_t* wrow, const float* x, int64_t cols) {
  // Reuse exact dequantize into a tiny 256-float stack buffer + AVX2 dot.
  const int64_t blocks = cols / 256;
  float buf[256];
  float total = 0.0f;
  for (int64_t b = 0; b < blocks; ++b) {
    quants::Dequantize(13u, wrow + b * 176, 256, buf);
    total += DotF32_Avx2(buf, x + b * 256, 256);
  }
  return total;
}

float DotQ6K_F32_Avx2(const uint8_t* wrow, const float* x, int64_t cols) {
  const int64_t blocks = cols / 256;
  float buf[256];
  float total = 0.0f;
  for (int64_t b = 0; b < blocks; ++b) {
    quants::Dequantize(14u, wrow + b * 210, 256, buf);
    total += DotF32_Avx2(buf, x + b * 256, 256);
  }
  return total;
}

}  // namespace odana::cpu::x86
