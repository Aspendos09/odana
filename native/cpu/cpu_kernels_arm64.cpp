// ARM64 SIMD kernels (see cpu_kernels_arm64.h).
// Built with .dotprod + .fullfp16 on aarch64 targets only.

#include "cpu/cpu_kernels_arm64.h"

#if defined(__aarch64__)
#include <arm_neon.h>

#include <cmath>
#include <cstring>
#include <type_traits>

namespace odana::cpu::arm64 {
namespace {

inline float LoadFp16(const uint8_t* p) {
  float16_t h;
  std::memcpy(&h, p, sizeof(h));
  return float(h);
}

inline void StoreFp16(uint8_t* p, float v) {
  const float16_t h = float16_t(v);
  std::memcpy(p, &h, sizeof(h));
}

inline void ScaleMinK4(int j, const uint8_t* q, uint8_t* sc, uint8_t* m) {
  if (j < 4) {
    *sc = uint8_t(q[j] & 63);
    *m = uint8_t(q[j + 4] & 63);
  } else {
    *sc = uint8_t((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    *m = uint8_t((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
  }
}

inline void AccumQ4KBlock(const uint8_t* block, const BlockQ8K& xb,
                          const uint8x16_t mask4, int32_t* acc_sc,
                          int32_t* acc_m) {
  const uint8_t* scales = block + 4;
  const uint8_t* q = block + 16;
  const int8_t* q8 = xb.qs;
  const int16_t* bsums = xb.bsums;
  int32_t sum_sc = 0;
  int32_t sum_m = 0;
  for (int pair = 0; pair < 4; ++pair, q += 32, q8 += 64, bsums += 4) {
    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
    ScaleMinK4(pair * 2, scales, &sc0, &m0);
    ScaleMinK4(pair * 2 + 1, scales, &sc1, &m1);
    const uint8x16_t w0 = vld1q_u8(q);
    const uint8x16_t w1 = vld1q_u8(q + 16);
    const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(w0, mask4));
    const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(w1, mask4));
    const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(w0, 4));
    const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(w1, 4));
    int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(q8));
    d0 = vdotq_s32(d0, lo1, vld1q_s8(q8 + 16));
    int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(q8 + 32));
    d1 = vdotq_s32(d1, hi1, vld1q_s8(q8 + 48));
    sum_sc += int32_t(sc0) * vaddvq_s32(d0) + int32_t(sc1) * vaddvq_s32(d1);
    sum_m += int32_t(m0) * (int32_t(bsums[0]) + int32_t(bsums[1])) +
             int32_t(m1) * (int32_t(bsums[2]) + int32_t(bsums[3]));
  }
  *acc_sc = sum_sc;
  *acc_m = sum_m;
}

}  // namespace

int32_t SdotPeakKernel(int iters) {
  int32x4_t c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0);
  int32x4_t c2 = vdupq_n_s32(0), c3 = vdupq_n_s32(0);
  int32x4_t c4 = vdupq_n_s32(0), c5 = vdupq_n_s32(0);
  int32x4_t c6 = vdupq_n_s32(0), c7 = vdupq_n_s32(0);
  const int8x16_t a = vdupq_n_s8(1);
  const int8x16_t b = vdupq_n_s8(1);
  for (int i = 0; i < iters; ++i) {
    c0 = vdotq_s32(c0, a, b);
    c1 = vdotq_s32(c1, a, b);
    c2 = vdotq_s32(c2, a, b);
    c3 = vdotq_s32(c3, a, b);
    c4 = vdotq_s32(c4, a, b);
    c5 = vdotq_s32(c5, a, b);
    c6 = vdotq_s32(c6, a, b);
    c7 = vdotq_s32(c7, a, b);
  }
  int32x4_t s = vaddq_s32(vaddq_s32(c0, c1), vaddq_s32(c2, c3));
  s = vaddq_s32(s, vaddq_s32(vaddq_s32(c4, c5), vaddq_s32(c6, c7)));
  return vaddvq_s32(s);
}

float Fp16PeakKernel(int iters) {
  float16x8_t c0 = vdupq_n_f16(0.0f), c1 = vdupq_n_f16(0.0f);
  float16x8_t c2 = vdupq_n_f16(0.0f), c3 = vdupq_n_f16(0.0f);
  float16x8_t c4 = vdupq_n_f16(0.0f), c5 = vdupq_n_f16(0.0f);
  float16x8_t c6 = vdupq_n_f16(0.0f), c7 = vdupq_n_f16(0.0f);
  const float16x8_t a = vdupq_n_f16(1.0f);
  const float16x8_t b = vdupq_n_f16(1.0f);
  for (int i = 0; i < iters; ++i) {
    c0 = vfmaq_f16(c0, a, b);
    c1 = vfmaq_f16(c1, a, b);
    c2 = vfmaq_f16(c2, a, b);
    c3 = vfmaq_f16(c3, a, b);
    c4 = vfmaq_f16(c4, a, b);
    c5 = vfmaq_f16(c5, a, b);
    c6 = vfmaq_f16(c6, a, b);
    c7 = vfmaq_f16(c7, a, b);
  }
  const float16x8_t s =
      vaddq_f16(vaddq_f16(vaddq_f16(c0, c1), vaddq_f16(c2, c3)),
                vaddq_f16(vaddq_f16(c4, c5), vaddq_f16(c6, c7)));
  return float(vgetq_lane_f16(s, 0));
}

void QuantizeQ8K(const float* src, BlockQ8K* dst, int64_t cols) {
  const int64_t nb = cols / kQK;
  for (int64_t b = 0; b < nb; ++b) {
    const float* x = src + b * kQK;
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 256; i += 8) {
      vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x + i)));
      vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x + i + 4)));
    }
    const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    if (amax == 0.0f) {
      dst[b].d = 0.0f;
      std::memset(dst[b].qs, 0, sizeof(dst[b].qs));
      std::memset(dst[b].bsums, 0, sizeof(dst[b].bsums));
      continue;
    }
    const float iscale = 127.0f / amax;
    const float d = amax / 127.0f;
    dst[b].d = d;
    const float32x4_t viscale = vdupq_n_f32(iscale);
    int8_t* qs = dst[b].qs;
    int16_t* bsums = dst[b].bsums;
    for (int j = 0; j < 16; ++j) {
      const float* xj = x + j * 16;
      const int32x4_t i0 =
          vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 0), viscale));
      const int32x4_t i1 =
          vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 4), viscale));
      const int32x4_t i2 =
          vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 8), viscale));
      const int32x4_t i3 =
          vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 12), viscale));
      const int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
      const int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
      const int8x16_t q = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
      vst1q_s8(qs + j * 16, q);
      bsums[j] = int16_t(vaddvq_s16(vaddq_s16(s01, s23)));
    }
  }
}

void QuantizeQ8_0(const float* src, uint8_t* dst, int64_t cols) {
  const int64_t nb = cols / kQ8_0Block;
  for (int64_t b = 0; b < nb; ++b) {
    const float* x = src + b * kQ8_0Block;
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 32; i += 8) {
      vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x + i)));
      vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x + i + 4)));
    }
    const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint8_t* out = dst + b * kQ8_0Bytes;
    StoreFp16(out, d);
    const float32x4_t vid = vdupq_n_f32(id);
    for (int j = 0; j < 2; ++j) {
      const float* xj = x + j * 16;
      const int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 0), vid));
      const int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 4), vid));
      const int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 8), vid));
      const int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 12), vid));
      const int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
      const int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
      vst1q_s8(reinterpret_cast<int8_t*>(out + 2 + j * 16),
               vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
  }
}

void DequantQ8_0(const uint8_t* src, float* dst, int64_t cols) {
  const int64_t nb = cols / kQ8_0Block;
  for (int64_t b = 0; b < nb; ++b) {
    const uint8_t* in = src + b * kQ8_0Bytes;
    const float32x4_t vd = vdupq_n_f32(LoadFp16(in));
    const int8_t* q = reinterpret_cast<const int8_t*>(in + 2);
    float* y = dst + b * kQ8_0Block;
    for (int j = 0; j < 2; ++j) {
      const int8x16_t qv = vld1q_s8(q + j * 16);
      const int16x8_t lo16 = vmovl_s8(vget_low_s8(qv));
      const int16x8_t hi16 = vmovl_s8(vget_high_s8(qv));
      vst1q_f32(y + j * 16 + 0,
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vd));
      vst1q_f32(y + j * 16 + 4,
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vd));
      vst1q_f32(y + j * 16 + 8,
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vd));
      vst1q_f32(y + j * 16 + 12,
                vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vd));
    }
  }
}

float DotQ4K_Q8K(const uint8_t* wrow, const BlockQ8K* x, int64_t nblocks) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  float sumf = 0.0f;
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      __builtin_prefetch(wrow + (b + 2) * kQ4KBytes, 0, 0);
    }
    const uint8_t* blk = wrow + b * kQ4KBytes;
    const float d = LoadFp16(blk);
    const float dmin = LoadFp16(blk + 2);
    int32_t acc_sc = 0, acc_m = 0;
    AccumQ4KBlock(blk, x[b], mask4, &acc_sc, &acc_m);
    sumf += x[b].d * (d * float(acc_sc) - dmin * float(acc_m));
  }
  return sumf;
}

void DotQ4K_Q8K_4Rows(const uint8_t* wbase, int64_t row_bytes,
                      const BlockQ8K* x, int64_t nblocks, float out[4]) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8_t* r0 = wbase;
  const uint8_t* r1 = wbase + row_bytes;
  const uint8_t* r2 = wbase + 2 * row_bytes;
  const uint8_t* r3 = wbase + 3 * row_bytes;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int64_t b = 0; b < nblocks; ++b) {
    const int64_t off = b * kQ4KBytes;
    if (b + 2 < nblocks) {
      const int64_t pf = (b + 2) * kQ4KBytes;
      __builtin_prefetch(r0 + pf, 0, 0);
      __builtin_prefetch(r1 + pf, 0, 0);
      __builtin_prefetch(r2 + pf, 0, 0);
      __builtin_prefetch(r3 + pf, 0, 0);
    }
    const BlockQ8K& xb = x[b];
    const float dx = xb.d;
    const uint8_t* sc0_p = r0 + off + 4;
    const uint8_t* sc1_p = r1 + off + 4;
    const uint8_t* sc2_p = r2 + off + 4;
    const uint8_t* sc3_p = r3 + off + 4;
    const uint8_t* q0_p = r0 + off + 16;
    const uint8_t* q1_p = r1 + off + 16;
    const uint8_t* q2_p = r2 + off + 16;
    const uint8_t* q3_p = r3 + off + 16;
    const int8_t* q8 = xb.qs;
    const int16_t* bsums = xb.bsums;
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    int32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
    for (int pair = 0; pair < 4; ++pair, q8 += 64, bsums += 4) {
      const int8x16_t x0 = vld1q_s8(q8 + 0);
      const int8x16_t x1 = vld1q_s8(q8 + 16);
      const int8x16_t x2 = vld1q_s8(q8 + 32);
      const int8x16_t x3 = vld1q_s8(q8 + 48);
      const int32_t bs_lo = int32_t(bsums[0]) + int32_t(bsums[1]);
      const int32_t bs_hi = int32_t(bsums[2]) + int32_t(bsums[3]);
      const int qoff = pair * 32;

      auto step_row = [&](const uint8_t* scp, const uint8_t* qp, int32_t& a,
                          int32_t& mm) {
        uint8_t s_lo = 0, mn_lo = 0, s_hi = 0, mn_hi = 0;
        ScaleMinK4(pair * 2, scp, &s_lo, &mn_lo);
        ScaleMinK4(pair * 2 + 1, scp, &s_hi, &mn_hi);
        const uint8x16_t w0 = vld1q_u8(qp + qoff);
        const uint8x16_t w1 = vld1q_u8(qp + qoff + 16);
        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0),
                                 vreinterpretq_s8_u8(vandq_u8(w0, mask4)), x0);
        d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vandq_u8(w1, mask4)), x1);
        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0),
                                 vreinterpretq_s8_u8(vshrq_n_u8(w0, 4)), x2);
        d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vshrq_n_u8(w1, 4)), x3);
        a += int32_t(s_lo) * vaddvq_s32(d0) + int32_t(s_hi) * vaddvq_s32(d1);
        mm += int32_t(mn_lo) * bs_lo + int32_t(mn_hi) * bs_hi;
      };
      step_row(sc0_p, q0_p, a0, m0);
      step_row(sc1_p, q1_p, a1, m1);
      step_row(sc2_p, q2_p, a2, m2);
      step_row(sc3_p, q3_p, a3, m3);
    }
    s0 += dx *
          (LoadFp16(r0 + off) * float(a0) - LoadFp16(r0 + off + 2) * float(m0));
    s1 += dx *
          (LoadFp16(r1 + off) * float(a1) - LoadFp16(r1 + off + 2) * float(m1));
    s2 += dx *
          (LoadFp16(r2 + off) * float(a2) - LoadFp16(r2 + off + 2) * float(m2));
    s3 += dx *
          (LoadFp16(r3 + off) * float(a3) - LoadFp16(r3 + off + 2) * float(m3));
  }
  out[0] = s0;
  out[1] = s1;
  out[2] = s2;
  out[3] = s3;
}

void DotQ4K_Q8K_2Rows(const uint8_t* wbase, int64_t row_bytes,
                      const BlockQ8K* x, int64_t nblocks, float out[2]) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8_t* r0 = wbase;
  const uint8_t* r1 = wbase + row_bytes;
  float s0 = 0.0f, s1 = 0.0f;
  for (int64_t b = 0; b < nblocks; ++b) {
    const int64_t off = b * kQ4KBytes;
    if (b + 2 < nblocks) {
      const int64_t pf = (b + 2) * kQ4KBytes;
      __builtin_prefetch(r0 + pf, 0, 0);
      __builtin_prefetch(r1 + pf, 0, 0);
    }
    const BlockQ8K& xb = x[b];
    const uint8_t* sc0_p = r0 + off + 4;
    const uint8_t* sc1_p = r1 + off + 4;
    const uint8_t* q0_p = r0 + off + 16;
    const uint8_t* q1_p = r1 + off + 16;
    const int8_t* q8 = xb.qs;
    const int16_t* bsums = xb.bsums;
    int32_t a0 = 0, a1 = 0, m0 = 0, m1 = 0;
    for (int pair = 0; pair < 4; ++pair, q8 += 64, bsums += 4) {
      const int8x16_t x0 = vld1q_s8(q8 + 0);
      const int8x16_t x1 = vld1q_s8(q8 + 16);
      const int8x16_t x2 = vld1q_s8(q8 + 32);
      const int8x16_t x3 = vld1q_s8(q8 + 48);
      const int32_t bs_lo = int32_t(bsums[0]) + int32_t(bsums[1]);
      const int32_t bs_hi = int32_t(bsums[2]) + int32_t(bsums[3]);
      const int qoff = pair * 32;
      auto step = [&](const uint8_t* scp, const uint8_t* qp, int32_t& a,
                      int32_t& mm) {
        uint8_t s_lo = 0, mn_lo = 0, s_hi = 0, mn_hi = 0;
        ScaleMinK4(pair * 2, scp, &s_lo, &mn_lo);
        ScaleMinK4(pair * 2 + 1, scp, &s_hi, &mn_hi);
        const uint8x16_t w0 = vld1q_u8(qp + qoff);
        const uint8x16_t w1 = vld1q_u8(qp + qoff + 16);
        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0),
                                 vreinterpretq_s8_u8(vandq_u8(w0, mask4)), x0);
        d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vandq_u8(w1, mask4)), x1);
        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0),
                                 vreinterpretq_s8_u8(vshrq_n_u8(w0, 4)), x2);
        d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vshrq_n_u8(w1, 4)), x3);
        a += int32_t(s_lo) * vaddvq_s32(d0) + int32_t(s_hi) * vaddvq_s32(d1);
        mm += int32_t(mn_lo) * bs_lo + int32_t(mn_hi) * bs_hi;
      };
      step(sc0_p, q0_p, a0, m0);
      step(sc1_p, q1_p, a1, m1);
    }
    const float dx = xb.d;
    s0 += dx *
          (LoadFp16(r0 + off) * float(a0) - LoadFp16(r0 + off + 2) * float(m0));
    s1 += dx *
          (LoadFp16(r1 + off) * float(a1) - LoadFp16(r1 + off + 2) * float(m1));
  }
  out[0] = s0;
  out[1] = s1;
}

float DotQ5K_Q8K(const uint8_t* wrow, const BlockQ8K* x, int64_t nblocks) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t v16 = vdupq_n_u8(16);
  const uint8x16_t vzero = vdupq_n_u8(0);
  float sumf = 0.0f;
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      __builtin_prefetch(wrow + (b + 2) * kQ5KBytes, 0, 0);
    }
    const uint8_t* blk = wrow + b * kQ5KBytes;
    const float d = LoadFp16(blk);
    const float dmin = LoadFp16(blk + 2);
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* q = blk + 48;
    const uint8x16_t qh0 = vld1q_u8(qh);
    const uint8x16_t qh1 = vld1q_u8(qh + 16);
    const int8_t* q8 = x[b].qs;
    const int16_t* bsums = x[b].bsums;
    int32_t sum_sc = 0, sum_m = 0;
    uint8_t lo_bit = 1, hi_bit = 2;
    for (int pair = 0; pair < 4; ++pair, q += 32, q8 += 64, bsums += 4) {
      uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
      ScaleMinK4(pair * 2, scales, &sc0, &m0);
      ScaleMinK4(pair * 2 + 1, scales, &sc1, &m1);
      const uint8x16_t w0 = vld1q_u8(q);
      const uint8x16_t w1 = vld1q_u8(q + 16);
      const uint8x16_t hlo = vdupq_n_u8(lo_bit);
      const uint8x16_t hhi = vdupq_n_u8(hi_bit);
      const uint8x16_t b0l = vbslq_u8(vtstq_u8(qh0, hlo), v16, vzero);
      const uint8x16_t b1l = vbslq_u8(vtstq_u8(qh1, hlo), v16, vzero);
      const uint8x16_t b0h = vbslq_u8(vtstq_u8(qh0, hhi), v16, vzero);
      const uint8x16_t b1h = vbslq_u8(vtstq_u8(qh1, hhi), v16, vzero);
      const int8x16_t q0l =
          vreinterpretq_s8_u8(vorrq_u8(vandq_u8(w0, mask4), b0l));
      const int8x16_t q1l =
          vreinterpretq_s8_u8(vorrq_u8(vandq_u8(w1, mask4), b1l));
      const int8x16_t q0h =
          vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(w0, 4), b0h));
      const int8x16_t q1h =
          vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(w1, 4), b1h));
      int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), q0l, vld1q_s8(q8));
      d0 = vdotq_s32(d0, q1l, vld1q_s8(q8 + 16));
      int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), q0h, vld1q_s8(q8 + 32));
      d1 = vdotq_s32(d1, q1h, vld1q_s8(q8 + 48));
      sum_sc += int32_t(sc0) * vaddvq_s32(d0) + int32_t(sc1) * vaddvq_s32(d1);
      sum_m += int32_t(m0) * (int32_t(bsums[0]) + int32_t(bsums[1])) +
               int32_t(m1) * (int32_t(bsums[2]) + int32_t(bsums[3]));
      lo_bit = uint8_t(lo_bit << 2);
      hi_bit = uint8_t(hi_bit << 2);
    }
    sumf += x[b].d * (d * float(sum_sc) - dmin * float(sum_m));
  }
  return sumf;
}

void DotQ5K_Q8K_2Rows(const uint8_t* wbase, int64_t row_bytes,
                      const BlockQ8K* x, int64_t nblocks, float out[2]) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t v16 = vdupq_n_u8(16);
  const uint8x16_t vzero = vdupq_n_u8(0);
  const uint8_t* r0 = wbase;
  const uint8_t* r1 = wbase + row_bytes;
  float s0 = 0.0f, s1 = 0.0f;
  for (int64_t b = 0; b < nblocks; ++b) {
    const int64_t off = b * kQ5KBytes;
    if (b + 2 < nblocks) {
      const int64_t pf = (b + 2) * kQ5KBytes;
      __builtin_prefetch(r0 + pf, 0, 0);
      __builtin_prefetch(r1 + pf, 0, 0);
    }
    const uint8_t* b0 = r0 + off;
    const uint8_t* b1 = r1 + off;
    const uint8x16_t h0_0 = vld1q_u8(b0 + 16);
    const uint8x16_t h0_1 = vld1q_u8(b0 + 32);
    const uint8x16_t h1_0 = vld1q_u8(b1 + 16);
    const uint8x16_t h1_1 = vld1q_u8(b1 + 32);
    const int8_t* q8 = x[b].qs;
    const int16_t* bsums = x[b].bsums;
    int32_t a0 = 0, a1 = 0, m0 = 0, m1 = 0;
    uint8_t lo_bit = 1, hi_bit = 2;
    for (int pair = 0; pair < 4; ++pair, q8 += 64, bsums += 4) {
      const int8x16_t x0 = vld1q_s8(q8 + 0);
      const int8x16_t x1 = vld1q_s8(q8 + 16);
      const int8x16_t x2 = vld1q_s8(q8 + 32);
      const int8x16_t x3 = vld1q_s8(q8 + 48);
      const int32_t bs_lo = int32_t(bsums[0]) + int32_t(bsums[1]);
      const int32_t bs_hi = int32_t(bsums[2]) + int32_t(bsums[3]);
      const uint8x16_t hlo = vdupq_n_u8(lo_bit);
      const uint8x16_t hhi = vdupq_n_u8(hi_bit);
      const int qoff = 48 + pair * 32;
      auto step = [&](const uint8_t* blk, uint8x16_t ha, uint8x16_t hb,
                      int32_t& a, int32_t& mm) {
        uint8_t sc_l = 0, mn_l = 0, sc_h = 0, mn_h = 0;
        ScaleMinK4(pair * 2, blk + 4, &sc_l, &mn_l);
        ScaleMinK4(pair * 2 + 1, blk + 4, &sc_h, &mn_h);
        const uint8x16_t w0 = vld1q_u8(blk + qoff);
        const uint8x16_t w1 = vld1q_u8(blk + qoff + 16);
        const int8x16_t q0l = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(w0, mask4), vbslq_u8(vtstq_u8(ha, hlo), v16, vzero)));
        const int8x16_t q1l = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(w1, mask4), vbslq_u8(vtstq_u8(hb, hlo), v16, vzero)));
        const int8x16_t q0h = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8(w0, 4), vbslq_u8(vtstq_u8(ha, hhi), v16, vzero)));
        const int8x16_t q1h = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8(w1, 4), vbslq_u8(vtstq_u8(hb, hhi), v16, vzero)));
        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), q0l, x0);
        d0 = vdotq_s32(d0, q1l, x1);
        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), q0h, x2);
        d1 = vdotq_s32(d1, q1h, x3);
        a += int32_t(sc_l) * vaddvq_s32(d0) + int32_t(sc_h) * vaddvq_s32(d1);
        mm += int32_t(mn_l) * bs_lo + int32_t(mn_h) * bs_hi;
      };
      step(b0, h0_0, h0_1, a0, m0);
      step(b1, h1_0, h1_1, a1, m1);
      lo_bit = uint8_t(lo_bit << 2);
      hi_bit = uint8_t(hi_bit << 2);
    }
    const float dx = x[b].d;
    s0 += dx * (LoadFp16(b0) * float(a0) - LoadFp16(b0 + 2) * float(m0));
    s1 += dx * (LoadFp16(b1) * float(a1) - LoadFp16(b1 + 2) * float(m1));
  }
  out[0] = s0;
  out[1] = s1;
}

float DotQ6K_Q8K(const uint8_t* wrow, const BlockQ8K* x, int64_t nblocks) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int8x16_t bias32 = vdupq_n_s8(-32);
  float sumf = 0.0f;
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      __builtin_prefetch(wrow + (b + 2) * kQ6KBytes, 0, 0);
    }
    const uint8_t* blk = wrow + b * kQ6KBytes;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = LoadFp16(blk + 208);
    const int8_t* q8 = x[b].qs;
    int32_t sum_i = 0;
    for (int half = 0; half < 2;
         ++half, ql += 64, qh += 32, sc += 8, q8 += 128) {
      for (int s = 0; s < 2; ++s) {
        const int l = s * 16;
        const uint8x16_t ql0 = vld1q_u8(ql + l);
        const uint8x16_t ql1 = vld1q_u8(ql + l + 32);
        const uint8x16_t qhv = vld1q_u8(qh + l);
        const int8x16_t q1 = vaddq_s8(
            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask4),
                                         vshlq_n_u8(vandq_u8(qhv, mask2), 4))),
            bias32);
        const int8x16_t q2 =
            vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(
                         vandq_u8(ql1, mask4),
                         vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask2), 4))),
                     bias32);
        const int8x16_t q3 =
            vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(
                         vshrq_n_u8(ql0, 4),
                         vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask2), 4))),
                     bias32);
        const int8x16_t q4 = vaddq_s8(
            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4),
                                         vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))),
            bias32);
        sum_i +=
            int32_t(sc[s + 0]) *
                vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(q8 + l))) +
            int32_t(sc[s + 2]) * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q2,
                                                      vld1q_s8(q8 + l + 32))) +
            int32_t(sc[s + 4]) * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q3,
                                                      vld1q_s8(q8 + l + 64))) +
            int32_t(sc[s + 6]) * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q4,
                                                      vld1q_s8(q8 + l + 96)));
      }
    }
    sumf += x[b].d * d * float(sum_i);
  }
  return sumf;
}

void DotQ6K_Q8K_2Rows(const uint8_t* wbase, int64_t row_bytes,
                      const BlockQ8K* x, int64_t nblocks, float out[2]) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int8x16_t bias32 = vdupq_n_s8(-32);
  const uint8_t* r0 = wbase;
  const uint8_t* r1 = wbase + row_bytes;
  float sumf0 = 0.0f, sumf1 = 0.0f;
  for (int64_t b = 0; b < nblocks; ++b) {
    const int64_t off = b * kQ6KBytes;
    if (b + 2 < nblocks) {
      const int64_t pf = (b + 2) * kQ6KBytes;
      __builtin_prefetch(r0 + pf, 0, 0);
      __builtin_prefetch(r1 + pf, 0, 0);
    }
    const uint8_t* ql0_p = r0 + off;
    const uint8_t* qh0_p = ql0_p + 128;
    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(ql0_p + 192);
    const uint8_t* ql1_p = r1 + off;
    const uint8_t* qh1_p = ql1_p + 128;
    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(ql1_p + 192);
    const int8_t* q8 = x[b].qs;
    int32_t sum0 = 0, sum1 = 0;
    for (int half = 0; half < 2; ++half, q8 += 128) {
      const int qlo = half * 64;
      const int qho = half * 32;
      const int sco = half * 8;
      for (int s = 0; s < 2; ++s) {
        const int l = s * 16;
        const int8x16_t x0 = vld1q_s8(q8 + l);
        const int8x16_t x1 = vld1q_s8(q8 + l + 32);
        const int8x16_t x2 = vld1q_s8(q8 + l + 64);
        const int8x16_t x3 = vld1q_s8(q8 + l + 96);
        auto step_row = [&](const uint8_t* qlp, const uint8_t* qhp,
                            const int8_t* scp, int32_t& acc) {
          const uint8x16_t a0 = vld1q_u8(qlp + qlo + l);
          const uint8x16_t a1 = vld1q_u8(qlp + qlo + l + 32);
          const uint8x16_t hv = vld1q_u8(qhp + qho + l);
          const int8x16_t q1 = vaddq_s8(
              vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a0, mask4),
                                           vshlq_n_u8(vandq_u8(hv, mask2), 4))),
              bias32);
          const int8x16_t q2 =
              vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(
                           vandq_u8(a1, mask4),
                           vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 2), mask2), 4))),
                       bias32);
          const int8x16_t q3 =
              vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(
                           vshrq_n_u8(a0, 4),
                           vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 4), mask2), 4))),
                       bias32);
          const int8x16_t q4 = vaddq_s8(
              vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a1, 4),
                                           vshlq_n_u8(vshrq_n_u8(hv, 6), 4))),
              bias32);
          acc += int32_t(scp[sco + s + 0]) *
                     vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, x0)) +
                 int32_t(scp[sco + s + 2]) *
                     vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q2, x1)) +
                 int32_t(scp[sco + s + 4]) *
                     vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q3, x2)) +
                 int32_t(scp[sco + s + 6]) *
                     vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q4, x3));
        };
        step_row(ql0_p, qh0_p, sc0_p, sum0);
        step_row(ql1_p, qh1_p, sc1_p, sum1);
      }
    }
    const float dx = x[b].d;
    sumf0 += dx * LoadFp16(r0 + off + 208) * float(sum0);
    sumf1 += dx * LoadFp16(r1 + off + 208) * float(sum1);
  }
  out[0] = sumf0;
  out[1] = sumf1;
}

float DotQ8_0_Q8_0(const uint8_t* wrow, const uint8_t* x, int64_t nblocks) {
  float sumf = 0.0f;
  for (int64_t b = 0; b < nblocks; ++b) {
    const uint8_t* wp = wrow + b * kQ8_0Bytes;
    const uint8_t* xp = x + b * kQ8_0Bytes;
    int32x4_t acc = vdupq_n_s32(0);
    acc = vdotq_s32(acc, reinterpret_cast<const int8x16_t>(vld1q_u8(wp + 2)),
                    reinterpret_cast<const int8x16_t>(vld1q_u8(xp + 2)));
    acc = vdotq_s32(acc, reinterpret_cast<const int8x16_t>(vld1q_u8(wp + 18)),
                    reinterpret_cast<const int8x16_t>(vld1q_u8(xp + 18)));
    sumf += LoadFp16(wp) * LoadFp16(xp) * float(vaddvq_s32(acc));
  }
  return sumf;
}

void DotQ8_0_Q8_0_4Rows(const uint8_t* wbase, int64_t row_bytes,
                        const uint8_t* x, int64_t nblocks, float out[4]) {
  const uint8_t* r0 = wbase;
  const uint8_t* r1 = wbase + row_bytes;
  const uint8_t* r2 = wbase + 2 * row_bytes;
  const uint8_t* r3 = wbase + 3 * row_bytes;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int64_t b = 0; b < nblocks; ++b) {
    const int64_t off = b * kQ8_0Bytes;
    const uint8_t* xp = x + off;
    const float dx = LoadFp16(xp);
    const int8x16_t x0 = vld1q_s8(reinterpret_cast<const int8_t*>(xp + 2));
    const int8x16_t x1 = vld1q_s8(reinterpret_cast<const int8_t*>(xp + 18));
    auto step = [&](const uint8_t* wp) {
      int32x4_t acc =
          vdotq_s32(vdupq_n_s32(0),
                    vld1q_s8(reinterpret_cast<const int8_t*>(wp + 2)), x0);
      acc = vdotq_s32(acc, vld1q_s8(reinterpret_cast<const int8_t*>(wp + 18)),
                      x1);
      return LoadFp16(wp) * dx * float(vaddvq_s32(acc));
    };
    s0 += step(r0 + off);
    s1 += step(r1 + off);
    s2 += step(r2 + off);
    s3 += step(r3 + off);
  }
  out[0] = s0;
  out[1] = s1;
  out[2] = s2;
  out[3] = s3;
}

float DotF16_F32(const uint16_t* wrow, const float* x, int64_t cols) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  int64_t i = 0;
  for (; i + 8 <= cols; i += 8) {
    const float16x8_t wh =
        vld1q_f16(reinterpret_cast<const float16_t*>(wrow + i));
    s0 = vfmaq_f32(s0, vcvt_f32_f16(vget_low_f16(wh)), vld1q_f32(x + i));
    s1 = vfmaq_f32(s1, vcvt_f32_f16(vget_high_f16(wh)), vld1q_f32(x + i + 4));
  }
  float sum = vaddvq_f32(vaddq_f32(s0, s1));
  for (; i < cols; ++i) {
    float16_t h;
    std::memcpy(&h, wrow + i, sizeof(h));
    sum += float(h) * x[i];
  }
  return sum;
}

float DotF32_F32(const float* wrow, const float* x, int64_t cols) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f);
  float32x4_t s3 = vdupq_n_f32(0.0f);
  int64_t i = 0;
  for (; i + 16 <= cols; i += 16) {
    s0 = vfmaq_f32(s0, vld1q_f32(wrow + i + 0), vld1q_f32(x + i + 0));
    s1 = vfmaq_f32(s1, vld1q_f32(wrow + i + 4), vld1q_f32(x + i + 4));
    s2 = vfmaq_f32(s2, vld1q_f32(wrow + i + 8), vld1q_f32(x + i + 8));
    s3 = vfmaq_f32(s3, vld1q_f32(wrow + i + 12), vld1q_f32(x + i + 12));
  }
  float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
  for (; i < cols; ++i) sum += wrow[i] * x[i];
  return sum;
}

void RmsNormF32(const float* x, const float* w, int64_t cols, float eps,
                float* y) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  int64_t i = 0;
  for (; i + 8 <= cols; i += 8) {
    const float32x4_t v0 = vld1q_f32(x + i);
    const float32x4_t v1 = vld1q_f32(x + i + 4);
    s0 = vfmaq_f32(s0, v0, v0);
    s1 = vfmaq_f32(s1, v1, v1);
  }
  float sum = vaddvq_f32(vaddq_f32(s0, s1));
  for (; i < cols; ++i) sum += x[i] * x[i];
  const float scale = 1.0f / std::sqrt(sum / float(cols) + eps);
  const float32x4_t vs = vdupq_n_f32(scale);
  i = 0;
  for (; i + 8 <= cols; i += 8) {
    vst1q_f32(y + i,
              vmulq_f32(vmulq_f32(vld1q_f32(x + i), vs), vld1q_f32(w + i)));
    vst1q_f32(y + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vs),
                                   vld1q_f32(w + i + 4)));
  }
  for (; i < cols; ++i) y[i] = x[i] * scale * w[i];
}

void RepackQ4KStrip4(const uint8_t* wbase, int64_t row_bytes, int64_t nblocks,
                     RepackedQ4K4* dst) {
  for (int64_t b = 0; b < nblocks; ++b) {
    RepackedQ4K4& out = dst[b];
    for (int m = 0; m < 4; ++m) {
      const uint8_t* blk = wbase + m * row_bytes + b * kQ4KBytes;
      out.d[m] = LoadFp16(blk);
      out.dmin[m] = LoadFp16(blk + 2);
      for (int is = 0; is < 8; ++is) {
        ScaleMinK4(is, blk + 4, &out.sc[m][is], &out.mn[m][is]);
      }
      const uint8_t* qs = blk + 16;
      for (int pair = 0; pair < 4; ++pair) {
        std::memcpy(out.q[pair][0][m], qs + pair * 32, 16);
        std::memcpy(out.q[pair][1][m], qs + pair * 32 + 16, 16);
      }
    }
  }
}

void RepackQ5KStrip4(const uint8_t* wbase, int64_t row_bytes, int64_t nblocks,
                     RepackedQ5K4* dst) {
  for (int64_t b = 0; b < nblocks; ++b) {
    RepackedQ5K4& out = dst[b];
    for (int m = 0; m < 4; ++m) {
      const uint8_t* blk = wbase + m * row_bytes + b * kQ5KBytes;
      out.d[m] = LoadFp16(blk);
      out.dmin[m] = LoadFp16(blk + 2);
      for (int is = 0; is < 8; ++is) {
        ScaleMinK4(is, blk + 4, &out.sc[m][is], &out.mn[m][is]);
      }
      std::memcpy(out.qh[m], blk + 16, 32);
      const uint8_t* qs = blk + 48;
      for (int pair = 0; pair < 4; ++pair) {
        std::memcpy(out.q[pair][0][m], qs + pair * 32, 16);
        std::memcpy(out.q[pair][1][m], qs + pair * 32 + 16, 16);
      }
    }
  }
}

void RepackQ6KStrip4(const uint8_t* wbase, int64_t row_bytes, int64_t nblocks,
                     RepackedQ6K4* dst) {
  for (int64_t b = 0; b < nblocks; ++b) {
    RepackedQ6K4& out = dst[b];
    for (int m = 0; m < 4; ++m) {
      const uint8_t* blk = wbase + m * row_bytes + b * kQ6KBytes;
      std::memcpy(out.sc[m], blk + 192, 16);
      out.d[m] = LoadFp16(blk + 208);
      std::memcpy(out.ql[0][m], blk, 64);
      std::memcpy(out.ql[1][m], blk + 64, 64);
      std::memcpy(out.qh[0][m], blk + 128, 32);
      std::memcpy(out.qh[1][m], blk + 160, 32);
    }
  }
}

namespace {

inline void StoreGemm4xN(float sum[4][4], int nt, float* out,
                         int64_t out_stride, bool add) {
  for (int t = 0; t < nt; ++t) {
    float* dst = out + t * out_stride;
    if (add) {
      dst[0] += sum[0][t];
      dst[1] += sum[1][t];
      dst[2] += sum[2][t];
      dst[3] += sum[3][t];
    } else {
      dst[0] = sum[0][t];
      dst[1] = sum[1][t];
      dst[2] = sum[2][t];
      dst[3] = sum[3][t];
    }
  }
}

template <int kNt>
void GemmQ4KRepacked4xT(const RepackedQ4K4* strip, const BlockQ8K* x,
                        int64_t x_stride, int64_t nblocks, float* out,
                        int64_t out_stride, bool add) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  float sumf[4][4] = {};
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      __builtin_prefetch(strip + b + 2, 0, 0);
    }
    const RepackedQ4K4& blk = strip[b];
    const BlockQ8K* xp[kNt];
    for (int t = 0; t < kNt; ++t) xp[t] = &x[t * x_stride + b];
    int32x4_t acc_sc_v[4][kNt];
    int32_t acc_m[4][kNt] = {};
    for (int m = 0; m < 4; ++m)
      for (int t = 0; t < kNt; ++t) acc_sc_v[m][t] = vdupq_n_s32(0);
    for (int pair = 0; pair < 4; ++pair) {
      const int qoff = pair * 64;
      const int boff = pair * 4;
      // Load 2 halves of activation for all kNt tokens once per pair.
      int8x16_t x_lo0[kNt], x_lo1[kNt], x_hi0[kNt], x_hi1[kNt];
      int32_t bs_lo[kNt], bs_hi[kNt];
      for (int t = 0; t < kNt; ++t) {
        x_lo0[t] = vld1q_s8(xp[t]->qs + qoff + 0);
        x_lo1[t] = vld1q_s8(xp[t]->qs + qoff + 16);
        x_hi0[t] = vld1q_s8(xp[t]->qs + qoff + 32);
        x_hi1[t] = vld1q_s8(xp[t]->qs + qoff + 48);
        bs_lo[t] =
            int32_t(xp[t]->bsums[boff + 0]) + int32_t(xp[t]->bsums[boff + 1]);
        bs_hi[t] =
            int32_t(xp[t]->bsums[boff + 2]) + int32_t(xp[t]->bsums[boff + 3]);
      }
      for (int m = 0; m < 4; ++m) {
        const uint8x16_t w0 = vld1q_u8(blk.q[pair][0][m]);
        const uint8x16_t w1 = vld1q_u8(blk.q[pair][1][m]);
        const int8x16_t wl0 = vreinterpretq_s8_u8(vandq_u8(w0, mask4));
        const int8x16_t wl1 = vreinterpretq_s8_u8(vandq_u8(w1, mask4));
        const int8x16_t wh0 = vreinterpretq_s8_u8(vshrq_n_u8(w0, 4));
        const int8x16_t wh1 = vreinterpretq_s8_u8(vshrq_n_u8(w1, 4));
        const int32_t sc0 = int32_t(blk.sc[m][pair * 2]);
        const int32_t sc1 = int32_t(blk.sc[m][pair * 2 + 1]);
        const int32_t mn0 = int32_t(blk.mn[m][pair * 2]);
        const int32_t mn1 = int32_t(blk.mn[m][pair * 2 + 1]);
        for (int t = 0; t < kNt; ++t) {
          int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), wl0, x_lo0[t]);
          d0 = vdotq_s32(d0, wl1, x_lo1[t]);
          int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), wh0, x_hi0[t]);
          d1 = vdotq_s32(d1, wh1, x_hi1[t]);
          acc_sc_v[m][t] = vmlaq_n_s32(acc_sc_v[m][t], d0, sc0);
          acc_sc_v[m][t] = vmlaq_n_s32(acc_sc_v[m][t], d1, sc1);
          acc_m[m][t] += mn0 * bs_lo[t] + mn1 * bs_hi[t];
        }
      }
    }
    for (int m = 0; m < 4; ++m) {
      const float dm = blk.d[m];
      const float dmm = blk.dmin[m];
      for (int t = 0; t < kNt; ++t) {
        sumf[m][t] += xp[t]->d * (dm * float(vaddvq_s32(acc_sc_v[m][t])) -
                                  dmm * float(acc_m[m][t]));
      }
    }
  }
  StoreGemm4xN(sumf, kNt, out, out_stride, add);
}

template <int kNt>
void GemmQ5KRepacked4xT(const RepackedQ5K4* strip, const BlockQ8K* x,
                        int64_t x_stride, int64_t nblocks, float* out,
                        int64_t out_stride, bool add) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t vbit4 = vdupq_n_u8(0x10);
  float sumf[4][4] = {};
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      __builtin_prefetch(strip + b + 2, 0, 0);
    }
    const RepackedQ5K4& blk = strip[b];
    const BlockQ8K* xp[kNt];
    for (int t = 0; t < kNt; ++t) xp[t] = &x[t * x_stride + b];
    uint8x16_t qh0[4], qh1[4];
    for (int m = 0; m < 4; ++m) {
      qh0[m] = vld1q_u8(blk.qh[m]);
      qh1[m] = vld1q_u8(blk.qh[m] + 16);
    }
    int32x4_t acc_sc_v[4][kNt];
    int32_t acc_m[4][kNt] = {};
    for (int m = 0; m < 4; ++m)
      for (int t = 0; t < kNt; ++t) acc_sc_v[m][t] = vdupq_n_s32(0);
    for (int pair = 0; pair < 4; ++pair) {
      const int qoff = pair * 64;
      const int boff = pair * 4;
      int8x16_t x_lo0[kNt], x_lo1[kNt], x_hi0[kNt], x_hi1[kNt];
      int32_t bs_lo[kNt], bs_hi[kNt];
      for (int t = 0; t < kNt; ++t) {
        x_lo0[t] = vld1q_s8(xp[t]->qs + qoff + 0);
        x_lo1[t] = vld1q_s8(xp[t]->qs + qoff + 16);
        x_hi0[t] = vld1q_s8(xp[t]->qs + qoff + 32);
        x_hi1[t] = vld1q_s8(xp[t]->qs + qoff + 48);
        bs_lo[t] =
            int32_t(xp[t]->bsums[boff + 0]) + int32_t(xp[t]->bsums[boff + 1]);
        bs_hi[t] =
            int32_t(xp[t]->bsums[boff + 2]) + int32_t(xp[t]->bsums[boff + 3]);
      }
      for (int m = 0; m < 4; ++m) {
        const uint8x16_t w0 = vld1q_u8(blk.q[pair][0][m]);
        const uint8x16_t w1 = vld1q_u8(blk.q[pair][1][m]);
        // Shift qh bit (2*pair) into bit 4, bit (2*pair+1) into bit 4:
        // faster than vtstq + vbslq!
        const uint8x16_t hl0 = vshlq_n_u8(qh0[m], 4);
        const uint8x16_t hl1 = vshlq_n_u8(qh1[m], 4);
        const uint8x16_t hh0 = vshlq_n_u8(qh0[m], 3);
        const uint8x16_t hh1 = vshlq_n_u8(qh1[m], 3);
        const int8x16_t wl0 = vreinterpretq_s8_u8(
            vorrq_u8(vandq_u8(w0, mask4), vandq_u8(hl0, vbit4)));
        const int8x16_t wl1 = vreinterpretq_s8_u8(
            vorrq_u8(vandq_u8(w1, mask4), vandq_u8(hl1, vbit4)));
        const int8x16_t wh0 = vreinterpretq_s8_u8(
            vorrq_u8(vshrq_n_u8(w0, 4), vandq_u8(hh0, vbit4)));
        const int8x16_t wh1 = vreinterpretq_s8_u8(
            vorrq_u8(vshrq_n_u8(w1, 4), vandq_u8(hh1, vbit4)));
        qh0[m] = vshrq_n_u8(qh0[m], 2);
        qh1[m] = vshrq_n_u8(qh1[m], 2);
        const int32_t sc0 = int32_t(blk.sc[m][pair * 2]);
        const int32_t sc1 = int32_t(blk.sc[m][pair * 2 + 1]);
        const int32_t mn0 = int32_t(blk.mn[m][pair * 2]);
        const int32_t mn1 = int32_t(blk.mn[m][pair * 2 + 1]);
        for (int t = 0; t < kNt; ++t) {
          int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), wl0, x_lo0[t]);
          d0 = vdotq_s32(d0, wl1, x_lo1[t]);
          int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), wh0, x_hi0[t]);
          d1 = vdotq_s32(d1, wh1, x_hi1[t]);
          acc_sc_v[m][t] = vmlaq_n_s32(acc_sc_v[m][t], d0, sc0);
          acc_sc_v[m][t] = vmlaq_n_s32(acc_sc_v[m][t], d1, sc1);
          acc_m[m][t] += mn0 * bs_lo[t] + mn1 * bs_hi[t];
        }
      }
    }
    for (int m = 0; m < 4; ++m) {
      const float dm = blk.d[m];
      const float dmm = blk.dmin[m];
      for (int t = 0; t < kNt; ++t) {
        sumf[m][t] += xp[t]->d * (dm * float(vaddvq_s32(acc_sc_v[m][t])) -
                                  dmm * float(acc_m[m][t]));
      }
    }
  }
  StoreGemm4xN(sumf, kNt, out, out_stride, add);
}

template <int kNt>
void GemmQ6KRepacked4xT(const RepackedQ6K4* strip, const BlockQ8K* x,
                        int64_t x_stride, int64_t nblocks, float* out,
                        int64_t out_stride, bool add) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int8x16_t bias32 = vdupq_n_s8(-32);
  float sumf[4][4] = {};
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      __builtin_prefetch(strip + b + 2, 0, 0);
    }
    const RepackedQ6K4& blk = strip[b];
    const BlockQ8K* xp[kNt];
    for (int t = 0; t < kNt; ++t) xp[t] = &x[t * x_stride + b];
    int32x4_t acc_v[4][kNt];
    for (int m = 0; m < 4; ++m)
      for (int t = 0; t < kNt; ++t) acc_v[m][t] = vdupq_n_s32(0);
    for (int half = 0; half < 2; ++half) {
      const int xbase = half * 128;
      const int sco = half * 8;
      for (int s = 0; s < 2; ++s) {
        const int l = s * 16;
        int8x16_t x0[kNt], x1[kNt], x2[kNt], x3[kNt];
        for (int t = 0; t < kNt; ++t) {
          const int8_t* q8 = xp[t]->qs + xbase + l;
          x0[t] = vld1q_s8(q8 + 0);
          x1[t] = vld1q_s8(q8 + 32);
          x2[t] = vld1q_s8(q8 + 64);
          x3[t] = vld1q_s8(q8 + 96);
        }
        for (int m = 0; m < 4; ++m) {
          const uint8x16_t a0 = vld1q_u8(blk.ql[half][m] + l);
          const uint8x16_t a1 = vld1q_u8(blk.ql[half][m] + l + 32);
          const uint8x16_t hv = vld1q_u8(blk.qh[half][m] + l);
          const int8x16_t q1 = vaddq_s8(
              vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a0, mask4),
                                           vshlq_n_u8(vandq_u8(hv, mask2), 4))),
              bias32);
          const int8x16_t q2 =
              vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(
                           vandq_u8(a1, mask4),
                           vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 2), mask2), 4))),
                       bias32);
          const int8x16_t q3 =
              vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(
                           vshrq_n_u8(a0, 4),
                           vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 4), mask2), 4))),
                       bias32);
          const int8x16_t q4 = vaddq_s8(
              vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a1, 4),
                                           vshlq_n_u8(vshrq_n_u8(hv, 6), 4))),
              bias32);
          const int32_t s0 = int32_t(blk.sc[m][sco + s + 0]);
          const int32_t s1 = int32_t(blk.sc[m][sco + s + 2]);
          const int32_t s2 = int32_t(blk.sc[m][sco + s + 4]);
          const int32_t s3 = int32_t(blk.sc[m][sco + s + 6]);
          for (int t = 0; t < kNt; ++t) {
            int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), q1, x0[t]);
            acc_v[m][t] = vmlaq_n_s32(acc_v[m][t], d0, s0);
            int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), q2, x1[t]);
            acc_v[m][t] = vmlaq_n_s32(acc_v[m][t], d1, s1);
            int32x4_t d2 = vdotq_s32(vdupq_n_s32(0), q3, x2[t]);
            acc_v[m][t] = vmlaq_n_s32(acc_v[m][t], d2, s2);
            int32x4_t d3 = vdotq_s32(vdupq_n_s32(0), q4, x3[t]);
            acc_v[m][t] = vmlaq_n_s32(acc_v[m][t], d3, s3);
          }
        }
      }
    }
    for (int m = 0; m < 4; ++m) {
      const float dm = blk.d[m];
      for (int t = 0; t < kNt; ++t) {
        sumf[m][t] += xp[t]->d * dm * float(vaddvq_s32(acc_v[m][t]));
      }
    }
  }
  StoreGemm4xN(sumf, kNt, out, out_stride, add);
}

}  // namespace

void GemmQ4KRepacked4xN(const RepackedQ4K4* strip, const BlockQ8K* x,
                        int64_t x_stride, int64_t nblocks, int nt, float* out,
                        int64_t out_stride, bool add) {
  switch (nt) {
    case 4:
      GemmQ4KRepacked4xT<4>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
    case 3:
      GemmQ4KRepacked4xT<3>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
    case 2:
      GemmQ4KRepacked4xT<2>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
    default:
      GemmQ4KRepacked4xT<1>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
  }
}

void GemmQ5KRepacked4xN(const RepackedQ5K4* strip, const BlockQ8K* x,
                        int64_t x_stride, int64_t nblocks, int nt, float* out,
                        int64_t out_stride, bool add) {
  switch (nt) {
    case 4:
      GemmQ5KRepacked4xT<4>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
    case 3:
      GemmQ5KRepacked4xT<3>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
    case 2:
      GemmQ5KRepacked4xT<2>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
    default:
      GemmQ5KRepacked4xT<1>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
  }
}

void GemmQ6KRepacked4xN(const RepackedQ6K4* strip, const BlockQ8K* x,
                        int64_t x_stride, int64_t nblocks, int nt, float* out,
                        int64_t out_stride, bool add) {
  switch (nt) {
    case 4:
      GemmQ6KRepacked4xT<4>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
    case 3:
      GemmQ6KRepacked4xT<3>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
    case 2:
      GemmQ6KRepacked4xT<2>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
    default:
      GemmQ6KRepacked4xT<1>(strip, x, x_stride, nblocks, out, out_stride, add);
      break;
  }
}

void MatvecQ4KRepacked4(const RepackedQ4K4* strip, const BlockQ8K* x,
                        int64_t nblocks, float out[4]) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  float32x4_t sumf = vdupq_n_f32(0.0f);
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      const uint8_t* pf = reinterpret_cast<const uint8_t*>(strip + b + 2);
      __builtin_prefetch(pf + 0, 0, 0);
      __builtin_prefetch(pf + 128, 0, 0);
      __builtin_prefetch(pf + 256, 0, 0);
      __builtin_prefetch(pf + 384, 0, 0);
      __builtin_prefetch(pf + 512, 0, 0);
    }
    const RepackedQ4K4& blk = strip[b];
    const BlockQ8K& xb = x[b];
    float32x4_t sub = vdupq_n_f32(0.0f);
    for (int pair = 0; pair < 4; ++pair) {
      const int8_t* q8 = xb.qs + pair * 64;
      const int8x16_t xl0 = vld1q_s8(q8 + 0);
      const int8x16_t xl1 = vld1q_s8(q8 + 16);
      const int8x16_t xh0 = vld1q_s8(q8 + 32);
      const int8x16_t xh1 = vld1q_s8(q8 + 48);
      int32x4_t dl[4];
      int32x4_t dh[4];
      for (int m = 0; m < 4; ++m) {
        const uint8x16_t w0 = vld1q_u8(blk.q[pair][0][m]);
        const uint8x16_t w1 = vld1q_u8(blk.q[pair][1][m]);
        const int8x16_t wl0 = vreinterpretq_s8_u8(vandq_u8(w0, mask4));
        const int8x16_t wl1 = vreinterpretq_s8_u8(vandq_u8(w1, mask4));
        const int8x16_t wh0 = vreinterpretq_s8_u8(vshrq_n_u8(w0, 4));
        const int8x16_t wh1 = vreinterpretq_s8_u8(vshrq_n_u8(w1, 4));
        dl[m] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl0, xl0), wl1, xl1);
        dh[m] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wh0, xh0), wh1, xh1);
      }
      const int32x4_t sl =
          vpaddq_s32(vpaddq_s32(dl[0], dl[1]), vpaddq_s32(dl[2], dl[3]));
      const int32x4_t sh =
          vpaddq_s32(vpaddq_s32(dh[0], dh[1]), vpaddq_s32(dh[2], dh[3]));
      const float scl[4] = {
          float(blk.sc[0][pair * 2]), float(blk.sc[1][pair * 2]),
          float(blk.sc[2][pair * 2]), float(blk.sc[3][pair * 2])};
      const float sch[4] = {
          float(blk.sc[0][pair * 2 + 1]), float(blk.sc[1][pair * 2 + 1]),
          float(blk.sc[2][pair * 2 + 1]), float(blk.sc[3][pair * 2 + 1])};
      sub = vfmaq_f32(sub, vcvtq_f32_s32(sl), vld1q_f32(scl));
      sub = vfmaq_f32(sub, vcvtq_f32_s32(sh), vld1q_f32(sch));
    }
    const int16x8_t bpair =
        vpaddq_s16(vld1q_s16(xb.bsums), vld1q_s16(xb.bsums + 8));
    int32x4_t am[4];
    for (int m = 0; m < 4; ++m) {
      const int16x8_t mn = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(blk.mn[m])));
      am[m] = vmlal_s16(vmull_s16(vget_low_s16(bpair), vget_low_s16(mn)),
                        vget_high_s16(bpair), vget_high_s16(mn));
    }
    const int32x4_t am4 =
        vpaddq_s32(vpaddq_s32(am[0], am[1]), vpaddq_s32(am[2], am[3]));
    const float32x4_t dm = vld1q_f32(blk.d);
    const float32x4_t dmm = vld1q_f32(blk.dmin);
    const float32x4_t term =
        vfmsq_f32(vmulq_f32(sub, dm), vcvtq_f32_s32(am4), dmm);
    sumf = vfmaq_n_f32(sumf, term, xb.d);
  }
  vst1q_f32(out, sumf);
}

void MatvecQ5KRepacked4(const RepackedQ5K4* strip, const BlockQ8K* x,
                        int64_t nblocks, float out[4]) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t vbit4 = vdupq_n_u8(0x10);
  float32x4_t sumf = vdupq_n_f32(0.0f);
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      const uint8_t* pf = reinterpret_cast<const uint8_t*>(strip + b + 2);
      __builtin_prefetch(pf + 0, 0, 0);
      __builtin_prefetch(pf + 128, 0, 0);
      __builtin_prefetch(pf + 256, 0, 0);
      __builtin_prefetch(pf + 384, 0, 0);
      __builtin_prefetch(pf + 512, 0, 0);
      __builtin_prefetch(pf + 640, 0, 0);
    }
    const RepackedQ5K4& blk = strip[b];
    const BlockQ8K& xb = x[b];
    uint8x16_t qh0[4], qh1[4];
    for (int m = 0; m < 4; ++m) {
      qh0[m] = vld1q_u8(blk.qh[m]);
      qh1[m] = vld1q_u8(blk.qh[m] + 16);
    }
    float32x4_t sub = vdupq_n_f32(0.0f);
    for (int pair = 0; pair < 4; ++pair) {
      const int8_t* q8 = xb.qs + pair * 64;
      const int8x16_t xl0 = vld1q_s8(q8 + 0);
      const int8x16_t xl1 = vld1q_s8(q8 + 16);
      const int8x16_t xh0 = vld1q_s8(q8 + 32);
      const int8x16_t xh1 = vld1q_s8(q8 + 48);
      int32x4_t dl[4];
      int32x4_t dh[4];
      for (int m = 0; m < 4; ++m) {
        const uint8x16_t w0 = vld1q_u8(blk.q[pair][0][m]);
        const uint8x16_t w1 = vld1q_u8(blk.q[pair][1][m]);
        const int8x16_t wl0 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(w0, mask4), vandq_u8(vshlq_n_u8(qh0[m], 4), vbit4)));
        const int8x16_t wl1 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(w1, mask4), vandq_u8(vshlq_n_u8(qh1[m], 4), vbit4)));
        const int8x16_t wh0 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8(w0, 4), vandq_u8(vshlq_n_u8(qh0[m], 3), vbit4)));
        const int8x16_t wh1 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8(w1, 4), vandq_u8(vshlq_n_u8(qh1[m], 3), vbit4)));
        qh0[m] = vshrq_n_u8(qh0[m], 2);
        qh1[m] = vshrq_n_u8(qh1[m], 2);
        dl[m] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl0, xl0), wl1, xl1);
        dh[m] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wh0, xh0), wh1, xh1);
      }
      const int32x4_t sl =
          vpaddq_s32(vpaddq_s32(dl[0], dl[1]), vpaddq_s32(dl[2], dl[3]));
      const int32x4_t sh =
          vpaddq_s32(vpaddq_s32(dh[0], dh[1]), vpaddq_s32(dh[2], dh[3]));
      const float scl[4] = {
          float(blk.sc[0][pair * 2]), float(blk.sc[1][pair * 2]),
          float(blk.sc[2][pair * 2]), float(blk.sc[3][pair * 2])};
      const float sch[4] = {
          float(blk.sc[0][pair * 2 + 1]), float(blk.sc[1][pair * 2 + 1]),
          float(blk.sc[2][pair * 2 + 1]), float(blk.sc[3][pair * 2 + 1])};
      sub = vfmaq_f32(sub, vcvtq_f32_s32(sl), vld1q_f32(scl));
      sub = vfmaq_f32(sub, vcvtq_f32_s32(sh), vld1q_f32(sch));
    }
    const int16x8_t bpair =
        vpaddq_s16(vld1q_s16(xb.bsums), vld1q_s16(xb.bsums + 8));
    int32x4_t am[4];
    for (int m = 0; m < 4; ++m) {
      const int16x8_t mn = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(blk.mn[m])));
      am[m] = vmlal_s16(vmull_s16(vget_low_s16(bpair), vget_low_s16(mn)),
                        vget_high_s16(bpair), vget_high_s16(mn));
    }
    const int32x4_t am4 =
        vpaddq_s32(vpaddq_s32(am[0], am[1]), vpaddq_s32(am[2], am[3]));
    const float32x4_t dm = vld1q_f32(blk.d);
    const float32x4_t dmm = vld1q_f32(blk.dmin);
    const float32x4_t term =
        vfmsq_f32(vmulq_f32(sub, dm), vcvtq_f32_s32(am4), dmm);
    sumf = vfmaq_n_f32(sumf, term, xb.d);
  }
  vst1q_f32(out, sumf);
}

void MatvecQ6KRepacked4(const RepackedQ6K4* strip, const BlockQ8K* x,
                        int64_t nblocks, float out[4]) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int8x16_t bias32 = vdupq_n_s8(-32);
  float32x4_t sumf = vdupq_n_f32(0.0f);
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      const uint8_t* pf = reinterpret_cast<const uint8_t*>(strip + b + 2);
      __builtin_prefetch(pf + 0, 0, 0);
      __builtin_prefetch(pf + 128, 0, 0);
      __builtin_prefetch(pf + 256, 0, 0);
      __builtin_prefetch(pf + 384, 0, 0);
      __builtin_prefetch(pf + 512, 0, 0);
      __builtin_prefetch(pf + 640, 0, 0);
      __builtin_prefetch(pf + 768, 0, 0);
    }
    const RepackedQ6K4& blk = strip[b];
    const BlockQ8K& xb = x[b];
    float32x4_t sub = vdupq_n_f32(0.0f);
    for (int half = 0; half < 2; ++half) {
      const int xbase = half * 128;
      const int sco = half * 8;
      for (int s = 0; s < 2; ++s) {
        const int l = s * 16;
        const int8_t* q8 = xb.qs + xbase + l;
        const int8x16_t x0 = vld1q_s8(q8 + 0);
        const int8x16_t x1 = vld1q_s8(q8 + 32);
        const int8x16_t x2 = vld1q_s8(q8 + 64);
        const int8x16_t x3 = vld1q_s8(q8 + 96);
        int32x4_t d0[4], d1[4], d2[4], d3[4];
        for (int m = 0; m < 4; ++m) {
          const uint8x16_t a0 = vld1q_u8(blk.ql[half][m] + l);
          const uint8x16_t a1 = vld1q_u8(blk.ql[half][m] + l + 32);
          const uint8x16_t hv = vld1q_u8(blk.qh[half][m] + l);
          const int8x16_t q1 = vaddq_s8(
              vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a0, mask4),
                                           vshlq_n_u8(vandq_u8(hv, mask2), 4))),
              bias32);
          const int8x16_t q2 =
              vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(
                           vandq_u8(a1, mask4),
                           vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 2), mask2), 4))),
                       bias32);
          const int8x16_t q3 =
              vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(
                           vshrq_n_u8(a0, 4),
                           vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 4), mask2), 4))),
                       bias32);
          const int8x16_t q4 = vaddq_s8(
              vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a1, 4),
                                           vshlq_n_u8(vshrq_n_u8(hv, 6), 4))),
              bias32);
          d0[m] = vdotq_s32(vdupq_n_s32(0), q1, x0);
          d1[m] = vdotq_s32(vdupq_n_s32(0), q2, x1);
          d2[m] = vdotq_s32(vdupq_n_s32(0), q3, x2);
          d3[m] = vdotq_s32(vdupq_n_s32(0), q4, x3);
        }
        const int32x4_t r0 =
            vpaddq_s32(vpaddq_s32(d0[0], d0[1]), vpaddq_s32(d0[2], d0[3]));
        const int32x4_t r1 =
            vpaddq_s32(vpaddq_s32(d1[0], d1[1]), vpaddq_s32(d1[2], d1[3]));
        const int32x4_t r2 =
            vpaddq_s32(vpaddq_s32(d2[0], d2[1]), vpaddq_s32(d2[2], d2[3]));
        const int32x4_t r3 =
            vpaddq_s32(vpaddq_s32(d3[0], d3[1]), vpaddq_s32(d3[2], d3[3]));
        const float sc0[4] = {
            float(blk.sc[0][sco + s + 0]), float(blk.sc[1][sco + s + 0]),
            float(blk.sc[2][sco + s + 0]), float(blk.sc[3][sco + s + 0])};
        const float sc1[4] = {
            float(blk.sc[0][sco + s + 2]), float(blk.sc[1][sco + s + 2]),
            float(blk.sc[2][sco + s + 2]), float(blk.sc[3][sco + s + 2])};
        const float sc2[4] = {
            float(blk.sc[0][sco + s + 4]), float(blk.sc[1][sco + s + 4]),
            float(blk.sc[2][sco + s + 4]), float(blk.sc[3][sco + s + 4])};
        const float sc3[4] = {
            float(blk.sc[0][sco + s + 6]), float(blk.sc[1][sco + s + 6]),
            float(blk.sc[2][sco + s + 6]), float(blk.sc[3][sco + s + 6])};
        sub = vfmaq_f32(sub, vcvtq_f32_s32(r0), vld1q_f32(sc0));
        sub = vfmaq_f32(sub, vcvtq_f32_s32(r1), vld1q_f32(sc1));
        sub = vfmaq_f32(sub, vcvtq_f32_s32(r2), vld1q_f32(sc2));
        sub = vfmaq_f32(sub, vcvtq_f32_s32(r3), vld1q_f32(sc3));
      }
    }
    sumf = vfmaq_n_f32(sumf, vmulq_f32(sub, vld1q_f32(blk.d)), xb.d);
  }
  vst1q_f32(out, sumf);
}

float DotQ8_0_Q8_0_Single(const uint8_t* q_q8, const uint8_t* k_q8,
                          int64_t nblocks) {
  float sumf = 0.0f;
  for (int64_t b = 0; b < nblocks; ++b) {
    const uint8_t* qp = q_q8 + b * kQ8_0Bytes;
    const uint8_t* kp = k_q8 + b * kQ8_0Bytes;
    int32x4_t acc = vdupq_n_s32(0);
    acc = vdotq_s32(acc, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 2)),
                    vld1q_s8(reinterpret_cast<const int8_t*>(kp + 2)));
    acc = vdotq_s32(acc, vld1q_s8(reinterpret_cast<const int8_t*>(qp + 18)),
                    vld1q_s8(reinterpret_cast<const int8_t*>(kp + 18)));
    sumf += LoadFp16(qp) * LoadFp16(kp) * float(vaddvq_s32(acc));
  }
  return sumf;
}

void DotQ8_0_Q8_0_Group(const uint8_t* const* q_ptrs, int group,
                        const uint8_t* k_q8, int64_t nblocks, float* out_dots) {
  if (group == 2) {
    float s0 = 0.0f, s1 = 0.0f;
    const uint8_t* q0 = q_ptrs[0];
    const uint8_t* q1 = q_ptrs[1];
    for (int64_t b = 0; b < nblocks; ++b) {
      const uint8_t* kp = k_q8 + b * kQ8_0Bytes;
      const float kd = LoadFp16(kp);
      const int8x16_t k0 = vld1q_s8(reinterpret_cast<const int8_t*>(kp + 2));
      const int8x16_t k1 = vld1q_s8(reinterpret_cast<const int8_t*>(kp + 18));
      const uint8_t* p0 = q0 + b * kQ8_0Bytes;
      const uint8_t* p1 = q1 + b * kQ8_0Bytes;
      const int32x4_t a0 = vdotq_s32(
          vdotq_s32(vdupq_n_s32(0),
                    vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 2)), k0),
          vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 18)), k1);
      const int32x4_t a1 = vdotq_s32(
          vdotq_s32(vdupq_n_s32(0),
                    vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 2)), k0),
          vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 18)), k1);
      s0 += LoadFp16(p0) * kd * float(vaddvq_s32(a0));
      s1 += LoadFp16(p1) * kd * float(vaddvq_s32(a1));
    }
    out_dots[0] = s0;
    out_dots[1] = s1;
    return;
  }
  if (group == 4) {
    float32x4_t s = vdupq_n_f32(0.0f);
    for (int64_t b = 0; b < nblocks; ++b) {
      const uint8_t* kp = k_q8 + b * kQ8_0Bytes;
      const float kd = LoadFp16(kp);
      const int8x16_t k0 = vld1q_s8(reinterpret_cast<const int8_t*>(kp + 2));
      const int8x16_t k1 = vld1q_s8(reinterpret_cast<const int8_t*>(kp + 18));
      const uint8_t* p0 = q_ptrs[0] + b * kQ8_0Bytes;
      const uint8_t* p1 = q_ptrs[1] + b * kQ8_0Bytes;
      const uint8_t* p2 = q_ptrs[2] + b * kQ8_0Bytes;
      const uint8_t* p3 = q_ptrs[3] + b * kQ8_0Bytes;
      const int32x4_t a0 = vdotq_s32(
          vdotq_s32(vdupq_n_s32(0),
                    vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 2)), k0),
          vld1q_s8(reinterpret_cast<const int8_t*>(p0 + 18)), k1);
      const int32x4_t a1 = vdotq_s32(
          vdotq_s32(vdupq_n_s32(0),
                    vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 2)), k0),
          vld1q_s8(reinterpret_cast<const int8_t*>(p1 + 18)), k1);
      const int32x4_t a2 = vdotq_s32(
          vdotq_s32(vdupq_n_s32(0),
                    vld1q_s8(reinterpret_cast<const int8_t*>(p2 + 2)), k0),
          vld1q_s8(reinterpret_cast<const int8_t*>(p2 + 18)), k1);
      const int32x4_t a3 = vdotq_s32(
          vdotq_s32(vdupq_n_s32(0),
                    vld1q_s8(reinterpret_cast<const int8_t*>(p3 + 2)), k0),
          vld1q_s8(reinterpret_cast<const int8_t*>(p3 + 18)), k1);
      const int32x4_t sums = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
      const float qd[4] = {LoadFp16(p0), LoadFp16(p1), LoadFp16(p2),
                           LoadFp16(p3)};
      s = vfmaq_f32(s, vmulq_n_f32(vld1q_f32(qd), kd), vcvtq_f32_s32(sums));
    }
    vst1q_f32(out_dots, s);
    return;
  }
  for (int g = 0; g < group; ++g) out_dots[g] = 0.0f;
  for (int64_t b = 0; b < nblocks; ++b) {
    const uint8_t* kp = k_q8 + b * kQ8_0Bytes;
    const float kd = LoadFp16(kp);
    const int8x16_t k0 = vld1q_s8(reinterpret_cast<const int8_t*>(kp + 2));
    const int8x16_t k1 = vld1q_s8(reinterpret_cast<const int8_t*>(kp + 18));
    for (int g = 0; g < group; ++g) {
      const uint8_t* pg = q_ptrs[g] + b * kQ8_0Bytes;
      const int32x4_t ag = vdotq_s32(
          vdotq_s32(vdupq_n_s32(0),
                    vld1q_s8(reinterpret_cast<const int8_t*>(pg + 2)), k0),
          vld1q_s8(reinterpret_cast<const int8_t*>(pg + 18)), k1);
      out_dots[g] += LoadFp16(pg) * kd * float(vaddvq_s32(ag));
    }
  }
}

void AccumQ8_0_F32(float weight, const uint8_t* v_q8, int64_t nblocks,
                   float* out) {
  for (int64_t b = 0; b < nblocks; ++b) {
    const uint8_t* vp = v_q8 + b * kQ8_0Bytes;
    const float32x4_t vw = vdupq_n_f32(weight * LoadFp16(vp));
    const int8_t* q = reinterpret_cast<const int8_t*>(vp + 2);
    float* o = out + b * kQ8_0Block;
    for (int j = 0; j < 2; ++j) {
      const int8x16_t qv = vld1q_s8(q + j * 16);
      const int16x8_t lo16 = vmovl_s8(vget_low_s8(qv));
      const int16x8_t hi16 = vmovl_s8(vget_high_s8(qv));
      float* oj = o + j * 16;
      vst1q_f32(oj + 0,
                vfmaq_f32(vld1q_f32(oj + 0),
                          vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vw));
      vst1q_f32(oj + 4,
                vfmaq_f32(vld1q_f32(oj + 4),
                          vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vw));
      vst1q_f32(oj + 8,
                vfmaq_f32(vld1q_f32(oj + 8),
                          vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vw));
      vst1q_f32(oj + 12,
                vfmaq_f32(vld1q_f32(oj + 12),
                          vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vw));
    }
  }
}

void AccumQ8_0_F32_Group(const float* weights, int group, const uint8_t* v_q8,
                         int64_t nblocks, float* const* out_ptrs) {
  for (int64_t b = 0; b < nblocks; ++b) {
    const uint8_t* vp = v_q8 + b * kQ8_0Bytes;
    const float vd = LoadFp16(vp);
    const int8_t* q = reinterpret_cast<const int8_t*>(vp + 2);
    const int64_t off = b * kQ8_0Block;
    for (int j = 0; j < 2; ++j) {
      const int8x16_t qv = vld1q_s8(q + j * 16);
      const int16x8_t lo16 = vmovl_s8(vget_low_s8(qv));
      const int16x8_t hi16 = vmovl_s8(vget_high_s8(qv));
      const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
      const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
      const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
      const float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
      for (int g = 0; g < group; ++g) {
        const float32x4_t vw = vdupq_n_f32(weights[g] * vd);
        float* oj = out_ptrs[g] + off + j * 16;
        vst1q_f32(oj + 0, vfmaq_f32(vld1q_f32(oj + 0), f0, vw));
        vst1q_f32(oj + 4, vfmaq_f32(vld1q_f32(oj + 4), f1, vw));
        vst1q_f32(oj + 8, vfmaq_f32(vld1q_f32(oj + 8), f2, vw));
        vst1q_f32(oj + 12, vfmaq_f32(vld1q_f32(oj + 12), f3, vw));
      }
    }
  }
}

void DotF16_F32_Group(const float* const* q_ptrs, int group, const uint16_t* k,
                      int64_t cols, float* out_dots) {
  for (int g = 0; g < group; ++g) out_dots[g] = 0.0f;
  int64_t i = 0;
  for (; i + 8 <= cols; i += 8) {
    const float16x8_t kh = vld1q_f16(reinterpret_cast<const float16_t*>(k + i));
    const float32x4_t k0 = vcvt_f32_f16(vget_low_f16(kh));
    const float32x4_t k1 = vcvt_f32_f16(vget_high_f16(kh));
    for (int g = 0; g < group; ++g) {
      const float* q = q_ptrs[g] + i;
      const float32x4_t s =
          vfmaq_f32(vmulq_f32(vld1q_f32(q), k0), vld1q_f32(q + 4), k1);
      out_dots[g] += vaddvq_f32(s);
    }
  }
  for (; i < cols; ++i) {
    float16_t h;
    std::memcpy(&h, k + i, sizeof(h));
    const float kv = float(h);
    for (int g = 0; g < group; ++g) out_dots[g] += q_ptrs[g][i] * kv;
  }
}

void AccumF16_F32_Group(const float* weights, int group, const uint16_t* v,
                        int64_t cols, float* const* out_ptrs) {
  int64_t i = 0;
  for (; i + 8 <= cols; i += 8) {
    const float16x8_t vh = vld1q_f16(reinterpret_cast<const float16_t*>(v + i));
    const float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vh));
    const float32x4_t v1 = vcvt_f32_f16(vget_high_f16(vh));
    for (int g = 0; g < group; ++g) {
      const float32x4_t vw = vdupq_n_f32(weights[g]);
      float* o = out_ptrs[g] + i;
      vst1q_f32(o + 0, vfmaq_f32(vld1q_f32(o + 0), v0, vw));
      vst1q_f32(o + 4, vfmaq_f32(vld1q_f32(o + 4), v1, vw));
    }
  }
  for (; i < cols; ++i) {
    float16_t h;
    std::memcpy(&h, v + i, sizeof(h));
    const float vv = float(h);
    for (int g = 0; g < group; ++g) out_ptrs[g][i] += weights[g] * vv;
  }
}

void AccumF16_F32(float weight, const uint16_t* v, int64_t cols, float* out) {
  const float32x4_t vw = vdupq_n_f32(weight);
  int64_t i = 0;
  for (; i + 8 <= cols; i += 8) {
    const float16x8_t vh = vld1q_f16(reinterpret_cast<const float16_t*>(v + i));
    vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i),
                                 vcvt_f32_f16(vget_low_f16(vh)), vw));
    vst1q_f32(out + i + 4, vfmaq_f32(vld1q_f32(out + i + 4),
                                     vcvt_f32_f16(vget_high_f16(vh)), vw));
  }
  for (; i < cols; ++i) {
    float16_t h;
    std::memcpy(&h, v + i, sizeof(h));
    out[i] += weight * float(h);
  }
}

void DeltaNetStepF32(float* S, const float* qn, const float* kn, const float* v,
                     float g, float bt, int64_t kd, int64_t vd, float* delta,
                     float* oh) {
  const float32x4_t vg = vdupq_n_f32(g);
  for (int64_t j = 0; j < vd; ++j) delta[j] = v[j];
  // Fuse decay + delta projection into ONE pass over S (halves L2/RAM
  // traffic!).
  for (int64_t i = 0; i < kd; ++i) {
    const float32x4_t vki = vdupq_n_f32(kn[i]);
    float* Si = S + i * vd;
    int64_t j = 0;
    for (; j + 4 <= vd; j += 4) {
      const float32x4_t sv = vmulq_f32(vld1q_f32(Si + j), vg);
      vst1q_f32(Si + j, sv);
      vst1q_f32(delta + j, vfmsq_f32(vld1q_f32(delta + j), sv, vki));
    }
    for (; j < vd; ++j) {
      Si[j] *= g;
      delta[j] -= Si[j] * kn[i];
    }
  }
  const float32x4_t vbt = vdupq_n_f32(bt);
  int64_t j = 0;
  for (; j + 4 <= vd; j += 4) {
    vst1q_f32(delta + j, vmulq_f32(vld1q_f32(delta + j), vbt));
    vst1q_f32(oh + j, vdupq_n_f32(0.0f));
  }
  for (; j < vd; ++j) {
    delta[j] *= bt;
    oh[j] = 0.0f;
  }
  // Fuse rank-1 update + output dot into ONE pass over S!
  for (int64_t i = 0; i < kd; ++i) {
    const float32x4_t vki = vdupq_n_f32(kn[i]);
    const float32x4_t vqi = vdupq_n_f32(qn[i]);
    float* Si = S + i * vd;
    j = 0;
    for (; j + 4 <= vd; j += 4) {
      const float32x4_t sv =
          vfmaq_f32(vld1q_f32(Si + j), vki, vld1q_f32(delta + j));
      vst1q_f32(Si + j, sv);
      vst1q_f32(oh + j, vfmaq_f32(vld1q_f32(oh + j), sv, vqi));
    }
    for (; j < vd; ++j) {
      Si[j] += kn[i] * delta[j];
      oh[j] += Si[j] * qn[i];
    }
  }
}

namespace {

// Branchless NEON exp(x) via range reduction 2^(k + f) and degree-5 minimax
// polynomial on [-0.5, 0.5]; max relative error < 1e-6.
inline float32x4_t FastExpF32x4(float32x4_t x) {
  x = vmaxq_f32(x, vdupq_n_f32(-87.33654475f));
  x = vminq_f32(x, vdupq_n_f32(88.72283936f));
  const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
  const float32x4_t ln2 = vdupq_n_f32(0.69314718055994531f);
  const float32x4_t kf = vrndnq_f32(vmulq_f32(x, log2e));
  const float32x4_t r =
      vfmsq_f32(x, kf, ln2);  // x - k * ln(2) in [-ln2/2, ln2/2]
  const int32x4_t k = vcvtq_s32_f32(kf);
  // Horner evaluation of exp(r) on [-0.347, 0.347]
  float32x4_t p = vdupq_n_f32(1.3888889e-3f);       // 1/720
  p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);  // 1/120
  p = vfmaq_f32(vdupq_n_f32(4.1666667e-2f), p, r);  // 1/24
  p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);  // 1/6
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);           // 1/2
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);           // 1
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);           // 1
  const int32x4_t pow2k = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(pow2k));
}

inline float32x4_t FastSigmoidF32x4(float32x4_t x) {
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t d = vaddq_f32(one, FastExpF32x4(vnegq_f32(x)));
  float32x4_t inv = vrecpeq_f32(d);
  inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
  inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
  return inv;
}

template <int kNt>
__attribute__((noinline)) void GemmQ4K4xNLoop(const RepackedQ4K4* strip,
                                              const BlockQ8K* x,
                                              int64_t x_stride, int64_t nblocks,
                                              float* out, int64_t out_stride,
                                              bool add) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  float sumf[4][kNt] = {};
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) __builtin_prefetch(strip + b + 2, 0, 0);
    const RepackedQ4K4& blk = strip[b];
    // m-outer keeps live NEON regs <= 20 even at kNt=8 (zero stack spills!),
    // while each unpacked weight vector feeds all kNt tokens from L1d cache.
    for (int m = 0; m < 4; ++m) {
      int32x4_t acc_sc[kNt];
      int32_t acc_m[kNt] = {};
      for (int t = 0; t < kNt; ++t) acc_sc[t] = vdupq_n_s32(0);
      for (int pair = 0; pair < 4; ++pair) {
        const int qoff = pair * 64;
        const int boff = pair * 4;
        const uint8x16_t w0 = vld1q_u8(blk.q[pair][0][m]);
        const uint8x16_t w1 = vld1q_u8(blk.q[pair][1][m]);
        const int8x16_t wl0 = vreinterpretq_s8_u8(vandq_u8(w0, mask4));
        const int8x16_t wl1 = vreinterpretq_s8_u8(vandq_u8(w1, mask4));
        const int8x16_t wh0 = vreinterpretq_s8_u8(vshrq_n_u8(w0, 4));
        const int8x16_t wh1 = vreinterpretq_s8_u8(vshrq_n_u8(w1, 4));
        const int32_t sc0 = int32_t(blk.sc[m][pair * 2]);
        const int32_t sc1 = int32_t(blk.sc[m][pair * 2 + 1]);
        const int32_t mn0 = int32_t(blk.mn[m][pair * 2]);
        const int32_t mn1 = int32_t(blk.mn[m][pair * 2 + 1]);
        for (int t = 0; t < kNt; ++t) {
          const BlockQ8K& xt = x[t * x_stride + b];
          const int8_t* qs = xt.qs + qoff;
          int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), wl0, vld1q_s8(qs + 0));
          d0 = vdotq_s32(d0, wl1, vld1q_s8(qs + 16));
          int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), wh0, vld1q_s8(qs + 32));
          d1 = vdotq_s32(d1, wh1, vld1q_s8(qs + 48));
          acc_sc[t] = vmlaq_n_s32(acc_sc[t], d0, sc0);
          acc_sc[t] = vmlaq_n_s32(acc_sc[t], d1, sc1);
          acc_m[t] +=
              mn0 *
                  (int32_t(xt.bsums[boff + 0]) + int32_t(xt.bsums[boff + 1])) +
              mn1 * (int32_t(xt.bsums[boff + 2]) + int32_t(xt.bsums[boff + 3]));
        }
      }
      const float dm = blk.d[m];
      const float dmm = blk.dmin[m];
      for (int t = 0; t < kNt; ++t) {
        sumf[m][t] +=
            x[t * x_stride + b].d *
            (dm * float(vaddvq_s32(acc_sc[t])) - dmm * float(acc_m[t]));
      }
    }
  }
  for (int t = 0; t < kNt; ++t) {
    float* dst = out + t * out_stride;
    if (add) {
      dst[0] += sumf[0][t];
      dst[1] += sumf[1][t];
      dst[2] += sumf[2][t];
      dst[3] += sumf[3][t];
    } else {
      dst[0] = sumf[0][t];
      dst[1] = sumf[1][t];
      dst[2] = sumf[2][t];
      dst[3] = sumf[3][t];
    }
  }
}

template <int kNt>
__attribute__((noinline)) void GemmQ5K4xNLoop(const RepackedQ5K4* strip,
                                              const BlockQ8K* x,
                                              int64_t x_stride, int64_t nblocks,
                                              float* out, int64_t out_stride,
                                              bool add) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t vbit4 = vdupq_n_u8(0x10);
  float sumf[4][kNt] = {};
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) __builtin_prefetch(strip + b + 2, 0, 0);
    const RepackedQ5K4& blk = strip[b];
    for (int m = 0; m < 4; ++m) {
      uint8x16_t qh0 = vld1q_u8(blk.qh[m]);
      uint8x16_t qh1 = vld1q_u8(blk.qh[m] + 16);
      int32x4_t acc_sc[kNt];
      int32_t acc_m[kNt] = {};
      for (int t = 0; t < kNt; ++t) acc_sc[t] = vdupq_n_s32(0);
      for (int pair = 0; pair < 4; ++pair) {
        const int qoff = pair * 64;
        const int boff = pair * 4;
        const uint8x16_t w0 = vld1q_u8(blk.q[pair][0][m]);
        const uint8x16_t w1 = vld1q_u8(blk.q[pair][1][m]);
        const int8x16_t wl0 = vreinterpretq_s8_u8(
            vorrq_u8(vandq_u8(w0, mask4), vandq_u8(vshlq_n_u8(qh0, 4), vbit4)));
        const int8x16_t wl1 = vreinterpretq_s8_u8(
            vorrq_u8(vandq_u8(w1, mask4), vandq_u8(vshlq_n_u8(qh1, 4), vbit4)));
        const int8x16_t wh0 = vreinterpretq_s8_u8(
            vorrq_u8(vshrq_n_u8(w0, 4), vandq_u8(vshlq_n_u8(qh0, 3), vbit4)));
        const int8x16_t wh1 = vreinterpretq_s8_u8(
            vorrq_u8(vshrq_n_u8(w1, 4), vandq_u8(vshlq_n_u8(qh1, 3), vbit4)));
        qh0 = vshrq_n_u8(qh0, 2);
        qh1 = vshrq_n_u8(qh1, 2);
        const int32_t sc0 = int32_t(blk.sc[m][pair * 2]);
        const int32_t sc1 = int32_t(blk.sc[m][pair * 2 + 1]);
        const int32_t mn0 = int32_t(blk.mn[m][pair * 2]);
        const int32_t mn1 = int32_t(blk.mn[m][pair * 2 + 1]);
        for (int t = 0; t < kNt; ++t) {
          const BlockQ8K& xt = x[t * x_stride + b];
          const int8_t* qs = xt.qs + qoff;
          int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), wl0, vld1q_s8(qs + 0));
          d0 = vdotq_s32(d0, wl1, vld1q_s8(qs + 16));
          int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), wh0, vld1q_s8(qs + 32));
          d1 = vdotq_s32(d1, wh1, vld1q_s8(qs + 48));
          acc_sc[t] = vmlaq_n_s32(acc_sc[t], d0, sc0);
          acc_sc[t] = vmlaq_n_s32(acc_sc[t], d1, sc1);
          acc_m[t] +=
              mn0 *
                  (int32_t(xt.bsums[boff + 0]) + int32_t(xt.bsums[boff + 1])) +
              mn1 * (int32_t(xt.bsums[boff + 2]) + int32_t(xt.bsums[boff + 3]));
        }
      }
      const float dm = blk.d[m];
      const float dmm = blk.dmin[m];
      for (int t = 0; t < kNt; ++t) {
        sumf[m][t] +=
            x[t * x_stride + b].d *
            (dm * float(vaddvq_s32(acc_sc[t])) - dmm * float(acc_m[t]));
      }
    }
  }
  for (int t = 0; t < kNt; ++t) {
    float* dst = out + t * out_stride;
    if (add) {
      dst[0] += sumf[0][t];
      dst[1] += sumf[1][t];
      dst[2] += sumf[2][t];
      dst[3] += sumf[3][t];
    } else {
      dst[0] = sumf[0][t];
      dst[1] = sumf[1][t];
      dst[2] = sumf[2][t];
      dst[3] = sumf[3][t];
    }
  }
}

template <int kNt>
__attribute__((noinline)) void GemmQ6K4xNLoop(const RepackedQ6K4* strip,
                                              const BlockQ8K* x,
                                              int64_t x_stride, int64_t nblocks,
                                              float* out, int64_t out_stride,
                                              bool add) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int8x16_t bias32 = vdupq_n_s8(-32);
  float sumf[4][kNt] = {};
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) __builtin_prefetch(strip + b + 2, 0, 0);
    const RepackedQ6K4& blk = strip[b];
    for (int m = 0; m < 4; ++m) {
      int32x4_t acc_v[kNt];
      for (int t = 0; t < kNt; ++t) acc_v[t] = vdupq_n_s32(0);
      for (int half = 0; half < 2; ++half) {
        const int xbase = half * 128;
        const int sco = half * 8;
        for (int s = 0; s < 2; ++s) {
          const int l = s * 16;
          const uint8x16_t a0 = vld1q_u8(blk.ql[half][m] + l);
          const uint8x16_t a1 = vld1q_u8(blk.ql[half][m] + l + 32);
          const uint8x16_t hv = vld1q_u8(blk.qh[half][m] + l);
          const int8x16_t q1 = vaddq_s8(
              vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a0, mask4),
                                           vshlq_n_u8(vandq_u8(hv, mask2), 4))),
              bias32);
          const int8x16_t q2 =
              vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(
                           vandq_u8(a1, mask4),
                           vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 2), mask2), 4))),
                       bias32);
          const int8x16_t q3 =
              vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(
                           vshrq_n_u8(a0, 4),
                           vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 4), mask2), 4))),
                       bias32);
          const int8x16_t q4 = vaddq_s8(
              vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a1, 4),
                                           vshlq_n_u8(vshrq_n_u8(hv, 6), 4))),
              bias32);
          const int32_t s0 = int32_t(blk.sc[m][sco + s + 0]);
          const int32_t s1 = int32_t(blk.sc[m][sco + s + 2]);
          const int32_t s2 = int32_t(blk.sc[m][sco + s + 4]);
          const int32_t s3 = int32_t(blk.sc[m][sco + s + 6]);
          for (int t = 0; t < kNt; ++t) {
            const int8_t* q8 = x[t * x_stride + b].qs + xbase + l;
            int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(q8 + 0));
            acc_v[t] = vmlaq_n_s32(acc_v[t], d0, s0);
            int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(q8 + 32));
            acc_v[t] = vmlaq_n_s32(acc_v[t], d1, s1);
            int32x4_t d2 = vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(q8 + 64));
            acc_v[t] = vmlaq_n_s32(acc_v[t], d2, s2);
            int32x4_t d3 = vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(q8 + 96));
            acc_v[t] = vmlaq_n_s32(acc_v[t], d3, s3);
          }
        }
      }
      const float dm = blk.d[m];
      for (int t = 0; t < kNt; ++t) {
        sumf[m][t] += x[t * x_stride + b].d * dm * float(vaddvq_s32(acc_v[t]));
      }
    }
  }
  for (int t = 0; t < kNt; ++t) {
    float* dst = out + t * out_stride;
    if (add) {
      dst[0] += sumf[0][t];
      dst[1] += sumf[1][t];
      dst[2] += sumf[2][t];
      dst[3] += sumf[3][t];
    } else {
      dst[0] = sumf[0][t];
      dst[1] = sumf[1][t];
      dst[2] = sumf[2][t];
      dst[3] = sumf[3][t];
    }
  }
}

}  // namespace

void SiluMulF32(float* g, const float* u, int64_t n) {
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const float32x4_t gv = vld1q_f32(g + i);
    const float32x4_t uv = vld1q_f32(u + i);
    vst1q_f32(g + i, vmulq_f32(vmulq_f32(gv, FastSigmoidF32x4(gv)), uv));
  }
  for (; i < n; ++i) {
    g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
  }
}

void MulSiluF32(float* y, const float* z, int64_t n) {
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const float32x4_t yv = vld1q_f32(y + i);
    const float32x4_t zv = vld1q_f32(z + i);
    vst1q_f32(y + i, vmulq_f32(yv, vmulq_f32(zv, FastSigmoidF32x4(zv))));
  }
  for (; i < n; ++i) {
    y[i] *= z[i] / (1.0f + std::exp(-z[i]));
  }
}

void SigmoidMulF32(float* y, const float* gate, int64_t n) {
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(y + i, vmulq_f32(vld1q_f32(y + i),
                               FastSigmoidF32x4(vld1q_f32(gate + i))));
  }
  for (; i < n; ++i) {
    y[i] *= 1.0f / (1.0f + std::exp(-gate[i]));
  }
}

void CausalConvSiluRowMajorF32(const float* x, const float* kernel,
                               const float* state, int64_t n, int64_t ch,
                               int64_t k, float* out) {
  // Note: kernel is [ch, k] (tap 0 = oldest). For k=4 (Qwen3.5), all 4 taps
  // across a row stream contiguously across ch with NEON!
  for (int64_t r = 0; r < n; ++r) {
    const float* t0 = (r - k + 1 < 0) ? state + (k - 1 + r - k + 1) * ch
                                      : x + (r - k + 1) * ch;
    const float* t1 = (r - k + 2 < 0) ? state + (k - 1 + r - k + 2) * ch
                                      : x + (r - k + 2) * ch;
    const float* t2 = (r - k + 3 < 0) ? state + (k - 1 + r - k + 3) * ch
                                      : x + (r - k + 3) * ch;
    const float* t3 = (r - k + 4 < 0) ? state + (k - 1 + r - k + 4) * ch
                                      : x + (r - k + 4) * ch;
    float* dst = out + r * ch;
    if (k == 4) {
      int64_t c = 0;
      for (; c + 4 <= ch; c += 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        const float k0[4] = {kernel[(c + 0) * 4 + 0], kernel[(c + 1) * 4 + 0],
                             kernel[(c + 2) * 4 + 0], kernel[(c + 3) * 4 + 0]};
        const float k1[4] = {kernel[(c + 0) * 4 + 1], kernel[(c + 1) * 4 + 1],
                             kernel[(c + 2) * 4 + 1], kernel[(c + 3) * 4 + 1]};
        const float k2[4] = {kernel[(c + 0) * 4 + 2], kernel[(c + 1) * 4 + 2],
                             kernel[(c + 2) * 4 + 2], kernel[(c + 3) * 4 + 2]};
        const float k3[4] = {kernel[(c + 0) * 4 + 3], kernel[(c + 1) * 4 + 3],
                             kernel[(c + 2) * 4 + 3], kernel[(c + 3) * 4 + 3]};
        acc = vfmaq_f32(acc, vld1q_f32(t0 + c), vld1q_f32(k0));
        acc = vfmaq_f32(acc, vld1q_f32(t1 + c), vld1q_f32(k1));
        acc = vfmaq_f32(acc, vld1q_f32(t2 + c), vld1q_f32(k2));
        acc = vfmaq_f32(acc, vld1q_f32(t3 + c), vld1q_f32(k3));
        vst1q_f32(dst + c, vmulq_f32(acc, FastSigmoidF32x4(acc)));
      }
      for (; c < ch; ++c) {
        const float sum = kernel[c * 4 + 0] * t0[c] +
                          kernel[c * 4 + 1] * t1[c] +
                          kernel[c * 4 + 2] * t2[c] + kernel[c * 4 + 3] * t3[c];
        dst[c] = sum / (1.0f + std::exp(-sum));
      }
    } else {
      for (int64_t c = 0; c < ch; ++c) {
        float sum = 0.0f;
        for (int64_t j = 0; j < k; ++j) {
          const int64_t sr = r - k + 1 + j;
          const float v =
              sr < 0 ? state[(k - 1 + sr) * ch + c] : x[sr * ch + c];
          sum += kernel[c * k + j] * v;
        }
        dst[c] = sum / (1.0f + std::exp(-sum));
      }
    }
  }
}

void SoftmaxRowF32(float* scores, int64_t len, float max_s) {
  const float32x4_t vmax = vdupq_n_f32(max_s);
  float32x4_t vsum = vdupq_n_f32(0.0f);
  int64_t i = 0;
  for (; i + 4 <= len; i += 4) {
    const float32x4_t e = FastExpF32x4(vsubq_f32(vld1q_f32(scores + i), vmax));
    vst1q_f32(scores + i, e);
    vsum = vaddq_f32(vsum, e);
  }
  float sum = vaddvq_f32(vsum);
  for (; i < len; ++i) {
    const float e = std::exp(scores[i] - max_s);
    scores[i] = e;
    sum += e;
  }
  const float inv = 1.0f / sum;
  const float32x4_t vinv = vdupq_n_f32(inv);
  i = 0;
  for (; i + 4 <= len; i += 4) {
    vst1q_f32(scores + i, vmulq_f32(vld1q_f32(scores + i), vinv));
  }
  for (; i < len; ++i) scores[i] *= inv;
}

void PackQ8KPanel4(const BlockQ8K* src, int64_t x_stride, int64_t nblocks,
                   int nt, BlockQ8K* dst) {
  for (int64_t b = 0; b < nblocks; ++b) {
    BlockQ8K* panel = dst + b * 4;
    for (int t = 0; t < nt; ++t) {
      panel[t] = src[t * x_stride + b];
    }
    for (int t = nt; t < 4; ++t) {
      std::memset(panel + t, 0, sizeof(BlockQ8K));
    }
  }
}

__attribute__((noinline)) void GemmQ4K4x4Packed(const RepackedQ4K4* strip,
                                                const BlockQ8K* x_packed,
                                                int64_t nblocks, int valid_nt,
                                                float* out, int64_t out_stride,
                                                bool add) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  float32x4_t sumf[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                         vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      const uint8_t* pf = reinterpret_cast<const uint8_t*>(strip + b + 2);
      __builtin_prefetch(pf + 0, 0, 0);
      __builtin_prefetch(pf + 128, 0, 0);
      __builtin_prefetch(pf + 256, 0, 0);
      __builtin_prefetch(pf + 384, 0, 0);
      __builtin_prefetch(pf + 512, 0, 0);
    }
    const RepackedQ4K4& blk = strip[b];
    const BlockQ8K* xb = x_packed + b * 4;
    float32x4_t sub[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                          vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
    for (int pair = 0; pair < 4; ++pair) {
      const int qoff = pair * 64;
      // Lo half (sb = 2 * pair): load 4 tokens ONCE, stream m = 0..3.
      {
        const int8x16_t x0a = vld1q_s8(xb[0].qs + qoff + 0);
        const int8x16_t x0b = vld1q_s8(xb[0].qs + qoff + 16);
        const int8x16_t x1a = vld1q_s8(xb[1].qs + qoff + 0);
        const int8x16_t x1b = vld1q_s8(xb[1].qs + qoff + 16);
        const int8x16_t x2a = vld1q_s8(xb[2].qs + qoff + 0);
        const int8x16_t x2b = vld1q_s8(xb[2].qs + qoff + 16);
        const int8x16_t x3a = vld1q_s8(xb[3].qs + qoff + 0);
        const int8x16_t x3b = vld1q_s8(xb[3].qs + qoff + 16);
        for (int m = 0; m < 4; ++m) {
          const int8x16_t wl0 =
              vreinterpretq_s8_u8(vandq_u8(vld1q_u8(blk.q[pair][0][m]), mask4));
          const int8x16_t wl1 =
              vreinterpretq_s8_u8(vandq_u8(vld1q_u8(blk.q[pair][1][m]), mask4));
          const int32x4_t d0 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl0, x0a), wl1, x0b);
          const int32x4_t d1 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl0, x1a), wl1, x1b);
          const int32x4_t d2 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl0, x2a), wl1, x2b);
          const int32x4_t d3 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl0, x3a), wl1, x3b);
          const int32x4_t s4 =
              vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
          sub[m] = vfmaq_n_f32(sub[m], vcvtq_f32_s32(s4),
                               float(blk.sc[m][pair * 2]));
        }
      }
      // Hi half (sb = 2 * pair + 1): load 4 tokens ONCE, stream m = 0..3.
      {
        const int8x16_t x0a = vld1q_s8(xb[0].qs + qoff + 32);
        const int8x16_t x0b = vld1q_s8(xb[0].qs + qoff + 48);
        const int8x16_t x1a = vld1q_s8(xb[1].qs + qoff + 32);
        const int8x16_t x1b = vld1q_s8(xb[1].qs + qoff + 48);
        const int8x16_t x2a = vld1q_s8(xb[2].qs + qoff + 32);
        const int8x16_t x2b = vld1q_s8(xb[2].qs + qoff + 48);
        const int8x16_t x3a = vld1q_s8(xb[3].qs + qoff + 32);
        const int8x16_t x3b = vld1q_s8(xb[3].qs + qoff + 48);
        for (int m = 0; m < 4; ++m) {
          const int8x16_t wh0 =
              vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(blk.q[pair][0][m]), 4));
          const int8x16_t wh1 =
              vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(blk.q[pair][1][m]), 4));
          const int32x4_t d0 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), wh0, x0a), wh1, x0b);
          const int32x4_t d1 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), wh0, x1a), wh1, x1b);
          const int32x4_t d2 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), wh0, x2a), wh1, x2b);
          const int32x4_t d3 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), wh0, x3a), wh1, x3b);
          const int32x4_t s4 =
              vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
          sub[m] = vfmaq_n_f32(sub[m], vcvtq_f32_s32(s4),
                               float(blk.sc[m][pair * 2 + 1]));
        }
      }
    }
    const float xd_arr[4] = {xb[0].d, xb[1].d, xb[2].d, xb[3].d};
    const float32x4_t xd = vld1q_f32(xd_arr);
    const int16x8_t bp0 =
        vpaddq_s16(vld1q_s16(xb[0].bsums), vld1q_s16(xb[0].bsums + 8));
    const int16x8_t bp1 =
        vpaddq_s16(vld1q_s16(xb[1].bsums), vld1q_s16(xb[1].bsums + 8));
    const int16x8_t bp2 =
        vpaddq_s16(vld1q_s16(xb[2].bsums), vld1q_s16(xb[2].bsums + 8));
    const int16x8_t bp3 =
        vpaddq_s16(vld1q_s16(xb[3].bsums), vld1q_s16(xb[3].bsums + 8));
    for (int m = 0; m < 4; ++m) {
      const int16x8_t mn = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(blk.mn[m])));
      const int16x4_t mlo = vget_low_s16(mn);
      const int16x4_t mhi = vget_high_s16(mn);
      const int32x4_t m0 =
          vmlal_s16(vmull_s16(vget_low_s16(bp0), mlo), vget_high_s16(bp0), mhi);
      const int32x4_t m1 =
          vmlal_s16(vmull_s16(vget_low_s16(bp1), mlo), vget_high_s16(bp1), mhi);
      const int32x4_t m2 =
          vmlal_s16(vmull_s16(vget_low_s16(bp2), mlo), vget_high_s16(bp2), mhi);
      const int32x4_t m3 =
          vmlal_s16(vmull_s16(vget_low_s16(bp3), mlo), vget_high_s16(bp3), mhi);
      const int32x4_t am4 = vpaddq_s32(vpaddq_s32(m0, m1), vpaddq_s32(m2, m3));
      const float32x4_t term = vfmsq_n_f32(vmulq_n_f32(sub[m], blk.d[m]),
                                           vcvtq_f32_s32(am4), blk.dmin[m]);
      sumf[m] = vfmaq_f32(sumf[m], xd, term);
    }
  }
  float res[4][4];
  for (int m = 0; m < 4; ++m) vst1q_f32(res[m], sumf[m]);
  for (int t = 0; t < valid_nt; ++t) {
    float* dst = out + t * out_stride;
    if (add) {
      dst[0] += res[0][t];
      dst[1] += res[1][t];
      dst[2] += res[2][t];
      dst[3] += res[3][t];
    } else {
      dst[0] = res[0][t];
      dst[1] = res[1][t];
      dst[2] = res[2][t];
      dst[3] = res[3][t];
    }
  }
}

namespace {

template <int kBit>
inline uint8x16_t ExtractQhBit4(uint8x16_t qh, uint8x16_t vbit4) {
  if constexpr (kBit < 4) {
    return vandq_u8(vshlq_n_u8(qh, 4 - kBit), vbit4);
  } else if constexpr (kBit == 4) {
    return vandq_u8(qh, vbit4);
  } else {
    return vandq_u8(vshrq_n_u8(qh, kBit - 4), vbit4);
  }
}

}  // namespace

__attribute__((noinline)) void GemmQ5K4x4Packed(const RepackedQ5K4* strip,
                                                const BlockQ8K* x_packed,
                                                int64_t nblocks, int valid_nt,
                                                float* out, int64_t out_stride,
                                                bool add) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t vbit4 = vdupq_n_u8(0x10);
  float32x4_t sumf[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                         vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      const uint8_t* pf = reinterpret_cast<const uint8_t*>(strip + b + 2);
      __builtin_prefetch(pf + 0, 0, 0);
      __builtin_prefetch(pf + 128, 0, 0);
      __builtin_prefetch(pf + 256, 0, 0);
      __builtin_prefetch(pf + 384, 0, 0);
      __builtin_prefetch(pf + 512, 0, 0);
      __builtin_prefetch(pf + 640, 0, 0);
    }
    const RepackedQ5K4& blk = strip[b];
    const BlockQ8K* xb = x_packed + b * 4;
    float32x4_t sub[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                          vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
    auto run_pair = [&](auto pair_tag) {
      constexpr int kPair = decltype(pair_tag)::value;
      constexpr int kQoff = kPair * 64;
      {
        constexpr int kXoff = kQoff;
        const int8x16_t x0a = vld1q_s8(xb[0].qs + kXoff + 0);
        const int8x16_t x0b = vld1q_s8(xb[0].qs + kXoff + 16);
        const int8x16_t x1a = vld1q_s8(xb[1].qs + kXoff + 0);
        const int8x16_t x1b = vld1q_s8(xb[1].qs + kXoff + 16);
        const int8x16_t x2a = vld1q_s8(xb[2].qs + kXoff + 0);
        const int8x16_t x2b = vld1q_s8(xb[2].qs + kXoff + 16);
        const int8x16_t x3a = vld1q_s8(xb[3].qs + kXoff + 0);
        const int8x16_t x3b = vld1q_s8(xb[3].qs + kXoff + 16);
        for (int m = 0; m < 4; ++m) {
          const uint8x16_t qh0 = vld1q_u8(blk.qh[m]);
          const uint8x16_t qh1 = vld1q_u8(blk.qh[m] + 16);
          const uint8x16_t w0 = vld1q_u8(blk.q[kPair][0][m]);
          const uint8x16_t w1 = vld1q_u8(blk.q[kPair][1][m]);
          const int8x16_t qw0 = vreinterpretq_s8_u8(vorrq_u8(
              vandq_u8(w0, mask4), ExtractQhBit4<kPair * 2>(qh0, vbit4)));
          const int8x16_t qw1 = vreinterpretq_s8_u8(vorrq_u8(
              vandq_u8(w1, mask4), ExtractQhBit4<kPair * 2>(qh1, vbit4)));
          const int32x4_t d0 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), qw0, x0a), qw1, x0b);
          const int32x4_t d1 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), qw0, x1a), qw1, x1b);
          const int32x4_t d2 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), qw0, x2a), qw1, x2b);
          const int32x4_t d3 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), qw0, x3a), qw1, x3b);
          const int32x4_t s4 =
              vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
          sub[m] = vfmaq_n_f32(sub[m], vcvtq_f32_s32(s4),
                               float(blk.sc[m][kPair * 2]));
        }
      }
      {
        constexpr int kXoff = kQoff + 32;
        const int8x16_t x0a = vld1q_s8(xb[0].qs + kXoff + 0);
        const int8x16_t x0b = vld1q_s8(xb[0].qs + kXoff + 16);
        const int8x16_t x1a = vld1q_s8(xb[1].qs + kXoff + 0);
        const int8x16_t x1b = vld1q_s8(xb[1].qs + kXoff + 16);
        const int8x16_t x2a = vld1q_s8(xb[2].qs + kXoff + 0);
        const int8x16_t x2b = vld1q_s8(xb[2].qs + kXoff + 16);
        const int8x16_t x3a = vld1q_s8(xb[3].qs + kXoff + 0);
        const int8x16_t x3b = vld1q_s8(xb[3].qs + kXoff + 16);
        for (int m = 0; m < 4; ++m) {
          const uint8x16_t qh0 = vld1q_u8(blk.qh[m]);
          const uint8x16_t qh1 = vld1q_u8(blk.qh[m] + 16);
          const uint8x16_t w0 = vld1q_u8(blk.q[kPair][0][m]);
          const uint8x16_t w1 = vld1q_u8(blk.q[kPair][1][m]);
          const int8x16_t qw0 = vreinterpretq_s8_u8(vorrq_u8(
              vshrq_n_u8(w0, 4), ExtractQhBit4<kPair * 2 + 1>(qh0, vbit4)));
          const int8x16_t qw1 = vreinterpretq_s8_u8(vorrq_u8(
              vshrq_n_u8(w1, 4), ExtractQhBit4<kPair * 2 + 1>(qh1, vbit4)));
          const int32x4_t d0 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), qw0, x0a), qw1, x0b);
          const int32x4_t d1 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), qw0, x1a), qw1, x1b);
          const int32x4_t d2 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), qw0, x2a), qw1, x2b);
          const int32x4_t d3 =
              vdotq_s32(vdotq_s32(vdupq_n_s32(0), qw0, x3a), qw1, x3b);
          const int32x4_t s4 =
              vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
          sub[m] = vfmaq_n_f32(sub[m], vcvtq_f32_s32(s4),
                               float(blk.sc[m][kPair * 2 + 1]));
        }
      }
    };
    run_pair(std::integral_constant<int, 0>{});
    run_pair(std::integral_constant<int, 1>{});
    run_pair(std::integral_constant<int, 2>{});
    run_pair(std::integral_constant<int, 3>{});
    const float xd_arr[4] = {xb[0].d, xb[1].d, xb[2].d, xb[3].d};
    const float32x4_t xd = vld1q_f32(xd_arr);
    const int16x8_t bp0 =
        vpaddq_s16(vld1q_s16(xb[0].bsums), vld1q_s16(xb[0].bsums + 8));
    const int16x8_t bp1 =
        vpaddq_s16(vld1q_s16(xb[1].bsums), vld1q_s16(xb[1].bsums + 8));
    const int16x8_t bp2 =
        vpaddq_s16(vld1q_s16(xb[2].bsums), vld1q_s16(xb[2].bsums + 8));
    const int16x8_t bp3 =
        vpaddq_s16(vld1q_s16(xb[3].bsums), vld1q_s16(xb[3].bsums + 8));
    for (int m = 0; m < 4; ++m) {
      const int16x8_t mn = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(blk.mn[m])));
      const int16x4_t mlo = vget_low_s16(mn);
      const int16x4_t mhi = vget_high_s16(mn);
      const int32x4_t m0 =
          vmlal_s16(vmull_s16(vget_low_s16(bp0), mlo), vget_high_s16(bp0), mhi);
      const int32x4_t m1 =
          vmlal_s16(vmull_s16(vget_low_s16(bp1), mlo), vget_high_s16(bp1), mhi);
      const int32x4_t m2 =
          vmlal_s16(vmull_s16(vget_low_s16(bp2), mlo), vget_high_s16(bp2), mhi);
      const int32x4_t m3 =
          vmlal_s16(vmull_s16(vget_low_s16(bp3), mlo), vget_high_s16(bp3), mhi);
      const int32x4_t am4 = vpaddq_s32(vpaddq_s32(m0, m1), vpaddq_s32(m2, m3));
      const float32x4_t term = vfmsq_n_f32(vmulq_n_f32(sub[m], blk.d[m]),
                                           vcvtq_f32_s32(am4), blk.dmin[m]);
      sumf[m] = vfmaq_f32(sumf[m], xd, term);
    }
  }
  float res[4][4];
  for (int m = 0; m < 4; ++m) vst1q_f32(res[m], sumf[m]);
  for (int t = 0; t < valid_nt; ++t) {
    float* dst = out + t * out_stride;
    if (add) {
      dst[0] += res[0][t];
      dst[1] += res[1][t];
      dst[2] += res[2][t];
      dst[3] += res[3][t];
    } else {
      dst[0] = res[0][t];
      dst[1] = res[1][t];
      dst[2] = res[2][t];
      dst[3] = res[3][t];
    }
  }
}

__attribute__((noinline)) void GemmQ6K4x4Packed(const RepackedQ6K4* strip,
                                                const BlockQ8K* x_packed,
                                                int64_t nblocks, int valid_nt,
                                                float* out, int64_t out_stride,
                                                bool add) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t mask30 = vdupq_n_u8(0x30);
  const int8x16_t bias32 = vdupq_n_s8(-32);
  float32x4_t sumf[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                         vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  for (int64_t b = 0; b < nblocks; ++b) {
    if (b + 2 < nblocks) {
      const uint8_t* pf = reinterpret_cast<const uint8_t*>(strip + b + 2);
      __builtin_prefetch(pf + 0, 0, 0);
      __builtin_prefetch(pf + 128, 0, 0);
      __builtin_prefetch(pf + 256, 0, 0);
      __builtin_prefetch(pf + 384, 0, 0);
      __builtin_prefetch(pf + 512, 0, 0);
      __builtin_prefetch(pf + 640, 0, 0);
      __builtin_prefetch(pf + 768, 0, 0);
    }
    const RepackedQ6K4& blk = strip[b];
    const BlockQ8K* xb = x_packed + b * 4;
    const float xd_arr[4] = {xb[0].d, xb[1].d, xb[2].d, xb[3].d};
    const float32x4_t xd = vld1q_f32(xd_arr);
    // m-outer keeps live NEON regs <= 20 (zero stack spills, zero MLA.4S)
    // while loading ql/qh once per (half, s) and reading L1d-hot x_packed.
    for (int m = 0; m < 4; ++m) {
      float32x4_t sub = vdupq_n_f32(0.0f);
      auto dot4_acc = [&](int8x16_t q, int xoff, float scale) {
        const int32x4_t d0 =
            vdotq_s32(vdupq_n_s32(0), q, vld1q_s8(xb[0].qs + xoff));
        const int32x4_t d1 =
            vdotq_s32(vdupq_n_s32(0), q, vld1q_s8(xb[1].qs + xoff));
        const int32x4_t d2 =
            vdotq_s32(vdupq_n_s32(0), q, vld1q_s8(xb[2].qs + xoff));
        const int32x4_t d3 =
            vdotq_s32(vdupq_n_s32(0), q, vld1q_s8(xb[3].qs + xoff));
        const int32x4_t s4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
        sub = vfmaq_n_f32(sub, vcvtq_f32_s32(s4), scale);
      };
      for (int half = 0; half < 2; ++half) {
        const int xbase = half * 128;
        const int sco = half * 8;
        for (int s = 0; s < 2; ++s) {
          const int l = s * 16;
          const uint8x16_t a0 = vld1q_u8(blk.ql[half][m] + l);
          const uint8x16_t a1 = vld1q_u8(blk.ql[half][m] + l + 32);
          const uint8x16_t hv = vld1q_u8(blk.qh[half][m] + l);
          const int8x16_t q1 = vaddq_s8(
              vreinterpretq_s8_u8(vorrq_u8(
                  vandq_u8(a0, mask4), vandq_u8(vshlq_n_u8(hv, 4), mask30))),
              bias32);
          dot4_acc(q1, xbase + l + 0, float(blk.sc[m][sco + s + 0]));
          const int8x16_t q2 = vaddq_s8(
              vreinterpretq_s8_u8(vorrq_u8(
                  vandq_u8(a1, mask4), vandq_u8(vshlq_n_u8(hv, 2), mask30))),
              bias32);
          dot4_acc(q2, xbase + l + 32, float(blk.sc[m][sco + s + 2]));
          const int8x16_t q3 =
              vaddq_s8(vreinterpretq_s8_u8(
                           vorrq_u8(vshrq_n_u8(a0, 4), vandq_u8(hv, mask30))),
                       bias32);
          dot4_acc(q3, xbase + l + 64, float(blk.sc[m][sco + s + 4]));
          const int8x16_t q4 = vaddq_s8(
              vreinterpretq_s8_u8(vorrq_u8(
                  vshrq_n_u8(a1, 4), vandq_u8(vshrq_n_u8(hv, 2), mask30))),
              bias32);
          dot4_acc(q4, xbase + l + 96, float(blk.sc[m][sco + s + 6]));
        }
      }
      sumf[m] = vfmaq_f32(sumf[m], xd, vmulq_n_f32(sub, blk.d[m]));
    }
  }
  float res[4][4];
  for (int m = 0; m < 4; ++m) vst1q_f32(res[m], sumf[m]);
  for (int t = 0; t < valid_nt; ++t) {
    float* dst = out + t * out_stride;
    if (add) {
      dst[0] += res[0][t];
      dst[1] += res[1][t];
      dst[2] += res[2][t];
      dst[3] += res[3][t];
    } else {
      dst[0] = res[0][t];
      dst[1] = res[1][t];
      dst[2] = res[2][t];
      dst[3] = res[3][t];
    }
  }
}

void GemmQ4KRepackedTile(const RepackedQ4K4* strip, const BlockQ8K* x,
                         int64_t x_stride, int64_t nblocks, int64_t nt,
                         float* out, int64_t out_stride, bool add) {
  int64_t t = 0;
  for (; t + 8 <= nt; t += 8) {
    GemmQ4K4xNLoop<8>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  }
  for (; t + 4 <= nt; t += 4) {
    GemmQ4K4xNLoop<4>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  }
  const int rem = int(nt - t);
  if (rem == 3) {
    GemmQ4K4xNLoop<3>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  } else if (rem == 2) {
    GemmQ4K4xNLoop<2>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  } else if (rem == 1) {
    float r4[4];
    MatvecQ4KRepacked4(strip, x + t * x_stride, nblocks, r4);
    float* dst = out + t * out_stride;
    if (add) {
      dst[0] += r4[0];
      dst[1] += r4[1];
      dst[2] += r4[2];
      dst[3] += r4[3];
    } else {
      dst[0] = r4[0];
      dst[1] = r4[1];
      dst[2] = r4[2];
      dst[3] = r4[3];
    }
  }
}

void GemmQ5KRepackedTile(const RepackedQ5K4* strip, const BlockQ8K* x,
                         int64_t x_stride, int64_t nblocks, int64_t nt,
                         float* out, int64_t out_stride, bool add) {
  int64_t t = 0;
  for (; t + 8 <= nt; t += 8) {
    GemmQ5K4xNLoop<8>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  }
  for (; t + 4 <= nt; t += 4) {
    GemmQ5K4xNLoop<4>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  }
  const int rem = int(nt - t);
  if (rem == 3) {
    GemmQ5K4xNLoop<3>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  } else if (rem == 2) {
    GemmQ5K4xNLoop<2>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  } else if (rem == 1) {
    float r4[4];
    MatvecQ5KRepacked4(strip, x + t * x_stride, nblocks, r4);
    float* dst = out + t * out_stride;
    if (add) {
      dst[0] += r4[0];
      dst[1] += r4[1];
      dst[2] += r4[2];
      dst[3] += r4[3];
    } else {
      dst[0] = r4[0];
      dst[1] = r4[1];
      dst[2] = r4[2];
      dst[3] = r4[3];
    }
  }
}

void GemmQ6KRepackedTile(const RepackedQ6K4* strip, const BlockQ8K* x,
                         int64_t x_stride, int64_t nblocks, int64_t nt,
                         float* out, int64_t out_stride, bool add) {
  int64_t t = 0;
  for (; t + 8 <= nt; t += 8) {
    GemmQ6K4xNLoop<8>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  }
  for (; t + 4 <= nt; t += 4) {
    GemmQ6K4xNLoop<4>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  }
  const int rem = int(nt - t);
  if (rem == 3) {
    GemmQ6K4xNLoop<3>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  } else if (rem == 2) {
    GemmQ6K4xNLoop<2>(strip, x + t * x_stride, x_stride, nblocks,
                      out + t * out_stride, out_stride, add);
  } else if (rem == 1) {
    float r4[4];
    MatvecQ6KRepacked4(strip, x + t * x_stride, nblocks, r4);
    float* dst = out + t * out_stride;
    if (add) {
      dst[0] += r4[0];
      dst[1] += r4[1];
      dst[2] += r4[2];
      dst[3] += r4[3];
    } else {
      dst[0] = r4[0];
      dst[1] = r4[1];
      dst[2] = r4[2];
      dst[3] = r4[3];
    }
  }
}

}  // namespace odana::cpu::arm64
#endif
