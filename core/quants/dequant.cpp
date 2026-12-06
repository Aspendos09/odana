// Row dequantization (see dequant.h). Formulas follow llama.cpp
// ggml-quants.c dequantize_row_q8_0 / _q4_K / _q5_K / _q6_K line by line.

#include "quants/dequant.h"

#include "base/bytes.h"
#include "gguf/ggml_types.h"
#include "quants/iq_grids.h"

namespace odana::quants {
namespace {

using gguf::GgmlType;

constexpr int kQK = 256;        // values per K-quant super-block
constexpr int kQ4KBytes = 144;  // half d, half dmin, 12 scale bytes, 128 qs
constexpr int kQ5KBytes = 176;  // half d, half dmin, 12 scales, 32 qh, 128 qs
constexpr int kQ6KBytes = 210;  // 128 ql, 64 qh, 16 scales, half d
constexpr int kQ8Bytes = 34;    // half d, 32 int8
constexpr int kIq4XsBytes = 136;  // half d, u16 scales_h, 4 scales_l, 128 qs

uint16_t LoadU16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }

/// Scale and min of sub-block j from the 12 packed scale bytes
/// (get_scale_min_k4).
void ScaleMinK4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

void DequantizeQ4K(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  const float dmin = HalfToFloat(LoadU16(block + 2));
  const uint8_t* scales = block + 4;
  const uint8_t* q = block + 16;
  for (int j = 0, is = 0; j < kQK; j += 64, is += 2, q += 32) {
    uint8_t sc = 0, m = 0;
    ScaleMinK4(is, scales, &sc, &m);
    const float d1 = d * sc, m1 = dmin * m;
    ScaleMinK4(is + 1, scales, &sc, &m);
    const float d2 = d * sc, m2 = dmin * m;
    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
  }
}

/// Q5_K: like Q4_K plus a fifth bit per value from qh (dequantize_row_q5_K):
/// bit (2 * pair) of qh[l] adds 16 to the low nibble, bit (2 * pair + 1) to
/// the high nibble, for the pair-th 64-value group.
void DequantizeQ5K(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  const float dmin = HalfToFloat(LoadU16(block + 2));
  const uint8_t* scales = block + 4;
  const uint8_t* qh = block + 16;
  const uint8_t* q = block + 48;
  uint8_t low_bit = 1, high_bit = 2;
  for (int j = 0, is = 0; j < kQK; j += 64, is += 2, q += 32) {
    uint8_t sc = 0, m = 0;
    ScaleMinK4(is, scales, &sc, &m);
    const float d1 = d * sc, m1 = dmin * m;
    ScaleMinK4(is + 1, scales, &sc, &m);
    const float d2 = d * sc, m2 = dmin * m;
    for (int l = 0; l < 32; ++l)
      *y++ = d1 * ((q[l] & 0xF) + ((qh[l] & low_bit) ? 16 : 0)) - m1;
    for (int l = 0; l < 32; ++l)
      *y++ = d2 * ((q[l] >> 4) + ((qh[l] & high_bit) ? 16 : 0)) - m2;
    low_bit = uint8_t(low_bit << 2);
    high_bit = uint8_t(high_bit << 2);
  }
}

void DequantizeQ6K(const uint8_t* block, float* y) {
  const uint8_t* ql = block;
  const uint8_t* qh = block + 128;
  const auto* sc = reinterpret_cast<const int8_t*>(block + 192);
  const float d = HalfToFloat(LoadU16(block + 208));
  for (int n = 0; n < kQK; n += 128, y += 128, ql += 64, qh += 32, sc += 8) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = int((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[l] = d * sc[is] * q1;
      y[l + 32] = d * sc[is + 2] * q2;
      y[l + 64] = d * sc[is + 4] * q3;
      y[l + 96] = d * sc[is + 6] * q4;
    }
  }
}

void DequantizeQ80(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  for (int i = 0; i < 32; ++i) y[i] = d * int8_t(block[2 + i]);
}

/// IQ4_XS (dequantize_row_iq4_xs): per 32 values a 6-bit scale (4 low bits
/// in scales_l, 2 high bits in scales_h) minus 32; 16 bytes whose low nibbles
/// are values 0-15 and high nibbles 16-31, levels kvalues_iq4nl.
void DequantizeIq4Xs(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  const uint16_t scales_h = LoadU16(block + 2);
  const uint8_t* scales_l = block + 4;
  const uint8_t* qs = block + 8;
  for (int ib = 0; ib < kQK / 32; ++ib, qs += 16, y += 32) {
    const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                   (((scales_h >> (2 * ib)) & 3) << 4);
    const float dl = d * float(ls - 32);
    for (int j = 0; j < 16; ++j) {
      y[j] = dl * kValuesIq4nl[qs[j] & 0xF];
      y[j + 16] = dl * kValuesIq4nl[qs[j] >> 4];
    }
  }
}

}  // namespace

float HalfToFloat(uint16_t half) {
  const uint32_t sign = uint32_t(half >> 15) << 31;
  uint32_t exponent = (half >> 10) & 0x1F;
  uint32_t mantissa = half & 0x3FF;
  uint32_t bits = 0;
  if (exponent == 0x1F) {
    bits = sign | 0x7F800000u | (mantissa << 13);
  } else if (exponent != 0) {
    bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
  } else if (mantissa != 0) {  // subnormal: renormalize
    exponent = 113;
    while ((mantissa & 0x400) == 0) {
      mantissa <<= 1;
      --exponent;
    }
    bits = sign | (exponent << 23) | ((mantissa & 0x3FF) << 13);
  } else {
    bits = sign;
  }
  return BitCast<float>(bits);
}

bool Dequantize(uint32_t type, const uint8_t* src, int64_t n, float* dst) {
  switch (GgmlType(type)) {
    case GgmlType::kF32:
      for (int64_t i = 0; i < n; ++i)
        dst[i] = BitCast<float>(LoadLe<uint32_t>(src + 4 * i));
      return true;
    case GgmlType::kF16:
      for (int64_t i = 0; i < n; ++i)
        dst[i] = HalfToFloat(LoadU16(src + 2 * i));
      return true;
    case GgmlType::kBF16:  // the high half of a float32
      for (int64_t i = 0; i < n; ++i)
        dst[i] = BitCast<float>(uint32_t(LoadU16(src + 2 * i)) << 16);
      return true;
    case GgmlType::kIQ4_XS:
      for (int64_t i = 0; i < n / kQK; ++i)
        DequantizeIq4Xs(src + i * kIq4XsBytes, dst + i * kQK);
      return true;
    case GgmlType::kQ8_0:
      for (int64_t i = 0; i < n / 32; ++i)
        DequantizeQ80(src + i * kQ8Bytes, dst + i * 32);
      return true;
    case GgmlType::kQ4_K:
      for (int64_t i = 0; i < n / kQK; ++i)
        DequantizeQ4K(src + i * kQ4KBytes, dst + i * kQK);
      return true;
    case GgmlType::kQ5_K:
      for (int64_t i = 0; i < n / kQK; ++i)
        DequantizeQ5K(src + i * kQ5KBytes, dst + i * kQK);
      return true;
    case GgmlType::kQ6_K:
      for (int64_t i = 0; i < n / kQK; ++i)
        DequantizeQ6K(src + i * kQ6KBytes, dst + i * kQK);
      return true;
    default:
      return false;
  }
}

int64_t RowBytes(uint32_t type, int64_t n) {
  const auto* traits = gguf::TraitsOf(type);
  if (traits == nullptr || traits->block_size == 0) return 0;
  return n / traits->block_size * traits->type_size;
}

}  // namespace odana::quants
