// Row dequantization (see dequant.h). Formulas follow llama.cpp
// ggml-quants.c dequantize_row_q8_0 / _q4_K / _q5_K / _q6_K line by line.

#include "quants/dequant.h"

#include "base/bytes.h"
#include "gguf/ggml_types.h"
#include "quants/iq_grids.h"
#include "quants/ternary.h"

namespace odana::quants {
namespace {

using gguf::GgmlType;

constexpr int kQK = 256;        // values per K-quant super-block
constexpr int kQ2KBytes = 84;   // 16 scales, 64 qs, half d, half dmin
constexpr int kQ3KBytes = 110;  // 32 hmask, 64 qs, 12 scales, half d
constexpr int kQ4KBytes = 144;  // half d, half dmin, 12 scale bytes, 128 qs
constexpr int kQ5KBytes = 176;  // half d, half dmin, 12 scales, 32 qh, 128 qs
constexpr int kQ6KBytes = 210;  // 128 ql, 64 qh, 16 scales, half d
constexpr int kQ8Bytes = 34;    // half d, 32 int8
constexpr int kIq3SBytes = 110;   // half d, 64 qs, 8 qh, 32 signs, 4 scales
constexpr int kIq4XsBytes = 136;  // half d, u16 scales_h, 4 scales_l, 128 qs

uint16_t LoadU16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
uint32_t LoadU32(const uint8_t* p);

/// Q2_K (dequantize_row_q2_K): 16 scale bytes (low 4 = scale, high 4 = min),
/// 64 qs bytes (2 bits per value), fp16 d, fp16 dmin.
void DequantizeQ2K(const uint8_t* block, float* y) {
  const uint8_t* scales = block;
  const uint8_t* q = block + 16;
  const float d = HalfToFloat(LoadU16(block + 80));
  const float min_val = HalfToFloat(LoadU16(block + 82));
  int is = 0;
  for (int n = 0; n < kQK; n += 128, q += 32) {
    int shift = 0;
    for (int j = 0; j < 4; ++j, shift += 2) {
      uint8_t sc = scales[is++];
      float dl = d * float(sc & 0xFu);
      float ml = min_val * float(sc >> 4u);
      for (int l = 0; l < 16; ++l) {
        *y++ = dl * float((q[l] >> shift) & 3) - ml;
      }
      sc = scales[is++];
      dl = d * float(sc & 0xFu);
      ml = min_val * float(sc >> 4u);
      for (int l = 0; l < 16; ++l) {
        *y++ = dl * float((q[l + 16] >> shift) & 3) - ml;
      }
    }
  }
}

/// Q3_K (dequantize_row_q3_K): 32 hmask bytes, 64 qs bytes, 12 packed 6-bit
/// scale bytes (minus 32), fp16 d.
void DequantizeQ3K(const uint8_t* block, float* y) {
  const uint8_t* hm = block;
  const uint8_t* q = block + 32;
  const uint32_t a0 = LoadU32(block + 96);
  const uint32_t a1 = LoadU32(block + 100);
  const uint32_t tmp = LoadU32(block + 104);
  constexpr uint32_t kMask1 = 0x03030303u;
  constexpr uint32_t kMask2 = 0x0f0f0f0fu;
  const uint32_t s[4] = {
      (a0 & kMask2) | (((tmp >> 0) & kMask1) << 4),
      (a1 & kMask2) | (((tmp >> 2) & kMask1) << 4),
      ((a0 >> 4) & kMask2) | (((tmp >> 4) & kMask1) << 4),
      ((a1 >> 4) & kMask2) | (((tmp >> 6) & kMask1) << 4),
  };
  const float d_all = HalfToFloat(LoadU16(block + 108));
  int is = 0;
  uint8_t m = 1;
  for (int n = 0; n < kQK; n += 128, q += 32) {
    int shift = 0;
    for (int j = 0; j < 4; ++j, shift += 2, m = uint8_t(m << 1)) {
      const int8_t sc0 = int8_t((s[is >> 2] >> (8 * (is & 3))) & 0xFFu);
      ++is;
      const float dl0 = d_all * float(int(sc0) - 32);
      for (int l = 0; l < 16; ++l) {
        *y++ = dl0 * float(int((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
      }
      const int8_t sc1 = int8_t((s[is >> 2] >> (8 * (is & 3))) & 0xFFu);
      ++is;
      const float dl1 = d_all * float(int(sc1) - 32);
      for (int l = 0; l < 16; ++l) {
        *y++ = dl1 * float(int((q[l + 16] >> shift) & 3) -
                           ((hm[l + 16] & m) ? 0 : 4));
      }
    }
  }
}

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
  const uint8_t* sc = block + 192;
  const float d = HalfToFloat(LoadU16(block + 208));
  for (int n = 0; n < kQK; n += 128, y += 128, ql += 64, qh += 32, sc += 8) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = int((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[l] = d * float(int8_t(sc[is])) * q1;
      y[l + 32] = d * float(int8_t(sc[is + 2])) * q2;
      y[l + 64] = d * float(int8_t(sc[is + 4])) * q3;
      y[l + 96] = d * float(int8_t(sc[is + 6])) * q4;
    }
  }
}

void DequantizeQ80(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  for (int i = 0; i < 32; ++i) y[i] = d * int8_t(block[2 + i]);
}

/// IQ3_S (dequantize_row_iq3_s): 256 values in 110 bytes. Per 32 values:
/// 4-bit scale (db = d * (1 + 2 * sc)), 1 byte qh (9th bit of 8 grid indices),
/// 8 bytes qs (low 8 bits), 4 bytes signs (1 bit per value, set = negative).
void DequantizeIq3S(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  const uint8_t* qs = block + 2;
  const uint8_t* qh = block + 66;
  const uint8_t* signs = block + 74;
  const uint8_t* scales = block + 106;
  for (int j = 0; j < 32; ++j, y += 8) {
    const int ib32 = j >> 2;
    const int l = j & 3;
    const uint32_t sc = (scales[ib32 >> 1] >> (4 * (ib32 & 1))) & 15u;
    const float db = d * float(1u + 2u * sc);
    const uint32_t h = qh[ib32];
    const uint32_t r1 = kIq3sGrid[qs[2 * j] | ((h << (8 - 2 * l)) & 256u)];
    const uint32_t r2 = kIq3sGrid[qs[2 * j + 1] | ((h << (7 - 2 * l)) & 256u)];
    const uint32_t s = signs[j];
    for (int k = 0; k < 4; ++k) {
      const float g1 = float((r1 >> (8 * k)) & 0xFFu);
      const float g2 = float((r2 >> (8 * k)) & 0xFFu);
      y[k] = db * g1 * ((s & (1u << k)) ? -1.0f : 1.0f);
      y[k + 4] = db * g2 * ((s & (1u << (k + 4))) ? -1.0f : 1.0f);
    }
  }
}

// --- i-quants with lookup grids (iq_grids.h), dequantize_row_iq* of
// ggml-quants.c; the Vulkan decoders (quant_decode.glsl) use the same steps.

constexpr int kIq2XxsBytes = 66;  // half d, 8 x (4 index bytes, u32 signs+scale)
constexpr int kIq2XsBytes = 74;   // half d, 32 u16 (9-bit index | 7 signs), 8 scales
constexpr int kIq2SBytes = 82;    // half d, 32 index, 32 signs, 8 qh, 8 scales
constexpr int kIq1SBytes = 50;    // half d, 32 index bytes, 8 u16 qh
constexpr int kIq1MBytes = 56;    // 32 index bytes, 16 qh, 8 scale bytes
constexpr int kIq3XxsBytes = 98;  // half d, 64 index, 8 u32 signs+scale
constexpr int kIq4NlBytes = 18;   // half d, 16 bytes of nibbles (32 values)
constexpr int kIq4NlValues = 32;
constexpr int kMxfp4Values = 32;
constexpr int kMxfp4Bytes = 17;   // e8m0 scale + 16 nibble bytes
constexpr int kNvfp4Values = 64;
constexpr int kNvfp4Bytes = 36;   // 4 ue4m3 scales + 32 nibble bytes
constexpr int kQ2_0Values = 64;
constexpr int kQ2_0Bytes = 18;    // half d + 16 2-bit bytes

inline float E8m0HalfToFloat(uint8_t e) {
  if (e == 0) return BitCast<float>(0x00400000u);  // 2^-127 * 0.5 = 2^-128
  if (e == 1) return BitCast<float>(0x00400000u);
  return BitCast<float>(uint32_t(e - 1u) << 23);
}

inline float Ue4m3HalfToFloat(uint8_t e) {
  if (e == 0u || e == 0x7fu) return 0.0f;
  const uint32_t ex = (e >> 3) & 15u;
  const float man = float(e & 7u);
  // ggml_ue4m3_to_fp32 * 0.5:
  //   ex == 0: man * 2^-10
  //   ex > 0:  (1 + man / 8) * 2^(ex - 8)
  if (ex == 0u) return man * BitCast<float>((127u - 10u) << 23);
  return (1.0f + man * 0.125f) * BitCast<float>((127u + ex - 8u) << 23);
}

constexpr float kFp4Values[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};

void DequantizeMxfp4(const uint8_t* block, float* y) {
  const float d = E8m0HalfToFloat(block[0]);
  const uint8_t* qs = block + 1;
  for (int i = 0; i < 16; ++i) {
    y[i] = kFp4Values[qs[i] & 15u] * d;
    y[i + 16] = kFp4Values[qs[i] >> 4] * d;
  }
}

void DequantizeNvfp4(const uint8_t* block, float* y) {
  for (int s = 0; s < 4; ++s) {
    const float d = Ue4m3HalfToFloat(block[s]);
    const uint8_t* qs = block + 4 + 8 * s;
    for (int k = 0; k < 8; ++k) {
      y[16 * s + k] = kFp4Values[qs[k] & 15u] * d;
      y[16 * s + 8 + k] = kFp4Values[qs[k] >> 4] * d;
    }
  }
}

void DequantizeQ2_0(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  const uint8_t* qs = block + 2;
  for (int i = 0; i < 16; ++i) {
    const uint8_t b = qs[i];
    for (int k = 0; k < 4; ++k) {
      y[4 * i + k] = float(int((b >> (2 * k)) & 3u) - 1) * d;
    }
  }
}
constexpr float kIq1Delta = 0.125f;  // IQ1S_DELTA (ggml-common.h)
constexpr int kGridGroups = kQK / 8;  // 8-value groups per super-block

/// Byte k (0..7) of row `row` of an 8-byte-per-row grid packed in words.
constexpr uint32_t GridByte8(const uint32_t* grid, uint32_t row, int k) {
  return (grid[2 * row + uint32_t(k >> 2)] >> (8 * (k & 3))) & 0xFFu;
}

/// Byte k (0..3) of a 4-byte-per-row grid.
constexpr uint32_t GridByte4(const uint32_t* grid, uint32_t row, int k) {
  return (grid[row] >> (8 * k)) & 0xFFu;
}

/// ksigns_iq2xs[i]: the 8 sign bits of 7 stored ones (bit k set: negative).
constexpr uint32_t Ksigns(uint32_t i) {
  return (kKsignsIq2xs[i >> 2] >> (8 * (i & 3))) & 0xFFu;
}

constexpr float SignOf(uint32_t bits, int k) {
  return ((bits >> k) & 1u) != 0 ? -1.0f : 1.0f;
}

uint32_t LoadU32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 |
         uint32_t(p[3]) << 24;
}

/// 8 values of an 8-byte grid row times db, with sign bits.
void GridRow8(const uint32_t* grid, uint32_t row, float db, uint32_t signs,
              float* y) {
  for (int k = 0; k < 8; ++k) {
    y[k] = db * float(GridByte8(grid, row, k)) * SignOf(signs, k);
  }
}

void DequantizeIq2Xxs(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  for (int ib32 = 0; ib32 < kQK / 32; ++ib32) {
    const uint8_t* q = block + 2 + 8 * ib32;
    const uint32_t aux = LoadU32(q + 4);
    const float db = d * (0.5f + float(aux >> 28)) * 0.25f;
    for (int l = 0; l < 4; ++l, y += 8) {
      GridRow8(kIq2xxsGrid, q[l], db, Ksigns((aux >> (7 * l)) & 127u), y);
    }
  }
}

void DequantizeIq2Xs(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  for (int j = 0; j < kGridGroups; ++j, y += 8) {
    const uint32_t q = LoadU16(block + 2 + 2 * j);
    const uint32_t sc = (block[66 + j / 4] >> (4 * ((j & 3) >> 1))) & 15u;
    const float db = d * (0.5f + float(sc)) * 0.25f;
    GridRow8(kIq2xsGrid, q & 511u, db, Ksigns(q >> 9), y);
  }
}

void DequantizeIq2S(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  for (int j = 0; j < kGridGroups; ++j, y += 8) {
    const int ib32 = j / 4, l = j & 3;
    const uint32_t qh = block[66 + ib32];
    const uint32_t sc = (block[74 + ib32] >> (4 * (l >> 1))) & 15u;
    const float db = d * (0.5f + float(sc)) * 0.25f;
    const uint32_t index = block[2 + j] | ((qh << (8 - 2 * l)) & 0x300u);
    GridRow8(kIq2sGrid, index, db, block[34 + j], y);
  }
}

/// 8 values of an IQ1 grid row (int8 -1/0/+1): dl * (grid + delta).
void Iq1Row8(uint32_t row, float dl, float delta, float* y) {
  for (int k = 0; k < 8; ++k) {
    const auto g = int8_t(uint8_t(GridByte8(kIq1sGrid, row, k)));
    y[k] = dl * (float(g) + delta);
  }
}

void DequantizeIq1S(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  for (int ib = 0; ib < kQK / 32; ++ib) {
    const uint32_t qh = LoadU16(block + 34 + 2 * ib);
    const float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
    const float delta = (qh & 0x8000u) != 0 ? -kIq1Delta : kIq1Delta;
    for (int l = 0; l < 4; ++l, y += 8) {
      const uint32_t index = block[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
      Iq1Row8(index, dl, delta, y);
    }
  }
}

/// IQ1_M: no d field; the fp16 super-block scale is the top nibbles of the
/// four scale words; each 32 values have two 3-bit scales (one per 16).
void DequantizeIq1M(const uint8_t* block, float* y) {
  const uint8_t* qs = block;
  const uint8_t* qh = block + 32;
  uint16_t sc[4];
  for (int k = 0; k < 4; ++k) sc[k] = LoadU16(block + 48 + 2 * k);
  const auto scale = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) |
                              ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
  const float d = HalfToFloat(scale);
  for (int ib = 0; ib < kQK / 32; ++ib, qs += 4, qh += 2) {
    const uint32_t s = sc[ib / 2] >> (6 * (ib % 2));
    const float dl[2] = {d * float(2u * (s & 7u) + 1u),
                         d * float(2u * ((s >> 3) & 7u) + 1u)};
    const uint32_t index[4] = {qs[0] | ((uint32_t(qh[0]) << 8) & 0x700u),
                               qs[1] | ((uint32_t(qh[0]) << 4) & 0x700u),
                               qs[2] | ((uint32_t(qh[1]) << 8) & 0x700u),
                               qs[3] | ((uint32_t(qh[1]) << 4) & 0x700u)};
    const uint8_t delta_bits[4] = {uint8_t(qh[0] & 0x08), uint8_t(qh[0] & 0x80),
                                   uint8_t(qh[1] & 0x08), uint8_t(qh[1] & 0x80)};
    for (int l = 0; l < 4; ++l, y += 8) {
      Iq1Row8(index[l], dl[l / 2], delta_bits[l] != 0 ? -kIq1Delta : kIq1Delta,
              y);
    }
  }
}

void DequantizeIq3Xxs(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  for (int j = 0; j < kGridGroups; ++j, y += 8) {
    const int ib32 = j / 4, l = j & 3;
    const uint32_t aux = LoadU32(block + 66 + 4 * ib32);
    const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
    const uint32_t signs = Ksigns((aux >> (7 * l)) & 127u);
    const uint32_t r1 = block[2 + 2 * j], r2 = block[3 + 2 * j];
    for (int k = 0; k < 4; ++k) {
      y[k] = db * float(GridByte4(kIq3xxsGrid, r1, k)) * SignOf(signs, k);
      y[k + 4] = db * float(GridByte4(kIq3xxsGrid, r2, k)) * SignOf(signs, k + 4);
    }
  }
}

void DequantizeIq4Nl(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  for (int j = 0; j < 16; ++j) {
    y[j] = d * kValuesIq4nl[block[2 + j] & 0xF];
    y[j + 16] = d * kValuesIq4nl[block[2 + j] >> 4];
  }
}

/// Runs `one` on each of the n / values blocks of `bytes` bytes.
template <typename Fn>
void Blocks(const uint8_t* src, int64_t n, float* dst, int values, int bytes,
            Fn one) {
  for (int64_t i = 0; i < n / values; ++i) one(src + i * bytes, dst + i * values);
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

constexpr int kQ4_0Bytes = 18;  // half d, 16 nibble bytes
constexpr int kQ4_1Bytes = 20;  // half d, half m, 16 nibble bytes
constexpr int kQ5_0Bytes = 22;  // half d, uint32 qh, 16 nibble bytes
constexpr int kQ5_1Bytes = 24;  // half d, half m, uint32 qh, 16 nibble bytes

/// Q4_0 (dequantize_row_q4_0): fp16 d, 16 bytes of 4-bit nibbles (val - 8).
void DequantizeQ4_0(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  const uint8_t* q = block + 2;
  for (int j = 0; j < 16; ++j) {
    y[j] = float(int(q[j] & 0xFu) - 8) * d;
    y[j + 16] = float(int(q[j] >> 4u) - 8) * d;
  }
}

/// Q4_1 (dequantize_row_q4_1): fp16 d, fp16 m, 16 nibble bytes (q * d + m).
void DequantizeQ4_1(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  const float m = HalfToFloat(LoadU16(block + 2));
  const uint8_t* q = block + 4;
  for (int j = 0; j < 16; ++j) {
    y[j] = float(q[j] & 0xFu) * d + m;
    y[j + 16] = float(q[j] >> 4u) * d + m;
  }
}

/// Q5_0 (dequantize_row_q5_0): fp16 d, u32 qh, 16 nibble bytes (val - 16).
void DequantizeQ5_0(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  const uint32_t qh = LoadU32(block + 2);
  const uint8_t* q = block + 6;
  for (int j = 0; j < 16; ++j) {
    const uint32_t xh0 = ((qh >> j) << 4u) & 0x10u;
    const uint32_t xh1 = (qh >> (j + 12)) & 0x10u;
    y[j] = float(int((q[j] & 0xFu) | xh0) - 16) * d;
    y[j + 16] = float(int((q[j] >> 4u) | xh1) - 16) * d;
  }
}

/// Q5_1 (dequantize_row_q5_1): fp16 d, fp16 m, u32 qh, 16 nibble bytes.
void DequantizeQ5_1(const uint8_t* block, float* y) {
  const float d = HalfToFloat(LoadU16(block));
  const float m = HalfToFloat(LoadU16(block + 2));
  const uint32_t qh = LoadU32(block + 4);
  const uint8_t* q = block + 8;
  for (int j = 0; j < 16; ++j) {
    const uint32_t xh0 = ((qh >> j) << 4u) & 0x10u;
    const uint32_t xh1 = (qh >> (j + 12)) & 0x10u;
    y[j] = float((q[j] & 0xFu) | xh0) * d + m;
    y[j + 16] = float((q[j] >> 4u) | xh1) * d + m;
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
  if (n < 0 || (n > 0 && (src == nullptr || dst == nullptr))) return false;
  if (n == 0) return true;
  if (type >= 1000u) return DequantizeExtended(type, src, n, dst);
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
    case GgmlType::kIQ3_S:
      for (int64_t i = 0; i < n / kQK; ++i)
        DequantizeIq3S(src + i * kIq3SBytes, dst + i * kQK);
      return true;
    case GgmlType::kIQ4_XS:
      for (int64_t i = 0; i < n / kQK; ++i)
        DequantizeIq4Xs(src + i * kIq4XsBytes, dst + i * kQK);
      return true;
    case GgmlType::kIQ2_XXS:
      Blocks(src, n, dst, kQK, kIq2XxsBytes, DequantizeIq2Xxs);
      return true;
    case GgmlType::kIQ2_XS:
      Blocks(src, n, dst, kQK, kIq2XsBytes, DequantizeIq2Xs);
      return true;
    case GgmlType::kIQ2_S:
      Blocks(src, n, dst, kQK, kIq2SBytes, DequantizeIq2S);
      return true;
    case GgmlType::kIQ1_S:
      Blocks(src, n, dst, kQK, kIq1SBytes, DequantizeIq1S);
      return true;
    case GgmlType::kIQ1_M:
      Blocks(src, n, dst, kQK, kIq1MBytes, DequantizeIq1M);
      return true;
    case GgmlType::kIQ3_XXS:
      Blocks(src, n, dst, kQK, kIq3XxsBytes, DequantizeIq3Xxs);
      return true;
    case GgmlType::kIQ4_NL:
      Blocks(src, n, dst, kIq4NlValues, kIq4NlBytes, DequantizeIq4Nl);
      return true;
    case GgmlType::kMXFP4:
      Blocks(src, n, dst, kMxfp4Values, kMxfp4Bytes, DequantizeMxfp4);
      return true;
    case GgmlType::kNVFP4:
      Blocks(src, n, dst, kNvfp4Values, kNvfp4Bytes, DequantizeNvfp4);
      return true;
    case GgmlType::kQ2_0:
      Blocks(src, n, dst, kQ2_0Values, kQ2_0Bytes, DequantizeQ2_0);
      return true;
    case GgmlType::kQ4_0:
      Blocks(src, n, dst, 32, kQ4_0Bytes, DequantizeQ4_0);
      return true;
    case GgmlType::kQ4_1:
      Blocks(src, n, dst, 32, kQ4_1Bytes, DequantizeQ4_1);
      return true;
    case GgmlType::kQ5_0:
      Blocks(src, n, dst, 32, kQ5_0Bytes, DequantizeQ5_0);
      return true;
    case GgmlType::kQ5_1:
      Blocks(src, n, dst, 32, kQ5_1Bytes, DequantizeQ5_1);
      return true;
    case GgmlType::kQ8_0:
      for (int64_t i = 0; i < n / 32; ++i)
        DequantizeQ80(src + i * kQ8Bytes, dst + i * 32);
      return true;
    case GgmlType::kQ2_K:
      for (int64_t i = 0; i < n / kQK; ++i)
        DequantizeQ2K(src + i * kQ2KBytes, dst + i * kQK);
      return true;
    case GgmlType::kQ3_K:
      for (int64_t i = 0; i < n / kQK; ++i)
        DequantizeQ3K(src + i * kQ3KBytes, dst + i * kQK);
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
  if (n <= 0) return 0;
  if (type >= 1000u) {
    const int64_t ext = ExtendedRowBytes(type, n);
    return ext >= 0 ? ext : 0;
  }
  const auto* traits = gguf::TraitsOf(type);
  if (traits == nullptr || traits->block_size == 0) return 0;
  if (n % int64_t(traits->block_size) != 0) return 0;
  uint64_t bytes = 0;
  if (!CheckedMul(uint64_t(n / int64_t(traits->block_size)),
                  uint64_t(traits->type_size), &bytes) ||
      bytes > uint64_t(INT64_MAX)) {
    return 0;
  }
  return int64_t(bytes);
}

}  // namespace odana::quants
