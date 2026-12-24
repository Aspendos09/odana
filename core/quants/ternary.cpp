// Ternary and 1-bit block decoders (see ternary.h).

#include "quants/ternary.h"

#include "base/bytes.h"
#include "base/math.h"
#include "quants/dequant.h"

namespace odana::quants {
namespace {

constexpr float ClampStep(float v) {
  if (v < 0.125f) return 0.125f;
  if (v > 2.0f) return 2.0f;
  return v;
}

void UnpackBase3Trits(const uint8_t* packed, int64_t count, int8_t* trits) {
  int64_t out = 0;
  int64_t byte_idx = 0;
  while (out < count) {
    uint32_t v = packed[byte_idx++];
    for (int k = 0; k < 5 && out < count; ++k) {
      trits[out++] = int8_t(int(v % 3u) - 1);  // 0->-1, 1->0, 2->+1
      v /= 3u;
    }
  }
}

void DequantPupTernary(const uint8_t* src, int64_t n, float* dst,
                       const float levels[4]) {
  const int64_t blocks = n / kPupTernaryBlockValues;
  int8_t trits[kPupTernaryBlockValues]{};
  for (int64_t b = 0; b < blocks; ++b) {
    const uint8_t* blk = src + b * kPupTernaryBlockBytes;
    const uint8_t* trit_ptr = blk;
    const float scale = HalfToFloat(LoadLe<uint16_t>(blk + kPupTernaryTritBytes));
    const uint8_t* step_ptr = blk + kPupTernaryTritBytes + 2;
    UnpackBase3Trits(trit_ptr, kPupTernaryBlockValues, trits);
    float* out = dst + b * kPupTernaryBlockValues;
    for (int64_t g = 0; g < kPupTernaryBlockValues / 4; ++g) {
      const uint32_t code = (step_ptr[g >> 2] >> (2 * (g & 3))) & 3u;
      int nnz = 0;
      for (int i = 0; i < 4; ++i) {
        if (trits[g * 4 + i] != 0) ++nnz;
      }
      const float inv_sqrt =
          float(1.0 / Sqrt(double(nnz > 0 ? nnz : 1)));
      const float step = ClampStep(1.0f + levels[code] * inv_sqrt);
      const float mul = scale * step;
      for (int i = 0; i < 4; ++i) {
        out[g * 4 + i] = float(trits[g * 4 + i]) * mul;
      }
    }
  }
}

void DequantPupInt8(const uint8_t* src, int64_t n, float* dst) {
  const int64_t blocks = n / kPupInt8BlockValues;
  for (int64_t b = 0; b < blocks; ++b) {
    const uint8_t* blk = src + b * kPupInt8BlockBytes;
    const float scale = HalfToFloat(LoadLe<uint16_t>(blk + kPupInt8BlockValues));
    float* out = dst + b * kPupInt8BlockValues;
    for (int64_t i = 0; i < kPupInt8BlockValues; ++i) {
      out[i] = float(int(blk[i]) - 127) * scale;
    }
  }
}

void DequantBase3Block(const uint8_t* src, int64_t n, int64_t block_values,
                       int64_t trit_bytes, int64_t block_bytes, float* dst) {
  const int64_t blocks = n / block_values;
  int8_t trits[kPupTernaryBlockValues]{};
  for (int64_t b = 0; b < blocks; ++b) {
    const uint8_t* blk = src + b * block_bytes;
    const float scale = HalfToFloat(LoadLe<uint16_t>(blk + trit_bytes));
    UnpackBase3Trits(blk, block_values, trits);
    float* out = dst + b * block_values;
    for (int64_t i = 0; i < block_values; ++i) {
      out[i] = float(trits[i]) * scale;
    }
  }
}

void DequantQ1_0G128(const uint8_t* src, int64_t n, float* dst) {
  const int64_t blocks = n / kQ1_0G128BlockValues;
  for (int64_t b = 0; b < blocks; ++b) {
    const uint8_t* blk = src + b * kQ1_0G128BlockBytes;
    const float scale = HalfToFloat(LoadLe<uint16_t>(blk + 16));
    float* out = dst + b * kQ1_0G128BlockValues;
    for (int64_t i = 0; i < kQ1_0G128BlockValues; ++i) {
      const bool pos = ((blk[i >> 3] >> (i & 7)) & 1u) != 0u;
      out[i] = pos ? scale : -scale;
    }
  }
}

}  // namespace

int64_t ExtendedRowBytes(uint32_t codec_id, int64_t n) {
  const CodecTraits* t = CodecTraitsOf(codec_id);
  if (t == nullptr || n < 0 || n % t->block_values != 0) return -1;
  return (n / t->block_values) * t->block_bytes;
}

bool DequantizeExtended(uint32_t codec_id, const uint8_t* src, int64_t n,
                        float* dst, const float step_levels[4]) {
  if (src == nullptr || dst == nullptr || ExtendedRowBytes(codec_id, n) < 0) {
    return false;
  }
  switch (codec_id) {
    case kCodecPupTernary:
      DequantPupTernary(src, n, dst,
                        step_levels != nullptr ? step_levels
                                               : kDefaultPupStepLevels);
      return true;
    case kCodecPupInt8:
      DequantPupInt8(src, n, dst);
      return true;
    case kCodecPupEngram:
      DequantBase3Block(src, n, kPupEngramBlockValues, kPupEngramTritBytes,
                        kPupEngramBlockBytes, dst);
      return true;
    case kCodecPtq1_0:
      DequantBase3Block(src, n, kPtq1_0BlockValues, kPtq1_0TritBytes,
                        kPtq1_0BlockBytes, dst);
      return true;
    case kCodecQ1_0_G128:
      DequantQ1_0G128(src, n, dst);
      return true;
    default:
      return false;
  }
}

}  // namespace odana::quants
