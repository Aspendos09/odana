// ARM64 tile GEMM and attention tiles: see cpu_gemm_arm64.h for the layout.
//
// Why integer MLA for the sub-block scales: measured on Cortex-A76 (4 cores,
// RESEARCH 44) the tile loop reaches 416 GOPS with MLA.4S against 378 with
// SCVTF + FMLA; both occupy the V0 pipe, MLA needs one instruction less.
//
// Extending: add an Unpack function and a case in GemmStripTile.

#include "cpu/cpu_gemm_arm64.h"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace odana::cpu::arm64 {
namespace {

constexpr int kGroups = 64;  // 4-column groups per 256-column block

/// One weight block (4 rows x 256 columns) expanded to int8 for SDOT.
struct alignas(64) UnpackedBlock {
  int8_t q[kGroups][16];  // [column group][row * 4 + column]
  int32_t sc[16][4];      // [sub-block][row] scale
  int16_t mn[8][4];       // [sub-block][row] minimum
  float d[4];
  float dmin[4];
};

/// Transposes 16 columns of 4 rows into 4 column groups.
inline void StoreGroups(int8x16_t r0, int8x16_t r1, int8x16_t r2, int8x16_t r3,
                        int8_t (*dst)[16]) {
  const int32x4_t a = vreinterpretq_s32_s8(r0), b = vreinterpretq_s32_s8(r1);
  const int32x4_t c = vreinterpretq_s32_s8(r2), d = vreinterpretq_s32_s8(r3);
  const int64x2_t ab0 = vreinterpretq_s64_s32(vtrn1q_s32(a, b));
  const int64x2_t ab1 = vreinterpretq_s64_s32(vtrn2q_s32(a, b));
  const int64x2_t cd0 = vreinterpretq_s64_s32(vtrn1q_s32(c, d));
  const int64x2_t cd1 = vreinterpretq_s64_s32(vtrn2q_s32(c, d));
  vst1q_s8(dst[0], vreinterpretq_s8_s64(vtrn1q_s64(ab0, cd0)));
  vst1q_s8(dst[1], vreinterpretq_s8_s64(vtrn1q_s64(ab1, cd1)));
  vst1q_s8(dst[2], vreinterpretq_s8_s64(vtrn2q_s64(ab0, cd0)));
  vst1q_s8(dst[3], vreinterpretq_s8_s64(vtrn2q_s64(ab1, cd1)));
}

/// Copies the scales and minimums of a Q4_K / Q5_K block to [sub-block][row].
template <class Block>
inline void UnpackScalesMins(const Block& blk, UnpackedBlock* u) {
  for (int s = 0; s < 8; ++s) {
    for (int m = 0; m < 4; ++m) {
      u->sc[s][m] = blk.sc[m][s];
      u->mn[s][m] = blk.mn[m][s];
    }
  }
  std::memcpy(u->d, blk.d, sizeof(u->d));
  std::memcpy(u->dmin, blk.dmin, sizeof(u->dmin));
}

/// Expands a Q4_K (kHigh = false) or Q5_K (kHigh = true) block.
template <bool kHigh, class Block>
inline void UnpackNibbles(const Block& blk, UnpackedBlock* u) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t bit4 = vdupq_n_u8(0x10);
  for (int pair = 0; pair < 4; ++pair) {
    // The stored byte holds sub-block 2 * pair (low) and 2 * pair + 1 (high).
    const uint8x16_t sel_lo = vdupq_n_u8(uint8_t(1u << (2 * pair)));
    const uint8x16_t sel_hi = vdupq_n_u8(uint8_t(2u << (2 * pair)));
    for (int half = 0; half < 2; ++half) {
      int8x16_t lo[4], hi[4];
      for (int m = 0; m < 4; ++m) {
        const uint8x16_t w = vld1q_u8(blk.q[pair][half][m]);
        uint8x16_t l = vandq_u8(w, mask4);
        uint8x16_t h = vshrq_n_u8(w, 4);
        if constexpr (kHigh) {
          const uint8x16_t qh = vld1q_u8(blk.qh[m] + half * 16);
          l = vorrq_u8(l, vandq_u8(vtstq_u8(qh, sel_lo), bit4));
          h = vorrq_u8(h, vandq_u8(vtstq_u8(qh, sel_hi), bit4));
        }
        lo[m] = vreinterpretq_s8_u8(l);
        hi[m] = vreinterpretq_s8_u8(h);
      }
      StoreGroups(lo[0], lo[1], lo[2], lo[3], u->q + pair * 16 + half * 4);
      StoreGroups(hi[0], hi[1], hi[2], hi[3], u->q + pair * 16 + 8 + half * 4);
    }
  }
  UnpackScalesMins(blk, u);
}

/// Expands a Q6_K block (values already centered, no minimums).
inline void UnpackQ6(const RepackedQ6K4& blk, UnpackedBlock* u) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t mask30 = vdupq_n_u8(0x30);
  const int8x16_t bias = vdupq_n_s8(-32);
  for (int half = 0; half < 2; ++half) {
    for (int s = 0; s < 2; ++s) {
      int8x16_t q[4][4];  // [32-column step][row]
      for (int m = 0; m < 4; ++m) {
        const uint8x16_t a0 = vld1q_u8(blk.ql[half][m] + s * 16);
        const uint8x16_t a1 = vld1q_u8(blk.ql[half][m] + s * 16 + 32);
        const uint8x16_t h = vld1q_u8(blk.qh[half][m] + s * 16);
        const uint8x16_t v[4] = {
            vorrq_u8(vandq_u8(a0, mask4), vandq_u8(vshlq_n_u8(h, 4), mask30)),
            vorrq_u8(vandq_u8(a1, mask4), vandq_u8(vshlq_n_u8(h, 2), mask30)),
            vorrq_u8(vshrq_n_u8(a0, 4), vandq_u8(h, mask30)),
            vorrq_u8(vshrq_n_u8(a1, 4), vandq_u8(vshrq_n_u8(h, 2), mask30))};
        for (int i = 0; i < 4; ++i) {
          q[i][m] = vaddq_s8(vreinterpretq_s8_u8(v[i]), bias);
        }
      }
      for (int i = 0; i < 4; ++i) {
        StoreGroups(q[i][0], q[i][1], q[i][2], q[i][3],
                    u->q + half * 32 + i * 8 + s * 4);
      }
    }
  }
  for (int s = 0; s < 16; ++s) {
    for (int m = 0; m < 4; ++m) u->sc[s][m] = blk.sc[m][s];
  }
  std::memcpy(u->d, blk.d, sizeof(u->d));
}

inline void Zero(int32x4_t (&v)[4]) {
  for (auto& x : v) x = vdupq_n_s32(0);
}

/// s[token] += the 4-column group w of 4 rows times group a of 4 tokens.
inline void DotGroup(int32x4_t (&s)[4], int8x16_t w, int8x16_t a) {
  s[0] = vdotq_laneq_s32(s[0], w, a, 0);
  s[1] = vdotq_laneq_s32(s[1], w, a, 1);
  s[2] = vdotq_laneq_s32(s[2], w, a, 2);
  s[3] = vdotq_laneq_s32(s[3], w, a, 3);
}

/// Applies block scales and minimums and adds to the float result.
template <bool kMins>
inline void FinishBlock(const UnpackedBlock& u, const PanelQ8K& x,
                        const int32x4_t (&t)[4], float acc[4][4]) {
  const float32x4_t d = vld1q_f32(u.d);
  float32x4_t f[4];
  for (int i = 0; i < 4; ++i) f[i] = vmulq_f32(vcvtq_f32_s32(t[i]), d);
  if constexpr (kMins) {
    int32x4_t m[4];
    Zero(m);
#pragma clang loop unroll(full)
    for (int s = 0; s < 8; ++s) {
      const int16x4_t mn = vld1_s16(u.mn[s]);
      const int16x4_t bs = vld1_s16(x.bsums[s]);
      m[0] = vmlal_lane_s16(m[0], mn, bs, 0);
      m[1] = vmlal_lane_s16(m[1], mn, bs, 1);
      m[2] = vmlal_lane_s16(m[2], mn, bs, 2);
      m[3] = vmlal_lane_s16(m[3], mn, bs, 3);
    }
    const float32x4_t dm = vld1q_f32(u.dmin);
    for (int i = 0; i < 4; ++i) {
      f[i] = vfmsq_f32(f[i], vcvtq_f32_s32(m[i]), dm);
    }
  }
  const float32x4_t xd = vld1q_f32(x.d);
  vst1q_f32(acc[0], vfmaq_laneq_f32(vld1q_f32(acc[0]), f[0], xd, 0));
  vst1q_f32(acc[1], vfmaq_laneq_f32(vld1q_f32(acc[1]), f[1], xd, 1));
  vst1q_f32(acc[2], vfmaq_laneq_f32(vld1q_f32(acc[2]), f[2], xd, 2));
  vst1q_f32(acc[3], vfmaq_laneq_f32(vld1q_f32(acc[3]), f[3], xd, 3));
}

/// acc[strip][token] += block product of kStrips * 4 rows with one panel.
/// kSub: 4-column groups per scale (8 = Q4_K / Q5_K, 4 = Q6_K). Two strips use
/// 8 sub-block and 8 total registers, so nothing spills.
template <int kStrips, int kSub, bool kMins>
inline void MultiplyPanel(const UnpackedBlock* u, const PanelQ8K& x,
                          float (*acc)[4][4], int64_t acc_stride) {
  int32x4_t t0[4], t1[4];
  Zero(t0);
  Zero(t1);
  for (int s = 0; s < kGroups / kSub; ++s) {
    int32x4_t s0[4], s1[4];
    Zero(s0);
    Zero(s1);
#pragma clang loop unroll(full)
    for (int g = 0; g < kSub; ++g) {
      const int8x16_t av = vld1q_s8(x.qs[s * kSub + g]);
      DotGroup(s0, vld1q_s8(u[0].q[s * kSub + g]), av);
      if constexpr (kStrips == 2) {
        DotGroup(s1, vld1q_s8(u[1].q[s * kSub + g]), av);
      }
    }
    const int32x4_t c0 = vld1q_s32(u[0].sc[s]);
    for (int i = 0; i < 4; ++i) t0[i] = vmlaq_s32(t0[i], s0[i], c0);
    if constexpr (kStrips == 2) {
      const int32x4_t c1 = vld1q_s32(u[1].sc[s]);
      for (int i = 0; i < 4; ++i) t1[i] = vmlaq_s32(t1[i], s1[i], c1);
    }
  }
  FinishBlock<kMins>(u[0], x, t0, acc[0]);
  if constexpr (kStrips == 2) FinishBlock<kMins>(u[1], x, t1, acc[acc_stride]);
}

constexpr int64_t kCacheLine = 64;

/// Hints the next weight block into L1 while the current one is multiplied.
template <class Block>
inline void PrefetchBlock(const Block* blk) {
  const auto* p = reinterpret_cast<const uint8_t*>(blk);
  for (int64_t i = 0; i < int64_t(sizeof(Block)); i += kCacheLine) {
    __builtin_prefetch(p + i, 0, 3);
  }
}

/// Blocks [b0, b1) of 1 or 2 strips times all panels, accumulated in acc
/// (panel p of strip i at acc[i * panels + p]).
template <int kSub, bool kMins, class Block, class Unpack>
void AccumulateStrips(const Block* strip, int strips, int64_t nblocks,
                      const PanelQ8K* x, int64_t panels, int64_t b0, int64_t b1,
                      float (*acc)[4][4], Unpack unpack) {
  UnpackedBlock u[2];
  for (int64_t b = b0; b < b1; ++b) {
    for (int i = 0; i < strips; ++i) {
      const Block* blk = strip + i * nblocks + b;
      if (b + 1 < b1) PrefetchBlock(blk + 1);
      unpack(*blk, &u[i]);
    }
    const PanelQ8K* xb = x + b * panels;
    for (int64_t p = 0; p < panels; ++p) {
      if (strips == 2) {
        MultiplyPanel<2, kSub, kMins>(u, xb[p], acc + p, panels);
      } else {
        MultiplyPanel<1, kSub, kMins>(u, xb[p], acc + p, panels);
      }
    }
  }
}

/// Panels handled per call of AccumulateStrip: bounds the stack buffer.
constexpr int64_t kMaxPanels = 128;

}  // namespace

void PackTileQ8K(const BlockQ8K* src, int64_t nblocks, int64_t tokens,
                 int64_t first_panel, int64_t last_panel, int64_t panels,
                 PanelQ8K* dst) {
  static const BlockQ8K kZero{};
  for (int64_t p = first_panel; p < last_panel; ++p) {
    for (int64_t b = 0; b < nblocks; ++b) {
      const BlockQ8K* in[4];
      for (int64_t t = 0; t < kPanelTokens; ++t) {
        const int64_t token = p * kPanelTokens + t;
        in[t] = token < tokens ? src + token * nblocks + b : &kZero;
      }
      PanelQ8K& out = dst[b * panels + p];
      for (int i = 0; i < 16; ++i) {
        StoreGroups(vld1q_s8(in[0]->qs + i * 16), vld1q_s8(in[1]->qs + i * 16),
                    vld1q_s8(in[2]->qs + i * 16), vld1q_s8(in[3]->qs + i * 16),
                    out.qs + i * 4);
      }
      for (int t = 0; t < 4; ++t) {
        out.d[t] = in[t]->d;
        for (int s = 0; s < 8; ++s) {
          out.bsums[s][t] =
              int16_t(in[t]->bsums[2 * s] + in[t]->bsums[2 * s + 1]);
        }
      }
    }
  }
}

void GemmStripTile(StripType type, const void* strip, int strips,
                   int64_t nblocks, const PanelQ8K* x, int64_t panels,
                   int64_t tokens, int64_t b0, int64_t b1, float* y,
                   int64_t y_stride, bool add) {
  // Generalize panels > kMaxPanels by chunking instead of silently returning.
  if (panels > kMaxPanels) {
    for (int64_t p = 0; p < panels; p += kMaxPanels) {
      const int64_t width = std::min<int64_t>(kMaxPanels, panels - p);
      const int64_t first_tok = p * kPanelTokens;
      const int64_t chunk_toks =
          std::min<int64_t>(width * kPanelTokens, tokens - first_tok);
      if (chunk_toks <= 0) break;
      GemmStripTile(type, strip, strips, nblocks, x + p * nblocks, width,
                    chunk_toks, b0, b1, y + first_tok * y_stride, y_stride,
                    add);
    }
    return;
  }
  alignas(64) float acc[2 * kMaxPanels][4][4];
  std::memset(acc, 0, size_t(strips * panels) * sizeof(acc[0]));
  switch (type) {
    case StripType::kQ4K:
      AccumulateStrips<8, true>(static_cast<const RepackedQ4K4*>(strip), strips,
                                nblocks, x, panels, b0, b1, acc,
                                [](const RepackedQ4K4& b, UnpackedBlock* u) {
                                  UnpackNibbles<false>(b, u);
                                });
      break;
    case StripType::kQ5K:
      AccumulateStrips<8, true>(static_cast<const RepackedQ5K4*>(strip), strips,
                                nblocks, x, panels, b0, b1, acc,
                                [](const RepackedQ5K4& b, UnpackedBlock* u) {
                                  UnpackNibbles<true>(b, u);
                                });
      break;
    case StripType::kQ6K:
      AccumulateStrips<4, false>(
          static_cast<const RepackedQ6K4*>(strip), strips, nblocks, x, panels,
          b0, b1, acc,
          [](const RepackedQ6K4& b, UnpackedBlock* u) { UnpackQ6(b, u); });
      break;
  }
  for (int64_t t = 0; t < tokens; ++t) {
    for (int i = 0; i < strips; ++i) {
      const float32x4_t v =
          vld1q_f32(acc[i * panels + t / kPanelTokens][t % kPanelTokens]);
      float* dst = y + t * y_stride + i * kRepackRows;
      vst1q_f32(dst, add ? vaddq_f32(vld1q_f32(dst), v) : v);
    }
  }
}

void PackPanelQ8_0(const uint8_t* const* rows_ptr, int rows, int64_t nblocks,
                   PanelQ8_0* dst) {
  for (int64_t b = 0; b < nblocks; ++b) {
    int8x16_t lo[4], hi[4];
    for (int r = 0; r < 4; ++r) {
      if (r >= rows) {
        lo[r] = hi[r] = vdupq_n_s8(0);
        dst[b].d[r] = 0.0f;
        continue;
      }
      const uint8_t* in = rows_ptr[r] + b * kQ8_0Bytes;
      float16_t scale;
      std::memcpy(&scale, in, sizeof(scale));
      dst[b].d[r] = float(scale);
      lo[r] = vld1q_s8(reinterpret_cast<const int8_t*>(in + 2));
      hi[r] = vld1q_s8(reinterpret_cast<const int8_t*>(in + 18));
    }
    StoreGroups(lo[0], lo[1], lo[2], lo[3], dst[b].qs);
    StoreGroups(hi[0], hi[1], hi[2], hi[3], dst[b].qs + 4);
  }
}

void DotPanelQ8_0(const PanelQ8_0* queries, const PanelQ8_0* keys,
                  int64_t nblocks, float out[4][4]) {
  float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
  for (int64_t b = 0; b < nblocks; ++b) {
    int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
#pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) {
      const int8x16_t k = vld1q_s8(keys[b].qs[g]);
      const int8x16_t q = vld1q_s8(queries[b].qs[g]);
      s0 = vdotq_laneq_s32(s0, k, q, 0);
      s1 = vdotq_laneq_s32(s1, k, q, 1);
      s2 = vdotq_laneq_s32(s2, k, q, 2);
      s3 = vdotq_laneq_s32(s3, k, q, 3);
    }
    const float32x4_t kd = vld1q_f32(keys[b].d);
    const float32x4_t qd = vld1q_f32(queries[b].d);
    f0 = vfmaq_f32(f0, vcvtq_f32_s32(s0), vmulq_laneq_f32(kd, qd, 0));
    f1 = vfmaq_f32(f1, vcvtq_f32_s32(s1), vmulq_laneq_f32(kd, qd, 1));
    f2 = vfmaq_f32(f2, vcvtq_f32_s32(s2), vmulq_laneq_f32(kd, qd, 2));
    f3 = vfmaq_f32(f3, vcvtq_f32_s32(s3), vmulq_laneq_f32(kd, qd, 3));
  }
  vst1q_f32(out[0], f0);
  vst1q_f32(out[1], f1);
  vst1q_f32(out[2], f2);
  vst1q_f32(out[3], f3);
}

namespace {

template <int kQueries>
void DotKeys4(const uint8_t* const* queries, const float* q_scale,
              const uint8_t* const* keys, int64_t nblocks, float* out,
              int64_t out_stride) {
  float32x4_t f[kQueries];
  for (auto& v : f) v = vdupq_n_f32(0.0f);
  for (int64_t b = 0; b < nblocks; ++b) {
    int8x16_t lo[4], hi[4];
    uint16_t scale[4];
    for (int k = 0; k < 4; ++k) {
      const uint8_t* in = keys[k] + b * kQ8_0Bytes;
      std::memcpy(&scale[k], in, sizeof(scale[k]));
      lo[k] = vld1q_s8(reinterpret_cast<const int8_t*>(in + 2));
      hi[k] = vld1q_s8(reinterpret_cast<const int8_t*>(in + 18));
    }
    const float32x4_t kd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(scale)));
    for (int i = 0; i < kQueries; ++i) {
      const uint8_t* in = queries[i] + b * kQ8_0Bytes;
      const int8x16_t q0 = vld1q_s8(reinterpret_cast<const int8_t*>(in + 2));
      const int8x16_t q1 = vld1q_s8(reinterpret_cast<const int8_t*>(in + 18));
      int32x4_t s[4];
      for (int k = 0; k < 4; ++k) {
        s[k] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, lo[k]), q1, hi[k]);
      }
      const int32x4_t sum =
          vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
      f[i] = vfmaq_f32(f[i], vcvtq_f32_s32(sum),
                       vmulq_n_f32(kd, q_scale[i * nblocks + b]));
    }
  }
  for (int i = 0; i < kQueries; ++i) vst1q_f32(out + i * out_stride, f[i]);
}

}  // namespace

void DotKeys4Q8_0(const uint8_t* const* queries, const float* q_scale,
                  int count, const uint8_t* const* keys, int64_t nblocks,
                  float* out, int64_t out_stride) {
  switch (count) {
    case 1:
      DotKeys4<1>(queries, q_scale, keys, nblocks, out, out_stride);
      return;
    case 2:
      DotKeys4<2>(queries, q_scale, keys, nblocks, out, out_stride);
      return;
    case 3:
      DotKeys4<3>(queries, q_scale, keys, nblocks, out, out_stride);
      return;
    default:
      DotKeys4<4>(queries, q_scale, keys, nblocks, out, out_stride);
      return;
  }
}

void DotRowsF32(const float* q, const float* k, int64_t np, int64_t cols,
                float* out) {
  int64_t p = 0;
  for (; p + 4 <= np; p += 4) {
    const float* k0 = k + p * cols;
    const float* k1 = k0 + cols;
    const float* k2 = k1 + cols;
    const float* k3 = k2 + cols;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    float32x4_t b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    int64_t c = 0;
    for (; c + 8 <= cols; c += 8) {
      const float32x4_t x = vld1q_f32(q + c), y = vld1q_f32(q + c + 4);
      a0 = vfmaq_f32(a0, x, vld1q_f32(k0 + c));
      a1 = vfmaq_f32(a1, x, vld1q_f32(k1 + c));
      a2 = vfmaq_f32(a2, x, vld1q_f32(k2 + c));
      a3 = vfmaq_f32(a3, x, vld1q_f32(k3 + c));
      b0 = vfmaq_f32(b0, y, vld1q_f32(k0 + c + 4));
      b1 = vfmaq_f32(b1, y, vld1q_f32(k1 + c + 4));
      b2 = vfmaq_f32(b2, y, vld1q_f32(k2 + c + 4));
      b3 = vfmaq_f32(b3, y, vld1q_f32(k3 + c + 4));
    }
    const float32x4_t s =
        vpaddq_f32(vpaddq_f32(vaddq_f32(a0, b0), vaddq_f32(a1, b1)),
                   vpaddq_f32(vaddq_f32(a2, b2), vaddq_f32(a3, b3)));
    vst1q_f32(out + p, s);
    for (; c < cols; ++c) {
      out[p] += q[c] * k0[c];
      out[p + 1] += q[c] * k1[c];
      out[p + 2] += q[c] * k2[c];
      out[p + 3] += q[c] * k3[c];
    }
  }
  for (; p < np; ++p) out[p] = DotF32_F32(k + p * cols, q, cols);
}

void MixRowsF32(const float* w, const float* v, int64_t np, int64_t cols,
                float* out) {
  constexpr int64_t kStep = 32;  // 8 registers hide the 4-cycle FMLA latency
  int64_t c = 0;
  for (; c + kStep <= cols; c += kStep) {
    float32x4_t o[8];
    for (int i = 0; i < 8; ++i) o[i] = vld1q_f32(out + c + i * 4);
    for (int64_t p = 0; p < np; ++p) {
      const float32x4_t wp = vld1q_dup_f32(w + p);
      const float* vp = v + p * cols + c;
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        o[i] = vfmaq_f32(o[i], vld1q_f32(vp + i * 4), wp);
      }
    }
    for (int i = 0; i < 8; ++i) vst1q_f32(out + c + i * 4, o[i]);
  }
  for (; c < cols; ++c) {
    for (int64_t p = 0; p < np; ++p) out[c] += w[p] * v[p * cols + c];
  }
}

void PackValuesQ8_0(const uint8_t* const* rows_ptr, int rows, int64_t nblocks,
                    PanelQ8_0* dst) {
  for (int64_t b = 0; b < nblocks; ++b) {
    int8x16_t v[2][4];
    for (int r = 0; r < 4; ++r) {
      if (r >= rows) {
        v[0][r] = v[1][r] = vdupq_n_s8(0);
        dst[b].d[r] = 0.0f;
        continue;
      }
      const uint8_t* in = rows_ptr[r] + b * kQ8_0Bytes;
      float16_t scale;
      std::memcpy(&scale, in, sizeof(scale));
      dst[b].d[r] = float(scale);
      v[0][r] = vld1q_s8(reinterpret_cast<const int8_t*>(in + 2));
      v[1][r] = vld1q_s8(reinterpret_cast<const int8_t*>(in + 18));
    }
    for (int h = 0; h < 2; ++h) {
      const int8x16_t a0 = vzip1q_s8(v[h][0], v[h][2]);
      const int8x16_t a1 = vzip2q_s8(v[h][0], v[h][2]);
      const int8x16_t b0 = vzip1q_s8(v[h][1], v[h][3]);
      const int8x16_t b1 = vzip2q_s8(v[h][1], v[h][3]);
      vst1q_s8(dst[b].qs[h * 4 + 0], vzip1q_s8(a0, b0));
      vst1q_s8(dst[b].qs[h * 4 + 1], vzip2q_s8(a0, b0));
      vst1q_s8(dst[b].qs[h * 4 + 2], vzip1q_s8(a1, b1));
      vst1q_s8(dst[b].qs[h * 4 + 3], vzip2q_s8(a1, b1));
    }
  }
}

void MixPanelsQ8_0(const float* w, const PanelQ8_0* v, int64_t np,
                   int64_t nblocks, float* out) {
  // Signed int14 split: hi = q >> 7 ([-127, 127]), lo = q - (hi << 7) ([0, 127]).
  // Peak uses |s| so negative attention weights or scales are never dropped.
  constexpr int kLowBits = 7;
  constexpr float kMaxWeight = 16255.0f;
  const int64_t panels = np / 4;
  for (int64_t b = 0; b < nblocks; ++b) {
    // Weight times block scale, as signed integers relative to peak |scaled|.
    float scaled[kMixMaxPositions];
    float32x4_t peak = vdupq_n_f32(0.0f);
    for (int64_t k = 0; k < panels; ++k) {
      const float32x4_t s =
          vmulq_f32(vld1q_f32(w + k * 4), vld1q_f32(v[k * nblocks + b].d));
      vst1q_f32(scaled + k * 4, s);
      peak = vmaxq_f32(peak, vabsq_f32(s));
    }
    const float max_weight = vmaxvq_f32(peak);
    if (!(max_weight > 0.0f)) continue;
    const float to_int = kMaxWeight / max_weight;
    if (!(to_int < INFINITY)) continue;  // denormal weights add nothing
    int32x4_t hi[8], lo[8];
    for (int i = 0; i < 8; ++i) hi[i] = lo[i] = vdupq_n_s32(0);
    for (int64_t k = 0; k < panels; ++k) {
      const int32x4_t q =
          vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(scaled + k * 4), to_int));
      const int32x4_t qh = vshrq_n_s32(q, kLowBits);
      const int32x4_t ql = vsubq_s32(q, vshlq_n_s32(qh, kLowBits));
      const int16x4_t h16 = vmovn_s32(qh);
      const int16x4_t l16 = vmovn_s32(ql);
      const int8x8_t h8 = vmovn_s16(vcombine_s16(h16, h16));
      const int8x8_t l8 = vmovn_s16(vcombine_s16(l16, l16));
      const int8x16_t wh = vcombine_s8(h8, h8);
      const int8x16_t wl = vcombine_s8(l8, l8);
      const PanelQ8_0& panel = v[k * nblocks + b];
#pragma clang loop unroll(full)
      for (int i = 0; i < 8; ++i) {
        const int8x16_t x = vld1q_s8(panel.qs[i]);
        hi[i] = vdotq_s32(hi[i], x, wh);
        lo[i] = vdotq_s32(lo[i], x, wl);
      }
    }
    const float32x4_t back = vdupq_n_f32(max_weight / kMaxWeight);
    float* o = out + b * kQ8_0Block;
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      const int32x4_t sum = vaddq_s32(vshlq_n_s32(hi[i], kLowBits), lo[i]);
      vst1q_f32(o + i * 4,
                vfmaq_f32(vld1q_f32(o + i * 4), vcvtq_f32_s32(sum), back));
    }
  }
}

void HalfToFloatRow(const uint16_t* src, float* dst, int64_t n) {
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
    vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
    vst1q_f32(dst + i + 4, vcvt_high_f32_f16(h));
  }
  for (; i < n; ++i) {
    float16_t h;
    std::memcpy(&h, src + i, sizeof(h));
    dst[i] = float(h);
  }
}

void FloatToHalfRow(const float* src, uint16_t* dst, int64_t n) {
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const float16x8_t h = vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(src + i)),
                                            vld1q_f32(src + i + 4));
    vst1q_u16(dst + i, vreinterpretq_u16_f16(h));
  }
  for (; i < n; ++i) {
    const float16_t h = float16_t(src[i]);
    std::memcpy(dst + i, &h, sizeof(h));
  }
}

}  // namespace odana::cpu::arm64
