// Shared block decoders for Inkling's weight types (ARCHITECTURE 5.3.8),
// included by linear_iq.comp and moe_iq.comp after they declare
//   W[] (uint, packed blocks) and G[] (uint, core/quants/iq_grids.h tables).
// Provides kBlockValues / kBlockBytes for the QTYPE_* the includer defines
// and Decode8(base, j, v): values 8 * j .. 8 * j + 7 of the block at byte
// offset base, with llama.cpp ggml-quants.c dequantize_row_* formulas.
//
// Extending: a new type is a size pair and a Decode8 branch here.

// Word offsets of the tables in Grid (sizes: iq_grids.h; 2 words per 8-byte
// row, 1 per 4-byte row). Must match VkBackend's upload order.
const uint kIq2xxsGrid = 0u;     // 256 rows x 2 words
const uint kIq2xsGrid = 512u;    // 512 rows x 2 words
const uint kIq1sGrid = 1536u;    // 2048 rows x 2 words
const uint kIq3xxsGrid = 5632u;  // 256 rows x 1 word
const uint kIq3sGrid = 5888u;    // 512 rows x 1 word
const uint kKsigns = 6400u;      // 128 bytes = 32 words
const uint kIq2sGrid = 6432u;    // 1024 rows x 2 words

#if defined(QTYPE_IQ2_XXS)
const uint kBlockValues = 256u;
const uint kBlockBytes = 66u;
#elif defined(QTYPE_IQ2_XS)
const uint kBlockValues = 256u;
const uint kBlockBytes = 74u;
#elif defined(QTYPE_IQ2_S)
const uint kBlockValues = 256u;
const uint kBlockBytes = 82u;
#elif defined(QTYPE_IQ1_S)
const uint kBlockValues = 256u;
const uint kBlockBytes = 50u;
#elif defined(QTYPE_IQ1_M)
const uint kBlockValues = 256u;
const uint kBlockBytes = 56u;
#elif defined(QTYPE_Q4_0)
const uint kBlockValues = 32u;
const uint kBlockBytes = 18u;
#elif defined(QTYPE_Q4_1)
const uint kBlockValues = 32u;
const uint kBlockBytes = 20u;
#elif defined(QTYPE_Q5_0)
const uint kBlockValues = 32u;
const uint kBlockBytes = 22u;
#elif defined(QTYPE_Q5_1)
const uint kBlockValues = 32u;
const uint kBlockBytes = 24u;
#elif defined(QTYPE_Q2_K)
const uint kBlockValues = 256u;
const uint kBlockBytes = 84u;
#elif defined(QTYPE_Q3_K)
const uint kBlockValues = 256u;
const uint kBlockBytes = 110u;
#elif defined(QTYPE_Q4_K)
const uint kBlockValues = 256u;
const uint kBlockBytes = 144u;
#elif defined(QTYPE_Q5_K)
const uint kBlockValues = 256u;
const uint kBlockBytes = 176u;
#elif defined(QTYPE_Q6_K)
const uint kBlockValues = 256u;
const uint kBlockBytes = 210u;
#elif defined(QTYPE_Q8_0)
const uint kBlockValues = 32u;
const uint kBlockBytes = 34u;
#elif defined(QTYPE_IQ3_XXS)
const uint kBlockValues = 256u;
const uint kBlockBytes = 98u;
#elif defined(QTYPE_IQ3_S)
const uint kBlockValues = 256u;
const uint kBlockBytes = 110u;
#elif defined(QTYPE_IQ4_XS)
const uint kBlockValues = 256u;
const uint kBlockBytes = 136u;
#elif defined(QTYPE_NVFP4)
const uint kBlockValues = 64u;
const uint kBlockBytes = 36u;
#elif defined(QTYPE_MXFP4)
const uint kBlockValues = 32u;
const uint kBlockBytes = 17u;
#elif defined(QTYPE_IQ4_NL)
const uint kBlockValues = 32u;
const uint kBlockBytes = 18u;
#elif defined(QTYPE_Q2_0)
const uint kBlockValues = 64u;
const uint kBlockBytes = 18u;
#elif defined(QTYPE_BF16)
const uint kBlockValues = 8u;  // no blocks: one 8-value group = 16 bytes
const uint kBlockBytes = 16u;
#elif defined(QTYPE_F32)
const uint kBlockValues = 8u;  // one 8-value group = 32 bytes
const uint kBlockBytes = 32u;
#elif defined(QTYPE_PUP_TERNARY)
const uint kBlockValues = 256u;  // 52 trit + 2 fp16 + 16 step bytes
const uint kBlockBytes = 70u;
#elif defined(QTYPE_PUP_INT8)
const uint kBlockValues = 128u;  // 128 uint8 + 2 fp16 scale
const uint kBlockBytes = 130u;
#elif defined(QTYPE_PTQ1_0)
const uint kBlockValues = 128u;  // 26 trit + 2 fp16 scale
const uint kBlockBytes = 28u;
#elif defined(QTYPE_Q1_0_G128)
const uint kBlockValues = 128u;  // 16 sign bytes + 2 fp16 scale
const uint kBlockBytes = 18u;
#else
#error "define one QTYPE_*"
#endif
const uint kGroupsPerBlock = kBlockValues / 8u;
const float kIq1sDelta = 0.125;  // IQ1S_DELTA (ggml-common.h)

uint ByteAt(uint offset) { return (W[offset >> 2u] >> ((offset & 3u) * 8u)) & 0xffu; }

/// Little-endian uint16 at an even byte offset (never straddles a word).
uint U16At(uint offset) { return (W[offset >> 2u] >> ((offset & 3u) * 8u)) & 0xffffu; }

/// Little-endian uint32 at any byte offset.
uint U32At(uint offset) {
  uint shift = (offset & 3u) * 8u;
  uint lo = W[offset >> 2u];
  if (shift == 0u) return lo;
  return (lo >> shift) | (W[(offset >> 2u) + 1u] << (32u - shift));
}

float HalfAt(uint offset) { return unpackHalf2x16(U16At(offset)).x; }

/// Byte k (0..7) of an 8-byte grid row starting at word w.
uint GridByte8(uint w, uint k) { return (G[w + (k >> 2u)] >> ((k & 3u) * 8u)) & 0xffu; }

/// Byte k (0..3) of a 4-byte grid row at word w.
uint GridByte4(uint w, uint k) { return (G[w] >> (k * 8u)) & 0xffu; }

/// ksigns_iq2xs[i]: 8 sign bits for 7 stored bits (bit k set = value k negative).
uint Ksigns(uint i) { return (G[kKsigns + (i >> 2u)] >> ((i & 3u) * 8u)) & 0xffu; }

float Sign(uint bits, uint k) { return ((bits >> k) & 1u) != 0u ? -1.0 : 1.0; }

/// Values 8 * j .. 8 * j + 7 of the block at byte `base`.
void Decode8(uint base, uint j, out float v[8]) {
#if defined(QTYPE_IQ2_XXS)
  // qs: 8 groups of 32 values, each 2 x uint32: 4 grid indices | 4 x 7 sign
  // bits + 4-bit scale (dequantize_row_iq2_xxs).
  uint ib32 = j >> 2u, l = j & 3u;
  uint at = base + 2u + 8u * ib32;
  uint aux = U32At(at + 4u);
  float db = HalfAt(base) * (0.5 + float(aux >> 28u)) * 0.25;
  uint row = kIq2xxsGrid + 2u * ByteAt(at + l);
  uint signs = Ksigns((aux >> (7u * l)) & 127u);
  for (uint k = 0u; k < 8u; ++k) v[k] = db * float(GridByte8(row, k)) * Sign(signs, k);
#elif defined(QTYPE_IQ2_XS)
  // qs: uint16 per group (9-bit grid index | 7 sign bits); scales: one byte
  // per 32 values, low nibble for groups 0-1, high for 2-3.
  uint ib32 = j >> 2u, l = j & 3u;
  uint q = U16At(base + 2u + 2u * j);
  uint sc = (ByteAt(base + 66u + ib32) >> (4u * (l >> 1u))) & 15u;
  float db = HalfAt(base) * (0.5 + float(sc)) * 0.25;
  uint row = kIq2xsGrid + 2u * (q & 511u);
  uint signs = Ksigns(q >> 9u);
  for (uint k = 0u; k < 8u; ++k) v[k] = db * float(GridByte8(row, k)) * Sign(signs, k);
#elif defined(QTYPE_IQ2_S)
  // qs: 32 low index bytes, then 32 sign bytes (one per group); qh: one byte
  // per 32 values holding 2 high index bits per group; scales: nibble pair
  // per 32 values like IQ2_XS (dequantize_row_iq2_s).
  uint ib32 = j >> 2u, l = j & 3u;
  uint qh = ByteAt(base + 66u + ib32);
  uint sc = (ByteAt(base + 74u + ib32) >> (4u * (l >> 1u))) & 15u;
  float db = HalfAt(base) * (0.5 + float(sc)) * 0.25;
  uint index = ByteAt(base + 2u + j) | ((qh << (8u - 2u * l)) & 0x300u);
  uint row = kIq2sGrid + 2u * index;
  uint signs = ByteAt(base + 34u + j);
  for (uint k = 0u; k < 8u; ++k) v[k] = db * float(GridByte8(row, k)) * Sign(signs, k);
#elif defined(QTYPE_IQ1_S)
  // qs: one byte per group (low 8 index bits); qh: uint16 per 32 values with
  // 3 high index bits per group, 3-bit scale (bits 12-14), delta sign (15).
  uint ib = j >> 2u, l = j & 3u;
  uint qh = U16At(base + 34u + 2u * ib);
  float dl = HalfAt(base) * float(2u * ((qh >> 12u) & 7u) + 1u);
  float delta = (qh & 0x8000u) != 0u ? -kIq1sDelta : kIq1sDelta;
  uint index = ByteAt(base + 2u + j) | (((qh >> (3u * l)) & 7u) << 8u);
  uint row = kIq1sGrid + 2u * index;
  for (uint k = 0u; k < 8u; ++k) {
    int g = int(GridByte8(row, k) << 24u) >> 24;  // int8 -1/0/+1
    v[k] = dl * (float(g) + delta);
  }
#elif defined(QTYPE_IQ1_M)
  // No leading d: qs (32 bytes, low 8 index bits per group), qh (2 bytes
  // per 32 values: per group 3 high index bits + a delta sign bit, low
  // nibble for even groups, high for odd), scales (4 x uint16: 3-bit scales
  // in 6-bit pairs; the fp16 d sits in the top nibbles of the 4 words)
  // (dequantize_row_iq1_m).
  uint ib = j >> 2u, l = j & 3u;
  uint s0 = U16At(base + 48u), s1 = U16At(base + 50u);
  uint s2 = U16At(base + 52u), s3 = U16At(base + 54u);
  uint d_bits = (s0 >> 12u) | ((s1 >> 8u) & 0xf0u) | ((s2 >> 4u) & 0xf00u) | (s3 & 0xf000u);
  float d = unpackHalf2x16(d_bits).x;
  uint sc = U16At(base + 48u + 2u * (ib >> 1u)) >> (6u * (ib & 1u) + 3u * (l >> 1u));
  float dl = d * float(2u * (sc & 7u) + 1u);
  uint qh = ByteAt(base + 32u + 2u * ib + (l >> 1u)) >> (4u * (l & 1u));
  float delta = (qh & 8u) != 0u ? -kIq1sDelta : kIq1sDelta;
  uint index = ByteAt(base + j) | ((qh & 7u) << 8u);
  uint row = kIq1sGrid + 2u * index;
  for (uint k = 0u; k < 8u; ++k) {
    int g = int(GridByte8(row, k) << 24u) >> 24;  // int8 -1/0/+1
    v[k] = dl * (float(g) + delta);
  }
#elif defined(QTYPE_Q2_K)
  // 16 scale bytes (low 4 = scale, high 4 = min), 64 qs bytes, fp16 d, dmin.
  uint half_idx = j >> 4u;
  uint in_half = j & 15u;
  uint s_idx = in_half >> 1u;
  uint sc = ByteAt(base + half_idx * 8u + s_idx);
  float dl = HalfAt(base + 80u) * float(sc & 15u);
  float ml = HalfAt(base + 82u) * float(sc >> 4u);
  uint shift = 2u * (s_idx >> 1u);
  uint qoff = base + 16u + 32u * half_idx + 16u * (s_idx & 1u) +
              8u * (in_half & 1u);
  for (uint k = 0u; k < 8u; ++k) {
    v[k] = dl * float((ByteAt(qoff + k) >> shift) & 3u) - ml;
  }
#elif defined(QTYPE_Q3_K)
  // 32 hmask bytes, 64 qs bytes, 12 packed 6-bit scale bytes (-32), fp16 d.
  uint half_idx = j >> 4u;
  uint in_half = j & 15u;
  uint s_idx = in_half >> 1u;
  uint is_ = half_idx * 8u + s_idx;
  uint lo_byte = ByteAt(base + 96u + (is_ & 7u));
  uint lo4 = (is_ & 8u) != 0u ? (lo_byte >> 4u) : (lo_byte & 15u);
  uint hi_byte = ByteAt(base + 104u + (is_ & 3u));
  uint hi2 = (hi_byte >> (2u * (is_ >> 2u))) & 3u;
  int sc = int(lo4 | (hi2 << 4u)) - 32;
  float dl = HalfAt(base + 108u) * float(sc);
  uint pair = s_idx >> 1u;
  uint shift = 2u * pair;
  uint m = 1u << (4u * half_idx + pair);
  uint qoff = base + 32u + 32u * half_idx + 16u * (s_idx & 1u) +
              8u * (in_half & 1u);
  uint hoff = base + 16u * (s_idx & 1u) + 8u * (in_half & 1u);
  for (uint k = 0u; k < 8u; ++k) {
    int q = int((ByteAt(qoff + k) >> shift) & 3u) -
            ((ByteAt(hoff + k) & m) != 0u ? 0 : 4);
    v[k] = dl * float(q);
  }
#elif defined(QTYPE_Q4_K)
  // fp16 d, fp16 dmin, 12 bytes of 6-bit scales / mins (get_scale_min_k4),
  // then 128 bytes: per 64 values 32 bytes, low nibbles first 32 values,
  // high nibbles the next 32 (dequantize_row_q4_K).
  uint chunk = j >> 3u, high = (j >> 2u) & 1u;
  uint is = 2u * chunk + high;
  uint sc, mn;
  if (is < 4u) {
    sc = ByteAt(base + 4u + is) & 63u;
    mn = ByteAt(base + 8u + is) & 63u;
  } else {
    sc = (ByteAt(base + 8u + is) & 15u) | ((ByteAt(base + is) >> 6u) << 4u);
    mn = (ByteAt(base + 8u + is) >> 4u) | ((ByteAt(base + 4u + is) >> 6u) << 4u);
  }
  float d = HalfAt(base) * float(sc);
  float m = HalfAt(base + 2u) * float(mn);
  uint at = base + 16u + 32u * chunk + 8u * (j & 3u);
  for (uint k = 0u; k < 8u; ++k) v[k] = d * float((ByteAt(at + k) >> (4u * high)) & 15u) - m;
#elif defined(QTYPE_IQ3_XXS)
  // qs: 2 grid indices (4 values each) per group; then per 32 values a uint32
  // of 4 x 7 sign bits + 4-bit scale.
  uint ib32 = j >> 2u, l = j & 3u;
  uint aux = U32At(base + 66u + 4u * ib32);
  float db = HalfAt(base) * (0.5 + float(aux >> 28u)) * 0.5;
  uint signs = Ksigns((aux >> (7u * l)) & 127u);
  uint row1 = kIq3xxsGrid + ByteAt(base + 2u + 2u * j);
  uint row2 = kIq3xxsGrid + ByteAt(base + 3u + 2u * j);
  for (uint k = 0u; k < 4u; ++k) {
    v[k] = db * float(GridByte4(row1, k)) * Sign(signs, k);
    v[k + 4u] = db * float(GridByte4(row2, k)) * Sign(signs, k + 4u);
  }
#elif defined(QTYPE_IQ3_S)
  // qs: 2 low index bytes per group; qh: one byte per 32 values (bit 2l and
  // 2l+1 are the 9th bits); signs: one byte per group; scales: nibble per 32.
  uint ib32 = j >> 2u, l = j & 3u;
  uint qh = ByteAt(base + 66u + ib32);
  uint sc = (ByteAt(base + 106u + (ib32 >> 1u)) >> (4u * (ib32 & 1u))) & 15u;
  float db = HalfAt(base) * float(1u + 2u * sc);
  uint signs = ByteAt(base + 74u + j);
  uint row1 = kIq3sGrid + (ByteAt(base + 2u + 2u * j) | ((qh << (8u - 2u * l)) & 256u));
  uint row2 = kIq3sGrid + (ByteAt(base + 3u + 2u * j) | ((qh << (7u - 2u * l)) & 256u));
  for (uint k = 0u; k < 4u; ++k) {
    v[k] = db * float(GridByte4(row1, k)) * Sign(signs, k);
    v[k + 4u] = db * float(GridByte4(row2, k)) * Sign(signs, k + 4u);
  }
#elif defined(QTYPE_IQ4_XS)
  // fp16 d, uint16 scales_h (2 high bits per 32 values), 4 bytes scales_l
  // (nibble per 32 values), then 16 bytes per 32 values: low nibbles are
  // values 0-15, high nibbles 16-31; level = kvalues_iq4nl
  // (dequantize_row_iq4_xs). 6-bit scale minus 32.
  const float kLevels[16] = float[16](-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
                                      1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
  uint ib = j >> 2u, sub = j & 3u;
  uint ls = ((ByteAt(base + 4u + (ib >> 1u)) >> (4u * (ib & 1u))) & 15u) |
            (((U16At(base + 2u) >> (2u * ib)) & 3u) << 4u);
  float dl = HalfAt(base) * float(int(ls) - 32);
  uint at = base + 8u + 16u * ib + 8u * (sub & 1u);
  uint shift = 4u * (sub >> 1u);
  for (uint k = 0u; k < 8u; ++k) v[k] = dl * kLevels[(ByteAt(at + k) >> shift) & 15u];
#elif defined(QTYPE_NVFP4)
  // 4 UE4M3 scale bytes (one per 16 values), then 8 bytes per 16 values:
  // low nibbles are values 0-7, high nibbles 8-15 (dequantize_row_nvfp4).
  const float kValues[16] = float[16](0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
                                      0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);
  uint s = j >> 1u, high = j & 1u;
  uint e = ByteAt(base + s);
  float d = 0.0;
  if (e != 0u && e != 0x7fu) {  // ggml_ue4m3_to_fp32, with its 0.5 factor
    uint ex = (e >> 3u) & 15u;
    float man = float(e & 7u);
    d = (ex == 0u ? ldexp(man, -9) : ldexp(1.0 + man / 8.0, int(ex) - 7)) * 0.5;
  }
  for (uint k = 0u; k < 8u; ++k) {
    uint q = (ByteAt(base + 4u + 8u * s + k) >> (4u * high)) & 15u;
    v[k] = kValues[q] * d;
  }
#elif defined(QTYPE_MXFP4)
  // E8M0 scale byte e, then 16 bytes: low nibbles are values 0-15, high
  // nibbles 16-31 (dequantize_row_mxfp4). The FP4 table is doubled
  // (kvalues_mxfp4), so the scale is ggml_e8m0_to_fp32_half: 2^(e - 128).
  const float kValues[16] = float[16](0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
                                      0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);
  float d = ldexp(1.0, int(ByteAt(base)) - 128);
  uint at = base + 1u + 8u * (j & 1u);
  uint shift = 4u * (j >> 1u);
  for (uint k = 0u; k < 8u; ++k) v[k] = kValues[(ByteAt(at + k) >> shift) & 15u] * d;
#elif defined(QTYPE_IQ4_NL)
  // fp16 d, then 16 bytes: low nibbles are values 0-15, high nibbles
  // 16-31; level = kvalues_iq4nl (dequantize_row_iq4_nl).
  const float kLevels[16] = float[16](-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
                                      1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
  float d = HalfAt(base);
  uint at = base + 2u + 8u * (j & 1u);
  uint shift = 4u * (j >> 1u);
  for (uint k = 0u; k < 8u; ++k) v[k] = d * kLevels[(ByteAt(at + k) >> shift) & 15u];
#elif defined(QTYPE_Q2_0)
  // fp16 d, then 2 bits per value from the low bits up: value (q - 1) * d.
  float d = HalfAt(base);
  uint bits = U16At(base + 2u + 2u * j);
  for (uint k = 0u; k < 8u; ++k) v[k] = float(int((bits >> (2u * k)) & 3u) - 1) * d;
#elif defined(QTYPE_BF16)
  // 8 bf16 values = 4 aligned words (rows are a multiple of 8 values).
  for (uint k = 0u; k < 4u; ++k) {
    uint w = W[(base >> 2u) + k];
    v[2u * k] = uintBitsToFloat(w << 16u);
    v[2u * k + 1u] = uintBitsToFloat(w & 0xffff0000u);
  }
#elif defined(QTYPE_F32)
  for (uint k = 0u; k < 8u; ++k) v[k] = uintBitsToFloat(W[(base >> 2u) + k]);
#elif defined(QTYPE_Q5_K)
  float d = HalfAt(base);
  float dmin = HalfAt(base + 2u);
  uint pair = j >> 3u;
  uint sub = (j >> 2u) & 1u;
  uint is = 2u * pair + sub;
  uint sc = 0u, mn = 0u;
  if (is < 4u) {
    sc = ByteAt(base + 4u + is) & 63u;
    mn = ByteAt(base + 4u + is + 4u) & 63u;
  } else {
    sc = (ByteAt(base + 4u + is + 4u) & 15u) |
         ((ByteAt(base + 4u + is - 4u) >> 6u) << 4u);
    mn = (ByteAt(base + 4u + is + 4u) >> 4u) |
         ((ByteAt(base + 4u + is) >> 6u) << 4u);
  }
  float d1 = d * float(sc);
  float m1 = dmin * float(mn);
  uint qoff = base + 48u + 32u * pair + 8u * (j & 3u);
  uint qhoff = base + 16u + 8u * (j & 3u);
  uint hbit = 1u << (2u * pair + sub);
  uint shift = 4u * sub;
  for (uint k = 0u; k < 8u; ++k) {
    uint q = (ByteAt(qoff + k) >> shift) & 15u;
    if ((ByteAt(qhoff + k) & hbit) != 0u) q += 16u;
    v[k] = d1 * float(q) - m1;
  }
#elif defined(QTYPE_Q6_K)
  uint half_idx = j >> 4u;        // 0 or 1 (128 values per half)
  uint in_half = j & 15u;         // 0..15 (16 groups of 8)
  uint qgrp = in_half >> 2u;      // 0..3 (32 values each)
  uint l0 = (in_half & 3u) * 8u;  // 0, 8, 16, 24
  float d = HalfAt(base + 208u);
  uint ql_base = base + 64u * half_idx + ((qgrp & 1u) != 0u ? 32u : 0u);
  uint qh_base = base + 128u + 32u * half_idx;
  uint sc_base = base + 192u + 8u * half_idx + 2u * qgrp;
  uint ql_shift = qgrp >= 2u ? 4u : 0u;
  uint qh_shift = 2u * qgrp;
  for (uint k = 0u; k < 8u; ++k) {
    uint l = l0 + k;
    uint is = l >> 4u;
    int sc = int(ByteAt(sc_base + is));
    if (sc >= 128) sc -= 256;
    uint q = ((ByteAt(ql_base + l) >> ql_shift) & 15u) |
             (((ByteAt(qh_base + l) >> qh_shift) & 3u) << 4u);
    v[k] = d * float(sc) * float(int(q) - 32);
  }
#elif defined(QTYPE_Q4_0)
  float d = HalfAt(base);
  uint at = base + 2u + 8u * (j & 1u);
  uint shift = 4u * (j >> 1u);
  for (uint k = 0u; k < 8u; ++k) {
    v[k] = float(int((ByteAt(at + k) >> shift) & 15u) - 8) * d;
  }
#elif defined(QTYPE_Q4_1)
  float d = HalfAt(base);
  float m = HalfAt(base + 2u);
  uint at = base + 4u + 8u * (j & 1u);
  uint shift = 4u * (j >> 1u);
  for (uint k = 0u; k < 8u; ++k) {
    v[k] = float((ByteAt(at + k) >> shift) & 15u) * d + m;
  }
#elif defined(QTYPE_Q5_0)
  float d = HalfAt(base);
  uint qh = U32At(base + 2u);
  uint at = base + 6u + 8u * (j & 1u);
  uint shift = 4u * (j >> 1u);
  uint hbase = 8u * j;
  for (uint k = 0u; k < 8u; ++k) {
    uint q = ((ByteAt(at + k) >> shift) & 15u) | (((qh >> (hbase + k)) & 1u) << 4u);
    v[k] = float(int(q) - 16) * d;
  }
#elif defined(QTYPE_Q5_1)
  float d = HalfAt(base);
  float m = HalfAt(base + 2u);
  uint qh = U32At(base + 4u);
  uint at = base + 8u + 8u * (j & 1u);
  uint shift = 4u * (j >> 1u);
  uint hbase = 8u * j;
  for (uint k = 0u; k < 8u; ++k) {
    uint q = ((ByteAt(at + k) >> shift) & 15u) | (((qh >> (hbase + k)) & 1u) << 4u);
    v[k] = float(q) * d + m;
  }
#elif defined(QTYPE_Q8_0)
  float d = HalfAt(base);
  uint qoff = base + 2u + 8u * j;
  for (uint k = 0u; k < 8u; ++k) {
    int q = int(ByteAt(qoff + k));
    if (q >= 128) q -= 256;
    v[k] = d * float(q);
  }
#elif defined(QTYPE_PUP_TERNARY)
  const float kLevels[4] = float[4](-0.5, -0.15, 0.15, 0.5);
  float scale = HalfAt(base + 52u);
  uint first = j * 8u;
  for (uint hg = 0u; hg < 2u; ++hg) {
    uint g = (first >> 2u) + hg;
    uint code = (ByteAt(base + 54u + (g >> 2u)) >> (2u * (g & 3u))) & 3u;
    int tr[4];
    int nnz = 0;
    for (uint i = 0u; i < 4u; ++i) {
      uint idx = g * 4u + i;
      uint b = ByteAt(base + idx / 5u);
      uint rem = idx % 5u;
      for (uint r = 0u; r < rem; ++r) b /= 3u;
      int t = int(b % 3u) - 1;
      tr[i] = t;
      if (t != 0) ++nnz;
    }
    float step = clamp(1.0 + kLevels[code] * inversesqrt(float(max(1, nnz))), 0.125, 2.0);
    float mul = scale * step;
    for (uint i = 0u; i < 4u; ++i) v[hg * 4u + i] = float(tr[i]) * mul;
  }
#elif defined(QTYPE_PUP_INT8)
  float scale = HalfAt(base + 128u);
  uint first = j * 8u;
  for (uint k = 0u; k < 8u; ++k) v[k] = float(int(ByteAt(base + first + k)) - 127) * scale;
#elif defined(QTYPE_PTQ1_0)
  float scale = HalfAt(base + 26u);
  uint first = j * 8u;
  for (uint k = 0u; k < 8u; ++k) {
    uint idx = first + k;
    uint b = ByteAt(base + idx / 5u);
    uint rem = idx % 5u;
    for (uint r = 0u; r < rem; ++r) b /= 3u;
    v[k] = float(int(b % 3u) - 1) * scale;
  }
#elif defined(QTYPE_Q1_0_G128)
  float scale = HalfAt(base + 16u);
  uint b = ByteAt(base + j);
  for (uint k = 0u; k < 8u; ++k) v[k] = ((b >> k) & 1u) != 0u ? scale : -scale;
#endif
}

