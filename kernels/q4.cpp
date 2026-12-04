// Quantized matrix kernels for the in-browser engine probe (WebAssembly SIMD).
//
// What it computes: y = W x for a weight matrix W stored in a 4-bit block
// format, with x quantized to 8 bits per block (the scheme llama.cpp uses for
// Q4_0 x Q8_0 dot products). matvec_q4 is one token (decoding); matmul_q4 is
// several tokens at once (prompt processing), reusing each unpacked weight
// block for four tokens.
//
// Formats (one block = 32 consecutive values of a row):
//   weights:     16 bytes per block; byte i holds value i in its low nibble and
//                value i + 16 in its high nibble, both stored as q + 8 (0..15).
//                One float scale per block in a separate array (row-major).
//   activations: 32 int8 per block plus one float scale per block.
//
// Build: tools/build.py kernels (zig c++ -> wasm32, simd128; a second build
// adds relaxed-simd and defines ODANA_RELAXED_SIMD). No libc: memory comes from a
// bump allocator on top of memory.grow. Tests: tests/test_kernels_q4.py.
//
// Extending: a new quant format is one more unpack helper plus a matvec/matmul
// pair with the same signatures; keep the activation format so one quantize
// pass serves every kernel.

#include <stddef.h>
#include <stdint.h>
#include <wasm_simd128.h>

#define EXPORT(name) extern "C" __attribute__((export_name(name)))

namespace {

constexpr int kBlock = 32;         // values per quant block
constexpr int kBlockBytes = 16;    // packed 4-bit bytes per block
constexpr int kTokensPerPass = 4;  // tokens sharing one unpacked block
constexpr uint32_t kPageBytes = 65536;
constexpr float kInt8Max = 127.0f;

extern "C" unsigned char __heap_base;
uintptr_t heap_top = 0;

/// Sum of the four float lanes.
inline float HorizontalSum(v128_t v) {
  return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) +
         wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}

#ifndef ODANA_RELAXED_SIMD
/// Unpacked block: the 32 weights as signed int8 (low = values 0..15,
/// high = values 16..31), each in -8..7.
struct Unpacked {
  v128_t low;
  v128_t high;
};

/// Splits one packed block into signed nibbles.
inline Unpacked Unpack(const uint8_t* packed) {
  const v128_t q = wasm_v128_load(packed);
  const v128_t mask = wasm_i8x16_splat(0x0F);
  const v128_t offset = wasm_i8x16_splat(8);
  return {wasm_i8x16_sub(wasm_v128_and(q, mask), offset),
          wasm_i8x16_sub(wasm_u8x16_shr(q, 4), offset)};
}
#endif  // !ODANA_RELAXED_SIMD

/// Integer dot product of 16 int8 pairs, as four int32 partial sums.
inline v128_t Dot16(v128_t a, v128_t b) {
#ifdef ODANA_RELAXED_SIMD
  // a must be the activations (any int8); b the weights. relaxed_dot needs
  // its second operand in 0..127, so the caller passes weights + 8 and
  // removes 8 * sum(x) afterwards (see BlockDot).
  return wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a, b, wasm_i32x4_splat(0));
#else
  const v128_t lo = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(a),
                                         wasm_i16x8_extend_low_i8x16(b));
  const v128_t hi = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(a),
                                         wasm_i16x8_extend_high_i8x16(b));
  return wasm_i32x4_add(lo, hi);
#endif
}

/// Integer dot product of one weight block with one activation block.
/// Returns four int32 partial sums.
inline v128_t BlockDot(const uint8_t* packed, const int8_t* x) {
  const v128_t x0 = wasm_v128_load(x);
  const v128_t x1 = wasm_v128_load(x + 16);
#ifdef ODANA_RELAXED_SIMD
  const v128_t q = wasm_v128_load(packed);
  const v128_t mask = wasm_i8x16_splat(0x0F);
  const v128_t low = wasm_v128_and(q, mask);  // 0..15, i.e. w + 8
  const v128_t high = wasm_u8x16_shr(q, 4);   // 0..15
  v128_t acc = wasm_i32x4_add(Dot16(x0, low), Dot16(x1, high));
  // sum(x * (w + 8)) - 8 * sum(x) = sum(x * w)
  const v128_t ones = wasm_i8x16_splat(1);
  const v128_t xsum = wasm_i32x4_add(Dot16(x0, ones), Dot16(x1, ones));
  return wasm_i32x4_sub(acc, wasm_i32x4_shl(xsum, 3));
#else
  const Unpacked w = Unpack(packed);
  return wasm_i32x4_add(Dot16(w.low, x0), Dot16(w.high, x1));
#endif
}

}  // namespace

/// Reserves bytes on the heap (16-byte aligned), growing memory as needed.
/// Returns the address, or 0 when memory cannot grow (4 GiB wasm32 limit).
EXPORT("alloc") uintptr_t Alloc(uint32_t bytes) {
  if (heap_top == 0) heap_top = reinterpret_cast<uintptr_t>(&__heap_base);
  heap_top = (heap_top + 15) & ~uintptr_t(15);
  const uintptr_t start = heap_top;
  const uint64_t end = uint64_t(start) + bytes;
  const uint64_t have = uint64_t(__builtin_wasm_memory_size(0)) * kPageBytes;
  if (end > have) {
    const uint64_t pages = (end - have + kPageBytes - 1) / kPageBytes;
    if (__builtin_wasm_memory_grow(0, pages) == size_t(-1)) return 0;
  }
  heap_top = uintptr_t(end);
  return start;
}

/// Frees everything alloc() handed out.
EXPORT("reset_heap") void ResetHeap() { heap_top = 0; }

/// Fills bytes with xorshift noise (probe weights; real weights come from a
/// GGUF file).
EXPORT("fill_random")
void FillRandom(uint8_t* dst, uint32_t bytes, uint32_t seed) {
  uint32_t s = seed ? seed : 1u;
  for (uint32_t i = 0; i < bytes; ++i) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    dst[i] = uint8_t(s);
  }
}

/// Quantizes n floats (n a multiple of 32) to int8 blocks with one scale per
/// block (absolute maximum / 127).
EXPORT("quantize_q8")
void QuantizeQ8(const float* x, int8_t* xq, float* xd, int n) {
  for (int b = 0; b < n / kBlock; ++b) {
    float amax = 0.0f;
    for (int i = 0; i < kBlock; ++i) {
      const float v = x[b * kBlock + i];
      amax = v > amax ? v : (-v > amax ? -v : amax);
    }
    const float d = amax / kInt8Max;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    xd[b] = d;
    for (int i = 0; i < kBlock; ++i) {
      const float v = x[b * kBlock + i] * inv;
      xq[b * kBlock + i] = int8_t(v >= 0.0f ? v + 0.5f : v - 0.5f);
    }
  }
}

/// One token: out[r] = sum over blocks of wd[r, b] * xd[b] * dot(w, x).
/// rows: output rows; blocks: blocks per row (columns / 32).
EXPORT("matvec_q4")
void MatvecQ4(const uint8_t* wq, const float* wd, const int8_t* xq,
              const float* xd, float* out, int rows, int blocks) {
  for (int r = 0; r < rows; ++r) {
    const uint8_t* row_q = wq + size_t(r) * blocks * kBlockBytes;
    const float* row_d = wd + size_t(r) * blocks;
    v128_t acc = wasm_f32x4_splat(0.0f);
    for (int b = 0; b < blocks; ++b) {
      const v128_t dot = BlockDot(row_q + b * kBlockBytes, xq + b * kBlock);
      const v128_t scale = wasm_f32x4_splat(row_d[b] * xd[b]);
      acc = wasm_f32x4_add(
          acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(dot), scale));
    }
    out[r] = HorizontalSum(acc);
  }
}

/// Several tokens: out[t * rows + r] for t in 0..tokens-1 (tokens a multiple
/// of 4). xq/xd hold the tokens one after another (blocks * 32 values each).
EXPORT("matmul_q4")
void MatmulQ4(const uint8_t* wq, const float* wd, const int8_t* xq,
              const float* xd, float* out, int rows, int blocks, int tokens) {
  const size_t token_q = size_t(blocks) * kBlock;
  for (int r = 0; r < rows; ++r) {
    const uint8_t* row_q = wq + size_t(r) * blocks * kBlockBytes;
    const float* row_d = wd + size_t(r) * blocks;
    for (int t0 = 0; t0 < tokens; t0 += kTokensPerPass) {
      v128_t acc[kTokensPerPass];
      for (int k = 0; k < kTokensPerPass; ++k) acc[k] = wasm_f32x4_splat(0.0f);
      for (int b = 0; b < blocks; ++b) {
        const uint8_t* packed = row_q + b * kBlockBytes;
        for (int k = 0; k < kTokensPerPass; ++k) {
          const int t = t0 + k;
          const v128_t dot = BlockDot(packed, xq + t * token_q + b * kBlock);
          const v128_t scale = wasm_f32x4_splat(row_d[b] * xd[t * blocks + b]);
          acc[k] = wasm_f32x4_add(
              acc[k], wasm_f32x4_mul(wasm_f32x4_convert_i32x4(dot), scale));
        }
      }
      for (int k = 0; k < kTokensPerPass; ++k)
        out[size_t(t0 + k) * rows + r] = HorizontalSum(acc[k]);
    }
  }
}
