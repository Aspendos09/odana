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

/// One unpacked weight block: low = values 0..15, high = values 16..31.
/// SIMD128 build: signed -8..7. Relaxed build: stored nibbles 0..15 (w + 8),
/// because relaxed_dot needs its second operand in 0..127; the caller then
/// removes 8 * sum(x) (see BlockXsum8).
struct Weights {
  v128_t low;
  v128_t high;
};

/// Unpacks one packed block (see Weights).
inline Weights Unpack(const uint8_t* packed) {
  const v128_t q = wasm_v128_load(packed);
  const v128_t mask = wasm_i8x16_splat(0x0F);
  v128_t low = wasm_v128_and(q, mask);
  v128_t high = wasm_u8x16_shr(q, 4);
#ifndef ODANA_RELAXED_SIMD
  const v128_t offset = wasm_i8x16_splat(8);
  low = wasm_i8x16_sub(low, offset);
  high = wasm_i8x16_sub(high, offset);
#endif
  return {low, high};
}

#ifdef ODANA_RELAXED_SIMD
/// 8 * sum(x) of one activation block as four int32 lane partials, laid out
/// like BlockDot's lanes so the subtraction is exact per lane.
inline v128_t BlockXsum8(const int8_t* x) {
  const v128_t ones = wasm_i8x16_splat(1);
  v128_t sum = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_load(x), ones,
                                                      wasm_i32x4_splat(0));
  sum =
      wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_load(x + 16), ones, sum);
  return wasm_i32x4_shl(sum, 3);
}
#endif

/// Integer dot product sum(w * x) of one unpacked weight block with one
/// activation block, as four int32 partial sums. xsum8 is BlockXsum8(x) in
/// the relaxed build (ignored otherwise); accumulators are chained.
inline v128_t BlockDot(Weights w, const int8_t* x, v128_t xsum8) {
  const v128_t x0 = wasm_v128_load(x);
  const v128_t x1 = wasm_v128_load(x + 16);
#ifdef ODANA_RELAXED_SIMD
  // sum(x * (w + 8)) - 8 * sum(x) = sum(x * w)
  v128_t acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      x0, w.low, wasm_i32x4_sub(wasm_i32x4_splat(0), xsum8));
  return wasm_i32x4_relaxed_dot_i8x16_i7x16_add(x1, w.high, acc);
#else
  (void)xsum8;
  v128_t acc = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w.low),
                                    wasm_i16x8_extend_low_i8x16(x0));
  acc = wasm_i32x4_add(acc,
                       wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w.low),
                                            wasm_i16x8_extend_high_i8x16(x0)));
  acc = wasm_i32x4_add(acc,
                       wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w.high),
                                            wasm_i16x8_extend_low_i8x16(x1)));
  return wasm_i32x4_add(
      acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w.high),
                                wasm_i16x8_extend_high_i8x16(x1)));
#endif
}

}  // namespace

extern "C" uintptr_t Alloc(uint32_t bytes);

namespace {

/// 8 * sum(x) for `count` activation blocks, computed once per call instead
/// of once per weight row. Uses scratch from the bump heap that is handed
/// back when the object dies; null (callers compute on the fly) when the
/// heap cannot grow or in the SIMD128 build, which needs no sums.
class XsumScratch {
 public:
  XsumScratch(const int8_t* x, int count) : saved_top_(heap_top) {
#ifdef ODANA_RELAXED_SIMD
    sums_ = reinterpret_cast<v128_t*>(Alloc(uint32_t(count) * 16));
    if (sums_ == nullptr) return;
    for (int b = 0; b < count; ++b) sums_[b] = BlockXsum8(x + b * kBlock);
#else
    (void)x;
    (void)count;
#endif
  }
  ~XsumScratch() { heap_top = saved_top_; }

  /// 8 * sum(x) of block b (x as given to the constructor).
  v128_t Get(const int8_t* x, int b) const {
#ifdef ODANA_RELAXED_SIMD
    return sums_ != nullptr ? sums_[b] : BlockXsum8(x + b * kBlock);
#else
    (void)x;
    (void)b;
    return wasm_i32x4_splat(0);
#endif
  }

 private:
  uintptr_t saved_top_;
#ifdef ODANA_RELAXED_SIMD
  v128_t* sums_ = nullptr;
#endif
};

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
  const XsumScratch xsum(xq, blocks);
  for (int r = 0; r < rows; ++r) {
    const uint8_t* row_q = wq + size_t(r) * blocks * kBlockBytes;
    const float* row_d = wd + size_t(r) * blocks;
    v128_t acc = wasm_f32x4_splat(0.0f);
    for (int b = 0; b < blocks; ++b) {
      const v128_t dot = BlockDot(Unpack(row_q + b * kBlockBytes),
                                  xq + b * kBlock, xsum.Get(xq, b));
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
  // All tokens' blocks are contiguous, so one scratch covers every token.
  const XsumScratch xsum(xq, tokens * blocks);
  for (int r = 0; r < rows; ++r) {
    const uint8_t* row_q = wq + size_t(r) * blocks * kBlockBytes;
    const float* row_d = wd + size_t(r) * blocks;
    for (int t0 = 0; t0 < tokens; t0 += kTokensPerPass) {
      v128_t acc[kTokensPerPass];
      for (int k = 0; k < kTokensPerPass; ++k) acc[k] = wasm_f32x4_splat(0.0f);
      for (int b = 0; b < blocks; ++b) {
        const Weights w = Unpack(row_q + b * kBlockBytes);  // once per 4 tokens
        for (int k = 0; k < kTokensPerPass; ++k) {
          const int t = t0 + k;
          const v128_t dot = BlockDot(w, xq + t * token_q + b * kBlock,
                                      xsum.Get(xq, t * blocks + b));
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
