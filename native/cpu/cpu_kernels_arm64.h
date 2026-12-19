// ARM64 SIMD kernels (ARMv8.2-A + DOTPROD + FP16) for native/cpu/
// (ARCHITECTURE 5.1.1). Built as a separate PIC static library in build.zig
// with .dotprod + .fullfp16 on aarch64 targets only; every entry point is
// gated at runtime by CpuFacts::{has_dotprod, has_fp16}.
//
// Inputs/outputs: see each function comment. Leaves to others: runtime feature
// detection and fallback selection (cpu_select.cpp), thread partitioning
// (cpu_fast_backend.cpp).
//
// Extending: Iteration 2 adds load-time 4-row repacked Q4_K/Q6_K strips and the
// MR=4 x NR=4 SDOT GEMM micro-kernel here; Iteration 3 adds Q8_0 SDOT
// attention and NEON GatedDeltaNet.

#pragma once

#include <cstdint>

namespace odana::cpu::arm64 {

inline constexpr int64_t kQK = 256;
inline constexpr int64_t kQ4KBytes = 144;
inline constexpr int64_t kQ5KBytes = 176;
inline constexpr int64_t kQ6KBytes = 210;
inline constexpr int64_t kQ8_0Block = 32;
inline constexpr int64_t kQ8_0Bytes = 34;

/// Exact ggml Q8_K activation block (256 values).
struct alignas(16) BlockQ8K {
  float d;
  int8_t qs[256];
  int16_t bsums[16];
};

/// Roofline micro-benchmarks (executed per worker thread).
int32_t SdotPeakKernel(int iters);
float Fp16PeakKernel(int iters);

/// Quantizes cols floats (multiple of 256) into cols / 256 Q8_K blocks.
void QuantizeQ8K(const float* src, BlockQ8K* dst, int64_t cols);

/// Quantizes cols floats (multiple of 32) into cols / 32 Q8_0 blocks (34 B).
void QuantizeQ8_0(const float* src, uint8_t* dst, int64_t cols);

/// Dequantizes cols / 32 Q8_0 blocks into cols floats.
void DequantQ8_0(const uint8_t* src, float* dst, int64_t cols);

/// Single-row SDOT dot products against quantized activation vectors.
float DotQ4K_Q8K(const uint8_t* wrow, const BlockQ8K* x, int64_t nblocks);
float DotQ5K_Q8K(const uint8_t* wrow, const BlockQ8K* x, int64_t nblocks);
float DotQ6K_Q8K(const uint8_t* wrow, const BlockQ8K* x, int64_t nblocks);
float DotQ8_0_Q8_0(const uint8_t* wrow, const uint8_t* x, int64_t nblocks);

/// Multi-row SDOT matvec (amortizes activation loads across 2 or 4 rows).
void DotQ4K_Q8K_2Rows(const uint8_t* wbase, int64_t row_bytes,
                      const BlockQ8K* x, int64_t nblocks, float out[2]);
void DotQ4K_Q8K_4Rows(const uint8_t* wbase, int64_t row_bytes,
                      const BlockQ8K* x, int64_t nblocks, float out[4]);
void DotQ5K_Q8K_2Rows(const uint8_t* wbase, int64_t row_bytes,
                      const BlockQ8K* x, int64_t nblocks, float out[2]);
void DotQ6K_Q8K_2Rows(const uint8_t* wbase, int64_t row_bytes,
                      const BlockQ8K* x, int64_t nblocks, float out[2]);
void DotQ8_0_Q8_0_4Rows(const uint8_t* wbase, int64_t row_bytes,
                        const uint8_t* x, int64_t nblocks, float out[4]);

/// NEON floating-point dot products for F16 and F32 weight matrices.
float DotF16_F32(const uint16_t* wrow, const float* x, int64_t cols);
float DotF32_F32(const float* wrow, const float* x, int64_t cols);

/// NEON RMSNorm row: y = x * inv_rms * w.
void RmsNormF32(const float* x, const float* w, int64_t cols, float eps,
                float* y);

// --- Iteration 2: compact 4-row interleaved repacked layouts (ARCHITECTURE
// 5.1.1). Kept within ~1.05x original byte size so LPDDR4X decode stays
// bandwidth-optimal AND MADV_DONTNEED keeps Pi 5 RSS ~1x model size.

inline constexpr int64_t kRepackRows = 4;

struct alignas(16) RepackedQ4K4 {
  float d[4];
  float dmin[4];
  uint8_t sc[4][8];
  uint8_t mn[4][8];
  // [pair 0..3][half 0..1][row 0..3][16 bytes: lo=sb 2*pair, hi=sb 2*pair+1]
  uint8_t q[4][2][4][16];
};
static_assert(sizeof(RepackedQ4K4) == 608);

struct alignas(16) RepackedQ5K4 {
  float d[4];
  float dmin[4];
  uint8_t sc[4][8];
  uint8_t mn[4][8];
  // [row 0..3][32 bytes of high bits]
  uint8_t qh[4][32];
  // [pair 0..3][half 0..1][row 0..3][16 bytes: lo=sb 2*pair, hi=sb 2*pair+1]
  uint8_t q[4][2][4][16];
};
static_assert(sizeof(RepackedQ5K4) == 736);

struct alignas(16) RepackedQ6K4 {
  float d[4];
  int8_t sc[4][16];
  // [half 0..1][row 0..3][64 bytes]
  uint8_t ql[2][4][64];
  // [half 0..1][row 0..3][32 bytes]
  uint8_t qh[2][4][32];
};
static_assert(sizeof(RepackedQ6K4) == 848);

/// Repacks one 4-row strip (rows r0..r0+3) into compact interleaved blocks.
void RepackQ4KStrip4(const uint8_t* wbase, int64_t row_bytes, int64_t nblocks,
                     RepackedQ4K4* dst);
void RepackQ5KStrip4(const uint8_t* wbase, int64_t row_bytes, int64_t nblocks,
                     RepackedQ5K4* dst);
void RepackQ6KStrip4(const uint8_t* wbase, int64_t row_bytes, int64_t nblocks,
                     RepackedQ6K4* dst);

/// Repacked 4-row x nt-token (1 <= nt <= 4) SDOT micro-kernels.
/// Writes out[t * out_stride + m] (or += when add=true).
void GemmQ4KRepacked4xN(const RepackedQ4K4* strip, const BlockQ8K* x,
                        int64_t x_stride, int64_t nblocks, int nt, float* out,
                        int64_t out_stride, bool add);
void GemmQ5KRepacked4xN(const RepackedQ5K4* strip, const BlockQ8K* x,
                        int64_t x_stride, int64_t nblocks, int nt, float* out,
                        int64_t out_stride, bool add);
void GemmQ6KRepacked4xN(const RepackedQ6K4* strip, const BlockQ8K* x,
                        int64_t x_stride, int64_t nblocks, int nt, float* out,
                        int64_t out_stride, bool add);

/// Convenience 4-row decode (n=1) over repacked strips.
void MatvecQ4KRepacked4(const RepackedQ4K4* strip, const BlockQ8K* x,
                        int64_t nblocks, float out[4]);
void MatvecQ5KRepacked4(const RepackedQ5K4* strip, const BlockQ8K* x,
                        int64_t nblocks, float out[4]);
void MatvecQ6KRepacked4(const RepackedQ6K4* strip, const BlockQ8K* x,
                        int64_t nblocks, float out[4]);

/// Attention helpers: direct Q8_0 SDOT dot product, GQA KV-head-grouped
/// dot/accum (reads each K/V row ONCE across all Q heads in the group), NEON
/// softmax, and FP16 helpers (zero dequant temp buffers, ARCHITECTURE 5.1.1).
float DotQ8_0_Q8_0_Single(const uint8_t* q_q8, const uint8_t* k_q8,
                          int64_t nblocks);
void DotQ8_0_Q8_0_Group(const uint8_t* const* q_ptrs, int group,
                        const uint8_t* k_q8, int64_t nblocks, float* out_dots);
void AccumQ8_0_F32(float weight, const uint8_t* v_q8, int64_t nblocks,
                   float* out);
void AccumQ8_0_F32_Group(const float* weights, int group, const uint8_t* v_q8,
                         int64_t nblocks, float* const* out_ptrs);
float DotF16_F32(const uint16_t* wrow, const float* x, int64_t cols);
void DotF16_F32_Group(const float* const* q_ptrs, int group, const uint16_t* k,
                      int64_t cols, float* out_dots);
void AccumF16_F32(float weight, const uint16_t* v, int64_t cols, float* out);
void AccumF16_F32_Group(const float* weights, int group, const uint16_t* v,
                        int64_t cols, float* const* out_ptrs);
void SoftmaxRowF32(float* scores, int64_t len, float max_s);

/// NEON GatedDeltaNet single-token inner update (kd x vd contiguous state).
void DeltaNetStepF32(float* S, const float* qn, const float* kn, const float* v,
                     float g, float bt, int64_t kd, int64_t vd, float* delta,
                     float* oh);

/// NEON vectorized activations (fast polynomial exp, < 1e-6 max error).
void SiluMulF32(float* g, const float* u, int64_t n);
void MulSiluF32(float* y, const float* z, int64_t n);
void SigmoidMulF32(float* y, const float* gate, int64_t n);
void CausalConvSiluRowMajorF32(const float* x, const float* kernel,
                               const float* state, int64_t n, int64_t ch,
                               int64_t k, float* out);

/// Packs up to 4 tokens of Q8_K activations into contiguous [b][0..3] layout
/// (zero-padded when nt < 4) for zero-stride inner loads in Gemm*4x4Packed.
void PackQ8KPanel4(const BlockQ8K* src, int64_t x_stride, int64_t nblocks,
                   int nt, BlockQ8K* dst);

/// Zero-MLA.4S ADDP+FMLA 4x4 SDOT micro-kernels over a packed [nblocks][4]
/// Q8_K panel. Writes out[t * out_stride + m] for t in [0, valid_nt).
void GemmQ4K4x4Packed(const RepackedQ4K4* strip, const BlockQ8K* x_packed,
                      int64_t nblocks, int valid_nt, float* out,
                      int64_t out_stride, bool add);
void GemmQ5K4x4Packed(const RepackedQ5K4* strip, const BlockQ8K* x_packed,
                      int64_t nblocks, int valid_nt, float* out,
                      int64_t out_stride, bool add);
void GemmQ6K4x4Packed(const RepackedQ6K4* strip, const BlockQ8K* x_packed,
                      int64_t nblocks, int valid_nt, float* out,
                      int64_t out_stride, bool add);

/// Tile-level repacked 4-row x [0..nt) SDOT GEMM.
void GemmQ4KRepackedTile(const RepackedQ4K4* strip, const BlockQ8K* x,
                         int64_t x_stride, int64_t nblocks, int64_t nt,
                         float* out, int64_t out_stride, bool add);
void GemmQ5KRepackedTile(const RepackedQ5K4* strip, const BlockQ8K* x,
                         int64_t x_stride, int64_t nblocks, int64_t nt,
                         float* out, int64_t out_stride, bool add);
void GemmQ6KRepackedTile(const RepackedQ6K4* strip, const BlockQ8K* x,
                         int64_t x_stride, int64_t nblocks, int64_t nt,
                         float* out, int64_t out_stride, bool add);

}  // namespace odana::cpu::arm64
