// ARM64 "unpack once, use for many tokens" GEMM and attention tiles
// (ARCHITECTURE 5.1.1). Same build flags and runtime gating (SDOT) as
// cpu_kernels_arm64.h, whose 4-row repacked weight strips are the input.
//
// Computes: y[token][row] = sum_col w[row][col] * x[token][col] for a tile of
// tokens. One weight block (4 rows x 256 columns) is expanded to int8 in L1
// and multiplied with every token panel of the tile, so the 4/5/6-bit unpack
// cost is divided by the tile size. Both operands are interleaved in groups
// of 4 columns, so SDOT-by-lane accumulates 4 rows per register and needs no
// horizontal additions. The attention tile uses the same idea with 4 KV
// positions in the place of the 4 rows.
//
// Leaves to others: threading, tile sizes and Q8_K quantization
// (cpu_fast_backend.cpp), the attention loop structure (cpu_attention.h).
//
// Extending: a new weight type adds one Unpack function; the multiply loop
// only knows the sub-block length and whether minimums exist.

#pragma once

#include <cstdint>

#include "cpu/cpu_kernels_arm64.h"

namespace odana::cpu::arm64 {

inline constexpr int64_t kPanelTokens = 4;  // tokens per panel (SDOT lanes)

/// One 256-column block of 4 tokens, interleaved in 4-column groups.
struct alignas(16) PanelQ8K {
  int8_t qs[64][16];    // [column group][token * 4 + column]
  int16_t bsums[8][4];  // [32-column sub-block][token]
  float d[4];           // activation scale per token
};
static_assert(sizeof(PanelQ8K) == 1104);

/// Packs a tile: dst[b * panels + p] holds block b of tokens 4p .. 4p + 3.
/// src is [token][block]; missing tokens of the last panel become zero.
void PackTileQ8K(const BlockQ8K* src, int64_t nblocks, int64_t tokens,
                 int64_t first_panel, int64_t last_panel, int64_t panels,
                 PanelQ8K* dst);

/// Repacked weight types the tile GEMM reads.
enum class StripType { kQ4K, kQ5K, kQ6K };

/// Multiplies `strips` (1 or 2) consecutive 4-row strips with a packed tile;
/// two strips share every activation load.
/// strip: nblocks Repacked*4 blocks; x: PackTileQ8K output; kc: weight blocks
/// per cache chunk is the caller's loop, so [b0, b1) selects the chunk.
/// Writes (add = false) or adds to y[token * y_stride + row],
/// row 0 .. 4 * strips - 1.
void GemmStripTile(StripType type, const void* strip, int strips,
                   int64_t nblocks, const PanelQ8K* x, int64_t panels,
                   int64_t tokens, int64_t b0, int64_t b1, float* y,
                   int64_t y_stride, bool add);

/// 4 interleaved Q8_0 rows of one 32-value block (queries or KV positions).
struct alignas(16) PanelQ8_0 {
  int8_t qs[8][16];  // [column group][row * 4 + column]
  float d[4];        // block scale per row
};
static_assert(sizeof(PanelQ8_0) == 144);

/// Interleaves `rows` (1..4) Q8_0 rows; missing rows become zero.
void PackPanelQ8_0(const uint8_t* const* rows_ptr, int rows, int64_t nblocks,
                   PanelQ8_0* dst);

/// Dot products of 4 queries with 4 keys: out[query][key].
void DotPanelQ8_0(const PanelQ8_0* queries, const PanelQ8_0* keys,
                  int64_t nblocks, float out[4][4]);

/// Dot products of few queries (1..4 Q8_0 rows, scales in q_scale[query *
/// nblocks + block]) with 4 keys: out[query * out_stride + key]. For decode,
/// where interleaving the keys would not pay off.
void DotKeys4Q8_0(const uint8_t* const* queries, const float* q_scale,
                  int count, const uint8_t* const* keys, int64_t nblocks,
                  float* out, int64_t out_stride);

/// out[p] = dot(q, k[p]) for np rows of cols floats.
void DotRowsF32(const float* q, const float* k, int64_t np, int64_t cols,
                float* out);

/// out[c] += sum_p w[p] * v[p][c] for np rows of cols floats.
void MixRowsF32(const float* w, const float* v, int64_t np, int64_t cols,
                float* out);

/// Interleaves 4 value rows for MixPanelsQ8_0: byte i of 32-bit lane c is
/// value c of row i. Missing rows (rows < 4) become zero.
void PackValuesQ8_0(const uint8_t* const* rows_ptr, int rows, int64_t nblocks,
                    PanelQ8_0* dst);

/// out += sum_p w[p] * v[p] in integer arithmetic for np (multiple of 4, at
/// most kMixMaxPositions) Q8_0 rows packed as [np / 4][nblocks]; w >= 0. The
/// weights keep 14 bits relative to the largest of the block, far below the
/// 7-bit rounding of the Q8_0 values themselves.
inline constexpr int64_t kMixMaxPositions = 64;
void MixPanelsQ8_0(const float* w, const PanelQ8_0* v, int64_t np,
                   int64_t nblocks, float* out);

/// IEEE half <-> float row conversions (round to nearest even).
void HalfToFloatRow(const uint16_t* src, float* dst, int64_t n);
void FloatToHalfRow(const float* src, uint16_t* dst, int64_t n);

}  // namespace odana::cpu::arm64
