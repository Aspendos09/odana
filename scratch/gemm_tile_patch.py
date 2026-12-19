"""mul_mm_bf16_f16.comp: tile sizes as preprocessor parameters with today's
values as defaults (ARCHITECTURE 5.3.11). Defaults must keep the SPIR-V
byte-identical (checked by scratch/spirv_compare.sh)."""

from pathlib import Path

p = Path(__file__).resolve().parents[1] / "native/vulkan/shaders/mul_mm_bf16_f16.comp"
s = p.read_text()


def rep(old: str, new: str) -> None:
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)


rep("""// Requires cols % 4 == 0 (BF16 two per uint, even element in low half; X4 vec4
// aligned along rows).
layout(local_size_x = 128) in;
""", """// Requires cols % 4 == 0 (BF16 two per uint, even element in low half; X4 vec4
// aligned along rows).
//
// Tile parameters (ARCHITECTURE 5.3.11; defaults = the RX 6700 XT tuning, whose
// SPIR-V they reproduce exactly): GEMM_THREADS threads per workgroup,
// GEMM_TILE rows = tokens per workgroup, GEMM_TX_BITS = log2 of the threads
// along tokens. Each thread holds GEMM_TM rows x 4 tokens; weights and inputs
// load as 8 lanes x 4 values (BK = 32) per row.
#ifndef GEMM_THREADS
#define GEMM_THREADS 128
#endif
#ifndef GEMM_TILE
#define GEMM_TILE 64
#endif
#ifndef GEMM_TX_BITS
#define GEMM_TX_BITS 4
#endif
#define GEMM_TX (1 << GEMM_TX_BITS)               // threads along tokens
#define GEMM_TY (GEMM_THREADS / GEMM_TX)          // threads along rows
#define GEMM_TM (GEMM_TILE / GEMM_TY)             // rows per thread
#define GEMM_LOAD_ROWS (GEMM_THREADS / 8)         // rows loaded per pass
#define GEMM_LOAD_ITERS (GEMM_TILE / GEMM_LOAD_ROWS)
#if GEMM_TX * 4 != GEMM_TILE || GEMM_TY * GEMM_TM != GEMM_TILE
#error "GEMM_TILE must be 4 tokens x GEMM_TX threads and GEMM_TM x GEMM_TY rows"
#endif
#if GEMM_LOAD_ROWS * GEMM_LOAD_ITERS != GEMM_TILE
#error "GEMM_TILE must be a multiple of GEMM_THREADS / 8"
#endif
layout(local_size_x = GEMM_THREADS) in;
""")
rep("""const uint kPairs = 16u;
const uint kStride = 68u;""", """const uint kPairs = 16u;
const uint kStride = uint(GEMM_TILE + 4);""")
rep("""  uint r_base = gl_WorkGroupID.x * 64u;
  uint t_base = gl_WorkGroupID.y * 64u;""", """  uint r_base = gl_WorkGroupID.x * uint(GEMM_TILE);
  uint t_base = gl_WorkGroupID.y * uint(GEMM_TILE);""")
rep("""  uint ty = tid >> 4u;
  uint tx = tid & 15u;
  uint r0 = ty * 8u;
  uint t0 = tx * 4u;

  vec4 acc[8];
  for (uint i = 0u; i < 8u; ++i) acc[i] = vec4(0.0);""", """  uint ty = tid >> uint(GEMM_TX_BITS);
  uint tx = tid & uint(GEMM_TX - 1);
  uint r0 = ty * uint(GEMM_TM);
  uint t0 = tx * 4u;

  vec4 acc[GEMM_TM];
  for (uint i = 0u; i < uint(GEMM_TM); ++i) acc[i] = vec4(0.0);""")
rep("""    for (uint iter = 0u; iter < 4u; ++iter) {
      uint r_loc = load_row + iter * 16u;""", """    for (uint iter = 0u; iter < uint(GEMM_LOAD_ITERS); ++iter) {
      uint r_loc = load_row + iter * uint(GEMM_LOAD_ROWS);""")
rep("""      uint t_loc = load_row + iter * 16u;""", """      uint t_loc = load_row + iter * uint(GEMM_LOAD_ROWS);""")
rep("""      uint b[4];
      uint w[8];
      for (uint j = 0u; j < 4u; ++j) b[j] = shX[kp][t0 + j];
      for (uint i = 0u; i < 8u; ++i) w[i] = shW[kp][r0 + i];
      for (uint i = 0u; i < 8u; ++i) {""", """      uint b[4];
      uint w[GEMM_TM];
      for (uint j = 0u; j < 4u; ++j) b[j] = shX[kp][t0 + j];
      for (uint i = 0u; i < uint(GEMM_TM); ++i) w[i] = shW[kp][r0 + i];
      for (uint i = 0u; i < uint(GEMM_TM); ++i) {""")
rep("""  for (uint i = 0u; i < 8u; ++i) {
    uint r_glob = r_base + r0 + i;""", """  for (uint i = 0u; i < uint(GEMM_TM); ++i) {
    uint r_glob = r_base + r0 + i;""")
p.write_text(s)
print("ok")
