"""Turns the FP16 GEMM tile macros into specialization constants (one-off)."""

p = "native/vulkan/shaders/mul_mm_bf16_f16.comp"
s = open(p, encoding="utf-8").read()
a = s.index("// Tile parameters (ARCHITECTURE")
end = "layout(local_size_x = GEMM_THREADS) in;\n"
b = s.index(end) + len(end)
new = """// Tile parameters: specialization constants (ARCHITECTURE 5.3.11 rule),
// defaults = the RX 6700 XT tuning; the host sets all three from
// Tuning::gemm_tile (GemmSpec) and checks them with GemmTileValid, which
// replaces the old #error checks:
//   0: GEMM_THREADS threads per workgroup (local_size_x_id)
//   1: GEMM_TILE rows = tokens per workgroup
//   2: GEMM_TX_BITS log2 of the threads along tokens
// Each thread holds GEMM_TM rows x 4 tokens; weights and inputs load as
// 8 lanes x 4 values (BK = 32) per row. Valid sets: GEMM_TX * 4 == GEMM_TILE,
// GEMM_TY * GEMM_TM == GEMM_TILE, GEMM_TILE a multiple of GEMM_THREADS / 8.
layout(local_size_x = 128, local_size_x_id = 0) in;
layout(constant_id = 1) const uint GEMM_TILE = 64u;
layout(constant_id = 2) const uint GEMM_TX_BITS = 4u;
const uint GEMM_THREADS = gl_WorkGroupSize.x;
const uint GEMM_TX = 1u << GEMM_TX_BITS;            // threads along tokens
const uint GEMM_TY = GEMM_THREADS / GEMM_TX;        // threads along rows
const uint GEMM_TM = GEMM_TILE / GEMM_TY;           // rows per thread
const uint GEMM_LOAD_ROWS = GEMM_THREADS / 8u;      // rows loaded per pass
const uint GEMM_LOAD_ITERS = GEMM_TILE / GEMM_LOAD_ROWS;
"""
s = s[:a] + new + s[b:]
s = s.replace(
    "const uint kStride = uint(GEMM_TILE + 4);", "const uint kStride = GEMM_TILE + 4u;"
)
s = s.replace("uint(GEMM_TX - 1)", "(GEMM_TX - 1u)")
s = s.replace(
    "//   - BM=64, BN=64, BK=32, 128 threads/WG, 8x4 contiguous register tile",
    "//   - default BM=64, BN=64, BK=32, 128 threads/WG, 8x4 register tile",
)
open(p, "w", encoding="utf-8").write(s)
print("ok")
