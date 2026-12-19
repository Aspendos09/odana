p = "tests/test_vk_f16_gemm.py"
s = open(p, encoding="utf-8").read()
old = '''# Tile variants (Tuning::gemm_tile, ARCHITECTURE 5.3.11): "" is the default 64
# tile (main's exact SPIR-V), 32 and 128 the opt-in builds. TILED_TOKENS is
# past every tile and not a multiple of any, so full and partial tiles run.
TILES = ["", "gemm_tile=32", "gemm_tile=128"]'''
new = '''# Tile values (Tuning::gemm_tile, specialization constants, ARCHITECTURE
# 5.3.11): "" is the default 64 tile, 16 the smallest and 128 the largest
# valid one (any power of two between runs the same SPIR-V). TILED_TOKENS is
# past every tile and not a multiple of any, so full and partial tiles run.
TILES = ["", "gemm_tile=16", "gemm_tile=128"]'''
assert s.count(old) == 1
s = s.replace(old, new).replace('ids=["tile64", "tile32", "tile128"]', 'ids=["tile64", "tile16", "tile128"]')
open(p, "w", encoding="utf-8").write(s)
print("ok")
