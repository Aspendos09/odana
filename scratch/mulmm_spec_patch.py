"""K-quant prompt GEMM tile (mul_mm_q*) as specialization constants (one-off)."""


def sub(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == count, (path, old[:70], s.count(old))
    open(path, "w", encoding="utf-8").write(s.replace(old, new))


def sub_all(s, old, new, path):
    assert old in s, (path, old)
    return s.replace(old, new)


HEADER = """// Tile: specialization constants (ARCHITECTURE 5.3.11; Tuning::mulmm_tile,
// host checks GemmTileValid and MulMmSharedBytes; defaults = the RX 6700 XT
// tuning BM = BN = 64, 128 threads, 8 x 4 per thread): 0 = threads = 2 x
// tile (local_size_x_id), 1 = kTile rows = tokens per workgroup. Weights and
// inputs load as 8 lanes x 4 values (BK = 32) per row.
layout(local_size_x = 128, local_size_x_id = 0) in;
layout(constant_id = 1) const uint kTile = 64u;
const uint kThreads = gl_WorkGroupSize.x;
const uint kTX = kTile / 4u;               // threads along tokens (4 each)
const uint kTY = kThreads / kTX;           // threads along rows (8)
const uint kTM = kTile / kTY;              // rows per thread
const uint kLoadRows = kThreads / 8u;      // rows loaded per pass
const uint kLoadIters = kTile / kLoadRows;  // passes per k step (4)
"""

for name in ("mul_mm_q4k", "mul_mm_q5k", "mul_mm_q6k", "mul_mm_q4k_f16", "mul_mm_q6k_f16"):
    p = f"native/vulkan/shaders/{name}.comp"
    s = open(p, encoding="utf-8").read()
    assert s.count("layout(local_size_x = 128) in;\n") == 1, p
    s = s.replace("layout(local_size_x = 128) in;\n", HEADER)
    if "_f16" in name:
        s = sub_all(s, "shared float16_t shW[32][66];", "shared float16_t shW[32][kTile + 2u];", p)
        s = sub_all(s, "shared float16_t shX[32][66];", "shared float16_t shX[32][kTile + 2u];", p)
        s = sub_all(s, "f16vec4 hacc[8];", "f16vec4 hacc[kTM];", p)
    else:
        s = sub_all(s, "shared float shW[32][65];", "shared float shW[32][kTile + 1u];", p)
        s = sub_all(s, "shared float shX[32][65];", "shared float shX[32][kTile + 1u];", p)
    for old, new in (
        ("gl_WorkGroupID.x * 64u", "gl_WorkGroupID.x * kTile"),
        ("gl_WorkGroupID.y * 64u", "gl_WorkGroupID.y * kTile"),
        ("uint ty = tid >> 4u;", "uint ty = tid / kTX;"),
        ("uint tx = tid & 15u;", "uint tx = tid % kTX;"),
        ("vec4 acc[8];", "vec4 acc[kTM];"),
        ("i < 8u", "i < kTM"),
        ("iter < 4u", "iter < kLoadIters"),
        ("iter * 16u", "iter * kLoadRows"),
        ("ty + i * 8u", "ty + i * kTY"),
        ("tx + 0u]", "tx]"),
        ("tx + 16u", "tx + kTX"),
        ("tx + 32u", "tx + 2u * kTX"),
        ("tx + 48u", "tx + 3u * kTX"),
    ):
        s = sub_all(s, old, new, p)
    for literal in ("64u;", "[8]", "& 15u;\n  ", "tx + 16u"):
        pass
    open(p, "w", encoding="utf-8").write(s)

H = "native/vulkan/vk_device_profile.h"
sub(H, """/// Threads per workgroup of the FP16 GEMM with `tile`.""", """// K-quant prompt GEMM (mul_mm_q4k/q5k/q6k[_f16]): same thread layout as the
// FP16 GEMM above (threads = 2 x tile, GemmTileValid), FP32 shared tiles of
// 32 x (tile + 1). Default 64 = the RX 6700 XT tuning; its 16.6 KB are above
// Vulkan's guaranteed 16 KB, so such devices get 32 (TuningFor).
inline constexpr uint32_t kDefaultMulMmTile = 64;
inline constexpr uint32_t kSmallMulMmTile = 32;
inline constexpr uint32_t kMulMmK = 32;  // BK: values per k step

/// Shared memory of mul_mm_q* with `tile` (the FP32 kernels; FP16 is half).
constexpr uint32_t MulMmSharedBytes(uint32_t tile) {
  return 2 * kMulMmK * (tile + 1) * uint32_t(sizeof(float));
}

/// Threads per workgroup of the FP16 GEMM with `tile`.""")
sub(H, """  /// Matvec rows per workgroup (MatvecRowsValid).""", """  /// K-quant prompt GEMM tile (GemmTileValid, MulMmSharedBytes).
  uint32_t mulmm_tile = kDefaultMulMmTile;
  /// Matvec rows per workgroup (MatvecRowsValid).""")
sub(H, """    t.mmq_threads = kSmallMmqThreads;
    t.mmq_tn = kSmallMmqTn;
  }
  return t;""", """    t.mmq_threads = kSmallMmqThreads;
    t.mmq_tn = kSmallMmqTn;
  }
  // Same for the K-quant GEMM (16.6 KB): without it such devices failed Init,
  // since mul_mm_q4k is a required pipeline.
  if (f.max_shared_bytes != 0 &&
      MulMmSharedBytes(t.mulmm_tile) > f.max_shared_bytes) {
    t.mulmm_tile = kSmallMulMmTile;
  }
  return t;""")
sub(H, """  if (!MmqTileValid(m) || !MatvecRowsValid(t.matvec_rows)) return false;""",
    """  if (!MmqTileValid(m) || !MatvecRowsValid(t.matvec_rows) ||
      !GemmTileValid(t.mulmm_tile)) {
    return false;
  }""")
sub(H, """      (e > limit || GemmThreads(g) > limit || m.threads > limit ||
       t.matvec_rows * kMatvecLanes > limit)) {""", """      (e > limit || GemmThreads(g) > limit || m.threads > limit ||
       t.matvec_rows * kMatvecLanes > limit ||
       GemmThreads(t.mulmm_tile) > limit)) {""")
sub(H, """         (GemmSharedBytes(g) <= shared && MmqSharedBytes(m) <= shared);""",
    """         (GemmSharedBytes(g) <= shared && MmqSharedBytes(m) <= shared &&
          MulMmSharedBytes(t.mulmm_tile) <= shared);""")
sub(H, """  if (Equals(key, key_end, "matvec_rows")) {""", """  if (Equals(key, key_end, "mulmm_tile")) {
    t->mulmm_tile = v;
    return true;
  }
  if (Equals(key, key_end, "matvec_rows")) {""")
sub(H, """/// GemmTileValid, the mmq_* values MmqTileValid, matvec_rows""",
    """/// and mulmm_tile GemmTileValid, the mmq_* values MmqTileValid, matvec_rows""")

C = "native/vulkan/vk_device_profile.cpp"
sub(C, """static_assert(TuningFor(kRdna).mmq_threads == 128);  // limit unknown here""",
    """static_assert(TuningFor(kRdna).mmq_threads == 128);  // limit unknown here
// K-quant GEMM: 64 (the old kMulMmTile) where it fits, 32 on 16 KB devices.
static_assert(MulMmSharedBytes(64) == 16640 && MulMmSharedBytes(32) == 8448);
static_assert(TuningFor(kRdna).mulmm_tile == 64);
static_assert(TuningFor(kShared16).mulmm_tile == 32);""")

B = "native/vulkan/vk_backend.cpp"
sub(B, """\"mmq_tn, matvec_rows)";""", """\"mmq_tn, mulmm_tile, matvec_rows)";""")

P = "native/vulkan/vk_pipelines.cpp"
sub(P, """  const std::array<uint32_t, 1> mv = {tuning_.matvec_rows};
""", """  const std::array<uint32_t, 1> mv = {tuning_.matvec_rows};
  // K-quant prompt GEMM tile (specialization constants 0, 1 of mul_mm_q*).
  const std::array<uint32_t, 2> mm = {GemmThreads(tuning_.mulmm_tile),
                                      tuning_.mulmm_tile};
""")
for name, sym in (("mul_mm_q4k", "kSpvMulMmQ4k"), ("mul_mm_q6k", "kSpvMulMmQ6k"),
                  ("mul_mm_q5k", "kSpvMulMmQ5k")):
    sub(P, f"""{{"{name}", &p_{name}_, {sym}, 3, sizeof(MulMmPC)}},""",
        f"""{{"{name}", &p_{name}_, {sym}, 3, sizeof(MulMmPC), 0, 1, mm}},""")
for name, sym in (("mul_mm_q4k_f16", "kSpvMulMmQ4kF16"), ("mul_mm_q6k_f16", "kSpvMulMmQ6kF16")):
    sub(P, f"""{{"{name}", &p_{name}_, {sym}, 3,
         sizeof(MulMmPC)}},""", f"""{{"{name}", &p_{name}_, {sym}, 3,
         sizeof(MulMmPC), 0, 1, mm}},""")

O = "native/vulkan/vk_ops.cpp"
sub(O, """  const uint32_t row_tile = mmq ? mmq_tile.threads : kMulMmTile;
  const uint32_t token_tile = mmq ? MmqTokenTile(mmq_tile) : kMulMmTile;""",
    """  static_assert(kDefaultMulMmTile == kMulMmTile);
  const uint32_t row_tile = mmq ? mmq_tile.threads : tuning_.mulmm_tile;
  const uint32_t token_tile = mmq ? MmqTokenTile(mmq_tile) : tuning_.mulmm_tile;""")
print("ok")
