"""Host side of the FP16 GEMM specialization constants (one-off patch)."""


def sub(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == count, (path, old[:60], s.count(old))
    open(path, "w", encoding="utf-8").write(s.replace(old, new))


H = "native/vulkan/vk_device_profile.h"
sub(H, """// FP16 GEMM (mul_mm_bf16_f16.comp) tiles, rows = tokens per workgroup: the
// default (RX 6700 XT tuning, the kernel's original SPIR-V) and the opt-in
// builds. Each thread holds 4 tokens, so threads = 2 x tile (8 rows each).
inline constexpr uint32_t kDefaultGemmTile = 64;
inline constexpr uint32_t kSmallGemmTile = 32;
inline constexpr uint32_t kLargeGemmTile = 128;

/// Threads per workgroup of the FP16 GEMM with `tile` (build.zig values).
constexpr uint32_t GemmThreads(uint32_t tile) { return 2 * tile; }
""", """// FP16 GEMM (mul_mm_bf16_f16.comp) tile, rows = tokens per workgroup, set by
// specialization constants (ARCHITECTURE 5.3.11). Default: the RX 6700 XT
// tuning. Each thread holds 4 tokens and tile / 8 rows (8 thread rows), so
// threads = 2 x tile. Range: 16 is the smallest tile with a full 32-lane
// workgroup; 128 already needs 256 threads and 16.9 KB of shared memory.
inline constexpr uint32_t kDefaultGemmTile = 64;
inline constexpr uint32_t kMinGemmTile = 16;
inline constexpr uint32_t kMaxGemmTile = 128;
inline constexpr uint32_t kGemmTokensPerThread = 4;  // shader: t0 = tx * 4
inline constexpr uint32_t kGemmThreadRows = 8;       // threads along rows
inline constexpr uint32_t kGemmLoadLanes = 8;        // lanes per loaded row
inline constexpr uint32_t kGemmKPairs = 16;          // BK = 32 as FP16 pairs
inline constexpr uint32_t kGemmRowPad = 4;           // shared rows + 4 (banks)

/// Specialization constants 0, 1, 2 of mul_mm_bf16_f16.comp.
struct GemmSpec {
  uint32_t threads;  // 0: threads per workgroup (local_size_x_id)
  uint32_t tile;     // 1: rows = tokens per workgroup
  uint32_t tx_bits;  // 2: log2(threads along tokens)
};

/// Threads per workgroup of the FP16 GEMM with `tile`.
constexpr uint32_t GemmThreads(uint32_t tile) {
  return kGemmThreadRows * tile / kGemmTokensPerThread;
}

/// The specialization constants for `tile` (a power of two).
constexpr GemmSpec GemmSpecFor(uint32_t tile) {
  uint32_t bits = 0;
  while ((1u << bits) * kGemmTokensPerThread < tile) ++bits;
  return GemmSpec{GemmThreads(tile), tile, bits};
}

/// Shared memory of the FP16 GEMM with `tile`, bytes (shW + shX of uints).
constexpr uint32_t GemmSharedBytes(uint32_t tile) {
  return 2 * kGemmKPairs * (tile + kGemmRowPad) * uint32_t(sizeof(uint32_t));
}

/// True when the shader's layout holds for `tile` (the checks its #error
/// lines made when the tile was a macro): a power of two in [kMinGemmTile,
/// kMaxGemmTile] whose derived thread grid covers the tile exactly.
constexpr bool GemmTileValid(uint32_t tile) {
  if (tile < kMinGemmTile || tile > kMaxGemmTile || (tile & (tile - 1)) != 0) {
    return false;
  }
  const GemmSpec s = GemmSpecFor(tile);
  const uint32_t tx = 1u << s.tx_bits;
  const uint32_t ty = s.threads / tx;
  const uint32_t tm = s.tile / ty;
  const uint32_t load_rows = s.threads / kGemmLoadLanes;
  return tx * kGemmTokensPerThread == s.tile && ty * tm == s.tile &&
         load_rows * (s.tile / load_rows) == s.tile;
}
""")
sub(H, """  uint32_t max_workgroup_threads = 0;  // maxComputeWorkGroupInvocations, 0 = ?
};""", """  uint32_t max_workgroup_threads = 0;  // maxComputeWorkGroupInvocations, 0 = ?
  uint32_t max_shared_bytes = 0;       // maxComputeSharedMemorySize, 0 = ?
};""")
sub(H, """  /// FP16 GEMM tile (kSmallGemmTile, kDefaultGemmTile or kLargeGemmTile; a
  /// separate SPIR-V build each).""", """  /// FP16 GEMM tile, rows = tokens per workgroup (GemmTileValid; one SPIR-V,
  /// specialization constants GemmSpecFor).""")
sub(H, """/// True when t can run on the device: element_threads is a power of two in
/// [kMinElementThreads, max_workgroup_threads (when known)].
constexpr bool TuningValid(const Tuning& t, const DeviceFacts& f) {
  const uint32_t e = t.element_threads;
  if (e < kMinElementThreads || (e & (e - 1)) != 0) return false;
  const uint32_t g = t.gemm_tile;
  if (g != kSmallGemmTile && g != kDefaultGemmTile && g != kLargeGemmTile) {
    return false;
  }
  const uint32_t limit = f.max_workgroup_threads;
  return limit == 0 || (e <= limit && GemmThreads(g) <= limit);
}""", """/// True when t can run on the device: element_threads is a power of two in
/// [kMinElementThreads, max_workgroup_threads], gemm_tile passes
/// GemmTileValid and its threads and shared memory fit the device (limits
/// that are 0, i.e. unknown, are not checked).
constexpr bool TuningValid(const Tuning& t, const DeviceFacts& f) {
  const uint32_t e = t.element_threads;
  if (e < kMinElementThreads || (e & (e - 1)) != 0) return false;
  const uint32_t g = t.gemm_tile;
  if (!GemmTileValid(g)) return false;
  const uint32_t limit = f.max_workgroup_threads;
  if (limit != 0 && (e > limit || GemmThreads(g) > limit)) return false;
  return f.max_shared_bytes == 0 || GemmSharedBytes(g) <= f.max_shared_bytes;
}""")

C = "native/vulkan/vk_device_profile.cpp"
sub(C, """static_assert(!TuningValid(Tuning{32, 256, 48}, kRdna));       // no such tile
static_assert(GemmThreads(32) == 64 && GemmThreads(64) == 128 &&
              GemmThreads(128) == 256);""", """static_assert(!TuningValid(Tuning{32, 256, 48}, kRdna));       // no such tile
static_assert(!TuningValid(Tuning{32, 256, 256}, kRdna));      // above max
constexpr DeviceFacts SmallShared(uint32_t bytes) {
  DeviceFacts f = kRdna;
  f.max_shared_bytes = bytes;
  return f;
}
// Vulkan's guaranteed 16 KB: tile 64 (8.7 KB) fits, tile 128 (16.9 KB) not.
static_assert(TuningValid(Tuning{32, 256, 64}, SmallShared(16384)));
static_assert(!TuningValid(Tuning{32, 256, 128}, SmallShared(16384)));
static_assert(GemmSharedBytes(64) == 8704);
// The values the separate macro builds used (build.zig before the
// specialization constants), so tile 32/64/128 run the same grid as then.
constexpr bool SpecIs(uint32_t tile, uint32_t threads, uint32_t bits) {
  const GemmSpec s = GemmSpecFor(tile);
  return s.threads == threads && s.tile == tile && s.tx_bits == bits;
}
static_assert(SpecIs(64, 128, 4));  // the RX 6700 XT tuning
static_assert(SpecIs(32, 64, 3));
static_assert(SpecIs(128, 256, 5));
static_assert(SpecIs(16, 32, 2));
static_assert(GemmTileValid(16) && GemmTileValid(128) && !GemmTileValid(8));""")

B = "native/vulkan/vk_backend.cpp"
sub(B, """      facts_.max_workgroup_threads =
          props.limits.maxComputeWorkGroupInvocations;
""", """      facts_.max_workgroup_threads =
          props.limits.maxComputeWorkGroupInvocations;
      facts_.max_shared_bytes = props.limits.maxComputeSharedMemorySize;
""")
sub(B, """                  "], gemm_tile 32, 64 or 128 (2 x tile threads within it)";""",
    """                  "], gemm_tile a power of two in [" +
                  std::to_string(kMinGemmTile) + ", " +
                  std::to_string(kMaxGemmTile) +
                  "] (2 x tile threads and its shared memory within limits)";""")

P = "native/vulkan/vk_pipelines.cpp"
sub(P, """    // FP16 GEMM build for Tuning::gemm_tile (64: the original SPIR-V).
    const auto gemm_spv = [&](std::span<const uint32_t> t32,
                              std::span<const uint32_t> t64,
                              std::span<const uint32_t> t128) {
      return tuning_.gemm_tile == kSmallGemmTile
                 ? t32
                 : (tuning_.gemm_tile == kLargeGemmTile ? t128 : t64);
    };
""", """    // FP16 GEMM tile from Tuning::gemm_tile (specialization constants).
    const GemmSpec gemm = GemmSpecFor(tuning_.gemm_tile);
    const std::array<uint32_t, 3> gemm_spec = {gemm.threads, gemm.tile,
                                               gemm.tx_bits};
""")
sub(P, """        {"mul_mm_bf16_f16", &p_mul_mm_bf16_f16_,
         gemm_spv(kSpvMulMmBf16F16T32, kSpvMulMmBf16F16, kSpvMulMmBf16F16T128), 3,
         sizeof(MulMmBf16PC)},
        {"mul_mm_f32_f16", &p_mul_mm_f32_f16_,
         gemm_spv(kSpvMulMmF32F16T32, kSpvMulMmF32F16, kSpvMulMmF32F16T128), 3,
         sizeof(MulMmBf16PC)},""", """        {"mul_mm_bf16_f16", &p_mul_mm_bf16_f16_, kSpvMulMmBf16F16, 3,
         sizeof(MulMmBf16PC), 0, 1, gemm_spec},
        {"mul_mm_f32_f16", &p_mul_mm_f32_f16_, kSpvMulMmF32F16, 3,
         sizeof(MulMmBf16PC), 0, 1, gemm_spec},""")

Z = "build.zig"
s = open(Z, encoding="utf-8").read()
lines = [l for l in s.split("\n") if "MulMmBf16F16T" not in l and "MulMmF32F16T" not in l]
assert len(s.split("\n")) - len(lines) == 4
open(Z, "w", encoding="utf-8").write("\n".join(lines))
print("ok")
