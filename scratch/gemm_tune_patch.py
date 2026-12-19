"""Tuning::gemm_tile (ARCHITECTURE 5.3.11): mul_mm_bf16_f16 / mul_mm_f32_f16
tile variants 32 and 128 next to the default 64 (main's exact SPIR-V)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch(rel: str, pairs: list[tuple[str, str]]) -> None:
    p = ROOT / rel
    s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (rel, old[:70], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)


patch("native/vulkan/vk_device_profile.h", [
    ("""inline constexpr uint32_t kMinElementThreads = 16;
""", """inline constexpr uint32_t kMinElementThreads = 16;

// FP16 GEMM (mul_mm_bf16_f16.comp) tiles, rows = tokens per workgroup: the
// default (RX 6700 XT tuning, the kernel's original SPIR-V) and the opt-in
// builds. Each thread holds 4 tokens, so threads = 2 x tile (8 rows each).
inline constexpr uint32_t kDefaultGemmTile = 64;
inline constexpr uint32_t kSmallGemmTile = 32;
inline constexpr uint32_t kLargeGemmTile = 128;

/// Threads per workgroup of the FP16 GEMM with `tile` (build.zig values).
constexpr uint32_t GemmThreads(uint32_t tile) { return 2 * tile; }
"""),
    ("""  uint32_t element_threads = kDefaultElementThreads;
};""", """  uint32_t element_threads = kDefaultElementThreads;
  /// FP16 GEMM tile (kSmallGemmTile, kDefaultGemmTile or kLargeGemmTile; a
  /// separate SPIR-V build each).
  uint32_t gemm_tile = kDefaultGemmTile;
};"""),
    ("""constexpr bool TuningValid(const Tuning& t, const DeviceFacts& f) {
  const uint32_t e = t.element_threads;
  if (e < kMinElementThreads || (e & (e - 1)) != 0) return false;
  return f.max_workgroup_threads == 0 || e <= f.max_workgroup_threads;
}""", """constexpr bool TuningValid(const Tuning& t, const DeviceFacts& f) {
  const uint32_t e = t.element_threads;
  if (e < kMinElementThreads || (e & (e - 1)) != 0) return false;
  const uint32_t g = t.gemm_tile;
  if (g != kSmallGemmTile && g != kDefaultGemmTile && g != kLargeGemmTile) {
    return false;
  }
  const uint32_t limit = f.max_workgroup_threads;
  return limit == 0 || (e <= limit && GemmThreads(g) <= limit);
}"""),
    ("""  if (Equals(key, key_end, "element_threads")) {
    t->element_threads = v;
    return true;
  }""", """  if (Equals(key, key_end, "element_threads")) {
    t->element_threads = v;
    return true;
  }
  if (Equals(key, key_end, "gemm_tile")) {
    t->gemm_tile = v;
    return true;
  }"""),
])

patch("native/vulkan/vk_device_profile.cpp", [
    ('''                "element_threads=%u wave=%u",''',
     '''                "element_threads=%u gemm_tile=%u wave=%u",'''),
    ("""                tuning.element_threads, tuning.wave);""",
     """                tuning.element_threads, tuning.gemm_tile, tuning.wave);"""),
])

patch("native/vulkan/vk_backend.cpp", [
    ('''tune + "\\" (keys: wave, element_threads)";''',
     '''tune + "\\" (keys: wave, element_threads, gemm_tile)";'''),
    ('''    tune_error_ = "ODANA_VK_TUNE: element_threads must be a power of two in [" +
                  std::to_string(kMinElementThreads) + ", " +
                  std::to_string(facts_.max_workgroup_threads) + "]";''',
     '''    tune_error_ = "ODANA_VK_TUNE: element_threads must be a power of two in [" +
                  std::to_string(kMinElementThreads) + ", " +
                  std::to_string(facts_.max_workgroup_threads) +
                  "], gemm_tile 32, 64 or 128 (2 x tile threads within it)";'''),
])

patch("build.zig", [
    ("""    define3: ?[]const u8 = null,
""", """    define3: ?[]const u8 = null,
    define4: ?[]const u8 = null,
"""),
    ("""        if (s.define3) |d| run.addArg(d);
""", """        if (s.define3) |d| run.addArg(d);
        if (s.define4) |d| run.addArg(d);
"""),
    ("""    .{ .file = "native/vulkan/shaders/mul_mm_bf16_f16.comp", .header = "spv_mul_mm_f32_f16.h", .symbol = "kSpvMulMmF32F16", .define = "-DW_F32" },
""", """    .{ .file = "native/vulkan/shaders/mul_mm_bf16_f16.comp", .header = "spv_mul_mm_f32_f16.h", .symbol = "kSpvMulMmF32F16", .define = "-DW_F32" },
    // Opt-in tiles (Tuning::gemm_tile, ARCHITECTURE 5.3.11): 32 (64 threads)
    // and 128 (256 threads); the two lines above stay the default 64.
    .{ .file = "native/vulkan/shaders/mul_mm_bf16_f16.comp", .header = "spv_mul_mm_bf16_f16_t32.h", .symbol = "kSpvMulMmBf16F16T32", .define = "-DGEMM_THREADS=64", .define2 = "-DGEMM_TILE=32", .define3 = "-DGEMM_TX_BITS=3" },
    .{ .file = "native/vulkan/shaders/mul_mm_bf16_f16.comp", .header = "spv_mul_mm_bf16_f16_t128.h", .symbol = "kSpvMulMmBf16F16T128", .define = "-DGEMM_THREADS=256", .define2 = "-DGEMM_TILE=128", .define3 = "-DGEMM_TX_BITS=5" },
    .{ .file = "native/vulkan/shaders/mul_mm_bf16_f16.comp", .header = "spv_mul_mm_f32_f16_t32.h", .symbol = "kSpvMulMmF32F16T32", .define = "-DW_F32", .define2 = "-DGEMM_THREADS=64", .define3 = "-DGEMM_TILE=32", .define4 = "-DGEMM_TX_BITS=3" },
    .{ .file = "native/vulkan/shaders/mul_mm_bf16_f16.comp", .header = "spv_mul_mm_f32_f16_t128.h", .symbol = "kSpvMulMmF32F16T128", .define = "-DW_F32", .define2 = "-DGEMM_THREADS=256", .define3 = "-DGEMM_TILE=128", .define4 = "-DGEMM_TX_BITS=5" },
"""),
])

patch("native/vulkan/vk_pipelines.cpp", [
    ("""  if (has_fp16_) {
    const std::array<Spec, 15> f16_specs = {{""",
     """  if (has_fp16_) {
    // FP16 GEMM build for Tuning::gemm_tile (64: the original SPIR-V).
    const auto gemm_spv = [&](std::span<const uint32_t> t32,
                              std::span<const uint32_t> t64,
                              std::span<const uint32_t> t128) {
      return tuning_.gemm_tile == kSmallGemmTile
                 ? t32
                 : (tuning_.gemm_tile == kLargeGemmTile ? t128 : t64);
    };
    const std::array<Spec, 15> f16_specs = {{"""),
    ("""        {"mul_mm_bf16_f16", &p_mul_mm_bf16_f16_, kSpvMulMmBf16F16, 3,""",
     """        {"mul_mm_bf16_f16", &p_mul_mm_bf16_f16_,
         gemm_spv(kSpvMulMmBf16F16T32, kSpvMulMmBf16F16, kSpvMulMmBf16F16T128), 3,"""),
    ("""        {"mul_mm_f32_f16", &p_mul_mm_f32_f16_, kSpvMulMmF32F16, 3,""",
     """        {"mul_mm_f32_f16", &p_mul_mm_f32_f16_,
         gemm_spv(kSpvMulMmF32F16T32, kSpvMulMmF32F16, kSpvMulMmF32F16T128), 3,"""),
])

patch("native/vulkan/vk_ops.cpp", [
    ("""    DispatchSimple(pipe, bufs, std::as_bytes(std::span{&pc, 1}),
                   MatmulStamp(name, w, n),
                   uint32_t((w.rows + kBf16GemmTile - 1) / kBf16GemmTile),
                   uint32_t((n + kBf16GemmTile - 1) / kBf16GemmTile), 1,
                   with_barrier);""",
     """    // FP16 builds use the tuned tile; the exact mul_mm_bf16 keeps its 64.
    const int64_t tile = (f32_gemm || f16) ? int64_t(tuning_.gemm_tile)
                                           : kBf16GemmTile;
    DispatchSimple(pipe, bufs, std::as_bytes(std::span{&pc, 1}),
                   MatmulStamp(name, w, n),
                   uint32_t((w.rows + tile - 1) / tile),
                   uint32_t((n + tile - 1) / tile), 1, with_barrier);"""),
])
print("ok")
