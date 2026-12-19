"""bias_gelu.comp: the default build is the original fixed-256 shader (SPIR-V
identical to main); -DTUNABLE_THREADS builds the specialization-constant
variant, used only when Tuning::element_threads differs from the default."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch(rel: str, pairs: list[tuple[str, str]]) -> None:
    p = ROOT / rel
    s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (rel, old[:70], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)


patch("native/vulkan/shaders/bias_gelu.comp", [
    ("""// 65535 workgroups, y: further slices) so counts above 16M fit. Threads
// per workgroup: specialization constant 0 (Tuning::element_threads,
// ARCHITECTURE 5.3.11; 256 unless tuned):
""", """// 65535 workgroups, y: further slices) so counts above 16M fit. Threads
// per workgroup: 256; with -DTUNABLE_THREADS specialization constant 0
// (Tuning::element_threads, ARCHITECTURE 5.3.11). The default build stays
// the exact SPIR-V every device ran before; the tunable one is only used for
// another value:
"""),
    ("layout(local_size_x_id = 0) in;\n",
     "#ifdef TUNABLE_THREADS\nlayout(local_size_x_id = 0) in;\n#else\nlayout(local_size_x = 256) in;\n#endif\n"),
    ("const uint kThreads = gl_WorkGroupSize.x;\n",
     "#ifdef TUNABLE_THREADS\nconst uint kThreads = gl_WorkGroupSize.x;\n#else\nconst uint kThreads = 256u;\n#endif\n"),
])

patch("build.zig", [
    ("""    .{ .file = "native/vulkan/shaders/bias_gelu.comp", .header = "spv_gelu.h", .symbol = "kSpvGelu", .define = "-DGELU" },
""", """    .{ .file = "native/vulkan/shaders/bias_gelu.comp", .header = "spv_gelu.h", .symbol = "kSpvGelu", .define = "-DGELU" },
    // Tunable workgroup size (Tuning::element_threads != 256, ARCHITECTURE 5.3.11).
    .{ .file = "native/vulkan/shaders/bias_gelu.comp", .header = "spv_add_bias_tuned.h", .symbol = "kSpvAddBiasTuned", .define = "-DADD_BIAS", .define2 = "-DTUNABLE_THREADS" },
    .{ .file = "native/vulkan/shaders/bias_gelu.comp", .header = "spv_add_scaled_tuned.h", .symbol = "kSpvAddScaledTuned", .define = "-DADD_SCALED", .define2 = "-DTUNABLE_THREADS" },
    .{ .file = "native/vulkan/shaders/bias_gelu.comp", .header = "spv_gelu_tuned.h", .symbol = "kSpvGeluTuned", .define = "-DGELU", .define2 = "-DTUNABLE_THREADS" },
"""),
])

patch("native/vulkan/vk_pipelines.cpp", [
    ("""  // bias_gelu.comp: local_size_x_id = 0 (Tuning::element_threads).
  const std::array<uint32_t, 1> element_spec = {tuning_.element_threads};
""", """  // bias_gelu.comp: the original fixed-256 SPIR-V by default; the
  // -DTUNABLE_THREADS build with local_size_x_id = 0 only for another
  // Tuning::element_threads (ARCHITECTURE 5.3.11).
  const bool element_tuned = tuning_.element_threads != kDefaultElementThreads;
  const std::array<uint32_t, 1> element_values = {tuning_.element_threads};
  const std::span<const uint32_t> element_spec =
      element_tuned ? std::span<const uint32_t>(element_values)
                    : std::span<const uint32_t>();
"""),
    ("""      {"add_bias", &p_add_bias_, kSpvAddBias, 2, sizeof(BiasGeluPC), 0, 1,
       element_spec},
      {"add_scaled", &p_add_scaled_, kSpvAddScaled, 3, sizeof(BiasGeluPC), 0, 1,
       element_spec},
      {"gelu", &p_gelu_, kSpvGelu, 1, sizeof(BiasGeluPC), 0, 1, element_spec},""",
     """      {"add_bias", &p_add_bias_, element_tuned ? kSpvAddBiasTuned : kSpvAddBias,
       2, sizeof(BiasGeluPC), 0, 1, element_spec},
      {"add_scaled", &p_add_scaled_,
       element_tuned ? kSpvAddScaledTuned : kSpvAddScaled, 3,
       sizeof(BiasGeluPC), 0, 1, element_spec},
      {"gelu", &p_gelu_, element_tuned ? kSpvGeluTuned : kSpvGelu, 1,
       sizeof(BiasGeluPC), 0, 1, element_spec},"""),
])
print("ok")
