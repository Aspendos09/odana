"""Matvec rows per workgroup as specialization constant 0 (one-off patch)."""
import re


def sub(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == count, (path, old[:70], s.count(old))
    open(path, "w", encoding="utf-8").write(s.replace(old, new))


SHADERS = ["linear_iq", "linear_iq4_xs_dp4a", "linear_q4k", "linear_q4k_dp4a",
           "linear_q5k", "linear_q5k_dp4a", "linear_q6k", "linear_q6k_dp4a",
           "linear_q8_0", "gate_up_q4k", "gate_up_q4k_dp4a", "qkv_q4k",
           "qkv_q4k_dp4a", "moe_iq"]
LAYOUT = "layout(local_size_x = 32, local_size_y = 4) in;\n"
NEW_LAYOUT = (
    "// Rows per workgroup: specialization constant 0 (Tuning::matvec_rows,\n"
    "// ARCHITECTURE 5.3.11; default 4). The 32 lanes per row are the lane\n"
    "// mapping and stay fixed.\n"
    "layout(local_size_x = 32, local_size_y = 4, local_size_y_id = 0) in;\n"
    "const uint kRowsPerGroup = gl_WorkGroupSize.y;\n"
)
for name in SHADERS:
    p = f"native/vulkan/shaders/{name}.comp"
    s = open(p, encoding="utf-8").read()
    assert s.count(LAYOUT) == 1, p
    s = s.replace(LAYOUT, NEW_LAYOUT)
    n = len(re.findall(r"shared (float|vec2) s_acc\[4\]\[32\];", s))
    assert n == 1, (p, n)
    s = re.sub(r"shared (float|vec2) s_acc\[4\]\[32\];",
               r"shared \1 s_acc[kRowsPerGroup][32];", s)
    k = s.count("* 4u + ry") + s.count("* 4u + gl_LocalInvocationID.y")
    assert k == 1, (p, k)
    s = s.replace("* 4u + ry", "* kRowsPerGroup + ry")
    s = s.replace("* 4u + gl_LocalInvocationID.y", "* kRowsPerGroup + gl_LocalInvocationID.y")
    s = s.replace("const uint kThreads = 128u;          // local_size_x * local_size_y",
                  "const uint kThreads = gl_WorkGroupSize.x * gl_WorkGroupSize.y;")
    s = s.replace("const uint kGroupRows = 4u;     // rows per workgroup (local_size_y)",
                  "const uint kGroupRows = kRowsPerGroup;  // divides kQ8Block (MatvecRowsValid)")
    s = s.replace("//   - layout(local_size_x = 32, local_size_y = 4): 4 wave32s/WG -> 32 waves/CU",
                  "//   - 32 x 4 threads by default: 4 wave32s/WG -> 32 waves/CU")
    open(p, "w", encoding="utf-8").write(s)
for name in ("linear_iq4_xs_dp4a",):
    assert "gl_WorkGroupSize.x * gl_WorkGroupSize.y" in open(f"native/vulkan/shaders/{name}.comp").read()
assert "kGroupRows = kRowsPerGroup" in open("native/vulkan/shaders/gate_up_q4k_dp4a.comp").read()

H = "native/vulkan/vk_device_profile.h"
sub(H, """/// Threads per workgroup of the FP16 GEMM with `tile`.""", """// Matvec kernels (linear_*, gate_up_q4k*, qkv_q4k*, moe_iq): rows per
// workgroup, one 32-lane group each (specialization constant 0). Default:
// the RX 6700 XT tuning (4 wave32s per workgroup); at most 16 (512 threads),
// and a power of two so it divides the 32 rows of a Q8_1 block that
// gate_up_q4k_dp4a counts workgroups over.
inline constexpr uint32_t kDefaultMatvecRows = 4;
inline constexpr uint32_t kMaxMatvecRows = 16;
inline constexpr uint32_t kMatvecLanes = 32;  // threads per row

/// True for a power of two in [1, kMaxMatvecRows].
constexpr bool MatvecRowsValid(uint32_t rows) {
  return rows != 0 && rows <= kMaxMatvecRows && (rows & (rows - 1)) == 0;
}

/// Workgroups for `rows` output rows at `per_group` rows per workgroup.
constexpr uint64_t MatvecGroups(uint64_t rows, uint32_t per_group) {
  return (rows + per_group - 1) / per_group;
}

/// Threads per workgroup of the FP16 GEMM with `tile`.""")
sub(H, """  uint32_t mmq_tn = kDefaultMmqTn;
};""", """  uint32_t mmq_tn = kDefaultMmqTn;
  /// Matvec rows per workgroup (MatvecRowsValid).
  uint32_t matvec_rows = kDefaultMatvecRows;
};""")
sub(H, """  const MmqSpec m = MmqSpecOf(t);
  if (!MmqTileValid(m)) return false;
  const uint32_t limit = f.max_workgroup_threads;
  if (limit != 0 &&
      (e > limit || GemmThreads(g) > limit || m.threads > limit)) {
    return false;
  }""", """  const MmqSpec m = MmqSpecOf(t);
  if (!MmqTileValid(m) || !MatvecRowsValid(t.matvec_rows)) return false;
  const uint32_t limit = f.max_workgroup_threads;
  if (limit != 0 &&
      (e > limit || GemmThreads(g) > limit || m.threads > limit ||
       t.matvec_rows * kMatvecLanes > limit)) {
    return false;
  }""")
sub(H, """  if (Equals(key, key_end, "mmq_tn")) {
    t->mmq_tn = v;
    return true;
  }""", """  if (Equals(key, key_end, "mmq_tn")) {
    t->mmq_tn = v;
    return true;
  }
  if (Equals(key, key_end, "matvec_rows")) {
    t->matvec_rows = v;
    return true;
  }""")
sub(H, """/// GemmTileValid, the mmq_* values MmqTileValid, and their threads and shared""",
    """/// GemmTileValid, the mmq_* values MmqTileValid, matvec_rows
/// MatvecRowsValid, and their threads and shared""")

C = "native/vulkan/vk_device_profile.cpp"
sub(C, """static_assert(TuningFor(kRdna).mmq_threads == 128);  // limit unknown here""",
"""static_assert(TuningFor(kRdna).mmq_threads == 128);  // limit unknown here

// Matvec rows per workgroup: 4 (the old (rows + 3) / 4 grid) everywhere.
static_assert(TuningFor(kRdna).matvec_rows == 4 && TuningFor(kV3d).matvec_rows == 4);
static_assert(MatvecGroups(10, 4) == (10 + 3) / 4 && MatvecGroups(10, 1) == 10);
static_assert(MatvecRowsValid(1) && MatvecRowsValid(16) && !MatvecRowsValid(3) &&
              !MatvecRowsValid(32) && !MatvecRowsValid(0));
static_assert(MmqTuned("matvec_rows=8").matvec_rows == 8);
static_assert(!TuningValid(MmqTuned("matvec_rows=8"), Small(128)));  // 256 threads""")

B = "native/vulkan/vk_backend.cpp"
sub(B, """mmq_threads, mmq_tm, \"
                  \"mmq_tn)";""", """mmq_threads, mmq_tm, \"
                  \"mmq_tn, matvec_rows)";""")

P = "native/vulkan/vk_pipelines.cpp"
sub(P, """  const uint32_t wave = MmqSubgroupSize();  // tuned (ARCHITECTURE 5.3.11)
""", """  const uint32_t wave = MmqSubgroupSize();  // tuned (ARCHITECTURE 5.3.11)
  // Matvec rows per workgroup (specialization constant 0 of linear_*,
  // gate_up_q4k*, qkv_q4k*, moe_iq).
  const std::array<uint32_t, 1> mv = {tuning_.matvec_rows};
""")
for name, sym, binds, pc in (
    ("linear_q4k", "kSpvLinearQ4k", 3, "LinearPC"),
    ("linear_q6k", "kSpvLinearQ6k", 3, "LinearPC"),
    ("gate_up_q4k", "kSpvGateUpQ4k", 4, "GateUpPC"),
    ("qkv_q4k", "kSpvQkvQ4k", 7, "QkvPC"),
    ("linear_q5k", "kSpvLinearQ5k", 3, "LinearPC"),
    ("linear_q8_0", "kSpvLinearQ8_0", 3, "LinearPC"),
):
    sub(P, f"""{{"{name}", &p_{name}_, {sym}, {binds}, sizeof({pc})}},""",
        f"""{{"{name}", &p_{name}_, {sym}, {binds}, sizeof({pc}), 0, 1, mv}},""")
sub(P, """        CreateComputePipeline(kIqNames[i], iq_spv[i], 4, sizeof(LinearPC), 0);""",
    """        CreateComputePipeline(kIqNames[i], iq_spv[i], 4, sizeof(LinearPC), 0,
                              1, mv);""")
sub(P, """    auto gate = CreateComputePipeline("moe_gate_up", moe_gate_spv[i], 7,
                                      sizeof(MoePC), 0);
    auto down = CreateComputePipeline("moe_down", moe_down_spv[i], 7,
                                      sizeof(MoePC), 0);""", """    auto gate = CreateComputePipeline("moe_gate_up", moe_gate_spv[i], 7,
                                      sizeof(MoePC), 0, 1, mv);
    auto down = CreateComputePipeline("moe_down", moe_down_spv[i], 7,
                                      sizeof(MoePC), 0, 1, mv);""")
s = open(P, encoding="utf-8").read()
for name in ("linear_iq4_xs_dp4a", "linear_q4k_dp4a", "linear_q6k_dp4a",
             "gate_up_q4k_dp4a", "qkv_q4k_dp4a", "linear_q5k_dp4a"):
    m = re.search(r'\{"' + name + r'", &p_' + name + r'_, (kSpv\w+),\s*(\d+), sizeof\((\w+)\)\},', s)
    assert m, name
    s = s.replace(m.group(0), f'{{"{name}", &p_{name}_, {m.group(1)}, {m.group(2)},\n         sizeof({m.group(3)}), 0, 1, mv}},')
open(P, "w", encoding="utf-8").write(s)

O = "native/vulkan/vk_ops.cpp"
sub(O, "  const int64_t row_groups = (w.rows + 3) / 4;",
    "  const int64_t row_groups =\n      int64_t(MatvecGroups(uint64_t(w.rows), tuning_.matvec_rows));", count=3)
sub(O, "uint32_t((shape.ff + 3) / 4)",
    "uint32_t(MatvecGroups(uint64_t(shape.ff), tuning_.matvec_rows))")
sub(O, "uint32_t((rows + 3) / 4), 1, uint32_t(n),",
    "uint32_t(MatvecGroups(uint64_t(rows), tuning_.matvec_rows)), 1,\n                uint32_t(n),")
sub(O, "fns_.vkCmdDispatch(cmd_, uint32_t((gate.rows + 3) / 4), uint32_t(n), 1);",
    "fns_.vkCmdDispatch(\n      cmd_, uint32_t(MatvecGroups(uint64_t(gate.rows), tuning_.matvec_rows)),\n      uint32_t(n), 1);")
sub(O, "uint32_t((wq.rows + wk.rows + v_rows + 3) / 4)",
    "uint32_t(MatvecGroups(uint64_t(wq.rows + wk.rows + v_rows),\n                                      tuning_.matvec_rows))", count=2)

T = "tests/test_vulkan_qwen35.py"
sub(T, '''def test_vulkan_fast_mmq_tile_values(vk_build, tiny_model, oracle_logits_q8, monkeypatch):
    """The Q4_K/Q5_K/Q6_K MMQ kernels with a non-default tile (Tuning::mmq_*,
    specialization constants, ARCHITECTURE 5.3.11) still match the Q8_1 oracle;
    the tile grid itself is checked on larger shapes in tests/test_vk_q8_0_mmq.py."""''',
'''def test_vulkan_fast_tuned_tiles(vk_build, tiny_model, oracle_logits_q8, monkeypatch):
    """The Q4_K/Q5_K/Q6_K MMQ kernels with a non-default tile (Tuning::mmq_*)
    and the DP4A matvecs (linear_*, gate_up_q4k_dp4a with its per-Q8_1-block
    workgroup counter, qkv_q4k_dp4a) with one row per workgroup
    (Tuning::matvec_rows), all specialization constants (ARCHITECTURE 5.3.11),
    still match the Q8_1 oracle; the grids themselves are checked on larger
    shapes in tests/test_vk_q8_0_mmq.py and tests/test_vk_quant_types.py."""''')
print("ok")
