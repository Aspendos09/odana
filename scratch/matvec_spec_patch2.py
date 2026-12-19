"""Second half of matvec_spec_patch.py (pipelines, dispatch, test)."""
import re
def sub(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == count, (path, old[:70], s.count(old))
    open(path, "w", encoding="utf-8").write(s.replace(old, new))

P = "native/vulkan/vk_pipelines.cpp"
sub(P, """bool VkBackend::CreatePipelines() {
  const uint32_t wave = MmqSubgroupSize();  // tuned (ARCHITECTURE 5.3.11)
""", """bool VkBackend::CreatePipelines() {
  const uint32_t wave = MmqSubgroupSize();  // tuned (ARCHITECTURE 5.3.11)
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
