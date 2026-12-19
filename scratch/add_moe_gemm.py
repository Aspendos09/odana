"""One-off edit: MoE prompt path (moe_sort, moe_mm per type and stage,
moe_combine) in build.zig and the Vulkan backend."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TYPES = [  # (define suffix, header suffix, symbol suffix) in kIqGgmlTypes order
    ("IQ2_XXS", "iq2_xxs", "Iq2Xxs"),
    ("IQ2_XS", "iq2_xs", "Iq2Xs"),
    ("IQ1_S", "iq1_s", "Iq1S"),
    ("IQ3_XXS", "iq3_xxs", "Iq3Xxs"),
    ("IQ3_S", "iq3_s", "Iq3S"),
    ("NVFP4", "nvfp4", "Nvfp4"),
    ("Q2_0", "q2_0", "Q2_0"),
    ("BF16", "bf16", "Bf16"),
    ("IQ2_S", "iq2_s", "Iq2S"),
    ("IQ4_XS", "iq4_xs", "Iq4Xs"),
    ("F32", "f32", "F32"),
]


def edit(rel: str, pairs: list[tuple[str, str]]) -> None:
    path = ROOT / rel
    text = path.read_text()
    for old, new in pairs:
        assert text.count(old) == 1, (rel, old)
        text = text.replace(old, new)
    path.write_text(text)


entries = ""
for define, header, symbol in TYPES:
    for stage, stage_h, stage_s in [("MOE_MM_GATE_UP", "gate_up", "GateUp"), ("MOE_MM_DOWN", "down", "Down")]:
        entries += (
            f'    .{{ .file = "native/vulkan/shaders/moe_mm.comp", .header = "spv_moe_mm_{stage_h}_{header}.h", '
            f'.symbol = "kSpvMoeMm{stage_s}{symbol}", .define = "-DQTYPE_{define}", .define2 = "-D{stage}" }},\n'
        )
anchor = '    .{ .file = "native/vulkan/shaders/moe_route.comp", .header = "spv_moe_route.h", .symbol = "kSpvMoeRoute" },\n'
edit(
    "build.zig",
    [
        (
            anchor,
            anchor
            + '    .{ .file = "native/vulkan/shaders/moe_sort.comp", .header = "spv_moe_sort.h", .symbol = "kSpvMoeSort" },\n'
            + '    .{ .file = "native/vulkan/shaders/moe_combine.comp", .header = "spv_moe_combine.h", .symbol = "kSpvMoeCombine" },\n'
            + entries,
        )
    ],
)

edit(
    "native/vulkan/vk_backend.h",
    [
        (
            "  std::array<VkPipelineObj, kIqTypes> p_moe_down_{};\n",
            "  std::array<VkPipelineObj, kIqTypes> p_moe_down_{};\n"
            "  // Prompt path (n >= kMoeGemmMinTokens): entries grouped by expert, tiled\n"
            "  // GEMM per stage, slot sum (ARCHITECTURE 5.3.8).\n"
            "  std::array<VkPipelineObj, kIqTypes> p_moe_mm_gate_up_{};\n"
            "  std::array<VkPipelineObj, kIqTypes> p_moe_mm_down_{};\n"
            "  VkPipelineObj p_moe_sort_{};\n"
            "  VkPipelineObj p_moe_combine_{};\n",
        ),
        (
            "  backend::Tensor moe_logits_{}, moe_ids_{}, moe_weights_{}, moe_h_{};\n",
            "  backend::Tensor moe_logits_{}, moe_ids_{}, moe_weights_{}, moe_h_{};\n"
            "  // Prompt path: expert offsets and tile offsets (2 x (experts + 1)\n"
            "  // uints), entries grouped by expert (n x used uints), and each\n"
            "  // entry's down output before the slot sum (n x used x dim).\n"
            "  backend::Tensor moe_offsets_{}, moe_order_{}, moe_d_{};\n",
        ),
    ],
)

gate_syms = ", ".join(f"kSpvMoeMmGateUp{s}" for _, _, s in TYPES)
down_syms = ", ".join(f"kSpvMoeMmDown{s}" for _, _, s in TYPES)
edit(
    "native/vulkan/vk_backend.cpp",
    [
        (
            "    for (VkPipelineObj& p : p_moe_down_) p.Reset();\n",
            "    for (VkPipelineObj& p : p_moe_down_) p.Reset();\n"
            "    for (VkPipelineObj& p : p_moe_mm_gate_up_) p.Reset();\n"
            "    for (VkPipelineObj& p : p_moe_mm_down_) p.Reset();\n"
            "    p_moe_sort_.Reset();\n"
            "    p_moe_combine_.Reset();\n",
        ),
        (
            "    p_moe_gate_up_[i] = std::move(*gate);\n    p_moe_down_[i] = std::move(*down);\n  }\n",
            "    p_moe_gate_up_[i] = std::move(*gate);\n    p_moe_down_[i] = std::move(*down);\n  }\n"
            "  const std::array<std::span<const uint32_t>, kIqTypes> moe_mm_gate_spv = {\n"
            f"      {gate_syms}}};\n"
            "  const std::array<std::span<const uint32_t>, kIqTypes> moe_mm_down_spv = {\n"
            f"      {down_syms}}};\n"
            "  for (size_t i = 0; i < kIqTypes; ++i) {\n"
            '    auto gate = CreateComputePipeline("moe_mm_gate_up", moe_mm_gate_spv[i], 7,\n'
            "                                      sizeof(MoeMmPC), 0);\n"
            '    auto down = CreateComputePipeline("moe_mm_down", moe_mm_down_spv[i], 7,\n'
            "                                      sizeof(MoeMmPC), 0);\n"
            "    if (!gate || !down) return false;\n"
            "    p_moe_mm_gate_up_[i] = std::move(*gate);\n"
            "    p_moe_mm_down_[i] = std::move(*down);\n"
            "  }\n"
            '  auto sort = CreateComputePipeline("moe_sort", kSpvMoeSort, 3,\n'
            "                                    sizeof(MoeSortPC), 0);\n"
            '  auto combine = CreateComputePipeline("moe_combine", kSpvMoeCombine, 5,\n'
            "                                       sizeof(MoeCombinePC), 0);\n"
            "  if (!sort || !combine) return false;\n"
            "  p_moe_sort_ = std::move(*sort);\n"
            "  p_moe_combine_ = std::move(*combine);\n",
        ),
        (
            "struct ClipQkvPC {\n",
            "// moe_mm.comp push constants.\n"
            "struct MoeMmPC {\n"
            "  uint32_t rows;\n"
            "  uint32_t cols;\n"
            "  uint32_t used;\n"
            "  uint32_t has_scale;\n"
            "  uint32_t x_first;\n"
            "  uint32_t experts;\n"
            "  float beta;\n"
            "  float linear_beta;\n"
            "};\n"
            "// moe_sort.comp push constants.\n"
            "struct MoeSortPC {\n"
            "  uint32_t entries;\n"
            "  uint32_t experts;\n"
            "};\n"
            "// moe_combine.comp push constants.\n"
            "struct MoeCombinePC {\n"
            "  uint32_t rows;\n"
            "  uint32_t used;\n"
            "  uint32_t has_scale;\n"
            "  uint32_t y_first;\n"
            "  uint32_t add;\n"
            "};\n"
            "// MoE prompt path from this many tokens on: below it the per-token\n"
            "// matvecs (moe_iq) read fewer weight bytes than one 64-entry tile per\n"
            "// touched expert. Tuned on the RX 6700 XT (RESEARCH 13.2).\n"
            "constexpr int64_t kMoeGemmMinTokens = 8;\n"
            "// moe_mm tile: weight rows x entries (moe_sort kTile).\n"
            "constexpr int64_t kMoeTileRows = 64;\n"
            "constexpr int64_t kMoeTileEntries = 64;\n"
            "// moe_combine workgroup width.\n"
            "constexpr int64_t kMoeCombineThreads = 64;\n\n"
            "struct ClipQkvPC {\n",
        ),
        (
            """  // 3. Selected experts' gate_up rows + situ -> moe_h_.
  const VkBuffer ids_buf = tensors_[moe_ids_.id].buf.handle();
  const VkBuffer wts_buf = tensors_[moe_weights_.id].buf.handle();
  const VkBuffer h_buf = tensors_[moe_h_.id].buf.handle();
  const auto scale_buf = [&](const backend::Weight& s) {
    return s.rows != 0 ? weights_[s.index].buf.handle() : wts_buf;
  };
""",
            """  // 3. Selected experts' gate_up rows + situ -> moe_h_.
  const VkBuffer ids_buf = tensors_[moe_ids_.id].buf.handle();
  const VkBuffer wts_buf = tensors_[moe_weights_.id].buf.handle();
  const VkBuffer h_buf = tensors_[moe_h_.id].buf.handle();
  const auto scale_buf = [&](const backend::Weight& s) {
    return s.rows != 0 ? weights_[s.index].buf.handle() : wts_buf;
  };
  if (n >= kMoeGemmMinTokens) {
    MoePrompt(in, n, gate_up, gate_up_scale, down, down_scale, shape, mode,
              out, gate_slot, down_slot);
    ++tensors_[moe_h_.id].version;
    ++tensors_[out.tensor.id].version;
    return;
  }
""",
        ),
        (
            """void VkBackend::Linear(const backend::Weight& w, backend::Rows x, int64_t n,
""",
            """void VkBackend::MoePrompt(const InputBinding& in, int64_t n,
                          const backend::Weight& gate_up,
                          const backend::Weight& gate_up_scale,
                          const backend::Weight& down,
                          const backend::Weight& down_scale,
                          const backend::MoeShape& shape, backend::Output mode,
                          backend::Rows out, int gate_slot, int down_slot) {
  const int64_t used = shape.used;
  const int64_t entries = n * used;
  const int64_t rows = down.rows / shape.experts;
  EnsureScratch(moe_offsets_, 1, 2 * (shape.experts + 1));
  EnsureScratch(moe_order_, 1, entries);
  EnsureScratch(moe_d_, entries, rows);
  const VkBuffer ids_buf = tensors_[moe_ids_.id].buf.handle();
  const VkBuffer wts_buf = tensors_[moe_weights_.id].buf.handle();
  const VkBuffer h_buf = tensors_[moe_h_.id].buf.handle();
  const VkBuffer d_buf = tensors_[moe_d_.id].buf.handle();
  const VkBuffer offsets_buf = tensors_[moe_offsets_.id].buf.handle();
  const VkBuffer order_buf = tensors_[moe_order_.id].buf.handle();
  const auto scale_buf = [&](const backend::Weight& s) {
    return s.rows != 0 ? weights_[s.index].buf.handle() : wts_buf;
  };
  // Upper bound of the tiles: every expert's last tile may be partial.
  const uint32_t tiles = uint32_t(
      (entries + kMoeTileEntries - 1) / kMoeTileEntries + shape.experts);
  {
    const std::array<VkBuffer, 3> bufs = {ids_buf, offsets_buf, order_buf};
    const MoeSortPC pc{uint32_t(entries), uint32_t(shape.experts)};
    Stamp stamp{};
    stamp.kernel = "moe_sort";
    DispatchSimple(p_moe_sort_, bufs, std::as_bytes(std::span{&pc, 1}), stamp,
                   1, 1, 1);
  }
  {
    const std::array<VkBuffer, 7> bufs = {
        weights_[gate_up.index].buf.handle(), in.buffer, h_buf,
        iq_grid_.handle(), order_buf, offsets_buf, scale_buf(gate_up_scale)};
    const MoeMmPC pc{uint32_t(shape.ff),     uint32_t(gate_up.cols),
                     uint32_t(used),         gate_up_scale.rows != 0 ? 1u : 0u,
                     in.x_first,             uint32_t(shape.experts),
                     shape.situ_beta,        shape.situ_linear_beta};
    DispatchSimple(p_moe_mm_gate_up_[size_t(gate_slot)], bufs,
                   std::as_bytes(std::span{&pc, 1}),
                   MoeStamp("moe_mm_gate_up", gate_up, shape, n),
                   uint32_t((shape.ff + kMoeTileRows / 2 - 1) /
                            (kMoeTileRows / 2)),
                   tiles, 1);
  }
  {
    const std::array<VkBuffer, 7> bufs = {
        weights_[down.index].buf.handle(), h_buf, d_buf, iq_grid_.handle(),
        order_buf, offsets_buf, wts_buf};
    const MoeMmPC pc{uint32_t(rows), uint32_t(shape.ff), uint32_t(used), 0u,
                     0u, uint32_t(shape.experts), 0.0f, 0.0f};
    DispatchSimple(p_moe_mm_down_[size_t(down_slot)], bufs,
                   std::as_bytes(std::span{&pc, 1}),
                   MoeStamp("moe_mm_down", down, shape, n),
                   uint32_t((rows + kMoeTileRows - 1) / kMoeTileRows), tiles,
                   1);
  }
  {
    const std::array<VkBuffer, 5> bufs = {
        d_buf, tensors_[out.tensor.id].buf.handle(), ids_buf, wts_buf,
        scale_buf(down_scale)};
    const MoeCombinePC pc{uint32_t(rows), uint32_t(used),
                          down_scale.rows != 0 ? 1u : 0u, uint32_t(out.first),
                          mode == backend::Output::kAdd ? 1u : 0u};
    DispatchSimple(p_moe_combine_, bufs, std::as_bytes(std::span{&pc, 1}),
                   RowsStamp("moe_combine", ProfileKind::kOther, n, rows),
                   uint32_t((rows + kMoeCombineThreads - 1) /
                            kMoeCombineThreads),
                   uint32_t(n), 1);
  }
  ++tensors_[moe_d_.id].version;
}

void VkBackend::Linear(const backend::Weight& w, backend::Rows x, int64_t n,
""",
        ),
    ],
)
edit(
    "native/vulkan/vk_backend.h",
    [
        (
            "  void EnsureAttnScratch(VkDeviceSize bytes);\n",
            "  void EnsureAttnScratch(VkDeviceSize bytes);\n"
            "  // MoeFfn for n >= kMoeGemmMinTokens: moe_sort, moe_mm gate_up and down,\n"
            "  // moe_combine (ARCHITECTURE 5.3.8). Ids and weights are routed already.\n"
            "  void MoePrompt(const InputBinding& in, int64_t n,\n"
            "                 const backend::Weight& gate_up,\n"
            "                 const backend::Weight& gate_up_scale,\n"
            "                 const backend::Weight& down,\n"
            "                 const backend::Weight& down_scale,\n"
            "                 const backend::MoeShape& shape, backend::Output mode,\n"
            "                 backend::Rows out, int gate_slot, int down_slot);\n",
        )
    ],
)
print("ok")
