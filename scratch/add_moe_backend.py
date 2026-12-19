"""One-off edit: wires moe_route / moe_iq pipelines and MoeFfn into the Vulkan backend."""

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


# build.zig: route + per-type gate_up / down shaders.
anchor = (
    '    .{ .file = "native/vulkan/shaders/linear_iq.comp", .header = "spv_linear_f32.h",'
    ' .symbol = "kSpvLinearF32", .define = "-DQTYPE_F32" },\n'
)
lines = [
    '    .{ .file = "native/vulkan/shaders/moe_route.comp", .header = "spv_moe_route.h",'
    ' .symbol = "kSpvMoeRoute" },\n'
]
for define, header, symbol in TYPES:
    for stage, stage_h, stage_s in (("GATE_UP", "gate_up", "GateUp"), ("DOWN", "down", "Down")):
        lines.append(
            f'    .{{ .file = "native/vulkan/shaders/moe_iq.comp", .header = "spv_moe_{stage_h}_{header}.h",'
            f' .symbol = "kSpvMoe{stage_s}{symbol}", .define = "-DQTYPE_{define}",'
            f' .define2 = "-DMOE_{stage}" }},\n'
        )
edit("build.zig", [(anchor, anchor + "".join(lines))])

# Header: pipelines, scratch tensors, MoeFfn override, Supports.
edit(
    "native/vulkan/vk_backend.h",
    [
        (
            "  std::array<VkPipelineObj, kIqTypes> p_linear_iq_{};\n",
            "  std::array<VkPipelineObj, kIqTypes> p_linear_iq_{};\n"
            "  // MoeFfn (moe_route.comp, moe_iq.comp per type and stage).\n"
            "  VkPipelineObj p_moe_route_{};\n"
            "  std::array<VkPipelineObj, kIqTypes> p_moe_gate_up_{};\n"
            "  std::array<VkPipelineObj, kIqTypes> p_moe_down_{};\n"
            "  // MoeFfn scratch, grown to the largest n seen: router logits [n x\n"
            "  // experts], ids and weights [n x used], expert activations\n"
            "  // [n * used x ff].\n"
            "  backend::Tensor moe_logits_{}, moe_ids_{}, moe_weights_{}, moe_h_{};\n",
        ),
        (
            "    return feature == backend::Feature::kRecurrent;\n",
            "    return feature == backend::Feature::kRecurrent ||\n"
            "           feature == backend::Feature::kInkling;\n",
        ),
        (
            "  void SigmoidGate(backend::Tensor y, int64_t n, backend::Heads gate,",
            "  void MoeFfn(backend::Tensor x, int64_t n, backend::Norm norm,\n"
            "              const backend::Weight& router,\n"
            "              const backend::Weight& probs_bias,\n"
            "              const backend::Weight& gate_up,\n"
            "              const backend::Weight& gate_up_scale,\n"
            "              const backend::Weight& down,\n"
            "              const backend::Weight& down_scale,\n"
            "              const backend::MoeShape& shape, backend::Output mode,\n"
            "              backend::Rows out) override;\n"
            "  void SigmoidGate(backend::Tensor y, int64_t n, backend::Heads gate,",
        ),
    ],
)

# Source: pipeline creation, teardown, MoeFfn.
spv_gate = ", ".join(f"kSpvMoeGateUp{s}" for _, _, s in TYPES)
spv_down = ", ".join(f"kSpvMoeDown{s}" for _, _, s in TYPES)
edit(
    "native/vulkan/vk_backend.cpp",
    [
        (
            "    for (VkPipelineObj& p : p_linear_iq_) p.Reset();\n",
            "    for (VkPipelineObj& p : p_linear_iq_) p.Reset();\n"
            "    for (VkPipelineObj& p : p_moe_gate_up_) p.Reset();\n"
            "    for (VkPipelineObj& p : p_moe_down_) p.Reset();\n"
            "    p_moe_route_.Reset();\n",
        ),
        (
            "    p_linear_iq_[i] = std::move(*pipe);\n  }\n",
            "    p_linear_iq_[i] = std::move(*pipe);\n  }\n"
            f"  const std::array<std::span<const uint32_t>, kIqTypes> moe_gate_spv = {{\n      {spv_gate}}};\n"
            f"  const std::array<std::span<const uint32_t>, kIqTypes> moe_down_spv = {{\n      {spv_down}}};\n"
            "  for (size_t i = 0; i < kIqTypes; ++i) {\n"
            "    auto gate = CreateComputePipeline(\"moe_gate_up\", moe_gate_spv[i], 7,\n"
            "                                      sizeof(MoePC), 0);\n"
            "    auto down = CreateComputePipeline(\"moe_down\", moe_down_spv[i], 7,\n"
            "                                      sizeof(MoePC), 0);\n"
            "    if (!gate || !down) return false;\n"
            "    p_moe_gate_up_[i] = std::move(*gate);\n"
            "    p_moe_down_[i] = std::move(*down);\n"
            "  }\n"
            "  auto route = CreateComputePipeline(\"moe_route\", kSpvMoeRoute, 4,\n"
            "                                     sizeof(MoeRoutePC), 0);\n"
            "  if (!route) return false;\n"
            "  p_moe_route_ = std::move(*route);\n",
        ),
    ],
)
print("ok")
