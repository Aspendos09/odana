"""One-off edit: build entries, pipelines and declarations for the Inkling ops."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (shader, header stem, symbol, define, pipeline member, bindings, PC struct, subgroup)
PIPES = [
    ("rel_attention", "rel_attention", "kSpvRelAttention", None, "p_rel_attention_", 7, "RelAttentionPC", "kMmqSubgroupSize"),
    ("rel_attention", "rel_attention_kv16", "kSpvRelAttentionKv16", "-DKV16", "p_rel_attention_kv16_", 7, "RelAttentionPC", "kMmqSubgroupSize"),
    ("clip_qkv", "clip_qkv", "kSpvClipQkv", None, "p_clip_qkv_", 8, "ClipQkvPC", "kMmqSubgroupSize"),
    ("clip_qkv", "clip_qkv_kv16", "kSpvClipQkvKv16", "-DKV16", "p_clip_qkv_kv16_", 8, "ClipQkvPC", "kMmqSubgroupSize"),
    ("depth_mix", "depth_mix", "kSpvDepthMix", None, "p_depth_mix_", 4, "DepthMixPC", "0"),
    ("short_conv", "short_conv", "kSpvShortConv", None, "p_short_conv_", 5, "ShortConvPC", "0"),
    ("norm_pair", "norm_pair", "kSpvNormPair", None, "p_norm_pair_", 3, "NormPairPC", "0"),
    ("control_mix", "control_mix", "kSpvControlMix", None, "p_control_mix_", 5, "ControlMixPC", "0"),
    ("softcap", "softcap", "kSpvSoftcap", None, "p_softcap_", 1, "SoftcapPC", "0"),
]


def edit(rel: str, pairs: list[tuple[str, str]]) -> None:
    path = ROOT / rel
    text = path.read_text()
    for old, new in pairs:
        assert text.count(old) == 1, (rel, old)
        text = text.replace(old, new)
    path.write_text(text)


anchor = (
    '    .{ .file = "native/vulkan/shaders/moe_route.comp", .header = "spv_moe_route.h",'
    ' .symbol = "kSpvMoeRoute" },\n'
)
lines = []
for shader, stem, symbol, define, *_ in PIPES:
    extra = f', .define = "{define}"' if define else ""
    lines.append(
        f'    .{{ .file = "native/vulkan/shaders/{shader}.comp", .header = "spv_{stem}.h",'
        f' .symbol = "{symbol}"{extra} }},\n'
    )
edit("build.zig", [(anchor, anchor + "".join(lines))])

members = "".join(f"  VkPipelineObj {p[4]}{{}};\n" for p in PIPES)
edit(
    "native/vulkan/vk_backend.h",
    [
        (
            "  VkPipelineObj p_moe_route_{};\n",
            "  VkPipelineObj p_moe_route_{};\n"
            "  // The other Inkling 2 Mini operations (ARCHITECTURE 5.3.8 step 3).\n"
            + members
            + "  // LoopControl scratch: [rms(x); rms(m)] rows, the rank-64 gate, and\n"
            "  // the gain / forget projections.\n"
            "  backend::Tensor ctrl_pair_{}, ctrl_gate_{}, ctrl_gain_{}, ctrl_forget_{};\n",
        ),
        (
            "  void MoeFfn(backend::Tensor x, int64_t n, backend::Norm norm,\n",
            "  void RmsNormRows(backend::Tensor x, int64_t n, backend::Norm norm,\n"
            "                   backend::Rows out) override;\n"
            "  void DepthMix(backend::Tensor stack, int64_t blocks, int64_t stack_stride,\n"
            "                backend::Tensor cur, int64_t n, const backend::Weight& query,\n"
            "                float eps, backend::Tensor out, int64_t out_stride) override;\n"
            "  void ShortConv(backend::Tensor x, int64_t n, const backend::Weight& kernel,\n"
            "                 backend::Tensor dyn, int64_t head_size,\n"
            "                 backend::Tensor state, backend::Rows out) override;\n"
            "  void ClipQKV(backend::Tensor q, backend::Tensor r, backend::Tensor k,\n"
            "               backend::Tensor v, int64_t n, const backend::Weight& q_clip,\n"
            "               const backend::Weight& r_clip, const backend::ClipShape& shape,\n"
            "               int32_t first_position, backend::Tensor keys,\n"
            "               backend::Tensor values) override;\n"
            "  void RelAttention(backend::Tensor q, backend::Tensor r,\n"
            "                    backend::Tensor sinks, int64_t n, backend::Tensor keys,\n"
            "                    backend::Tensor values, const backend::Weight& rel_bias,\n"
            "                    const backend::RelAttentionShape& shape,\n"
            "                    int32_t first_position, backend::Tensor out) override;\n"
            "  void LoopControl(backend::Rows x, backend::Rows m, int64_t n,\n"
            "                   const backend::Weight& down, const backend::Weight& gain,\n"
            "                   const backend::Weight& forget, float eps,\n"
            "                   backend::Rows out) override;\n"
            "  void Softcap(backend::Tensor x, int64_t count, float cap) override;\n"
            "  void MoeFfn(backend::Tensor x, int64_t n, backend::Norm norm,\n",
        ),
    ],
)

creates = []
for _, _, symbol, _, member, bindings, pc, subgroup in PIPES:
    creates.append(
        f'      {{"{member[2:-1]}", &{member}, {symbol}, {bindings}, sizeof({pc}), {subgroup}}},\n'
    )
resets = "".join(f"    {p[4]}.Reset();\n" for p in PIPES)
edit(
    "native/vulkan/vk_backend.cpp",
    [
        (
            "  auto route = CreateComputePipeline(\"moe_route\", kSpvMoeRoute, 4,\n",
            "  const std::array<Spec, " + str(len(PIPES)) + "> inkling_specs = {{\n"
            + "".join(creates)
            + "  }};\n"
            "  for (const Spec& s : inkling_specs) {\n"
            "    auto pipe = CreateComputePipeline(s.name, s.spv, s.bindings, s.push_bytes,\n"
            "                                      s.subgroup_size);\n"
            "    if (!pipe) return false;\n"
            "    *s.slot = std::move(*pipe);\n"
            "  }\n"
            "  auto route = CreateComputePipeline(\"moe_route\", kSpvMoeRoute, 4,\n",
        ),
        ("    p_moe_route_.Reset();\n", "    p_moe_route_.Reset();\n" + resets),
    ],
)
print("ok")
