s = ""


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


b = "build.zig"
s = open(b).read()
rep(
    """    .{ .file = "native/vulkan/shaders/gated_delta_net.comp", .header = "spv_gated_delta_net.h", .symbol = "kSpvGatedDeltaNet" },
""",
    """    .{ .file = "native/vulkan/shaders/gated_delta_net.comp", .header = "spv_gated_delta_net.h", .symbol = "kSpvGatedDeltaNet" },
    .{ .file = "native/vulkan/shaders/gated_delta_net_wave.comp", .header = "spv_gated_delta_net_wave.h", .symbol = "kSpvGatedDeltaNetWave" },
""",
)
open(b, "w").write(s)

p = "native/vulkan/vk_backend.h"
s = open(p).read()
rep(
    "  VkPipelineObj p_gated_delta_net_{};\n",
    """  VkPipelineObj p_gated_delta_net_{};
  VkPipelineObj p_gated_delta_net_wave_{};  // prompts: one wave per group
""",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.cpp"
s = open(p).read()
rep(
    """      {"gated_delta_net", &p_gated_delta_net_, kSpvGatedDeltaNet, 7,
       sizeof(GatedDeltaNetPC)},""",
    """      {"gated_delta_net", &p_gated_delta_net_, kSpvGatedDeltaNet, 7,
       sizeof(GatedDeltaNetPC)},
      {"gated_delta_net_wave", &p_gated_delta_net_wave_, kSpvGatedDeltaNetWave,
       7, sizeof(GatedDeltaNetPC)},""",
)
rep(
    """    p_gated_delta_net_.Reset();""",
    """    p_gated_delta_net_.Reset();
    p_gated_delta_net_wave_.Reset();""",
)
rep(
    """  DispatchSimple(
      p_gated_delta_net_, bufs, std::as_bytes(std::span{&pc, 1}),
      RowsStamp("gated_delta_net", ProfileKind::kOther, n,
                shape.v_heads * shape.k_dim * shape.v_dim),""",
    """  // Prompts: the sequential token loop dominates, so one wave per group (no
  // barriers between key slices); decode: 4 waves per group for bandwidth.
  const bool wave = n > 1;
  DispatchSimple(
      wave ? p_gated_delta_net_wave_ : p_gated_delta_net_, bufs,
      std::as_bytes(std::span{&pc, 1}),
      RowsStamp(wave ? "gated_delta_net_wave" : "gated_delta_net",
                ProfileKind::kOther, n,
                shape.v_heads * shape.k_dim * shape.v_dim),""",
)
open(p, "w").write(s)
print("ok")
