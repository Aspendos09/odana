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
    .{ .file = "native/vulkan/shaders/gated_delta_net_chunk.comp", .header = "spv_gated_delta_net_chunk.h", .symbol = "kSpvGatedDeltaNetChunk" },
""",
)
open(b, "w").write(s)

p = "native/vulkan/vk_backend.h"
s = open(p).read()
rep(
    "  VkPipelineObj p_gated_delta_net_{};\n",
    """  VkPipelineObj p_gated_delta_net_{};
  VkPipelineObj p_gated_delta_net_chunk_{};  // prompts: chunked form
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
      {"gated_delta_net_chunk", &p_gated_delta_net_chunk_, kSpvGatedDeltaNetChunk,
       7, sizeof(GatedDeltaNetPC)},""",
)
rep(
    """    p_gated_delta_net_.Reset();""",
    """    p_gated_delta_net_.Reset();
    p_gated_delta_net_chunk_.Reset();""",
)
rep(
    """  DispatchSimple(
      p_gated_delta_net_, bufs, std::as_bytes(std::span{&pc, 1}),
      RowsStamp("gated_delta_net", ProfileKind::kOther, n,
                shape.v_heads * shape.k_dim * shape.v_dim),""",
    """  // Prompts: chunks of tokens with a few barriers each (ARCHITECTURE 5.3.6);
  // decode: the sequential kernel, which reads the state at full bandwidth.
  const bool chunked = n > 1;
  DispatchSimple(
      chunked ? p_gated_delta_net_chunk_ : p_gated_delta_net_, bufs,
      std::as_bytes(std::span{&pc, 1}),
      RowsStamp(chunked ? "gated_delta_net_chunk" : "gated_delta_net",
                ProfileKind::kOther, n,
                shape.v_heads * shape.k_dim * shape.v_dim),""",
)
open(p, "w").write(s)
print("ok")
