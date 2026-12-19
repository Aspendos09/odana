"""One-off edit: depth_mix runs as two dispatches (DEPTH_PARTIAL, DEPTH_APPLY)
over dim slices (RESEARCH 21)."""


def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


z = "build.zig"
s = open(z).read()
s = rep(
    s,
    """    .{ .file = "native/vulkan/shaders/depth_mix.comp", .header = "spv_depth_mix.h", .symbol = "kSpvDepthMix" },""",
    """    .{ .file = "native/vulkan/shaders/depth_mix.comp", .header = "spv_depth_mix_partial.h", .symbol = "kSpvDepthMixPartial", .define = "-DDEPTH_PARTIAL" },
    .{ .file = "native/vulkan/shaders/depth_mix.comp", .header = "spv_depth_mix_apply.h", .symbol = "kSpvDepthMixApply", .define = "-DDEPTH_APPLY" },""",
)
open(z, "w").write(s)

h = "native/vulkan/vk_backend.h"
s = open(h).read()
s = rep(
    s,
    "  VkPipelineObj p_depth_mix_{};\n",
    "  VkPipelineObj p_depth_mix_partial_{}, p_depth_mix_apply_{};\n",
)
s = rep(
    s,
    "  backend::Tensor moe_logits_{}, moe_ids_{}, moe_weights_{}, moe_h_{};\n",
    """  backend::Tensor moe_logits_{}, moe_ids_{}, moe_weights_{}, moe_h_{};
  // depth_mix.comp DEPTH_PARTIAL sums: [tokens * slices][kDepthMixValues].
  backend::Tensor depth_partials_{};
""",
)
open(h, "w").write(s)

c = "native/vulkan/vk_backend.cpp"
s = open(c).read()
s = rep(
    s,
    """constexpr int64_t kDepthMixMaxQueries = 4;  // depth_mix.comp kMaxQueries
""",
    """constexpr int64_t kDepthMixMaxQueries = 4;  // depth_mix.comp kMaxQueries
constexpr int64_t kDepthMixSlice = 256;     // depth_mix.comp kSlice
constexpr int64_t kDepthMixValues =         // depth_mix.comp kValues
    kDepthMixMaxStates * (1 + kDepthMixMaxQueries);
""",
)
s = rep(s, "    p_depth_mix_.Reset();\n", "    p_depth_mix_partial_.Reset();\n    p_depth_mix_apply_.Reset();\n")
s = rep(
    s,
    """      {"depth_mix", &p_depth_mix_, kSpvDepthMix, 4, sizeof(DepthMixPC), 0},""",
    """      {"depth_mix_partial", &p_depth_mix_partial_, kSpvDepthMixPartial, 5,
       sizeof(DepthMixPC), 0},
      {"depth_mix_apply", &p_depth_mix_apply_, kSpvDepthMixApply, 5,
       sizeof(DepthMixPC), 0},""",
)
s = rep(
    s,
    """  const std::array<VkBuffer, 4> bufs = {
      tensors_[stack.id].buf.handle(), tensors_[cur.id].buf.handle(),
      weights_[query.index].buf.handle(), tensors_[out.id].buf.handle()};
  const DepthMixPC pc{uint32_t(cur.cols),     uint32_t(blocks),
                      uint32_t(stack_stride), uint32_t(query.rows),
                      uint32_t(out_stride),   eps};
  DispatchSimple(p_depth_mix_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("depth_mix", ProfileKind::kNorm, n * (blocks + 1),
                           cur.cols),
                 uint32_t(n), 1, 1);""",
    """  // Two passes over dim slices (depth_mix.comp): partial sums, then the
  // softmaxes and weighted sums; a decode token spans dim / 256 workgroups.
  const int64_t slices = (cur.cols + kDepthMixSlice - 1) / kDepthMixSlice;
  EnsureScratch(depth_partials_, n * slices, kDepthMixValues);
  const std::array<VkBuffer, 5> bufs = {
      tensors_[stack.id].buf.handle(), tensors_[cur.id].buf.handle(),
      weights_[query.index].buf.handle(), tensors_[out.id].buf.handle(),
      tensors_[depth_partials_.id].buf.handle()};
  const DepthMixPC pc{uint32_t(cur.cols),     uint32_t(blocks),
                      uint32_t(stack_stride), uint32_t(query.rows),
                      uint32_t(out_stride),   eps};
  const auto pc_bytes = std::as_bytes(std::span{&pc, 1});
  DispatchSimple(p_depth_mix_partial_, bufs, pc_bytes,
                 RowsStamp("depth_mix_partial", ProfileKind::kNorm,
                           n * (blocks + 1), cur.cols),
                 uint32_t(slices), uint32_t(n), 1);
  DispatchSimple(p_depth_mix_apply_, bufs, pc_bytes,
                 RowsStamp("depth_mix_apply", ProfileKind::kNorm,
                           n * (blocks + 1), cur.cols),
                 uint32_t(slices), uint32_t(n), 1);""",
)
open(c, "w").write(s)
print("ok")
