"""One-off edit: wires linear_iq4_xs_dp4a.comp (--fast IQ4_XS matvec)."""


def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


z = "build.zig"
s = open(z).read()
s = rep(
    s,
    """    .{ .file = "native/vulkan/shaders/linear_q6k_dp4a.comp", .header = "spv_linear_q6k_dp4a.h", .symbol = "kSpvLinearQ6kDp4a" },""",
    """    .{ .file = "native/vulkan/shaders/linear_q6k_dp4a.comp", .header = "spv_linear_q6k_dp4a.h", .symbol = "kSpvLinearQ6kDp4a" },
    .{ .file = "native/vulkan/shaders/linear_iq4_xs_dp4a.comp", .header = "spv_linear_iq4_xs_dp4a.h", .symbol = "kSpvLinearIq4XsDp4a" },""",
)
open(z, "w").write(s)

h = "native/vulkan/vk_backend.h"
s = open(h).read()
s = rep(
    s,
    "  VkPipelineObj p_linear_q6k_dp4a_{};\n",
    "  VkPipelineObj p_linear_q6k_dp4a_{};\n"
    "  VkPipelineObj p_linear_iq4_xs_dp4a_{};  // --fast IQ4_XS (Inkling lm_head)\n",
)
open(h, "w").write(s)

c = "native/vulkan/vk_backend.cpp"
s = open(c).read()
s = rep(
    s,
    "constexpr uint32_t kGgmlIq2S = 22;\n",
    "constexpr uint32_t kGgmlIq2S = 22;\nconstexpr uint32_t kGgmlIq4Xs = 23;\n",
)
s = rep(
    s,
    "    p_linear_q6k_dp4a_.Reset();\n",
    "    p_linear_q6k_dp4a_.Reset();\n    p_linear_iq4_xs_dp4a_.Reset();\n",
)
s = rep(
    s,
    "    const std::array<Spec, 12> dp4a_specs = {{\n",
    "    const std::array<Spec, 13> dp4a_specs = {{\n"
    "        {\"linear_iq4_xs_dp4a\", &p_linear_iq4_xs_dp4a_, kSpvLinearIq4XsDp4a,\n"
    "         3, sizeof(LinearPC)},\n",
)
s = rep(
    s,
    """  if (const int slot = IqSlot(w.type); slot >= 0) {
    DispatchLinearIq(""",
    """  // --fast IQ4_XS: the DP4A matvec on Q8_1 input (Inkling's lm_head).
  if (w.type == kGgmlIq4Xs && has_int_dot_ && w.cols % 256 == 0) {
    DispatchLinearDp4a(w, p_linear_iq4_xs_dp4a_, "linear_iq4_xs_dp4a", in, n,
                       mode, dst_buf, uint32_t(y.first), with_barrier, q8_buf);
    if (dst_override == VK_NULL_HANDLE) ++tensors_[y.tensor.id].version;
    return;
  }
  if (const int slot = IqSlot(w.type); slot >= 0) {
    DispatchLinearIq(""",
)
s = rep(
    s,
    """void VkBackend::DispatchLinearIq(""",
    """void VkBackend::DispatchLinearDp4a(const backend::Weight& w,
                                   const VkPipelineObj& p, const char* name,
                                   InputBinding in, int64_t n,
                                   backend::Output mode, VkBuffer dst,
                                   uint32_t y_first, bool with_barrier,
                                   VkBuffer q8_buf) {
  const VkBuffer x_buf =
      (q8_buf != VK_NULL_HANDLE) ? q8_buf : QuantizeInputQ8(in, w.cols, n);
  BeginCmd();
  const std::array<VkBuffer, 3> bufs = {weights_[w.index].buf.handle(), x_buf,
                                        dst};
  const VkDescriptorSet set = BindBuffers(p, bufs);
  g_vk.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
  g_vk.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(),
                               0, 1, &set, 0, nullptr);
  const LinearPC pc{uint32_t(w.rows), uint32_t(w.cols), 0u, y_first,
                    mode == backend::Output::kAdd ? 1u : 0u};
  g_vk.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(pc), &pc);
  const int64_t row_groups = (w.rows + 3) / 4;
  const uint32_t gx =
      uint32_t(row_groups > kMaxWorkgroupsX ? kMaxWorkgroupsX : row_groups);
  const uint32_t gy =
      uint32_t((row_groups + kMaxWorkgroupsX - 1) / kMaxWorkgroupsX);
  StampBegin(MatmulStamp(name, w, n));
  g_vk.vkCmdDispatch(cmd_, gx, gy, uint32_t(n));
  StampEnd();
  if (with_barrier) Barrier();
}

void VkBackend::DispatchLinearIq(""",
)
open(c, "w").write(s)

h = "native/vulkan/vk_backend.h"
s = open(h).read()
marker = "  void DispatchLinearIq("
assert s.count(marker) == 1
s = s.replace(
    marker,
    """  // A 4-rows-per-workgroup DP4A matvec p (LinearPC, bindings W, Q8_1 X, Y)
  // over n tokens; X is quantized here unless q8_buf already holds it.
  void DispatchLinearDp4a(const backend::Weight& w, const VkPipelineObj& p,
                          const char* name, InputBinding in, int64_t n,
                          backend::Output mode, VkBuffer dst, uint32_t y_first,
                          bool with_barrier, VkBuffer q8_buf);
"""
    + marker,
)
open(h, "w").write(s)
print("ok")
