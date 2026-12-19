"""One-off edit: LoopControl in two dispatches (loop_ctrl.comp, ARCHITECTURE
5.3.8); norm_pair and control_mix go away."""
import os


def rep(path, a, b):
    s = open(path).read()
    assert s.count(a) == 1, (path, a)
    open(path, "w").write(s.replace(a, b))


Z = "build.zig"
rep(Z, """    .{ .file = "native/vulkan/shaders/norm_pair.comp", .header = "spv_norm_pair.h", .symbol = "kSpvNormPair" },
    .{ .file = "native/vulkan/shaders/control_mix.comp", .header = "spv_control_mix.h", .symbol = "kSpvControlMix" },
""", """    .{ .file = "native/vulkan/shaders/loop_ctrl.comp", .header = "spv_loop_ctrl_down.h", .symbol = "kSpvLoopCtrlDown", .define = "-DCTRL_DOWN" },
    .{ .file = "native/vulkan/shaders/loop_ctrl.comp", .header = "spv_loop_ctrl_apply.h", .symbol = "kSpvLoopCtrlApply", .define = "-DCTRL_APPLY" },
""")

H = "native/vulkan/vk_backend.h"
rep(H, """  VkPipelineObj p_norm_pair_{};
  VkPipelineObj p_control_mix_{};
""", """  VkPipelineObj p_loop_ctrl_down_{}, p_loop_ctrl_apply_{};
""")
rep(H, """  // LoopControl scratch: [rms(x); rms(m)] rows, the rank-64 gate, and
  // the gain / forget projections.
  backend::Tensor ctrl_pair_{}, ctrl_gate_{}, ctrl_gain_{}, ctrl_forget_{};""",
    """  // LoopControl scratch: the rank-64 gate g per token.
  backend::Tensor ctrl_gate_{};""")

C = "native/vulkan/vk_backend.cpp"
rep(C, """    p_norm_pair_.Reset();
    p_control_mix_.Reset();
""", """    p_loop_ctrl_down_.Reset();
    p_loop_ctrl_apply_.Reset();
""")
rep(C, """struct NormPairPC {
  uint32_t dim;
  uint32_t a_first;
  uint32_t b_first;
  float eps;
};

struct ControlMixPC {
  uint32_t dim;
  uint32_t n;
  uint32_t x_first;
  uint32_t m_first;
  uint32_t out_first;
};
""", """// loop_ctrl.comp push constants (both passes).
struct LoopCtrlPC {
  uint32_t dim;
  uint32_t rank;
  uint32_t x_first;
  uint32_t m_first;
  uint32_t out_first;
  float eps;
};
""")
rep(C, """      {"norm_pair", &p_norm_pair_, kSpvNormPair, 3, sizeof(NormPairPC), 0},
      {"control_mix", &p_control_mix_, kSpvControlMix, 5, sizeof(ControlMixPC), 0},
""", """      {"loop_ctrl_down", &p_loop_ctrl_down_, kSpvLoopCtrlDown, 4,
       sizeof(LoopCtrlPC), 0},
      {"loop_ctrl_apply", &p_loop_ctrl_apply_, kSpvLoopCtrlApply, 6,
       sizeof(LoopCtrlPC), 0},
""")
s = open(C).read()
a = s.index("void VkBackend::LoopControl(")
b = s.index("void VkBackend::CopyRows(")
s = s[:a] + """void VkBackend::LoopControl(backend::Rows x, backend::Rows m, int64_t n,
                            const backend::Weight& down,
                            const backend::Weight& gain,
                            const backend::Weight& forget, float eps,
                            backend::Rows out) {
  const int64_t dim = x.tensor.cols, rank = down.rows;
  EnsureScratch(ctrl_gate_, n, rank);
  const VkBuffer x_buf = tensors_[x.tensor.id].buf.handle();
  const VkBuffer m_buf = tensors_[m.tensor.id].buf.handle();
  const VkBuffer gate_buf = tensors_[ctrl_gate_.id].buf.handle();
  const LoopCtrlPC pc{uint32_t(dim),     uint32_t(rank),
                      uint32_t(x.first), uint32_t(m.first),
                      uint32_t(out.first), eps};
  const auto pc_bytes = std::as_bytes(std::span{&pc, 1});
  {
    // g = down [rms(x); rms(m)]: workgroup (rank row, token).
    const std::array<VkBuffer, 4> bufs = {x_buf, m_buf,
                                          weights_[down.index].buf.handle(),
                                          gate_buf};
    DispatchSimple(p_loop_ctrl_down_, bufs, pc_bytes,
                   MatmulStamp("loop_ctrl_down", down, n), uint32_t(rank),
                   uint32_t(n), 1);
    ++tensors_[ctrl_gate_.id].version;
  }
  {
    // out = x - tanh(forget g) x + tanh(gain g) m: workgroup (columns, token).
    const std::array<VkBuffer, 6> bufs = {
        x_buf, m_buf, gate_buf, weights_[gain.index].buf.handle(),
        weights_[forget.index].buf.handle(),
        tensors_[out.tensor.id].buf.handle()};
    DispatchSimple(p_loop_ctrl_apply_, bufs, pc_bytes,
                   RowsStamp("loop_ctrl_apply", ProfileKind::kOther, n, dim),
                   uint32_t((dim + kLoopCtrlColumns - 1) / kLoopCtrlColumns),
                   uint32_t(n), 1);
    ++tensors_[out.tensor.id].version;
  }
}

""" + s[b:]
open(C, "w").write(s)
rep(C, """constexpr uint32_t kRowThreads = 256;       // norm_pair, softcap""",
    """constexpr uint32_t kRowThreads = 256;       // softcap
// loop_ctrl.comp -DCTRL_APPLY: output columns per workgroup (256 threads,
// 16 lanes per column).
constexpr int64_t kLoopCtrlColumns = 16;""")
os.remove("native/vulkan/shaders/norm_pair.comp")
os.remove("native/vulkan/shaders/control_mix.comp")
print("ok")
