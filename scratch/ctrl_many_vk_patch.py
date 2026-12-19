"""One-off edit: Vulkan LoopControlMany (ARCHITECTURE 5.3.8)."""


def rep(path, a, b, count=1):
    s = open(path).read()
    assert s.count(a) == count, (path, a)
    open(path, "w").write(s.replace(a, b))


C = "native/vulkan/vk_backend.cpp"
rep(C, """struct LoopCtrlPC {
  uint32_t dim;
  uint32_t rank;
  uint32_t x_first;
  uint32_t m_first;
  uint32_t out_first;
  float eps;
};""", """struct LoopCtrlPC {
  uint32_t dim;
  uint32_t rank;
  float eps;
  uint32_t pad;
  std::array<uint32_t, 4> x_first;  // per job (uvec4 in the shader)
  std::array<uint32_t, 4> m_first;
  std::array<uint32_t, 4> out_first;
};
static_assert(sizeof(LoopCtrlPC) == 64, "matches loop_ctrl.comp's PC");""")
rep(C, """      {"loop_ctrl_down", &p_loop_ctrl_down_, kSpvLoopCtrlDown, 4,
       sizeof(LoopCtrlPC), 0},
      {"loop_ctrl_apply", &p_loop_ctrl_apply_, kSpvLoopCtrlApply, 6,
       sizeof(LoopCtrlPC), 0},
      {"loop_ctrl_down_bf16", &p_loop_ctrl_down_bf16_, kSpvLoopCtrlDownBf16, 4,
       sizeof(LoopCtrlPC), 0},
      {"loop_ctrl_apply_bf16", &p_loop_ctrl_apply_bf16_, kSpvLoopCtrlApplyBf16,
       6, sizeof(LoopCtrlPC), 0},""", """      {"loop_ctrl_down", &p_loop_ctrl_down_, kSpvLoopCtrlDown,
       kLoopCtrlDownBindings, sizeof(LoopCtrlPC), 0},
      {"loop_ctrl_apply", &p_loop_ctrl_apply_, kSpvLoopCtrlApply,
       kLoopCtrlApplyBindings, sizeof(LoopCtrlPC), 0},
      {"loop_ctrl_down_bf16", &p_loop_ctrl_down_bf16_, kSpvLoopCtrlDownBf16,
       kLoopCtrlDownBindings, sizeof(LoopCtrlPC), 0},
      {"loop_ctrl_apply_bf16", &p_loop_ctrl_apply_bf16_, kSpvLoopCtrlApplyBf16,
       kLoopCtrlApplyBindings, sizeof(LoopCtrlPC), 0},""")
rep(C, """constexpr int64_t kLoopCtrlColumns = 16;""", """constexpr int64_t kLoopCtrlColumns = 16;
// loop_ctrl.comp: controllers per dispatch (one weight binding each per
// weight kind), and the bindings: X, M, kMaxCtrlJobs downs, Gate; X, M,
// Gate, kMaxCtrlJobs gains, kMaxCtrlJobs forgets, Out.
constexpr size_t kMaxCtrlJobs = 3;
constexpr uint32_t kLoopCtrlDownBindings = 3 + kMaxCtrlJobs;
constexpr uint32_t kLoopCtrlApplyBindings = 4 + 2 * kMaxCtrlJobs;""")
s = open(C).read()
a = s.index("void VkBackend::LoopControl(backend::Rows x,")
b = s.index("VkBuffer VkBackend::Bf16Copy(")
s = s[:a] + """void VkBackend::LoopControl(backend::Rows x, backend::Rows m, int64_t n,
                            const backend::Weight& down,
                            const backend::Weight& gain,
                            const backend::Weight& forget, float eps,
                            backend::Rows out) {
  const ControlJob job{x, m, &down, &gain, &forget, out};
  LoopControlMany({&job, 1}, n, eps);
}

bool VkBackend::CanMergeControls(Span<const ControlJob> jobs) const {
  if (jobs.size > kMaxCtrlJobs) return false;
  const ControlJob& first = jobs[0];
  for (const ControlJob& j : jobs) {
    if (j.x.tensor.id != first.x.tensor.id ||
        j.m.tensor.id != first.m.tensor.id ||
        j.out.tensor.id != first.out.tensor.id ||
        j.down->rows != first.down->rows) {
      return false;
    }
  }
  // With several jobs, one job's out rows must not be another's input.
  return jobs.size == 1 || (first.out.tensor.id != first.x.tensor.id &&
                            first.out.tensor.id != first.m.tensor.id);
}

void VkBackend::LoopControlMany(Span<const ControlJob> jobs, int64_t n,
                                float eps) {
  if (jobs.empty()) return;
  if (!CanMergeControls(jobs)) {
    for (uint64_t i = 0; i < jobs.size; ++i) LoopControlMany(jobs.Sub(i, 1), n, eps);
    return;
  }
  const ControlJob& first = jobs[0];
  const int64_t dim = first.x.tensor.cols, rank = first.down->rows;
  const uint32_t count = uint32_t(jobs.size);
  EnsureScratch(ctrl_gate_, int64_t(count) * n, rank);
  // Weight buffers per job: down, gain, forget. --fast: BF16 copies (half
  // the bytes) when every weight converts. Unused job slots repeat job 0.
  std::array<std::array<VkBuffer, 3>, kMaxCtrlJobs> w{};
  bool bf16 = fast_math_;
  for (size_t k = 0; k < kMaxCtrlJobs; ++k) {
    const ControlJob& j = jobs[k < count ? k : 0];
    const std::array<const backend::Weight*, 3> ws = {j.down, j.gain, j.forget};
    for (size_t i = 0; i < 3; ++i) {
      const VkBuffer copy = bf16 ? Bf16Copy(*ws[i]) : VK_NULL_HANDLE;
      bf16 = bf16 && copy != VK_NULL_HANDLE;
      w[k][i] = copy;
    }
  }
  for (size_t k = 0; k < kMaxCtrlJobs && !bf16; ++k) {
    const ControlJob& j = jobs[k < count ? k : 0];
    w[k] = {weights_[j.down->index].buf.handle(),
            weights_[j.gain->index].buf.handle(),
            weights_[j.forget->index].buf.handle()};
  }
  LoopCtrlPC pc{uint32_t(dim), uint32_t(rank), eps, 0, {}, {}, {}};
  for (uint32_t k = 0; k < count; ++k) {
    pc.x_first[k] = uint32_t(jobs[k].x.first);
    pc.m_first[k] = uint32_t(jobs[k].m.first);
    pc.out_first[k] = uint32_t(jobs[k].out.first);
  }
  const auto pc_bytes = std::as_bytes(std::span{&pc, 1});
  const VkBuffer x_buf = tensors_[first.x.tensor.id].buf.handle();
  const VkBuffer m_buf = tensors_[first.m.tensor.id].buf.handle();
  const VkBuffer gate_buf = tensors_[ctrl_gate_.id].buf.handle();
  {
    // g = down [rms(x); rms(m)]: workgroup (rank row, token, job).
    const std::array<VkBuffer, kLoopCtrlDownBindings> bufs = {
        x_buf, m_buf, w[0][0], w[1][0], w[2][0], gate_buf};
    DispatchSimple(bf16 ? p_loop_ctrl_down_bf16_ : p_loop_ctrl_down_, bufs,
                   pc_bytes,
                   MatmulStamp(bf16 ? "loop_ctrl_down_bf16" : "loop_ctrl_down",
                               *first.down, n * count),
                   uint32_t(rank), uint32_t(n), count);
    ++tensors_[ctrl_gate_.id].version;
  }
  {
    // out = x - tanh(forget g) x + tanh(gain g) m: workgroup (columns,
    // token, job).
    const std::array<VkBuffer, kLoopCtrlApplyBindings> bufs = {
        x_buf,   m_buf,   gate_buf, w[0][1], w[1][1], w[2][1],
        w[0][2], w[1][2], w[2][2],  tensors_[first.out.tensor.id].buf.handle()};
    DispatchSimple(bf16 ? p_loop_ctrl_apply_bf16_ : p_loop_ctrl_apply_, bufs,
                   pc_bytes,
                   RowsStamp(bf16 ? "loop_ctrl_apply_bf16" : "loop_ctrl_apply",
                             ProfileKind::kOther, n * count, dim),
                   uint32_t((dim + kLoopCtrlColumns - 1) / kLoopCtrlColumns),
                   uint32_t(n), count);
    ++tensors_[first.out.tensor.id].version;
  }
}

""" + s[b:]
open(C, "w").write(s)

H = "native/vulkan/vk_backend.h"
s = open(H).read()
i = s.index("  void LoopControl(backend::Rows x, backend::Rows m, int64_t n,")
s = s[:i] + """  using ControlJob = backend::Backend::ControlJob;
  /// One loop_ctrl down and one apply dispatch for up to three controllers
  /// that share x, m and out tensors (ARCHITECTURE 5.3.8); others one by one.
  void LoopControlMany(Span<const ControlJob> jobs, int64_t n,
                       float eps) override;
""" + s[i:]
s = s.replace("""  VkBuffer Bf16Copy(const backend::Weight& w);
""", """  VkBuffer Bf16Copy(const backend::Weight& w);
  /// Whether jobs fit one loop_ctrl dispatch pair (LoopControlMany).
  [[nodiscard]] bool CanMergeControls(Span<const ControlJob> jobs) const;
""")
open(H, "w").write(s)
print("ok")
