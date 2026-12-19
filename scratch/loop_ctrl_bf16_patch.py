"""One-off edit: --fast BF16 controller weights (ARCHITECTURE 5.3.8)."""


def rep(path, a, b):
    s = open(path).read()
    assert s.count(a) == 1, (path, a)
    open(path, "w").write(s.replace(a, b))


H = "native/vulkan/vk_backend.h"
rep(H, """  VkPipelineObj p_loop_ctrl_down_{}, p_loop_ctrl_apply_{};
""", """  VkPipelineObj p_loop_ctrl_down_{}, p_loop_ctrl_apply_{};
  VkPipelineObj p_loop_ctrl_down_bf16_{}, p_loop_ctrl_apply_bf16_{};
  VkPipelineObj p_f32_to_bf16_{};
  // --fast BF16 copies of F32 controller weights, by weight index, made on
  // first use (Bf16Copy); empty until then.
  std::vector<VkBufferAlloc> ctrl_bf16_;
  /// The BF16 copy of F32 weight w (made now on first use), or
  /// VK_NULL_HANDLE when w is not F32 or has an odd element count.
  VkBuffer Bf16Copy(const backend::Weight& w);
""")
C = "native/vulkan/vk_backend.cpp"
rep(C, """    p_loop_ctrl_down_.Reset();
    p_loop_ctrl_apply_.Reset();
""", """    p_loop_ctrl_down_.Reset();
    p_loop_ctrl_apply_.Reset();
    p_loop_ctrl_down_bf16_.Reset();
    p_loop_ctrl_apply_bf16_.Reset();
    p_f32_to_bf16_.Reset();
    ctrl_bf16_.clear();
""")
rep(C, """      {"loop_ctrl_apply", &p_loop_ctrl_apply_, kSpvLoopCtrlApply, 6,
       sizeof(LoopCtrlPC), 0},
""", """      {"loop_ctrl_apply", &p_loop_ctrl_apply_, kSpvLoopCtrlApply, 6,
       sizeof(LoopCtrlPC), 0},
      {"loop_ctrl_down_bf16", &p_loop_ctrl_down_bf16_, kSpvLoopCtrlDownBf16, 4,
       sizeof(LoopCtrlPC), 0},
      {"loop_ctrl_apply_bf16", &p_loop_ctrl_apply_bf16_, kSpvLoopCtrlApplyBf16,
       6, sizeof(LoopCtrlPC), 0},
      {"f32_to_bf16", &p_f32_to_bf16_, kSpvF32ToBf16, 2, sizeof(uint32_t), 0},
""")
rep(C, "  const std::array<Spec, 12> inkling_specs = {{", "  const std::array<Spec, 15> inkling_specs = {{")
rep(C, """  const int64_t dim = x.tensor.cols, rank = down.rows;
  EnsureScratch(ctrl_gate_, n, rank);""", """  const int64_t dim = x.tensor.cols, rank = down.rows;
  EnsureScratch(ctrl_gate_, n, rank);
  // --fast: BF16 weights (half the bytes), when all three convert.
  std::array<VkBuffer, 3> w_bufs = {weights_[down.index].buf.handle(),
                                    weights_[gain.index].buf.handle(),
                                    weights_[forget.index].buf.handle()};
  bool bf16 = false;
  if (fast_math_) {
    const std::array<VkBuffer, 3> copies = {Bf16Copy(down), Bf16Copy(gain),
                                            Bf16Copy(forget)};
    bf16 = copies[0] != VK_NULL_HANDLE && copies[1] != VK_NULL_HANDLE &&
           copies[2] != VK_NULL_HANDLE;
    if (bf16) w_bufs = copies;
  }""")
rep(C, """    const std::array<VkBuffer, 4> bufs = {x_buf, m_buf,
                                          weights_[down.index].buf.handle(),
                                          gate_buf};
    DispatchSimple(p_loop_ctrl_down_, bufs, pc_bytes,
                   MatmulStamp("loop_ctrl_down", down, n), uint32_t(rank),
                   uint32_t(n), 1);""", """    const std::array<VkBuffer, 4> bufs = {x_buf, m_buf, w_bufs[0], gate_buf};
    DispatchSimple(bf16 ? p_loop_ctrl_down_bf16_ : p_loop_ctrl_down_, bufs,
                   pc_bytes,
                   MatmulStamp(bf16 ? "loop_ctrl_down_bf16" : "loop_ctrl_down",
                               down, n),
                   uint32_t(rank), uint32_t(n), 1);""")
rep(C, """    const std::array<VkBuffer, 6> bufs = {
        x_buf, m_buf, gate_buf, weights_[gain.index].buf.handle(),
        weights_[forget.index].buf.handle(),
        tensors_[out.tensor.id].buf.handle()};
    DispatchSimple(p_loop_ctrl_apply_, bufs, pc_bytes,
                   RowsStamp("loop_ctrl_apply", ProfileKind::kOther, n, dim),""",
    """    const std::array<VkBuffer, 6> bufs = {
        x_buf,      m_buf, gate_buf, w_bufs[1], w_bufs[2],
        tensors_[out.tensor.id].buf.handle()};
    DispatchSimple(bf16 ? p_loop_ctrl_apply_bf16_ : p_loop_ctrl_apply_, bufs,
                   pc_bytes,
                   RowsStamp(bf16 ? "loop_ctrl_apply_bf16" : "loop_ctrl_apply",
                             ProfileKind::kOther, n, dim),""")
rep(C, """void VkBackend::CopyRows(backend::Tensor src, int64_t n, backend::Rows dst) {""",
    """VkBuffer VkBackend::Bf16Copy(const backend::Weight& w) {
  const int64_t count = w.rows * w.cols;
  if (w.type != kGgmlF32 || count % 2 != 0) return VK_NULL_HANDLE;
  if (ctrl_bf16_.size() < weights_.size()) ctrl_bf16_.resize(weights_.size());
  VkBufferAlloc& copy = ctrl_bf16_[w.index];
  if (copy.handle() != VK_NULL_HANDLE) return copy.handle();
  const uint32_t words = uint32_t(count / 2);
  auto buf = CreateBuffer(VkDeviceSize(words) * sizeof(uint32_t),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
  if (!buf) return VK_NULL_HANDLE;
  copy = std::move(*buf);
  const std::array<VkBuffer, 2> bufs = {weights_[w.index].buf.handle(),
                                        copy.handle()};
  const int64_t groups = (int64_t(words) + kRowThreads - 1) / kRowThreads;
  DispatchSimple(p_f32_to_bf16_, bufs, std::as_bytes(std::span{&words, 1}),
                 RowsStamp("f32_to_bf16", ProfileKind::kOther, w.rows, w.cols),
                 uint32_t(std::min<int64_t>(groups, kMaxWorkgroupsX)),
                 uint32_t((groups + kMaxWorkgroupsX - 1) / kMaxWorkgroupsX), 1);
  return copy.handle();
}

void VkBackend::CopyRows(backend::Tensor src, int64_t n, backend::Rows dst) {""")
print("ok")
