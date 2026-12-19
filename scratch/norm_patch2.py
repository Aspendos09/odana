s = ""


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old)
    s = s.replace(old, new)


p = "native/vulkan/vk_backend.h"
s = open(p).read()
rep(
    """  [[nodiscard]] VkBuffer GateUpCounters(int64_t count);
""",
    """  [[nodiscard]] VkBuffer GateUpCounters(int64_t count);
  /// Buffers of a residual matvec's norm epilogue (norm_q8_epilogue.glsl).
  struct NormEpilogue {
    VkBuffer gamma;   // next norm weight
    VkBuffer q8_out;  // Q8_1 rows (q8_scratch_)
    VkBuffer out;     // float rows (norm_scratch_)
    VkBuffer count;   // one zeroed uint
    float eps;
  };
""",
)
rep(
    """  VkPipelineObj p_linear_q4k_dp4a_{};
  VkPipelineObj p_linear_q6k_dp4a_{};
""",
    """  VkPipelineObj p_linear_q4k_dp4a_{};
  VkPipelineObj p_linear_q6k_dp4a_{};
  // The DP4A matvecs with the norm epilogue (-DNORM_EPILOGUE builds).
  VkPipelineObj p_linear_q4k_norm_dp4a_{};
  VkPipelineObj p_linear_q5k_norm_dp4a_{};
  VkPipelineObj p_linear_q6k_norm_dp4a_{};
""",
)
rep(
    """  backend::Tensor gate_up_count_{};
""",
    """  backend::Tensor gate_up_count_{};
  backend::Tensor norm_count_{};  // NormEpilogue's counter
""",
)
rep(
    """                      VkBuffer q8_buf = VK_NULL_HANDLE,
                      VkBuffer dst_override = VK_NULL_HANDLE);""",
    """                      VkBuffer q8_buf = VK_NULL_HANDLE,
                      VkBuffer dst_override = VK_NULL_HANDLE,
                      const NormEpilogue* epilogue = nullptr);""",
)
rep(
    """                  Span<const backend::Rows> outputs) override;
""",
    """                  Span<const backend::Rows> outputs) override;
  void LinearResidual(const backend::Weight& w, backend::Rows x, int64_t n,
                      backend::Rows y, backend::Norm next) override;
""",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.cpp"
s = open(p).read()
rep(
    """  uint32_t y_first;
  uint32_t add;
};

struct MulMmPC {""",
    """  uint32_t y_first;
  uint32_t add;
};

// linear_q*k_norm_dp4a: LinearPC, then the next norm's eps (shader order).
struct LinearNormPC {
  LinearPC linear;
  float next_eps;
};

struct MulMmPC {""",
)
rep(
    """    p_linear_q5k_dp4a_.Reset();""",
    """    p_linear_q5k_dp4a_.Reset();
    p_linear_q4k_norm_dp4a_.Reset();
    p_linear_q5k_norm_dp4a_.Reset();
    p_linear_q6k_norm_dp4a_.Reset();""",
)
rep(
    """        {"linear_q5k_dp4a", &p_linear_q5k_dp4a_, kSpvLinearQ5kDp4a, 3,
         sizeof(LinearPC)},""",
    """        {"linear_q5k_dp4a", &p_linear_q5k_dp4a_, kSpvLinearQ5kDp4a, 3,
         sizeof(LinearPC)},
        {"linear_q4k_norm_dp4a", &p_linear_q4k_norm_dp4a_,
         kSpvLinearQ4kNormDp4a, 7, sizeof(LinearNormPC)},
        {"linear_q5k_norm_dp4a", &p_linear_q5k_norm_dp4a_,
         kSpvLinearQ5kNormDp4a, 7, sizeof(LinearNormPC)},
        {"linear_q6k_norm_dp4a", &p_linear_q6k_norm_dp4a_,
         kSpvLinearQ6kNormDp4a, 7, sizeof(LinearNormPC)},""",
)
rep("std::array<Spec, 8> dp4a_specs", "std::array<Spec, 11> dp4a_specs")
rep(
    """                               bool with_barrier, VkBuffer q8_buf,
                               VkBuffer dst_override) {""",
    """                               bool with_barrier, VkBuffer q8_buf,
                               VkBuffer dst_override,
                               const NormEpilogue* epilogue) {""",
)
rep(
    """  BeginCmd();
  const std::array<VkBuffer, 3> bufs = {weights_[w.index].buf.handle(), x_buf,
                                        dst_buf};
  const VkDescriptorSet set = BindBuffers(p, bufs);
  g_vk.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
  g_vk.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(),
                               0, 1, &set, 0, nullptr);
  const LinearPC pc{uint32_t(w.rows), uint32_t(w.cols), x_first,
                    uint32_t(y.first), mode == backend::Output::kAdd ? 1u : 0u};
  g_vk.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(pc), &pc);""",
    """  // LinearResidual passes an epilogue only for a K-quant DP4A matvec.
  const VkPipelineObj& pipe =
      !epilogue                ? p
      : (w.type == kGgmlQ5K)   ? p_linear_q5k_norm_dp4a_
      : (w.type == kGgmlQ6K)   ? p_linear_q6k_norm_dp4a_
                               : p_linear_q4k_norm_dp4a_;
  BeginCmd();
  const VkBuffer w_buf = weights_[w.index].buf.handle();
  const VkDescriptorSet set =
      epilogue
          ? BindBuffers(pipe, std::array<VkBuffer, 7>{w_buf, x_buf, dst_buf,
                                                      epilogue->gamma,
                                                      epilogue->q8_out,
                                                      epilogue->out,
                                                      epilogue->count})
          : BindBuffers(pipe, std::array<VkBuffer, 3>{w_buf, x_buf, dst_buf});
  g_vk.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.handle());
  g_vk.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                               pipe.layout(), 0, 1, &set, 0, nullptr);
  const LinearPC pc{uint32_t(w.rows), uint32_t(w.cols), x_first,
                    uint32_t(y.first), mode == backend::Output::kAdd ? 1u : 0u};
  const LinearNormPC norm_pc{pc, epilogue ? epilogue->eps : 0.0f};
  if (epilogue) {
    g_vk.vkCmdPushConstants(cmd_, pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                            sizeof(norm_pc), &norm_pc);
  } else {
    g_vk.vkCmdPushConstants(cmd_, pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                            sizeof(pc), &pc);
  }""",
)
rep(
    """  const char* name =
      (w.type == kGgmlQ5K)    ? (use_dp4a ? "linear_q5k_dp4a" : "linear_q5k")""",
    """  const char* name =
      epilogue ? ((w.type == kGgmlQ5K)   ? "linear_q5k_norm_dp4a"
                  : (w.type == kGgmlQ6K) ? "linear_q6k_norm_dp4a"
                                         : "linear_q4k_norm_dp4a")
      : (w.type == kGgmlQ5K) ? (use_dp4a ? "linear_q5k_dp4a" : "linear_q5k")""",
)
# LinearResidual + generic counters.
rep(
    """VkBuffer VkBackend::GateUpCounters(int64_t count) {""",
    """void VkBackend::LinearResidual(const backend::Weight& w, backend::Rows x,
                               int64_t n, backend::Rows y, backend::Norm next) {
  // The epilogue variants exist for the K-quant DP4A matvecs at n = 1, with
  // the whole residual row being the output (rows % 32 for Q8_1 blocks).
  const bool k_quant =
      w.type == kGgmlQ4K || w.type == kGgmlQ5K || w.type == kGgmlQ6K;
  const bool fuse = n == 1 && next.enabled && k_quant && UsesQ8Input(w) &&
                    w.cols % 256 == 0 && w.rows % 32 == 0 && y.first == 0 &&
                    y.tensor.cols == w.rows && next.weight.cols == w.rows;
  if (!fuse) {
    Linear(w, x, n, backend::Norm::None(), backend::Output::kAdd, y);
    return;
  }
  const VkBuffer q8_in =
      PrepareInputQ8(x.tensor.id, x.first, n, backend::Norm::None());
  if (q8_in == q8_scratch_.handle()) {  // the epilogue writes q8_scratch_
    DispatchLinear(w, {q8_in, 0u}, n, backend::Output::kAdd, y, true, q8_in);
    return;
  }
  EnsureQ8Scratch(VkDeviceSize((w.rows / 32) * 9) * sizeof(uint32_t));
  EnsureScratchNorm(VkDeviceSize(w.rows) * sizeof(float));
  const VkBuffer count = Counters(norm_count_, 1);
  const NormEpilogue epilogue{weights_[next.weight.index].buf.handle(),
                              q8_scratch_.handle(), norm_scratch_.handle(),
                              count, next.eps};
  DispatchLinear(w, {q8_in, 0u}, n, backend::Output::kAdd, y, true, q8_in,
                 VK_NULL_HANDLE, &epilogue);
  // Both input forms of the next norm are now cached (PrepareInputQ8 and
  // PrepareInput find them).
  const NormCache key{y.tensor.id, tensors_[y.tensor.id].version, 0, n,
                      next.weight.index, next.eps, true};
  q8_norm_cache_ = key;
  norm_cache_ = key;
}

VkBuffer VkBackend::GateUpCounters(int64_t count) {
  return Counters(gate_up_count_, count);
}

VkBuffer VkBackend::Counters(backend::Tensor& counters, int64_t count) {""",
)
rep(
    """  if (gate_up_count_.size() < count) {
    gate_up_count_ = Allocate(1, count);
    BeginCmd();
    g_vk.vkCmdFillBuffer(cmd_, tensors_[gate_up_count_.id].buf.handle(), 0,
                         VK_WHOLE_SIZE, 0u);
    TransferBarrier();
  }
  return tensors_[gate_up_count_.id].buf.handle();""",
    """  if (counters.size() < count) {
    counters = Allocate(1, count);
    BeginCmd();
    g_vk.vkCmdFillBuffer(cmd_, tensors_[counters.id].buf.handle(), 0,
                         VK_WHOLE_SIZE, 0u);
    TransferBarrier();
  }
  return tensors_[counters.id].buf.handle();""",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.h"
s = open(p).read()
rep(
    """  [[nodiscard]] VkBuffer GateUpCounters(int64_t count);
""",
    """  [[nodiscard]] VkBuffer GateUpCounters(int64_t count);
  /// `count` zeroed uints in `counters` (allocated or grown here); kernels
  /// that count workgroups leave them at 0 again.
  [[nodiscard]] VkBuffer Counters(backend::Tensor& counters, int64_t count);
""",
)
open(p, "w").write(s)
print("ok")
