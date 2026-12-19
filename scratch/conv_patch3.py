s = ""


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


p = "native/vulkan/vk_backend.h"
s = open(p).read()
rep(
    """  [[nodiscard]] VkBuffer GateUpCounters(int64_t count);
""",
    """  [[nodiscard]] VkBuffer GateUpCounters(int64_t count);
  /// Causal conv + SiLU applied by a matvec to its own output rows (one
  /// channel per row; linear_q5k_conv_dp4a, decode only).
  struct ConvEpilogue {
    VkBuffer kernel;
    VkBuffer state;
    VkBuffer out;
    uint32_t taps;
  };
  /// LinearMany's recording; conv0, if set, is the first product's epilogue.
  void RecordLinearMany(Span<const backend::Weight> weights, backend::Rows x,
                        int64_t n, backend::Norm norm,
                        Span<const backend::Rows> outputs,
                        const ConvEpilogue* conv0);
""",
)
rep(
    """  VkPipelineObj p_linear_q5k_dp4a_{};  // --fast""",
    """  VkPipelineObj p_linear_q5k_dp4a_{};  // --fast
  VkPipelineObj p_linear_q5k_conv_dp4a_{};  // --fast decode, conv epilogue""",
)
rep(
    """                  Span<const backend::Rows> outputs) override;
""",
    """                  Span<const backend::Rows> outputs) override;
  void LinearManyConvSilu(Span<const backend::Weight> weights,
                          backend::Rows x, int64_t n, backend::Norm norm,
                          Span<const backend::Rows> outputs,
                          const backend::Weight& kernel, backend::Tensor state,
                          backend::Tensor conv_out) override;
""",
)
rep(
    """                      VkBuffer q8_buf = VK_NULL_HANDLE,
                      VkBuffer dst_override = VK_NULL_HANDLE);""",
    """                      VkBuffer q8_buf = VK_NULL_HANDLE,
                      VkBuffer dst_override = VK_NULL_HANDLE,
                      const ConvEpilogue* conv = nullptr);""",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.cpp"
s = open(p).read()
rep(
    """    p_linear_q5k_dp4a_.Reset();""",
    """    p_linear_q5k_dp4a_.Reset();
    p_linear_q5k_conv_dp4a_.Reset();""",
)
rep(
    """        {"linear_q5k_dp4a", &p_linear_q5k_dp4a_, kSpvLinearQ5kDp4a, 3,
         sizeof(LinearPC)},""",
    """        {"linear_q5k_dp4a", &p_linear_q5k_dp4a_, kSpvLinearQ5kDp4a, 3,
         sizeof(LinearPC)},
        {"linear_q5k_conv_dp4a", &p_linear_q5k_conv_dp4a_,
         kSpvLinearQ5kConvDp4a, 6, sizeof(LinearConvPC)},""",
)
rep(
    """                               bool with_barrier, VkBuffer q8_buf,
                               VkBuffer dst_override) {""",
    """                               bool with_barrier, VkBuffer q8_buf,
                               VkBuffer dst_override,
                               const ConvEpilogue* conv) {""",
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
    """  // The caller (LinearManyConvSilu) only passes conv for a Q5_K DP4A matvec.
  const VkPipelineObj& pipe = conv ? p_linear_q5k_conv_dp4a_ : p;
  BeginCmd();
  const VkBuffer w_buf = weights_[w.index].buf.handle();
  const VkDescriptorSet set =
      conv ? BindBuffers(pipe, std::array<VkBuffer, 6>{w_buf, x_buf, dst_buf,
                                                       conv->kernel,
                                                       conv->state, conv->out})
           : BindBuffers(pipe, std::array<VkBuffer, 3>{w_buf, x_buf, dst_buf});
  g_vk.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.handle());
  g_vk.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                               pipe.layout(), 0, 1, &set, 0, nullptr);
  const LinearPC pc{uint32_t(w.rows), uint32_t(w.cols), x_first,
                    uint32_t(y.first), mode == backend::Output::kAdd ? 1u : 0u};
  const LinearConvPC conv_pc{pc, conv ? conv->taps : 0u};
  if (conv) {
    g_vk.vkCmdPushConstants(cmd_, pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                            sizeof(conv_pc), &conv_pc);
  } else {
    g_vk.vkCmdPushConstants(cmd_, pipe.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                            sizeof(pc), &pc);
  }""",
)
rep(
    """  const char* name =
      (w.type == kGgmlQ5K)    ? (use_dp4a ? "linear_q5k_dp4a" : "linear_q5k")""",
    """  const char* name =
      conv                    ? "linear_q5k_conv_dp4a"
      : (w.type == kGgmlQ5K)  ? (use_dp4a ? "linear_q5k_dp4a" : "linear_q5k")""",
)
# LinearMany -> RecordLinearMany(conv0)
rep(
    """void VkBackend::LinearMany(Span<const backend::Weight> weights, backend::Rows x,
                           int64_t n, backend::Norm norm,
                           Span<const backend::Rows> outputs) {""",
    """void VkBackend::LinearMany(Span<const backend::Weight> weights, backend::Rows x,
                           int64_t n, backend::Norm norm,
                           Span<const backend::Rows> outputs) {
  RecordLinearMany(weights, x, n, norm, outputs, nullptr);
}

void VkBackend::LinearManyConvSilu(Span<const backend::Weight> weights,
                                   backend::Rows x, int64_t n,
                                   backend::Norm norm,
                                   Span<const backend::Rows> outputs,
                                   const backend::Weight& kernel,
                                   backend::Tensor state,
                                   backend::Tensor conv_out) {
  // The epilogue variant exists for the Q5_K DP4A matvec (Qwen3.5's attn_qkv)
  // at n = 1; anything else composes the two operations.
  const backend::Weight& w0 = weights[0];
  const bool fuse = n == 1 && UsesQ8Input(w0) && w0.type == kGgmlQ5K &&
                    w0.cols % 256 == 0 && outputs[0].first == 0 &&
                    kernel.cols >= 2 && kernel.cols <= kConvMaxTaps &&
                    kernel.rows == w0.rows && state.cols == w0.rows;
  if (!fuse) {
    Backend::LinearManyConvSilu(weights, x, n, norm, outputs, kernel, state,
                                conv_out);
    return;
  }
  const ConvEpilogue conv{weights_[kernel.index].buf.handle(),
                          tensors_[state.id].buf.handle(),
                          tensors_[conv_out.id].buf.handle(),
                          uint32_t(kernel.cols)};
  RecordLinearMany(weights, x, n, norm, outputs, &conv);
  ++tensors_[state.id].version;
  ++tensors_[conv_out.id].version;
}

void VkBackend::RecordLinearMany(Span<const backend::Weight> weights,
                                 backend::Rows x, int64_t n, backend::Norm norm,
                                 Span<const backend::Rows> outputs,
                                 const ConvEpilogue* conv0) {""",
)
rep(
    """      DispatchLinear(w, {q8_buf, 0u}, n, backend::Output::kOverwrite,
                     outputs[i], false, q8_buf);""",
    """      DispatchLinear(w, {q8_buf, 0u}, n, backend::Output::kOverwrite,
                     outputs[i], false, q8_buf, VK_NULL_HANDLE,
                     i == 0 ? conv0 : nullptr);""",
)
rep(
    """  uint32_t y_first;
  uint32_t add;
};

struct MulMmPC {""",
    """  uint32_t y_first;
  uint32_t add;
};

// linear_q5k_conv_dp4a: LinearPC, then the conv taps (shader PC order).
struct LinearConvPC {
  LinearPC linear;
  uint32_t taps;
};

struct MulMmPC {""",
)
open(p, "w").write(s)
print("ok")
