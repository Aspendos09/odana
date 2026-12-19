import re

s = ""


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


p = "core/models/qwen35.cpp"
s = open(p).read()
rep(
    """  b.GatedDeltaNet(mixed_, alpha_, beta_, n, l.dt_bias, l.decay, shape, l.state,
                  delta_out_);
  b.GatedRmsNorm(delta_out_, n, NormOf(l.ssm_norm), config_.state, z_);""",
    """  // The gated norm runs per value head (shape.v_dim == config_.state).
  b.GatedDeltaNetNorm(mixed_, alpha_, beta_, n, l.dt_bias, l.decay, shape,
                      l.state, delta_out_, NormOf(l.ssm_norm), z_);""",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.h"
s = open(p).read()
rep(
    "  VkPipelineObj p_gated_delta_net_{};\n",
    """  VkPipelineObj p_gated_delta_net_{};
  VkPipelineObj p_gated_delta_net_norm_{};  // -DNORM_EPILOGUE (decode)
  backend::Tensor delta_net_count_{};       // its per-head counters
""",
)
m = re.search(r"  void GatedDeltaNet\([^;]*\) override;\n", s)
assert m, "GatedDeltaNet decl"
s = s.replace(
    m.group(0),
    m.group(0)
    + """  void GatedDeltaNetNorm(backend::Tensor qkv, backend::Tensor alpha,
                         backend::Tensor beta, int64_t n,
                         const backend::Weight& dt_bias,
                         const backend::Weight& decay,
                         const backend::DeltaNetShape& shape,
                         backend::Tensor state, backend::Tensor out,
                         backend::Norm norm, backend::Tensor z) override;
""",
)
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

p = "native/vulkan/vk_backend.cpp"
s = open(p).read()
rep(
    """struct GatedDeltaNetPC {
  uint32_t k_heads;
  uint32_t v_heads;
  uint32_t k_dim;
  uint32_t v_dim;
  uint32_t n;
  uint32_t qkv_cols;
  float eps;
  float scale;
};
""",
    """struct GatedDeltaNetPC {
  uint32_t k_heads;
  uint32_t v_heads;
  uint32_t k_dim;
  uint32_t v_dim;
  uint32_t n;
  uint32_t qkv_cols;
  float eps;
  float scale;
};

// gated_delta_net_norm: GatedDeltaNetPC, then the gated RMSNorm's eps.
struct GatedDeltaNetNormPC {
  GatedDeltaNetPC delta;
  float norm_eps;
};
""",
)
rep(
    """      {"gated_delta_net", &p_gated_delta_net_, kSpvGatedDeltaNet, 7,
       sizeof(GatedDeltaNetPC)},""",
    """      {"gated_delta_net", &p_gated_delta_net_, kSpvGatedDeltaNet, 7,
       sizeof(GatedDeltaNetPC)},
      {"gated_delta_net_norm", &p_gated_delta_net_norm_, kSpvGatedDeltaNetNorm,
       11, sizeof(GatedDeltaNetNormPC)},""",
)
rep("std::array<Spec, 26> specs", "std::array<Spec, 27> specs")
rep(
    """    p_gated_delta_net_.Reset();""",
    """    p_gated_delta_net_.Reset();
    p_gated_delta_net_norm_.Reset();""",
)
rep(
    """VkBuffer VkBackend::GateUpCounters(int64_t count) {""",
    """void VkBackend::GatedDeltaNetNorm(backend::Tensor qkv, backend::Tensor alpha,
                                  backend::Tensor beta, int64_t n,
                                  const backend::Weight& dt_bias,
                                  const backend::Weight& decay,
                                  const backend::DeltaNetShape& shape,
                                  backend::Tensor state, backend::Tensor out,
                                  backend::Norm norm, backend::Tensor z) {
  // Decode only: the epilogue normalizes one token per head.
  const bool fuse = n == 1 && norm.enabled &&
                    shape.k_dim <= kDeltaNetMaxKeyDim &&
                    norm.weight.cols == shape.v_dim &&
                    out.cols == shape.v_heads * shape.v_dim;
  if (!fuse) {
    Backend::GatedDeltaNetNorm(qkv, alpha, beta, n, dt_bias, decay, shape,
                               state, out, norm, z);
    return;
  }
  constexpr int64_t kQ8Block = 32;
  const bool writes_q8 = shape.v_dim % kQ8Block == 0;
  EnsureQ8Shadow(VkDeviceSize(out.cols / kQ8Block * 9) * sizeof(uint32_t));
  const VkBuffer count = Counters(delta_net_count_, shape.v_heads);
  const std::array<VkBuffer, 11> bufs = {
      tensors_[qkv.id].buf.handle(),      tensors_[alpha.id].buf.handle(),
      tensors_[beta.id].buf.handle(),     weights_[dt_bias.index].buf.handle(),
      weights_[decay.index].buf.handle(), tensors_[state.id].buf.handle(),
      tensors_[out.id].buf.handle(),      weights_[norm.weight.index].buf.handle(),
      tensors_[z.id].buf.handle(),        q8_shadow_.handle(),
      count};
  const GatedDeltaNetNormPC pc{{uint32_t(shape.k_heads), uint32_t(shape.v_heads),
                                uint32_t(shape.k_dim), uint32_t(shape.v_dim),
                                uint32_t(n), uint32_t(qkv.cols), shape.eps,
                                float(1.0 / std::sqrt(double(shape.k_dim)))},
                               norm.eps};
  DispatchSimple(
      p_gated_delta_net_norm_, bufs, std::as_bytes(std::span{&pc, 1}),
      RowsStamp("gated_delta_net_norm", ProfileKind::kOther, n,
                shape.v_heads * shape.k_dim * shape.v_dim),
      uint32_t(shape.v_heads),
      uint32_t((shape.v_dim + kDeltaNetColumns - 1) / kDeltaNetColumns), 1);
  ++tensors_[state.id].version;
  ++tensors_[out.id].version;
  q8_shadow_key_ = {out.id, tensors_[out.id].version, 0, n, 0, 0.0f, writes_q8};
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
print("ok")
