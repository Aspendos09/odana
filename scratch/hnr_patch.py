s = ""


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


p = "core/backend/backend.h"
s = open(p).read()
rep(
    """  /// For r < n, each head h of y (y.cols / head_dim heads), i < head_dim:""",
    """  /// HeadNormRope of q (into q_out) and of k (into k_out) with the same n,
  /// head_dim, rope_dims, table and positions. The two are independent, so a
  /// backend may run them without a barrier between.
  virtual void HeadNormRopeQK(Heads q, Norm q_norm, Rows q_out, Heads k,
                              Norm k_norm, Rows k_out, int64_t n,
                              int64_t head_dim, int64_t rope_dims, Tensor table,
                              int32_t first_position) {
    HeadNormRope(q, n, q_norm, head_dim, rope_dims, table, first_position,
                 q_out);
    HeadNormRope(k, n, k_norm, head_dim, rope_dims, table, first_position,
                 k_out);
  }
  /// For r < n, each head h of y (y.cols / head_dim heads), i < head_dim:""",
)
open(p, "w").write(s)

p = "core/models/qwen35.cpp"
s = open(p).read()
rep(
    """  b.HeadNormRope({q_gate_, 0, 2 * d}, n, NormOf(l.q_norm), d, config_.rope_dims,
                 rope_, first_position, {q_});
  b.HeadNormRope({k_, 0, d}, n, NormOf(l.k_norm), d, config_.rope_dims, rope_,
                 first_position, {l.keys, first_position});""",
    """  b.HeadNormRopeQK({q_gate_, 0, 2 * d}, NormOf(l.q_norm), {q_}, {k_, 0, d},
                   NormOf(l.k_norm), {l.keys, first_position}, n, d,
                   config_.rope_dims, rope_, first_position);""",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.h"
s = open(p).read()
rep(
    """  void DispatchSimple(const VkPipelineObj& p, std::span<const VkBuffer> bufs,
                      std::span<const std::byte> pc, const Stamp& stamp,
                      uint32_t gx, uint32_t gy, uint32_t gz);""",
    """  void DispatchSimple(const VkPipelineObj& p, std::span<const VkBuffer> bufs,
                      std::span<const std::byte> pc, const Stamp& stamp,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      bool with_barrier = true);
  /// HeadNormRope's recording; with_barrier = false leaves the closing
  /// barrier to the caller (HeadNormRopeQK).
  void RecordHeadNormRope(backend::Heads x, int64_t n, backend::Norm norm,
                          int64_t head_dim, int64_t rope_dims,
                          backend::Tensor table, int32_t first_position,
                          backend::Rows out, bool with_barrier);""",
)
import re

m = re.search(r"  void HeadNormRope\([^;]*\) override;\n", s)
assert m, "HeadNormRope decl"
s = s.replace(
    m.group(0),
    m.group(0)
    + """  void HeadNormRopeQK(backend::Heads q, backend::Norm q_norm,
                      backend::Rows q_out, backend::Heads k,
                      backend::Norm k_norm, backend::Rows k_out, int64_t n,
                      int64_t head_dim, int64_t rope_dims,
                      backend::Tensor table, int32_t first_position) override;
""",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.cpp"
s = open(p).read()
rep(
    """                               const Stamp& stamp, uint32_t gx, uint32_t gy,
                               uint32_t gz) {""",
    """                               const Stamp& stamp, uint32_t gx, uint32_t gy,
                               uint32_t gz, bool with_barrier) {""",
)
rep(
    """  g_vk.vkCmdDispatch(cmd_, gx, gy, gz);
  StampEnd();
  Barrier();
}

void VkBackend::HeadNormRope(backend::Heads x, int64_t n, backend::Norm norm,
                             int64_t head_dim, int64_t rope_dims,
                             backend::Tensor table, int32_t first_position,
                             backend::Rows out) {""",
    """  g_vk.vkCmdDispatch(cmd_, gx, gy, gz);
  StampEnd();
  if (with_barrier) Barrier();
}

void VkBackend::HeadNormRope(backend::Heads x, int64_t n, backend::Norm norm,
                             int64_t head_dim, int64_t rope_dims,
                             backend::Tensor table, int32_t first_position,
                             backend::Rows out) {
  RecordHeadNormRope(x, n, norm, head_dim, rope_dims, table, first_position,
                     out, true);
}

void VkBackend::HeadNormRopeQK(backend::Heads q, backend::Norm q_norm,
                               backend::Rows q_out, backend::Heads k,
                               backend::Norm k_norm, backend::Rows k_out,
                               int64_t n, int64_t head_dim, int64_t rope_dims,
                               backend::Tensor table, int32_t first_position) {
  // q and k read and write separate tensors: one barrier after both.
  RecordHeadNormRope(q, n, q_norm, head_dim, rope_dims, table, first_position,
                     q_out, false);
  RecordHeadNormRope(k, n, k_norm, head_dim, rope_dims, table, first_position,
                     k_out, true);
}

void VkBackend::RecordHeadNormRope(backend::Heads x, int64_t n,
                                   backend::Norm norm, int64_t head_dim,
                                   int64_t rope_dims, backend::Tensor table,
                                   int32_t first_position, backend::Rows out,
                                   bool with_barrier) {""",
)
rep(
    """      RowsStamp("head_norm_rope", ProfileKind::kNorm, n, out.tensor.cols),
      uint32_t(heads), uint32_t(n), 1);""",
    """      RowsStamp("head_norm_rope", ProfileKind::kNorm, n, out.tensor.cols),
      uint32_t(heads), uint32_t(n), 1, with_barrier);""",
)
open(p, "w").write(s)
print("ok")
