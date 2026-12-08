// Vision encoder operations of the Vulkan backend (ARCHITECTURE 4.8, 4.9 B):
// LayerNorm, bias and scaled adds, GELU, embedding blend, 2D RoPE and
// non-causal full attention (FP32 or FP16 FlashAttention-2 in --fast).
//
// Input: device tensors of patch rows. Output: recorded dispatches. Leaves
// to others: the encoder's GEMMs (DispatchLinear in vk_ops.cpp), pipelines
// and submission.
//
// Extending: a new encoder operation is a Backend override here; elementwise
// ones use ElementGrid for their dispatch size.

#include "vulkan/vk_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "vulkan/vk_internal.h"

namespace odana::vulkan {

using namespace internal;

// --- Feature::kVision (ARCHITECTURE 4.8).

void VkBackend::LayerNorm(backend::Tensor x, int64_t n,
                          const backend::Weight& w, const backend::Weight& b,
                          float eps, backend::Rows out) {
  const std::array<VkBuffer, 4> bufs = {
      tensors_[x.id].buf.handle(), weights_[w.index].buf.handle(),
      weights_[b.index].buf.handle(), tensors_[out.tensor.id].buf.handle()};
  const LayerNormPC pc{uint32_t(x.cols), uint32_t(out.first), eps};
  DispatchSimple(p_layer_norm_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("layer_norm", ProfileKind::kNorm, n, x.cols),
                 uint32_t(n), 1, 1);
  ++tensors_[out.tensor.id].version;
}

/// Workgroups (x, y) covering count threads of bias_gelu.comp's 2D grid of
/// `threads`-thread workgroups (Tuning::element_threads).
static std::array<uint32_t, 2> ElementGrid(int64_t count, int64_t threads) {
  const int64_t groups = (count + threads - 1) / threads;
  const int64_t gx = groups < kMaxGroupsX ? groups : kMaxGroupsX;
  return {uint32_t(gx), uint32_t((groups + kMaxGroupsX - 1) / kMaxGroupsX)};
}

void VkBackend::AddBias(backend::Rows y, int64_t n,
                        const backend::Weight& bias) {
  const int64_t cols = y.tensor.cols, count = n * cols;
  const std::array<VkBuffer, 2> bufs = {tensors_[y.tensor.id].buf.handle(),
                                        weights_[bias.index].buf.handle()};
  const BiasGeluPC pc{uint32_t(y.first * cols), uint32_t(count),
                      uint32_t(cols)};
  const auto grid = ElementGrid(count, tuning_.element_threads);
  DispatchSimple(p_add_bias_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("add_bias", ProfileKind::kOther, n, cols), grid[0],
                 grid[1], 1);
  ++tensors_[y.tensor.id].version;
}

void VkBackend::AddScaled(backend::Tensor x, int64_t n,
                          const backend::Weight& scale, backend::Rows y) {
  const int64_t cols = y.tensor.cols, count = n * cols;
  const std::array<VkBuffer, 3> bufs = {tensors_[y.tensor.id].buf.handle(),
                                        tensors_[x.id].buf.handle(),
                                        weights_[scale.index].buf.handle()};
  const BiasGeluPC pc{uint32_t(y.first * cols), uint32_t(count),
                      uint32_t(cols)};
  const auto grid = ElementGrid(count, tuning_.element_threads);
  DispatchSimple(p_add_scaled_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("add_scaled", ProfileKind::kOther, n, cols), grid[0],
                 grid[1], 1);
  ++tensors_[y.tensor.id].version;
}

void VkBackend::Gelu(backend::Tensor x, int64_t n, backend::GeluKind kind) {
  const int64_t count = n * x.cols;
  const std::array<VkBuffer, 1> bufs = {tensors_[x.id].buf.handle()};
  const BiasGeluPC pc{0u, uint32_t(count),
                      kind == backend::GeluKind::kErf ? 1u : 0u};
  const auto grid = ElementGrid(count, tuning_.element_threads);
  DispatchSimple(p_gelu_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("gelu", ProfileKind::kOther, n, x.cols), grid[0],
                 grid[1], 1);
  ++tensors_[x.id].version;
}

void VkBackend::EmbedBlend(const backend::Weight& table,
                           Span<const int32_t> index, Span<const float> weights,
                           int64_t taps, backend::Tensor out) {
  // The table is F32 in the mapped file (the encoder's learned positions);
  // blend on the host and upload, as Embed does for token rows.
  const int64_t n = out.rows, cols = table.cols;
  if (embed_scratch_.size() < size_t(n * cols)) {
    embed_scratch_.resize(size_t(n * cols));
  }
  const gguf::TensorInfo& ti = tensor_infos_[table.index];
  const float* base =
      reinterpret_cast<const float*>(tensor_data_.data + ti.offset);
  for (int64_t r = 0; r < n; ++r) {
    float* dst = embed_scratch_.data() + r * cols;
    std::fill(dst, dst + cols, 0.0f);
    for (int64_t k = 0; k < taps; ++k) {
      const uint64_t at = uint64_t(r * taps + k);
      const float* src = base + int64_t(index[at]) * cols;
      for (int64_t i = 0; i < cols; ++i) dst[i] += weights[at] * src[i];
    }
  }
  const VkDeviceSize bytes = VkDeviceSize(n * cols) * sizeof(float);
  EnsureStaging(bytes);
  Flush();  // an earlier recorded copy may still read the staging buffer
  std::memcpy(staging_.mapped().data(), embed_scratch_.data(), size_t(bytes));
  BeginCmd();
  const VkBufferCopy region{0, 0, bytes};
  fns_.vkCmdCopyBuffer(cmd_, staging_.handle(), tensors_[out.id].buf.handle(),
                       1, &region);
  TransferBarrier();
  ++tensors_[out.id].version;
}

void VkBackend::Rope(backend::Heads x, int64_t n, int64_t head_dim,
                     int64_t rope_dims, backend::Tensor table,
                     int64_t table_first, backend::Rows out,
                     bool normal_pairs) {
  // head_norm_rope.comp -DNO_NORM: binding 1 (the norm weight) is not read;
  // the table is bound in its place.
  const std::array<VkBuffer, 4> bufs = {
      tensors_[x.tensor.id].buf.handle(), tensors_[table.id].buf.handle(),
      tensors_[table.id].buf.handle(), tensors_[out.tensor.id].buf.handle()};
  const HeadNormRopePC pc{
      uint32_t(x.tensor.cols), uint32_t(x.offset),     uint32_t(x.stride),
      uint32_t(head_dim),      uint32_t(rope_dims),    uint32_t(table_first),
      uint32_t(out.tensor.cols), uint32_t(out.first), 0.0f};
  const int64_t heads = out.tensor.cols / head_dim;
  DispatchSimple(normal_pairs ? p_rope_only_normal_ : p_rope_only_, bufs,
                 std::as_bytes(std::span{&pc, 1}),
                 RowsStamp(normal_pairs ? "rope_normal" : "rope",
                           ProfileKind::kNorm, n, out.tensor.cols),
                 uint32_t(heads), uint32_t(n), 1);
  ++tensors_[out.tensor.id].version;
}

void VkBackend::FullAttention(backend::Heads q, backend::Heads k,
                              backend::Heads v, int64_t n,
                              const backend::AttentionShape& shape,
                              backend::Tensor out) {
  if (shape.head_dim > kFullAttentionMaxDim) {
    std::fprintf(stderr, "FullAttention: head_dim > %lld\n",
                 static_cast<long long>(kFullAttentionMaxDim));
    return;
  }
  const std::array<VkBuffer, 4> bufs = {
      tensors_[q.tensor.id].buf.handle(), tensors_[k.tensor.id].buf.handle(),
      tensors_[v.tensor.id].buf.handle(), tensors_[out.id].buf.handle()};
  const FullAttentionPC pc{
      uint32_t(n),
      uint32_t(shape.heads / shape.kv_heads),
      uint32_t(shape.head_dim),
      uint32_t(q.tensor.cols), uint32_t(q.offset), uint32_t(q.stride),
      uint32_t(k.tensor.cols), uint32_t(k.offset), uint32_t(k.stride),
      uint32_t(v.tensor.cols), uint32_t(v.offset), uint32_t(v.stride),
      uint32_t(out.cols),
      shape.scale};
  const bool f16 = fast_math_ && has_fp16_ && shape.head_dim % 8 == 0;
  const bool d64 = f16 && shape.head_dim == 64;
  const char* name =
      d64 ? "full_attention_f16_d64"
          : (f16 ? "full_attention_f16" : "full_attention");
  Stamp stamp = RowsStamp(name, ProfileKind::kAttention, n, out.cols);
  stamp.flops = 4.0 * double(shape.heads) * double(n) * double(n) *
                double(shape.head_dim);
  const VkPipelineObj& pipe =
      d64 ? p_full_attention_f16_d64_
          : (f16 ? p_full_attention_f16_ : p_full_attention_);
  DispatchSimple(pipe, bufs, std::as_bytes(std::span{&pc, 1}), stamp,
                 uint32_t(shape.heads),
                 uint32_t((n + kFullAttentionBq - 1) / kFullAttentionBq), 1);
  ++tensors_[out.id].version;
}

}  // namespace odana::vulkan
