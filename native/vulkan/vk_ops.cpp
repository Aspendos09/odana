// Language-model operations of the Vulkan backend (ARCHITECTURE 5.3.2-5.3.8):
// input preparation (float / Q8_1), Linear and GEMM routing per weight type,
// GateUp, QKV with norm and RoPE, attention (split decode, FlashAttention),
// MoE, Inkling (relative attention, depth mix, loop control, short conv)
// and the Qwen3.5 recurrent layers (gated delta net, causal conv).
//
// Input: device tensors and weights (vk_backend.cpp). Output: recorded
// dispatches into the open command buffer. Leaves to others: pipelines
// (vk_pipelines.cpp), submission (vk_backend.cpp), vision encoder ops
// (vk_vision_ops.cpp).
//
// Extending: a new operation is a Backend override here that binds its
// buffers (BindBuffers), pushes its constants (vk_internal.h) and dispatches,
// with a StampBegin/StampEnd pair for the profile.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "vulkan/vk_backend.h"
#include "vulkan/vk_internal.h"
#include "vulkan/vk_select.h"

namespace odana::vulkan {

using namespace internal;

// Verify vk_select.h mirrors vk_internal.h exactly (no Vulkan headers in
// vk_select.h).
static_assert(kSelTypeF32 == kGgmlF32 && kSelTypeF16 == kGgmlF16 &&
              kSelTypeQ4_0 == kGgmlQ4_0 && kSelTypeQ4_1 == kGgmlQ4_1 &&
              kSelTypeQ5_0 == kGgmlQ5_0 && kSelTypeQ5_1 == kGgmlQ5_1 &&
              kSelTypeQ8_0 == kGgmlQ8_0 && kSelTypeQ2K == kGgmlQ2K &&
              kSelTypeQ3K == kGgmlQ3K && kSelTypeQ4K == kGgmlQ4K &&
              kSelTypeQ5K == kGgmlQ5K && kSelTypeQ6K == kGgmlQ6K &&
              kSelTypeIq2Xxs == kGgmlIq2Xxs && kSelTypeIq2Xs == kGgmlIq2Xs &&
              kSelTypeIq3Xxs == kGgmlIq3Xxs && kSelTypeIq1S == kGgmlIq1S &&
              kSelTypeIq4Nl == kGgmlIq4Nl && kSelTypeIq3S == kGgmlIq3S &&
              kSelTypeIq2S == kGgmlIq2S && kSelTypeIq4Xs == kGgmlIq4Xs &&
              kSelTypeIq1M == kGgmlIq1M && kSelTypeMxfp4 == kGgmlMxfp4 &&
              kSelTypeNvfp4 == kGgmlNvfp4 && kSelTypeQ2_0 == kGgmlQ2_0);
static_assert(kSelGemmMinTokens == kGemmMinTokens &&
              kSelBf16GemmMinRows == kBf16GemmMinRows &&
              kSelSplitKMaxRows == kSplitKMaxRows &&
              kSelMmqQ8_0ColStep == kMmqQ8_0ColStep &&
              kSelMoeGemmMinTokens == kMoeGemmMinTokens &&
              kSelMoeSortMaxExperts == kMoeSortMaxExperts &&
              kSelMaxMoeExperts == kMaxMoeExperts &&
              kSelDecMaxGroup == kDecMaxGroup &&
              kSelFaHeadDim == kFaHeadDim &&
              kSelFaHeadDimWide == kFaHeadDimWide &&
              kSelRelDecNRel == kRelDecNRel &&
              kSelFullAttentionMaxDim == kFullAttentionMaxDim &&
              kSelQsaMaxHeadDim == kQsaMaxHeadDim &&
              kSelQsaMaxIndexHeads == kQsaMaxIndexHeads &&
              kSelIndexerMaxDim == kIndexerMaxDim);

namespace {

bool ForceSerialAttn() {
  const char* env = std::getenv("ODANA_VK_ATTN");
  return env != nullptr && std::strcmp(env, "serial") == 0;
}

}  // namespace

VkBuffer VkBackend::QuantizeInputQ8(InputBinding in, int64_t cols, int64_t n) {
  const VkDeviceSize bytes =
      VkDeviceSize(n * (cols / 32) * 9) * sizeof(uint32_t);
  EnsureQ8Scratch(bytes);
  q8_norm_cache_.valid = false;  // q8_scratch_ now holds other rows
  const std::array<VkBuffer, 2> bufs = {in.buffer, q8_scratch_.handle()};
  const QuantQ8PC pc{uint32_t(cols), in.x_first};
  const uint32_t blocks = uint32_t(cols / 32);
  DispatchSimple(p_quantize_q8_1_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("quantize_q8_1", ProfileKind::kNorm, n, cols),
                 (blocks + 63u) / 64u, uint32_t(n), 1, /*with_barrier=*/true);
  return q8_scratch_.handle();
}

VkBuffer VkBackend::PrepareInputQ8(uint32_t x_id, int64_t x_first, int64_t n,
                                   backend::Norm norm, bool barrier) {
  const TensorRecord& x = tensors_[x_id];
  if (norm.enabled) {
    // Qwen3.5's DeltaNet layer feeds one normed input to several Q8_1
    // products (qkv, z): reuse the quantized rows while x is unchanged.
    const bool has_w = norm.weight.rows > 0;
    const uint32_t norm_idx = has_w ? norm.weight.index : UINT32_MAX;
    const NormCache key{x_id,     x.version, x_first, n, norm_idx,
                        norm.eps, true};
    if (q8_norm_cache_.valid && q8_norm_cache_.x_id == key.x_id &&
        q8_norm_cache_.x_version == key.x_version &&
        q8_norm_cache_.x_first == key.x_first && q8_norm_cache_.n == key.n &&
        q8_norm_cache_.norm_index == key.norm_index &&
        q8_norm_cache_.eps == key.eps) {
      return q8_scratch_.handle();
    }
    const VkDeviceSize bytes =
        VkDeviceSize(n * (x.cols / 32) * 9) * sizeof(uint32_t);
    EnsureQ8Scratch(bytes);
    q8_norm_cache_ = key;
    const std::array<VkBuffer, 3> bufs = {
        x.buf.handle(),
        has_w ? weights_[norm.weight.index].buf.handle() : x.buf.handle(),
        q8_scratch_.handle()};
    const RmsNormPC pc{uint32_t(x_first), uint32_t(x.cols), norm.eps,
                       has_w ? 1u : 0u};
    DispatchSimple(p_rms_norm_q8_1_, bufs, std::as_bytes(std::span{&pc, 1}),
                   RowsStamp("rms_norm_q8_1", ProfileKind::kNorm, n, x.cols),
                   uint32_t(n), 1, 1, barrier);
    return q8_scratch_.handle();
  }
  if (q8_shadow_key_.valid && q8_shadow_key_.x_id == x_id &&
      q8_shadow_key_.x_version == x.version && x_first == 0 &&
      q8_shadow_key_.n == n) {
    return q8_shadow_.handle();
  }
  const InputBinding in = PrepareInput(x_id, x_first, n, norm);
  return QuantizeInputQ8(in, x.cols, n);
}

void VkBackend::Embed(const backend::Weight& w, Span<const int32_t> tokens,
                      backend::Tensor out) {
  const int64_t n = int64_t(tokens.size);
  const int64_t cols = w.cols;
  if (embed_scratch_.size() < size_t(n * cols)) {
    embed_scratch_.resize(size_t(n * cols));
  }
  const gguf::TensorInfo& ti = tensor_infos_[w.index];
  const uint64_t row_bytes = ti.nbytes / uint64_t(w.rows);
  const uint8_t* base = tensor_data_.data + ti.offset;
  for (int64_t r = 0; r < n; ++r) {
    const int32_t tok = tokens[uint64_t(r)];
    if (tok < 0 || int64_t(tok) >= w.rows) {
      std::fprintf(stderr, "vulkan: Embed token %d out of range [0, %lld)\n",
                   tok, static_cast<long long>(w.rows));
      return;
    }
    quants::Dequantize(w.type, base + uint64_t(tok) * row_bytes, cols,
                       embed_scratch_.data() + r * cols);
  }
  const VkDeviceSize bytes = VkDeviceSize(n * cols) * sizeof(float);
  if (!EnsureStaging(bytes)) return;
  // A copy recorded earlier (the previous prompt chunk's embedding) may still
  // read the staging buffer: submit and wait before overwriting it.
  Flush();
  std::memcpy(staging_.mapped().data(), embed_scratch_.data(), size_t(bytes));
  BeginCmd();
  const VkBufferCopy region{0, 0, bytes};
  fns_.vkCmdCopyBuffer(cmd_, staging_.handle(), tensors_[out.id].buf.handle(),
                       1, &region);
  TransferBarrier();
  ++tensors_[out.id].version;
}

VkBackend::InputBinding VkBackend::PrepareInput(uint32_t x_id, int64_t x_first,
                                                int64_t n, backend::Norm norm,
                                                bool barrier) {
  const TensorRecord& x = tensors_[x_id];
  if (!norm.enabled) return {x.buf.handle(), uint32_t(x_first)};
  const bool has_w = norm.weight.rows > 0;
  const uint32_t norm_idx = has_w ? norm.weight.index : UINT32_MAX;
  if (norm_cache_.valid && norm_cache_.x_id == x_id &&
      norm_cache_.x_version == x.version && norm_cache_.x_first == x_first &&
      norm_cache_.n == n && norm_cache_.norm_index == norm_idx &&
      norm_cache_.eps == norm.eps) {
    return {norm_scratch_.handle(), 0};
  }
  EnsureScratchNorm(VkDeviceSize(n * x.cols) * sizeof(float));
  BeginCmd();
  const std::array<VkBuffer, 3> bufs = {
      x.buf.handle(),
      has_w ? weights_[norm.weight.index].buf.handle() : x.buf.handle(),
      norm_scratch_.handle()};
  const VkDescriptorSet set = BindBuffers(p_rms_norm_, bufs);
  fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                         p_rms_norm_.handle());
  fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                               p_rms_norm_.layout(), 0, 1, &set, 0, nullptr);
  const RmsNormPC pc{uint32_t(x_first), uint32_t(x.cols), norm.eps,
                     has_w ? 1u : 0u};
  fns_.vkCmdPushConstants(cmd_, p_rms_norm_.layout(),
                          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
  StampBegin(RowsStamp("rms_norm", ProfileKind::kNorm, n, x.cols));
  fns_.vkCmdDispatch(cmd_, uint32_t(n), 1, 1);
  StampEnd();
  if (barrier) Barrier();
  norm_cache_ = {x_id,     x.version, x_first, n, norm_idx,
                 norm.eps, true};
  return {norm_scratch_.handle(), 0};
}

uint32_t VkBackend::MmqSubgroupSize() const { return tuning_.wave; }

bool VkBackend::UseMmq(const backend::Weight& w, int64_t n) const {
  if (!has_int_dot_ || n < kGemmMinTokens) return false;
  if (w.type == kGgmlQ8_0) return w.cols % kMmqQ8_0ColStep == 0;
  return (w.cols % kSuperBlockValues == 0) &&
         (w.type == kGgmlQ4K || w.type == kGgmlQ5K || w.type == kGgmlQ6K);
}

void VkBackend::DispatchMulMm(const backend::Weight& w, InputBinding in,
                              int64_t n, backend::Output mode, VkBuffer dst_buf,
                              uint32_t y_first, bool with_barrier,
                              VkBuffer q8_buf) {
  // Priority (ARCHITECTURE 5.3.2): int8 MMQ on a Q8_1 input, else FP16, else
  // FP32 tiles.
  const bool mmq = (q8_buf != VK_NULL_HANDLE) && UseMmq(w, n);
  const bool q6 = (w.type == kGgmlQ6K);
  const bool q5 = (w.type == kGgmlQ5K);   // no FP16 tiles (5.3.6)
  const bool q8 = (w.type == kGgmlQ8_0);  // MMQ only (DispatchLinear routes)
  const VkPipelineObj& p = q8    ? p_mul_mmq_q8_0_
                           : q5  ? (mmq ? p_mul_mmq_q5k_ : p_mul_mm_q5k_)
                           : mmq ? (q6 ? p_mul_mmq_q6k_ : p_mul_mmq_q4k_)
                           : has_fp16_
                               ? (q6 ? p_mul_mm_q6k_f16_ : p_mul_mm_q4k_f16_)
                               : (q6 ? p_mul_mm_q6k_ : p_mul_mm_q4k_);
  // MMQ tiles follow Tuning::mmq_* (the pipelines' specialization constants).
  static_assert(kDefaultMmqThreads == kMmqRowTile &&
                kDefaultMmqTm * kDefaultMmqTn == kMmqTokenTile);
  const MmqSpec mmq_tile = MmqSpecOf(tuning_);
  static_assert(kDefaultMulMmTile == kMulMmTile);
  const uint32_t row_tile = mmq ? mmq_tile.threads : tuning_.mulmm_tile;
  const uint32_t token_tile = mmq ? MmqTokenTile(mmq_tile) : tuning_.mulmm_tile;
  BeginCmd();
  const std::array<VkBuffer, 3> bufs = {weights_[w.index].buf.handle(),
                                        mmq ? q8_buf : in.buffer, dst_buf};
  const VkDescriptorSet set = BindBuffers(p, bufs);
  fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
  fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(),
                               0, 1, &set, 0, nullptr);
  const MulMmPC pc{uint32_t(w.rows), uint32_t(w.cols),
                   uint32_t(n),      in.x_first,
                   y_first,          mode == backend::Output::kAdd ? 1u : 0u};
  fns_.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(pc), &pc);
  const uint32_t gx = uint32_t((w.rows + row_tile - 1) / row_tile);
  const uint32_t gy = uint32_t((n + token_tile - 1) / token_tile);
  const char* name = q8          ? "mul_mmq_q8_0"
                     : q5        ? (mmq ? "mul_mmq_q5k" : "mul_mm_q5k")
                     : mmq       ? (q6 ? "mul_mmq_q6k" : "mul_mmq_q4k")
                     : has_fp16_ ? (q6 ? "mul_mm_q6k_f16" : "mul_mm_q4k_f16")
                                 : (q6 ? "mul_mm_q6k" : "mul_mm_q4k");
  StampBegin(MatmulStamp(name, w, n));
  // mul_mmq_* take token tiles in x (neighbouring workgroups share a weight
  // tile in cache), mul_mm_* row tiles in x.
  if (mmq) {
    fns_.vkCmdDispatch(cmd_, gy, gx, 1);
  } else {
    fns_.vkCmdDispatch(cmd_, gx, gy, 1);
  }
  StampEnd();
  if (with_barrier) Barrier();
}

void VkBackend::DispatchLinear(const backend::Weight& w, InputBinding in,
                               int64_t n, backend::Output mode, backend::Rows y,
                               bool with_barrier, VkBuffer q8_buf,
                               VkBuffer dst_override) {
  const VkBuffer dst_buf = (dst_override != VK_NULL_HANDLE)
                               ? dst_override
                               : tensors_[y.tensor.id].buf.handle();
  OpKey key{};
  key.op = Op::kLinear;
  key.ggml_type = w.type;
  key.rows = w.rows;
  key.cols = w.cols;
  key.n = n;
  key.fast_math = fast_math_;
  key.has_q8_input = (q8_buf != VK_NULL_HANDLE);
  key.bf16_gemm_enabled = bf16_gemm_;
  const Choice choice = SelectWithDb(key, facts_, tuning_, ActivePerfDb());
  LogFallbackOnce(key, choice);

  // --fast IQ4_XS: the DP4A matvec on Q8_1 input (Inkling's lm_head).
  if (w.type == kGgmlIq4Xs && choice.variant == Variant::kLinearDp4a) {
    DispatchLinearDp4a(w, p_linear_iq4_xs_dp4a_, "linear_iq4_xs_dp4a", in, n,
                       mode, dst_buf, uint32_t(y.first), with_barrier, q8_buf);
    if (dst_override == VK_NULL_HANDLE) ++tensors_[y.tensor.id].version;
    return;
  }
  const bool f32_gemm = choice.variant == Variant::kMulMmF32F16;
  const bool bf16_gemm_sel = choice.variant == Variant::kMulMmBf16F16 ||
                             choice.variant == Variant::kMulMmBf16;
  if (f32_gemm || bf16_gemm_sel) {
    const bool f16 = choice.variant == Variant::kMulMmBf16F16;
    const std::array<VkBuffer, 3> bufs = {weights_[w.index].buf.handle(),
                                          in.buffer, dst_buf};
    const MulMmBf16PC pc{uint32_t(w.rows),
                         uint32_t(w.cols),
                         in.x_first,
                         uint32_t(y.first),
                         mode == backend::Output::kAdd ? 1u : 0u,
                         uint32_t(n)};
    const VkPipelineObj& pipe =
        f32_gemm ? p_mul_mm_f32_f16_
                 : (f16 ? p_mul_mm_bf16_f16_ : p_mul_mm_bf16_);
    const char* name =
        f32_gemm ? "mul_mm_f32_f16" : (f16 ? "mul_mm_bf16_f16" : "mul_mm_bf16");
    // FP16 builds use the tuned tile; the exact mul_mm_bf16 keeps its 64.
    // The default tile is the one the grid always used (same dispatch).
    static_assert(kDefaultGemmTile == kBf16GemmTile);
    const int64_t tile =
        (f32_gemm || f16) ? int64_t(tuning_.gemm_tile) : kBf16GemmTile;
    DispatchSimple(pipe, bufs, std::as_bytes(std::span{&pc, 1}),
                   MatmulStamp(name, w, n),
                   uint32_t((w.rows + tile - 1) / tile),
                   uint32_t((n + tile - 1) / tile), 1, with_barrier);
    if (dst_override == VK_NULL_HANDLE) ++tensors_[y.tensor.id].version;
    return;
  }
  if (const int eslot = ExtraLinearSlot(w.type); eslot >= 0) {
    const VkPipelineObj& p = p_linear_extra_[size_t(eslot)];
    const char* name = kExtraLinearNames[size_t(eslot)];
    const std::array<VkBuffer, 4> bufs = {weights_[w.index].buf.handle(),
                                          in.buffer, dst_buf,
                                          iq_grid_.handle()};
    const LinearPC pc{uint32_t(w.rows), uint32_t(w.cols), in.x_first,
                      uint32_t(y.first), mode == backend::Output::kAdd ? 1u : 0u};
    const int64_t row_groups =
        int64_t(MatvecGroups(uint64_t(w.rows), tuning_.matvec_rows));
    const uint32_t gx =
        uint32_t(row_groups > kMaxWorkgroupsX ? kMaxWorkgroupsX : row_groups);
    const uint32_t gy =
        uint32_t((row_groups + kMaxWorkgroupsX - 1) / kMaxWorkgroupsX);
    DispatchSimple(p, bufs, std::as_bytes(std::span{&pc, 1}),
                   MatmulStamp(name, w, n), gx, gy, uint32_t(n), with_barrier);
    if (dst_override == VK_NULL_HANDLE) ++tensors_[y.tensor.id].version;
    return;
  }
  if (const int slot = IqSlot(w.type); slot >= 0) {
    DispatchLinearIq(w, size_t(slot), in, n, mode, dst_buf, uint32_t(y.first),
                     with_barrier);
    if (dst_override == VK_NULL_HANDLE) ++tensors_[y.tensor.id].version;
    return;
  }
  if (const int tslot = TernarySlot(w.type); tslot >= 0) {
    const VkPipelineObj& p = p_linear_ternary_[size_t(tslot)];
    BeginCmd();
    const std::array<VkBuffer, 4> bufs = {weights_[w.index].buf.handle(),
                                          in.buffer, dst_buf,
                                          iq_grid_.handle()};
    const VkDescriptorSet set = BindBuffers(p, bufs);
    fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
    fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 p.layout(), 0, 1, &set, 0, nullptr);
    const LinearPC pc{uint32_t(w.rows), uint32_t(w.cols), in.x_first,
                      uint32_t(y.first), mode == backend::Output::kAdd ? 1u : 0u};
    fns_.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                            sizeof(pc), &pc);
    const int64_t row_groups =
        int64_t(MatvecGroups(uint64_t(w.rows), tuning_.matvec_rows));
    const uint32_t gx =
        uint32_t(row_groups > kMaxWorkgroupsX ? kMaxWorkgroupsX : row_groups);
    const uint32_t gy =
        uint32_t((row_groups + kMaxWorkgroupsX - 1) / kMaxWorkgroupsX);
    StampBegin(MatmulStamp(kTernaryNames[size_t(tslot)], w, n));
    fns_.vkCmdDispatch(cmd_, gx, gy, uint32_t(n));
    StampEnd();
    if (with_barrier) Barrier();
    if (dst_override == VK_NULL_HANDLE) ++tensors_[y.tensor.id].version;
    return;
  }
  // Q8_0 / K-quant prompt GEMMs selected via Select().
  if (choice.variant == Variant::kMulMmq ||
      choice.variant == Variant::kMulMmF16 ||
      choice.variant == Variant::kMulMmF32) {
    DispatchMulMm(w, in, n, mode, dst_buf, uint32_t(y.first), with_barrier,
                  q8_buf);
    if (dst_override == VK_NULL_HANDLE) ++tensors_[y.tensor.id].version;
    return;
  }
  const bool use_dp4a = choice.variant == Variant::kLinearDp4a;
  VkBuffer x_buf = in.buffer;
  uint32_t x_first = in.x_first;
  if (use_dp4a) {
    x_buf =
        (q8_buf != VK_NULL_HANDLE) ? q8_buf : QuantizeInputQ8(in, w.cols, n);
    x_first = 0u;
  }
  // Few-row Q8_0 matvecs (one token): one row per workgroup, its waves
  // splitting the columns, so the dispatch has enough waves to stream.
  const bool split_k = choice.variant == Variant::kLinearSplitK;
  const VkPipelineObj& p =
      (w.type == kGgmlQ5K)    ? (use_dp4a ? p_linear_q5k_dp4a_ : p_linear_q5k_)
      : split_k               ? p_linear_q8_0_split_k_
      : (w.type == kGgmlQ8_0) ? p_linear_q8_0_
      : use_dp4a
          ? ((w.type == kGgmlQ6K) ? p_linear_q6k_dp4a_ : p_linear_q4k_dp4a_)
          : ((w.type == kGgmlQ6K) ? p_linear_q6k_ : p_linear_q4k_);
  BeginCmd();
  const std::array<VkBuffer, 3> bufs = {weights_[w.index].buf.handle(), x_buf,
                                        dst_buf};
  const VkDescriptorSet set = BindBuffers(p, bufs);
  fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
  fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(),
                               0, 1, &set, 0, nullptr);
  const LinearPC pc{uint32_t(w.rows), uint32_t(w.cols), x_first,
                    uint32_t(y.first), mode == backend::Output::kAdd ? 1u : 0u};
  fns_.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(pc), &pc);
  const int64_t row_groups =
      split_k ? w.rows
              : int64_t(MatvecGroups(uint64_t(w.rows), tuning_.matvec_rows));
  const uint32_t gx =
      uint32_t(row_groups > kMaxWorkgroupsX ? kMaxWorkgroupsX : row_groups);
  const uint32_t gy =
      uint32_t((row_groups + kMaxWorkgroupsX - 1) / kMaxWorkgroupsX);
  const char* name =
      (w.type == kGgmlQ5K)    ? (use_dp4a ? "linear_q5k_dp4a" : "linear_q5k")
      : split_k               ? "linear_q8_0_split_k"
      : (w.type == kGgmlQ8_0) ? "linear_q8_0"
      : (w.type == kGgmlQ6K)  ? (use_dp4a ? "linear_q6k_dp4a" : "linear_q6k")
                              : (use_dp4a ? "linear_q4k_dp4a" : "linear_q4k");
  StampBegin(MatmulStamp(name, w, n));
  fns_.vkCmdDispatch(cmd_, gx, gy, uint32_t(n));
  StampEnd();
  if (with_barrier) Barrier();
  if (dst_override == VK_NULL_HANDLE) ++tensors_[y.tensor.id].version;
}

void VkBackend::DispatchLinearDp4a(const backend::Weight& w,
                                   const VkPipelineObj& p, const char* name,
                                   InputBinding in, int64_t n,
                                   backend::Output mode, VkBuffer dst,
                                   uint32_t y_first, bool with_barrier,
                                   VkBuffer q8_buf) {
  const VkBuffer x_buf =
      (q8_buf != VK_NULL_HANDLE) ? q8_buf : QuantizeInputQ8(in, w.cols, n);
  const std::array<VkBuffer, 3> bufs = {weights_[w.index].buf.handle(), x_buf,
                                        dst};
  const LinearPC pc{uint32_t(w.rows), uint32_t(w.cols), 0u, y_first,
                    mode == backend::Output::kAdd ? 1u : 0u};
  const int64_t row_groups =
      int64_t(MatvecGroups(uint64_t(w.rows), tuning_.matvec_rows));
  const uint32_t gx =
      uint32_t(row_groups > kMaxWorkgroupsX ? kMaxWorkgroupsX : row_groups);
  const uint32_t gy =
      uint32_t((row_groups + kMaxWorkgroupsX - 1) / kMaxWorkgroupsX);
  DispatchSimple(p, bufs, std::as_bytes(std::span{&pc, 1}),
                 MatmulStamp(name, w, n), gx, gy, uint32_t(n), with_barrier);
}

void VkBackend::DispatchLinearIq(const backend::Weight& w, size_t slot,
                                 InputBinding in, int64_t n,
                                 backend::Output mode, VkBuffer dst,
                                 uint32_t y_first, bool with_barrier) {
  // F32 / BF16 products of few rows for one token: one row per workgroup.
  const bool split_k = n == 1 && w.rows < kSplitKMaxRows &&
                       (slot == kIqSlotF32 || slot == kIqSlotBf16);
  const VkPipelineObj& p =
      !split_k ? p_linear_iq_[slot]
               : (slot == kIqSlotF32 ? p_linear_f32_split_k_
                                     : p_linear_bf16_split_k_);
  const std::array<VkBuffer, 4> bufs = {weights_[w.index].buf.handle(),
                                        in.buffer, dst, iq_grid_.handle()};
  const LinearPC pc{uint32_t(w.rows), uint32_t(w.cols), in.x_first, y_first,
                    mode == backend::Output::kAdd ? 1u : 0u};
  const int64_t row_groups =
      split_k ? w.rows
              : int64_t(MatvecGroups(uint64_t(w.rows), tuning_.matvec_rows));
  const uint32_t gx =
      uint32_t(row_groups > kMaxWorkgroupsX ? kMaxWorkgroupsX : row_groups);
  const uint32_t gy =
      uint32_t((row_groups + kMaxWorkgroupsX - 1) / kMaxWorkgroupsX);
  DispatchSimple(p, bufs, std::as_bytes(std::span{&pc, 1}),
                 MatmulStamp(kIqNames[slot], w, n), gx, gy, uint32_t(n),
                 with_barrier);
}

VkBackend::Stamp VkBackend::MoeStamp(const char* kernel,
                                     const backend::Weight& w,
                                     const backend::MoeShape& shape,
                                     int64_t n) const {
  // Weight bytes read: the selected experts' slices, once per token (the
  // decode-form kernels re-read them for every token).
  const double expert_bytes =
      double(tensor_infos_[w.index].nbytes) / double(shape.experts);
  const int64_t rows = w.rows / shape.experts;
  Stamp s{};
  s.kernel = kernel;
  s.kind = ProfileKind::kMatmul;
  s.rows = rows;
  s.cols = w.cols;
  s.n = n;
  s.flops = 2.0 * double(rows) * double(w.cols) * double(shape.used * n);
  s.bytes = expert_bytes * double(shape.used * n);
  return s;
}

void VkBackend::DispatchMoe(const VkPipelineObj& p,
                            std::span<const VkBuffer> bufs, const void* pc,
                            uint32_t pc_bytes, uint32_t gx, uint32_t gy,
                            uint32_t gz, const Stamp& stamp) {
  BeginCmd();
  const VkDescriptorSet set = BindBuffers(p, bufs);
  fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
  fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(),
                               0, 1, &set, 0, nullptr);
  fns_.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          pc_bytes, pc);
  StampBegin(stamp);
  fns_.vkCmdDispatch(cmd_, gx, gy, gz);
  StampEnd();
  Barrier();
}

void VkBackend::RmsNormRows(backend::Tensor x, int64_t n, backend::Norm norm,
                            backend::Rows out) {
  const bool has_w = norm.weight.rows > 0;
  const std::array<VkBuffer, 3> bufs = {
      tensors_[x.id].buf.handle(),
      has_w ? weights_[norm.weight.index].buf.handle()
            : tensors_[x.id].buf.handle(),
      tensors_[out.tensor.id].buf.handle()};
  // rms_norm.comp writes output row t at t: bind with out.first == 0 only.
  if (out.first != 0) {
    std::fprintf(stderr, "RmsNormRows: out.first must be 0\n");
    return;
  }
  const RmsNormPC pc{0u, uint32_t(x.cols), norm.eps, has_w ? 1u : 0u};
  DispatchSimple(p_rms_norm_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("rms_norm", ProfileKind::kNorm, n, x.cols),
                 uint32_t(n), 1, 1);
  ++tensors_[out.tensor.id].version;
}

void VkBackend::DepthMix(backend::Tensor stack, int64_t blocks,
                         int64_t stack_stride, backend::Tensor cur, int64_t n,
                         const backend::Weight& query, float eps,
                         backend::Tensor out, int64_t out_stride) {
  if (blocks + 1 > kDepthMixMaxStates || query.rows > kDepthMixMaxQueries) {
    std::fprintf(stderr, "DepthMix: too many states or queries\n");
    return;
  }
  // Two passes over dim slices (depth_mix.comp): partial sums, then the
  // softmaxes and weighted sums; a decode token spans dim / 256 workgroups.
  const int64_t slices = (cur.cols + kDepthMixSlice - 1) / kDepthMixSlice;
  depth_slot_ ^= 1u;
  backend::Tensor& partials = depth_partials_[depth_slot_];
  EnsureScratch(partials, n * slices, kDepthMixValues);
  const std::array<VkBuffer, 5> bufs = {
      tensors_[stack.id].buf.handle(), tensors_[cur.id].buf.handle(),
      weights_[query.index].buf.handle(), tensors_[out.id].buf.handle(),
      tensors_[partials.id].buf.handle()};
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
                 uint32_t(slices), uint32_t(n), 1);
  ++tensors_[out.id].version;
}

void VkBackend::ShortConv(backend::Tensor x, int64_t n,
                          const backend::Weight& kernel, backend::Tensor dyn,
                          int64_t head_size, backend::Tensor state,
                          backend::Tensor residual, backend::Rows out) {
  if (kernel.cols != kShortConvTaps) {
    std::fprintf(stderr, "ShortConv: kernel must have %lld taps\n",
                 static_cast<long long>(kShortConvTaps));
    return;
  }
  const bool has_dyn = dyn.valid();
  const VkBuffer x_buf = tensors_[x.id].buf.handle();
  const std::array<VkBuffer, 6> bufs = {
      x_buf,
      weights_[kernel.index].buf.handle(),
      has_dyn ? tensors_[dyn.id].buf.handle() : x_buf,
      tensors_[state.id].buf.handle(),
      tensors_[out.tensor.id].buf.handle(),
      residual.valid() ? tensors_[residual.id].buf.handle() : x_buf};
  const int64_t branches = has_dyn ? 2 : 1;
  const float out_scale =
      1.0f / std::sqrt(float(kShortConvTaps * branches + 1));
  const ShortConvPC pc{uint32_t(x.cols),
                       uint32_t(n),
                       has_dyn ? 1u : 0u,
                       uint32_t(head_size > 0 ? head_size : x.cols),
                       uint32_t(has_dyn ? dyn.cols : 0),
                       uint32_t(out.first),
                       residual.valid() ? 1u : 0u,
                       out_scale};
  DispatchSimple(p_short_conv_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("short_conv", ProfileKind::kOther, n, x.cols),
                 uint32_t((x.cols + kShortConvThreads - 1) / kShortConvThreads),
                 1, 1);
  ++tensors_[state.id].version;
  ++tensors_[out.tensor.id].version;
}

void VkBackend::ClipQKV(backend::Tensor q, backend::Tensor r, backend::Tensor k,
                        backend::Tensor v, int64_t n,
                        const backend::Weight& q_clip,
                        const backend::Weight& r_clip,
                        const backend::ClipShape& shape, int32_t first_position,
                        backend::Tensor keys, backend::Tensor values) {
  const auto kv_fmt = tensors_[keys.id].kv_fmt;
  if (kv_fmt != tensors_[values.id].kv_fmt) {
    std::fprintf(stderr,
                 "vulkan: ClipQKV keys/values kv_fmt mismatch (%d vs %d)\n",
                 int(kv_fmt), int(tensors_[values.id].kv_fmt));
    std::abort();
  }
  const VkPipelineObj& p =
      kv_fmt == TensorRecord::KvFormat::kTurboD4
          ? p_clip_qkv_turbo_d4_
          : (kv_fmt == TensorRecord::KvFormat::kTurbo4
                 ? p_clip_qkv_turbo_
                 : (kv_fmt == TensorRecord::KvFormat::kQ8
                        ? p_clip_qkv_kv8_
                        : (kv_fmt == TensorRecord::KvFormat::kF16
                               ? p_clip_qkv_kv16_
                               : p_clip_qkv_)));
  const char* kname =
      kv_fmt == TensorRecord::KvFormat::kTurboD4
          ? "clip_qkv_turbo_d4"
          : (kv_fmt == TensorRecord::KvFormat::kTurbo4
                 ? "clip_qkv_turbo"
                 : (kv_fmt == TensorRecord::KvFormat::kQ8
                        ? "clip_qkv_kv8"
                        : (kv_fmt == TensorRecord::KvFormat::kF16
                               ? "clip_qkv_kv16"
                               : "clip_qkv")));
  const std::array<VkBuffer, 8> bufs = {
      tensors_[q.id].buf.handle(),         tensors_[r.id].buf.handle(),
      tensors_[k.id].buf.handle(),         tensors_[v.id].buf.handle(),
      weights_[q_clip.index].buf.handle(), weights_[r_clip.index].buf.handle(),
      tensors_[keys.id].buf.handle(),      tensors_[values.id].buf.handle()};
  const ClipQkvPC pc{uint32_t(shape.heads),
                     uint32_t(shape.kv_heads),
                     uint32_t(shape.n_rel),
                     uint32_t(first_position),
                     uint32_t(keys.rows),
                     shape.log_scale ? 1u : 0u,
                     shape.qk_clip,
                     shape.r_clip,
                     shape.eps,
                     shape.scale_alpha,
                     shape.scale_floor};
  const int64_t slots = 2 * shape.heads + 2 * shape.kv_heads;
  DispatchSimple(
      p, bufs, std::as_bytes(std::span{&pc, 1}),
      RowsStamp(kname, ProfileKind::kNorm, n, slots * kInklingHeadDim),
      uint32_t(slots), uint32_t(n), 1);
  ++tensors_[q.id].version;
  ++tensors_[r.id].version;
  ++tensors_[keys.id].version;
  ++tensors_[values.id].version;
}

void VkBackend::RelAttention(backend::Tensor q, backend::Tensor r,
                             backend::Tensor sinks, int64_t n,
                             backend::Tensor keys, backend::Tensor values,
                             const backend::Weight& rel_bias,
                             const backend::RelAttentionShape& shape,
                             int32_t first_position, backend::Tensor out) {
  const auto kv_fmt = tensors_[keys.id].kv_fmt;
  if (kv_fmt != tensors_[values.id].kv_fmt) {
    std::fprintf(stderr,
                 "vulkan: RelAttention keys/values kv_fmt mismatch (%d vs %d)\n",
                 int(kv_fmt), int(tensors_[values.id].kv_fmt));
    std::abort();
  }
  const bool is_d4 = kv_fmt == TensorRecord::KvFormat::kTurboD4;
  const bool is_turbo = kv_fmt == TensorRecord::KvFormat::kTurbo4 || is_d4;
  const uint32_t group = uint32_t(shape.heads / shape.kv_heads);
  const bool force_serial = ForceSerialAttn();
  OpKey rel_key{};
  rel_key.op = Op::kRelAttention;
  rel_key.layout = is_turbo
                       ? Layout::kKvTurbo4
                       : (kv_fmt == TensorRecord::KvFormat::kQ8
                              ? Layout::kKvQ8
                              : (kv_fmt == TensorRecord::KvFormat::kF16
                                     ? Layout::kKvF16
                                     : Layout::kKvF32));
  rel_key.n = n;
  rel_key.group = group;
  rel_key.n_rel = shape.n_rel;
  rel_key.head_dim = kInklingHeadDim;
  rel_key.fast_math = fast_math_;
  rel_key.force_serial_attn = force_serial;
  const Choice rel_choice =
      SelectWithDb(rel_key, facts_, tuning_, ActivePerfDb());
  LogFallbackOnce(rel_key, rel_choice);
  if (rel_choice.variant == Variant::kRelAttentionDec &&
      (is_d4 ? p_rel_attention_dec_turbo_d4_.handle()
             : (is_turbo
                    ? p_rel_attention_dec_turbo_.handle()
                    : (kv_fmt == TensorRecord::KvFormat::kQ8
                           ? p_rel_attention_dec_kv8_.handle()
                           : p_rel_attention_dec_.handle()))) != VK_NULL_HANDLE) {
    RelAttentionDecode(q, r, sinks, keys, values, rel_bias, shape,
                       first_position, out);
    return;
  }
  if (rel_choice.variant == Variant::kRelAttentionFa &&
      (is_d4 ? p_rel_attention_fa_turbo_d4_.handle()
             : (is_turbo ? p_rel_attention_fa_turbo_.handle()
                         : (kv_fmt == TensorRecord::KvFormat::kQ8
                                ? p_rel_attention_fa_kv8_.handle()
                                : p_rel_attention_fa_f16_.handle()))) !=
          VK_NULL_HANDLE) {
    DispatchRelFlashAttention(q, r, sinks, n, keys, values, rel_bias, shape,
                              first_position, out, kv_fmt);
    return;
  }
  const VkPipelineObj& p =
      is_d4 ? p_rel_attention_turbo_d4_
            : (is_turbo
                   ? p_rel_attention_turbo_
                   : (kv_fmt == TensorRecord::KvFormat::kQ8
                          ? p_rel_attention_kv8_
                          : (kv_fmt == TensorRecord::KvFormat::kF16
                                 ? p_rel_attention_kv16_
                                 : p_rel_attention_)));
  const std::array<VkBuffer, 7> bufs = {
      tensors_[q.id].buf.handle(),      tensors_[keys.id].buf.handle(),
      tensors_[values.id].buf.handle(), tensors_[out.id].buf.handle(),
      tensors_[r.id].buf.handle(),      weights_[rel_bias.index].buf.handle(),
      tensors_[sinks.id].buf.handle()};
  const RelAttentionPC pc{uint32_t(shape.heads),
                          group,
                          uint32_t(shape.kv_heads * kInklingHeadDim),
                          uint32_t(first_position),
                          shape.scale,
                          uint32_t(keys.rows),
                          uint32_t(shape.window),
                          uint32_t(shape.extent),
                          uint32_t(shape.n_rel)};
  // Keys read per query: the window, or every earlier position.
  const int64_t last = first_position + n;
  const int64_t span =
      shape.window > 0 && shape.window < last ? shape.window : last;
  const double bytes_per_elem =
      is_turbo
          ? 0.53125
          : (kv_fmt == TensorRecord::KvFormat::kQ8
                 ? 1.125
                 : (kv_fmt == TensorRecord::KvFormat::kF16 ? 2.0 : 4.0));
  Stamp stamp{};
  stamp.kernel =
      is_d4
          ? "rel_attention_turbo_d4"
          : (is_turbo
                 ? "rel_attention_turbo"
                 : (kv_fmt == TensorRecord::KvFormat::kQ8
                        ? "rel_attention_kv8"
                        : (kv_fmt == TensorRecord::KvFormat::kF16
                               ? "rel_attention_kv16"
                               : "rel_attention")));
  stamp.kind = ProfileKind::kAttention;
  stamp.rows = shape.heads;
  stamp.cols = span;
  stamp.n = n;
  stamp.flops = 4.0 * double(shape.heads * kInklingHeadDim) * double(span * n);
  stamp.bytes = double(2 * shape.kv_heads * kInklingHeadDim) * double(span) *
                bytes_per_elem;
  DispatchSimple(p, bufs, std::as_bytes(std::span{&pc, 1}), stamp,
                 uint32_t(shape.heads), uint32_t(n), 1);
  ++tensors_[out.id].version;
}

void VkBackend::DispatchTurboUnrotate(backend::Tensor out, int64_t n) {
  const std::array<VkBuffer, 1> bufs = {tensors_[out.id].buf.handle()};
  const TurboUnrotatePC pc{uint32_t(out.cols / 4)};
  DispatchSimple(p_turbo_unrotate_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("turbo_unrotate", ProfileKind::kAttention, n, out.cols),
                 uint32_t(out.cols / 128), uint32_t(n), 1);
}

void VkBackend::DispatchRelFlashAttention(
    backend::Tensor q, backend::Tensor r, backend::Tensor sinks, int64_t n,
    backend::Tensor keys, backend::Tensor values,
    const backend::Weight& rel_bias, const backend::RelAttentionShape& shape,
    int32_t first_position, backend::Tensor out,
    TensorRecord::KvFormat kv_fmt) {
  const uint32_t group = uint32_t(shape.heads / shape.kv_heads);
  static_assert(kDefaultFaRows == kFaRows);
  const uint32_t bq = tuning_.fa_rows / group;
  const bool is_q8 = kv_fmt == TensorRecord::KvFormat::kQ8;
  const bool is_d4 = kv_fmt == TensorRecord::KvFormat::kTurboD4;
  const bool is_turbo = kv_fmt == TensorRecord::KvFormat::kTurbo4 || is_d4;
  const VkPipelineObj& p =
      is_d4 ? p_rel_attention_fa_turbo_d4_
            : (is_turbo ? p_rel_attention_fa_turbo_
                        : (is_q8 ? p_rel_attention_fa_kv8_
                                 : p_rel_attention_fa_f16_));
  const std::array<VkBuffer, 7> bufs = {
      tensors_[q.id].buf.handle(),      tensors_[keys.id].buf.handle(),
      tensors_[values.id].buf.handle(), tensors_[out.id].buf.handle(),
      tensors_[r.id].buf.handle(),      weights_[rel_bias.index].buf.handle(),
      tensors_[sinks.id].buf.handle()};
  const RelAttentionFaPC pc{uint32_t(shape.heads),
                            group,
                            uint32_t(shape.kv_heads * kInklingHeadDim),
                            uint32_t(first_position),
                            uint32_t(n),
                            shape.scale,
                            uint32_t(keys.rows),
                            uint32_t(shape.window),
                            uint32_t(shape.extent)};
  const int64_t last = first_position + n;
  const int64_t span =
      shape.window > 0 && shape.window < last ? shape.window : last;
  Stamp stamp{};
  stamp.kernel = is_d4 ? "rel_attention_fa_turbo_d4"
                       : (is_turbo ? "rel_attention_fa_turbo"
                                   : (is_q8 ? "rel_attention_fa_kv8"
                                            : "rel_attention_fa_f16"));
  stamp.kind = ProfileKind::kAttention;
  stamp.rows = shape.heads;
  stamp.cols = span;
  stamp.n = n;
  stamp.flops = 4.0 * double(shape.heads * kInklingHeadDim) * double(span * n);
  stamp.bytes = double(2 * shape.kv_heads * kInklingHeadDim) * double(span) *
                (is_turbo ? 0.53125 : (is_q8 ? 1.125 : 2.0));
  DispatchSimple(p, bufs, std::as_bytes(std::span{&pc, 1}), stamp,
                 uint32_t(shape.kv_heads), uint32_t((n + bq - 1) / bq), 1);
  if (is_turbo) DispatchTurboUnrotate(out, n);
  ++tensors_[out.id].version;
}

void VkBackend::RelAttentionDecode(backend::Tensor q, backend::Tensor r,
                                   backend::Tensor sinks, backend::Tensor keys,
                                   backend::Tensor values,
                                   const backend::Weight& rel_bias,
                                   const backend::RelAttentionShape& shape,
                                   int32_t first_position,
                                   backend::Tensor out) {
  const auto kv_fmt = tensors_[keys.id].kv_fmt;
  if (kv_fmt != tensors_[values.id].kv_fmt) {
    std::fprintf(
        stderr,
        "vulkan: RelAttentionDecode keys/values kv_fmt mismatch (%d vs %d)\n",
        int(kv_fmt), int(tensors_[values.id].kv_fmt));
    std::abort();
  }
  const bool is_q8 = kv_fmt == TensorRecord::KvFormat::kQ8;
  const bool is_d4 = kv_fmt == TensorRecord::KvFormat::kTurboD4;
  const bool is_turbo = kv_fmt == TensorRecord::KvFormat::kTurbo4 || is_d4;
  const int64_t last = int64_t(first_position) + 1;
  const int64_t span =
      shape.window > 0 && shape.window < last ? shape.window : last;
  const uint32_t splits = DecodeSplits(span, shape.kv_heads, kRelDecMinSlice,
                                       int64_t(tuning_.dec_slice));
  const uint32_t head4 = uint32_t(kInklingHeadDim / 4);
  EnsureAttnScratch(VkDeviceSize(shape.heads) * splits * (head4 + 1u) * 16u);
  const std::array<VkBuffer, 7> bufs = {
      tensors_[q.id].buf.handle(),      tensors_[keys.id].buf.handle(),
      tensors_[values.id].buf.handle(), attn_scratch_.handle(),
      tensors_[r.id].buf.handle(),      weights_[rel_bias.index].buf.handle(),
      tensors_[sinks.id].buf.handle()};
  const RelAttentionDecPC pc{uint32_t(shape.heads),
                             uint32_t(shape.heads / shape.kv_heads),
                             uint32_t(shape.kv_heads * kInklingHeadDim),
                             uint32_t(first_position),
                             splits,
                             shape.scale,
                             uint32_t(keys.rows),
                             uint32_t(shape.window),
                             uint32_t(shape.extent)};
  Stamp stamp{};
  stamp.kernel = is_d4 ? "rel_attention_dec_turbo_d4"
                       : (is_turbo ? "rel_attention_dec_turbo"
                                   : (is_q8 ? "rel_attention_dec_kv8"
                                            : "rel_attention_dec"));
  stamp.kind = ProfileKind::kAttention;
  stamp.rows = shape.heads;
  stamp.cols = span;
  stamp.n = 1;
  stamp.flops = 4.0 * double(shape.heads * kInklingHeadDim) * double(span);
  stamp.bytes = double(2 * shape.kv_heads * kInklingHeadDim) * double(span) *
                (is_turbo ? 0.53125 : (is_q8 ? 1.125 : 2.0));
  const VkPipelineObj& p_dec =
      is_d4 ? p_rel_attention_dec_turbo_d4_
            : (is_turbo ? p_rel_attention_dec_turbo_
                        : (is_q8 ? p_rel_attention_dec_kv8_
                                 : p_rel_attention_dec_));
  // One workgroup per KV head and key slice.
  DispatchSimple(p_dec, bufs, std::as_bytes(std::span{&pc, 1}), stamp,
                 uint32_t(shape.kv_heads), splits, 1);
  const std::array<VkBuffer, 2> red_bufs = {attn_scratch_.handle(),
                                            tensors_[out.id].buf.handle()};
  const AttentionReducePC rpc{uint32_t(shape.heads), uint32_t(kInklingHeadDim),
                              splits};
  DispatchSimple(p_attention_reduce_sink_, red_bufs,
                 std::as_bytes(std::span{&rpc, 1}),
                 RowsStamp("attention_reduce", ProfileKind::kAttention, 1,
                           int64_t(splits) * shape.heads * kInklingHeadDim),
                 uint32_t(shape.heads), 1, 1);
  if (is_turbo) DispatchTurboUnrotate(out, 1);
  ++tensors_[out.id].version;
}

void VkBackend::LoopControl(backend::Rows x, backend::Rows m, int64_t n,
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
    for (uint64_t i = 0; i < jobs.size; ++i)
      LoopControlMany(jobs.Sub(i, 1), n, eps);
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
        x_buf,    m_buf,
        gate_buf, w[0][1],
        w[1][1],  w[2][1],
        w[0][2],  w[1][2],
        w[2][2],  tensors_[first.out.tensor.id].buf.handle()};
    DispatchSimple(bf16 ? p_loop_ctrl_apply_bf16_ : p_loop_ctrl_apply_, bufs,
                   pc_bytes,
                   RowsStamp(bf16 ? "loop_ctrl_apply_bf16" : "loop_ctrl_apply",
                             ProfileKind::kOther, n * count, dim),
                   uint32_t((dim + kLoopCtrlColumns - 1) / kLoopCtrlColumns),
                   uint32_t(n), count);
    ++tensors_[first.out.tensor.id].version;
  }
}

VkBuffer VkBackend::Bf16Copy(const backend::Weight& w) {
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

void VkBackend::CopyRows(backend::Tensor src, int64_t n, backend::Rows dst) {
  CopyRowRange({src, 0}, n, dst);
}

void VkBackend::CopyRowRange(backend::Rows src, int64_t n, backend::Rows dst) {
  const VkDeviceSize bytes = VkDeviceSize(n * src.tensor.cols) * sizeof(float);
  const VkDeviceSize from =
      VkDeviceSize(src.first * src.tensor.cols) * sizeof(float);
  const VkDeviceSize to =
      VkDeviceSize(dst.first * dst.tensor.cols) * sizeof(float);
  BeginCmd();
  // compute writes -> transfer read, then transfer write -> later reads.
  TransferBarrier();
  const VkBufferCopy region{from, to, bytes};
  fns_.vkCmdCopyBuffer(cmd_, tensors_[src.tensor.id].buf.handle(),
                       tensors_[dst.tensor.id].buf.handle(), 1, &region);
  TransferBarrier();
  ++tensors_[dst.tensor.id].version;
}

void VkBackend::Copy2D(backend::Tensor src, int64_t src_stride,
                       int64_t src_offset, backend::Tensor dst,
                       int64_t dst_stride, int64_t dst_offset, int64_t rows,
                       int64_t cols) {
  const int64_t total = rows * cols;
  if (total <= 0) return;
  const std::array<VkBuffer, 2> bufs = {tensors_[src.id].buf.handle(),
                                        tensors_[dst.id].buf.handle()};
  const Copy2DPC pc{uint32_t(src_stride), uint32_t(src_offset),
                    uint32_t(dst_stride), uint32_t(dst_offset),
                    uint32_t(rows),       uint32_t(cols)};
  DispatchSimple(p_copy_2d_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("copy_2d", ProfileKind::kOther, rows, cols),
                 uint32_t((total + kRowThreads - 1) / kRowThreads), 1, 1);
  ++tensors_[dst.id].version;
}

void VkBackend::WriteKv(backend::Tensor k, backend::Tensor v, int64_t n,
                        int64_t head_dim, int32_t first_position,
                        backend::Tensor keys, backend::Tensor values) {
  if (n <= 0) return;
  const TensorRecord::KvFormat kv_fmt = tensors_[keys.id].kv_fmt;
  if (kv_fmt == TensorRecord::KvFormat::kF32) {
    CopyRows(k, n, {keys, first_position});
    CopyRows(v, n, {values, first_position});
    return;
  }
  const VkPipelineObj& p =
      kv_fmt == TensorRecord::KvFormat::kQ8 ? p_write_kv_8_ : p_write_kv_16_;
  const char* name =
      kv_fmt == TensorRecord::KvFormat::kQ8 ? "write_kv_8" : "write_kv_16";
  const uint32_t kv_heads = uint32_t(keys.cols / head_dim);
  const std::array<VkBuffer, 4> bufs = {
      tensors_[k.id].buf.handle(), tensors_[v.id].buf.handle(),
      tensors_[keys.id].buf.handle(), tensors_[values.id].buf.handle()};
  const WriteKvPC pc{kv_heads, uint32_t(head_dim), uint32_t(first_position)};
  DispatchSimple(p, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp(name, ProfileKind::kOther, n, 2 * keys.cols),
                 2u * kv_heads, uint32_t(n), 1);
  ++tensors_[keys.id].version;
  ++tensors_[values.id].version;
}

void VkBackend::Softcap(backend::Tensor x, int64_t count, float cap) {
  if (cap <= 0.0f) return;
  const std::array<VkBuffer, 1> bufs = {tensors_[x.id].buf.handle()};
  const SoftcapPC pc{0u, uint32_t(count), cap};
  DispatchSimple(p_softcap_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("softcap", ProfileKind::kOther, 1, count),
                 uint32_t((count + kRowThreads - 1) / kRowThreads), 1, 1);
  ++tensors_[x.id].version;
}

void VkBackend::Clamp(backend::Tensor x, int64_t count, float lo, float hi) {
  const std::array<VkBuffer, 1> bufs = {tensors_[x.id].buf.handle()};
  const ClampPC pc{uint32_t(count), lo, hi};
  DispatchSimple(p_clamp_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("clamp", ProfileKind::kOther, 1, count),
                 uint32_t((count + kRowThreads - 1) / kRowThreads), 1, 1);
  ++tensors_[x.id].version;
}

void VkBackend::ElemBinary(backend::Tensor a, int64_t a_offset,
                           backend::Tensor b, int64_t b_offset, int64_t count,
                           uint32_t op, float scale_a, float scale_b,
                           int64_t b_wrap) {
  if (count <= 0) return;
  const std::array<VkBuffer, 2> bufs = {tensors_[a.id].buf.handle(),
                                        tensors_[b.id].buf.handle()};
  const ElemBinaryPC pc{uint32_t(a_offset), uint32_t(b_offset), uint32_t(count),
                        op,                 scale_a,            scale_b,
                        uint32_t(b_wrap)};
  DispatchSimple(p_elem_binary_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("elem_binary", ProfileKind::kOther, 1, count),
                 uint32_t((count + kRowThreads - 1) / kRowThreads), 1, 1);
  ++tensors_[a.id].version;
}

void VkBackend::MoeFfn(
    backend::Tensor x, int64_t n, backend::Norm norm,
    const backend::Weight& router, const backend::Weight& probs_bias,
    const backend::Weight& gate_up, const backend::Weight& gate_up_scale,
    const backend::Weight& down, const backend::Weight& down_scale,
    const backend::MoeShape& shape, backend::Output mode, backend::Rows out) {
  const int gate_slot = IqSlot(gate_up.type);
  const int down_slot = IqSlot(down.type);
  const int gate_kq = MoeKQuantSlot(gate_up.type);
  const int down_kq = MoeKQuantSlot(down.type);
  if ((gate_slot < 0 && gate_kq < 0) || (down_slot < 0 && down_kq < 0) ||
      shape.experts > kMaxMoeExperts ||
      gate_up.rows != shape.experts * 2 * shape.ff || down.cols != shape.ff) {
    std::fprintf(stderr, "MoeFfn: unsupported expert types or shapes\n");
    return;
  }
  const bool use_kq = (gate_slot < 0 || down_slot < 0);
  const int64_t used = shape.used;
  EnsureScratch(moe_logits_, n, shape.experts);
  EnsureScratch(moe_ids_, n, used);
  EnsureScratch(moe_weights_, n, used);
  EnsureScratch(moe_h_, n * used, shape.ff);

  // 1. Router logits from the normed input (F32 matvec).
  const InputBinding in = PrepareInput(x.id, 0, n, norm);
  DispatchLinear(router, in, n, backend::Output::kOverwrite, {moe_logits_, 0},
                 true);

  // 2. Top-k selection and weights.
  const VkBuffer logits_buf = tensors_[moe_logits_.id].buf.handle();
  const bool has_bias = probs_bias.rows != 0;
  {
    const std::array<VkBuffer, 4> bufs = {
        logits_buf,
        has_bias ? weights_[probs_bias.index].buf.handle() : logits_buf,
        tensors_[moe_ids_.id].buf.handle(),
        tensors_[moe_weights_.id].buf.handle()};
    BeginCmd();
    const VkDescriptorSet set = BindBuffers(p_moe_route_, bufs);
    fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                           p_moe_route_.handle());
    fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 p_moe_route_.layout(), 0, 1, &set, 0, nullptr);
    MoeRoutePC pc{uint32_t(shape.experts), uint32_t(used),
                  has_bias ? 1u : 0u, shape.weights_scale};
    if (moe_debug_hook_ != nullptr && moe_debug_hook_->mask.size == 8) {
      for (int w = 0; w < 8; ++w) pc.mask[w] = moe_debug_hook_->mask[uint64_t(w)];
    }
    fns_.vkCmdPushConstants(cmd_, p_moe_route_.layout(),
                            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    Stamp stamp{};
    stamp.kernel = "moe_route";
    StampBegin(stamp);
    fns_.vkCmdDispatch(cmd_, uint32_t(n), 1, 1);
    StampEnd();
    Barrier();
    if (moe_debug_hook_ != nullptr && moe_debug_hook_->out_count != nullptr) {
      const uint64_t row_ids = uint64_t(used) * sizeof(uint32_t);
      const uint64_t row_wts = uint64_t(used) * sizeof(float);
      std::vector<uint8_t> raw_ids(row_ids);
      std::vector<uint8_t> raw_wts(row_wts);
      const uint64_t off_ids = uint64_t(n - 1) * row_ids;
      const uint64_t off_wts = uint64_t(n - 1) * row_wts;
      if (ReadBytesAt(moe_ids_, off_ids, {raw_ids.data(), raw_ids.size()}) &&
          ReadBytesAt(moe_weights_, off_wts,
                      {raw_wts.data(), raw_wts.size()})) {
        const uint64_t cap_ids = moe_debug_hook_->out_ids.size;
        const uint64_t cap_wts = moe_debug_hook_->out_weights.size;
        uint64_t count = uint64_t(used);
        if (cap_ids < count) count = cap_ids;
        if (cap_wts < count) count = cap_wts;
        for (uint64_t s = 0; s < count; ++s) {
          moe_debug_hook_->out_ids[s] =
              int32_t(LoadLe<uint32_t>(raw_ids.data() + s * 4u));
          moe_debug_hook_->out_weights[s] =
              BitCast<float>(LoadLe<uint32_t>(raw_wts.data() + s * 4u));
        }
        *moe_debug_hook_->out_count = int32_t(count);
      }
    }
  }

  // 3. Selected experts' gate_up rows + situ -> moe_h_.
  const VkBuffer ids_buf = tensors_[moe_ids_.id].buf.handle();
  const VkBuffer wts_buf = tensors_[moe_weights_.id].buf.handle();
  const VkBuffer h_buf = tensors_[moe_h_.id].buf.handle();
  const auto scale_buf = [&](const backend::Weight& s) {
    return s.rows != 0 ? weights_[s.index].buf.handle() : wts_buf;
  };
  OpKey moe_key{};
  moe_key.op = Op::kMoeExperts;
  moe_key.ggml_type = gate_up.type;
  moe_key.ggml_type2 = down.type;
  moe_key.layout = Layout::kFusedGateUp;
  moe_key.rows = shape.ff;
  moe_key.cols = gate_up.cols;
  moe_key.n = n;
  moe_key.experts = shape.experts;
  moe_key.used = used;
  moe_key.fast_math = fast_math_;
  const Choice moe_choice =
      SelectWithDb(moe_key, facts_, tuning_, ActivePerfDb());
  LogFallbackOnce(moe_key, moe_choice);
  if (!use_kq && (moe_choice.variant == Variant::kMoeMmF16 ||
                  moe_choice.variant == Variant::kMoeMmF32)) {
    MoePrompt(in, n, gate_up, gate_up_scale, down, down_scale, shape, mode, out,
              gate_slot, down_slot);
    ++tensors_[moe_h_.id].version;
    ++tensors_[out.tensor.id].version;
    return;
  }
  if (!use_kq && moe_choice.variant == Variant::kMoeDecDp4a &&
      UseMoeDec(gate_slot, down_slot, gate_up.cols, shape.ff, used)) {
    MoeDecode(in, n, gate_up, gate_up_scale, down, down_scale, shape, mode, out,
              gate_slot, down_slot);
    ++tensors_[moe_h_.id].version;
    ++tensors_[out.tensor.id].version;
    return;
  }
  {
    const std::array<VkBuffer, 7> bufs = {weights_[gate_up.index].buf.handle(),
                                          in.buffer,
                                          h_buf,
                                          iq_grid_.handle(),
                                          ids_buf,
                                          wts_buf,
                                          scale_buf(gate_up_scale)};
    const MoePC pc{uint32_t(shape.ff),
                   uint32_t(gate_up.cols),
                   uint32_t(used),
                   gate_up_scale.rows != 0 ? 1u : 0u,
                   in.x_first,
                   0u,
                   0u,
                   shape.situ_beta,
                   shape.situ_linear_beta};
    const VkPipelineObj& gate_pipe =
        gate_slot >= 0 ? p_moe_gate_up_[size_t(gate_slot)]
                       : p_moe_kquant_gate_up_[size_t(gate_kq)];
    DispatchMoe(gate_pipe, bufs, &pc, sizeof(pc),
                uint32_t(MatvecGroups(uint64_t(shape.ff), tuning_.matvec_rows)),
                uint32_t(used), uint32_t(n),
                MoeStamp("moe_gate_up", gate_up, shape, n));
  }

  // 4. Selected experts' down rows, weighted sum -> out.
  const int64_t rows = down.rows / shape.experts;
  {
    const std::array<VkBuffer, 7> bufs = {weights_[down.index].buf.handle(),
                                          h_buf,
                                          tensors_[out.tensor.id].buf.handle(),
                                          iq_grid_.handle(),
                                          ids_buf,
                                          wts_buf,
                                          scale_buf(down_scale)};
    const MoePC pc{uint32_t(rows),
                   uint32_t(shape.ff),
                   uint32_t(used),
                   down_scale.rows != 0 ? 1u : 0u,
                   0u,
                   uint32_t(out.first),
                   mode == backend::Output::kAdd ? 1u : 0u,
                   0.0f,
                   0.0f};
    const VkPipelineObj& down_pipe =
        down_slot >= 0 ? p_moe_down_[size_t(down_slot)]
                       : p_moe_kquant_down_[size_t(down_kq)];
    DispatchMoe(down_pipe, bufs, &pc, sizeof(pc),
                uint32_t(MatvecGroups(uint64_t(rows), tuning_.matvec_rows)), 1,
                uint32_t(n), MoeStamp("moe_down", down, shape, n));
  }
  ++tensors_[moe_h_.id].version;
  ++tensors_[out.tensor.id].version;
}

bool VkBackend::UseMoeDec(int gate_slot, int down_slot, int64_t cols,
                          int64_t ff, int64_t used) const {
  // moe_dec.comp's LDS activation copies (kActWords): 9 words per 32 values.
  constexpr int64_t kGateActWords = 2304, kDownActWords = 4608;
  return fast_math_ && has_int_dot_ && cols % 32 == 0 && ff % 32 == 0 &&
         cols / 32 * 9 <= kGateActWords &&
         used * ff / 32 * 9 <= kDownActWords &&
         p_moe_dec_gate_up_[size_t(gate_slot)].handle() != VK_NULL_HANDLE &&
         p_moe_dec_down_[size_t(down_slot)].handle() != VK_NULL_HANDLE;
}

void VkBackend::MoeDecode(const InputBinding& in, int64_t n,
                          const backend::Weight& gate_up,
                          const backend::Weight& gate_up_scale,
                          const backend::Weight& down,
                          const backend::Weight& down_scale,
                          const backend::MoeShape& shape, backend::Output mode,
                          backend::Rows out, int gate_slot, int down_slot) {
  const int64_t used = shape.used;
  const int64_t rows = down.rows / shape.experts;
  const VkBuffer ids_buf = tensors_[moe_ids_.id].buf.handle();
  const VkBuffer wts_buf = tensors_[moe_weights_.id].buf.handle();
  const VkBuffer h_buf = tensors_[moe_h_.id].buf.handle();
  const auto scale_buf = [&](const backend::Weight& s) {
    return s.rows != 0 ? weights_[s.index].buf.handle() : wts_buf;
  };
  // X and H go through the one Q8_1 scratch buffer in turn; size it for the
  // larger (H: used rows of ff per token) first so it is not reallocated
  // between the two stages.
  constexpr int64_t kQ8BlockBytes = 9 * sizeof(uint32_t);  // per 32 values
  EnsureQ8Scratch(VkDeviceSize(std::max(n * gate_up.cols, n * used * shape.ff) /
                               32 * kQ8BlockBytes));
  constexpr uint32_t kGateRowsPerGroup = 32;  // moe_dec.comp: 8 waves x 4
  constexpr uint32_t kDownRowsPerGroup = 8;   // moe_dec.comp: 32 / 4 lanes
  {
    const VkBuffer xq = QuantizeInputQ8(in, gate_up.cols, n);
    const std::array<VkBuffer, 7> bufs = {weights_[gate_up.index].buf.handle(),
                                          xq,
                                          h_buf,
                                          iq_grid_.handle(),
                                          ids_buf,
                                          wts_buf,
                                          scale_buf(gate_up_scale)};
    const MoePC pc{uint32_t(shape.ff),
                   uint32_t(gate_up.cols),
                   uint32_t(used),
                   gate_up_scale.rows != 0 ? 1u : 0u,
                   0u,
                   0u,
                   0u,
                   shape.situ_beta,
                   shape.situ_linear_beta};
    DispatchMoe(
        p_moe_dec_gate_up_[size_t(gate_slot)], bufs, &pc, sizeof(pc),
        uint32_t((shape.ff + kGateRowsPerGroup - 1) / kGateRowsPerGroup),
        uint32_t(used), uint32_t(n),
        MoeStamp("moe_gate_up_dp4a", gate_up, shape, n));
  }
  {
    const VkBuffer hq =
        QuantizeInputQ8(InputBinding{h_buf, 0u}, shape.ff, n * used);
    const std::array<VkBuffer, 7> bufs = {weights_[down.index].buf.handle(),
                                          hq,
                                          tensors_[out.tensor.id].buf.handle(),
                                          iq_grid_.handle(),
                                          ids_buf,
                                          wts_buf,
                                          scale_buf(down_scale)};
    const MoePC pc{uint32_t(rows),
                   uint32_t(shape.ff),
                   uint32_t(used),
                   down_scale.rows != 0 ? 1u : 0u,
                   0u,
                   uint32_t(out.first),
                   mode == backend::Output::kAdd ? 1u : 0u,
                   0.0f,
                   0.0f};
    DispatchMoe(p_moe_dec_down_[size_t(down_slot)], bufs, &pc, sizeof(pc),
                uint32_t((rows + kDownRowsPerGroup - 1) / kDownRowsPerGroup), 1,
                uint32_t(n), MoeStamp("moe_down_dp4a", down, shape, n));
  }
}

void VkBackend::MoePrompt(const InputBinding& in, int64_t n,
                          const backend::Weight& gate_up,
                          const backend::Weight& gate_up_scale,
                          const backend::Weight& down,
                          const backend::Weight& down_scale,
                          const backend::MoeShape& shape, backend::Output mode,
                          backend::Rows out, int gate_slot, int down_slot) {
  const int64_t used = shape.used;
  const int64_t entries = n * used;
  const int64_t rows = down.rows / shape.experts;
  EnsureScratch(moe_offsets_, 1, 2 * (shape.experts + 1));
  EnsureScratch(moe_order_, 1, entries);
  EnsureScratch(moe_d_, entries, rows);
  const VkBuffer ids_buf = tensors_[moe_ids_.id].buf.handle();
  const VkBuffer wts_buf = tensors_[moe_weights_.id].buf.handle();
  const VkBuffer h_buf = tensors_[moe_h_.id].buf.handle();
  const VkBuffer d_buf = tensors_[moe_d_.id].buf.handle();
  const VkBuffer offsets_buf = tensors_[moe_offsets_.id].buf.handle();
  const VkBuffer order_buf = tensors_[moe_order_.id].buf.handle();
  const auto scale_buf = [&](const backend::Weight& s) {
    return s.rows != 0 ? weights_[s.index].buf.handle() : wts_buf;
  };
  // Upper bound of the tiles: every expert's last tile may be partial.
  const uint32_t tiles = uint32_t(
      (entries + kMoeTileEntries - 1) / kMoeTileEntries + shape.experts);
  {
    const std::array<VkBuffer, 3> bufs = {ids_buf, offsets_buf, order_buf};
    const MoeSortPC pc{uint32_t(entries), uint32_t(shape.experts)};
    Stamp stamp{};
    stamp.kernel = "moe_sort";
    DispatchSimple(p_moe_sort_, bufs, std::as_bytes(std::span{&pc, 1}), stamp,
                   1, 1, 1);
  }
  const bool use_fp16 = fast_math_ && has_fp16_;
  {
    const std::array<VkBuffer, 7> bufs = {weights_[gate_up.index].buf.handle(),
                                          in.buffer,
                                          h_buf,
                                          iq_grid_.handle(),
                                          order_buf,
                                          offsets_buf,
                                          scale_buf(gate_up_scale)};
    const MoeMmPC pc{uint32_t(shape.ff), uint32_t(gate_up.cols),
                     uint32_t(used),     gate_up_scale.rows != 0 ? 1u : 0u,
                     in.x_first,         uint32_t(shape.experts),
                     shape.situ_beta,    shape.situ_linear_beta};
    const VkPipelineObj& p = use_fp16 ? p_moe_mm_gate_up_f16_[size_t(gate_slot)]
                                      : p_moe_mm_gate_up_[size_t(gate_slot)];
    const char* name = use_fp16 ? "moe_mm_gate_up_f16" : "moe_mm_gate_up";
    DispatchSimple(
        p, bufs, std::as_bytes(std::span{&pc, 1}),
        MoeStamp(name, gate_up, shape, n),
        uint32_t((shape.ff + kMoeTileRows / 2 - 1) / (kMoeTileRows / 2)), tiles,
        1);
  }
  {
    const std::array<VkBuffer, 7> bufs = {weights_[down.index].buf.handle(),
                                          h_buf,
                                          d_buf,
                                          iq_grid_.handle(),
                                          order_buf,
                                          offsets_buf,
                                          wts_buf};
    const MoeMmPC pc{uint32_t(rows),
                     uint32_t(shape.ff),
                     uint32_t(used),
                     0u,
                     0u,
                     uint32_t(shape.experts),
                     0.0f,
                     0.0f};
    const VkPipelineObj& p = use_fp16 ? p_moe_mm_down_f16_[size_t(down_slot)]
                                      : p_moe_mm_down_[size_t(down_slot)];
    const char* name = use_fp16 ? "moe_mm_down_f16" : "moe_mm_down";
    DispatchSimple(p, bufs, std::as_bytes(std::span{&pc, 1}),
                   MoeStamp(name, down, shape, n),
                   uint32_t((rows + kMoeTileRows - 1) / kMoeTileRows), tiles,
                   1);
  }
  {
    const std::array<VkBuffer, 5> bufs = {
        d_buf, tensors_[out.tensor.id].buf.handle(), ids_buf, wts_buf,
        scale_buf(down_scale)};
    const MoeCombinePC pc{uint32_t(rows), uint32_t(used),
                          down_scale.rows != 0 ? 1u : 0u, uint32_t(out.first),
                          mode == backend::Output::kAdd ? 1u : 0u};
    DispatchSimple(
        p_moe_combine_, bufs, std::as_bytes(std::span{&pc, 1}),
        RowsStamp("moe_combine", ProfileKind::kOther, n, rows),
        uint32_t((rows + kMoeCombineThreads - 1) / kMoeCombineThreads),
        uint32_t(n), 1);
  }
  ++tensors_[moe_d_.id].version;
}

void VkBackend::Linear(const backend::Weight& w, backend::Rows x, int64_t n,
                       backend::Norm norm, backend::Output mode,
                       backend::Rows y) {
  step_rows_ = std::max(step_rows_, n);
  if (UsesQ8Input(w, n)) {
    // DP4A matvec (n < 4) and int8 MMQ GEMM (n >= 4) both read Q8_1.
    const VkBuffer q8_buf = PrepareInputQ8(x.tensor.id, x.first, n, norm);
    DispatchLinear(w, {q8_buf, 0u}, n, mode, y, true, q8_buf);
    return;
  }
  const InputBinding in = PrepareInput(x.tensor.id, x.first, n, norm);
  DispatchLinear(w, in, n, mode, y, true);
}

bool VkBackend::UsesQ8Input(const backend::Weight& w, int64_t n) const {
  // Q8_0 reads Q8_1 only in its prompt GEMM: its matvec takes floats.
  if (w.type == kGgmlQ8_0) return UseMmq(w, n);
  return has_int_dot_ && (w.cols % 256 == 0) &&
         (w.type == kGgmlQ4K || w.type == kGgmlQ5K || w.type == kGgmlQ6K);
}

void VkBackend::LinearMany(Span<const backend::Weight> weights, backend::Rows x,
                           int64_t n, backend::Norm norm,
                           Span<const backend::Rows> outputs) {
  step_rows_ = std::max(step_rows_, n);
  // Every input form is prepared first (one barrier after them),
  // then the products, which only read them and write separate outputs, are
  // recorded back to back with one barrier at the end. Preparing a form
  // between products would make its barrier wait for the products before it
  // (Qwen3.5: the float norm for alpha/beta waited for qkv and z).
  bool any_q8 = false;
  bool any_float = false;
  for (uint64_t i = 0; i < weights.size; ++i) {
    (UsesQ8Input(weights[i], n) ? any_q8 : any_float) = true;
  }
  // The two forms only read x, so one barrier after both suffices.
  const VkBuffer q8_buf =
      any_q8 ? PrepareInputQ8(x.tensor.id, x.first, n, norm, !any_float)
             : VK_NULL_HANDLE;
  std::optional<InputBinding> in;
  if (any_float) {
    in = PrepareInput(x.tensor.id, x.first, n, norm, false);
    Barrier();
  }
  for (uint64_t i = 0; i < weights.size; ++i) {
    const backend::Weight& w = weights[i];
    if (UsesQ8Input(w, n)) {
      DispatchLinear(w, {q8_buf, 0u}, n, backend::Output::kOverwrite,
                     outputs[i], false, q8_buf);
    } else {
      DispatchLinear(w, *in, n, backend::Output::kOverwrite, outputs[i], false);
    }
  }
  Barrier();
}

void VkBackend::GateUp(const backend::Weight& gate, const backend::Weight& up,
                       backend::Tensor x, int64_t n, backend::Norm norm,
                       backend::Tensor out) {
  // The fused decode kernels (gate_up_q4k[_dp4a]) read Q4_K only; every other
  // type, and prefill, takes the two-GEMM path, which handles all types.
  OpKey gu_key{};
  gu_key.op = Op::kGateUp;
  gu_key.ggml_type = gate.type;
  gu_key.ggml_type2 = up.type;
  gu_key.rows = gate.rows;
  gu_key.cols = gate.cols;
  gu_key.n = n;
  gu_key.fast_math = fast_math_;
  gu_key.has_q8_input = UseMmq(gate, n) && UseMmq(up, n);
  const Choice gu_choice =
      SelectWithDb(gu_key, facts_, tuning_, ActivePerfDb());
  LogFallbackOnce(gu_key, gu_choice);
  const bool fused_q4k = gu_choice.variant == Variant::kGateUpDp4a ||
                         gu_choice.variant == Variant::kGateUpF32;
  if (!fused_q4k) {
    const VkDeviceSize bytes = VkDeviceSize(n * gate.rows) * sizeof(float);
    EnsureGateScratch(bytes);
    // One Q8_1 quantization feeds both MMQ GEMMs when DP4A applies to both
    // (a mixed pair takes the float input for both).
    const VkBuffer q8_buf = UseMmq(gate, n) && UseMmq(up, n)
                                ? PrepareInputQ8(x.id, 0, n, norm)
                                : VK_NULL_HANDLE;
    const InputBinding in = (q8_buf != VK_NULL_HANDLE)
                                ? InputBinding{q8_buf, 0u}
                                : PrepareInput(x.id, 0, n, norm);
    // DispatchLinear routes every weight type (K-quants at n >= 4 to the same
    // DispatchMulMm as before; F32, BF16, IQ and Q8_0 to their own kernels).
    DispatchLinear(gate, in, n, backend::Output::kOverwrite, {out, 0}, false,
                   q8_buf, gate_scratch_.handle());
    DispatchLinear(up, in, n, backend::Output::kOverwrite, {out, 0}, true,
                   q8_buf);
    BeginCmd();
    const std::array<VkBuffer, 2> bufs = {gate_scratch_.handle(),
                                          tensors_[out.id].buf.handle()};
    const VkDescriptorSet set = BindBuffers(p_silu_mul_, bufs);
    fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                           p_silu_mul_.handle());
    fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 p_silu_mul_.layout(), 0, 1, &set, 0, nullptr);
    const uint32_t count4 = uint32_t((n * gate.rows) / 4);
    const SiluMulPC pc{count4};
    fns_.vkCmdPushConstants(cmd_, p_silu_mul_.layout(),
                            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    StampBegin(RowsStamp("silu_mul", ProfileKind::kOther, n, gate.rows));
    fns_.vkCmdDispatch(cmd_, (count4 + 255u) / 256u, 1, 1);
    StampEnd();
    Barrier();
    ++tensors_[out.id].version;
    return;
  }
  const bool use_dp4a = has_int_dot_ && (gate.cols % 256 == 0);
  const VkBuffer x_buf = use_dp4a ? PrepareInputQ8(x.id, 0, n, norm)
                                  : PrepareInput(x.id, 0, n, norm).buffer;
  const VkPipelineObj& p = use_dp4a ? p_gate_up_q4k_dp4a_ : p_gate_up_q4k_;
  // The DP4A kernel also writes the Q8_1 form of out for the down projection
  // (q8_shadow_), counting finished workgroups per block in gate_up_count_.
  constexpr int64_t kQ8Block = 32;
  const bool writes_q8_ok = use_dp4a && gate.rows % kQ8Block == 0;
  bool q8_ready = false;
  VkBuffer count_buf = VK_NULL_HANDLE;
  if (use_dp4a) {
    q8_ready = EnsureQ8Shadow(VkDeviceSize(n * (gate.rows / kQ8Block) * 9) *
                              sizeof(uint32_t));
    count_buf = GateUpCounters(n * (gate.rows / kQ8Block));
  }
  const bool writes_q8 = writes_q8_ok && q8_ready;
  BeginCmd();
  const VkBuffer w_gate = weights_[gate.index].buf.handle();
  const VkBuffer w_up = weights_[up.index].buf.handle();
  const VkBuffer out_buf = tensors_[out.id].buf.handle();
  const VkDescriptorSet set =
      use_dp4a ? BindBuffers(
                     p, std::array<VkBuffer, 6>{w_gate, w_up, x_buf, out_buf,
                                                q8_shadow_.handle(), count_buf})
               : BindBuffers(
                     p, std::array<VkBuffer, 4>{w_gate, w_up, x_buf, out_buf});
  fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
  fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(),
                               0, 1, &set, 0, nullptr);
  const GateUpPC pc{uint32_t(gate.rows), uint32_t(gate.cols)};
  fns_.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(pc), &pc);
  StampBegin(SumStamps(
      MatmulStamp(use_dp4a ? "gate_up_q4k_dp4a" : "gate_up_q4k", gate, n),
      MatmulStamp("", up, n)));
  fns_.vkCmdDispatch(
      cmd_, uint32_t(MatvecGroups(uint64_t(gate.rows), tuning_.matvec_rows)),
      uint32_t(n), 1);
  StampEnd();
  Barrier();
  ++tensors_[out.id].version;
  q8_shadow_key_ = {out.id, tensors_[out.id].version, 0, n, 0, 0.0f, writes_q8};
}

VkBuffer VkBackend::GateUpCounters(int64_t count) {
  // A tensor serves as the uints, zero-filled by Allocate; the kernel leaves
  // every counter at 0 again. Grows only, once in practice.
  if (gate_up_count_.size() < count) gate_up_count_ = Allocate(1, count);
  return tensors_[gate_up_count_.id].buf.handle();
}

void VkBackend::DispatchNormRope(backend::Tensor x, int64_t n,
                                 backend::Norm norm, int64_t head_dim,
                                 backend::Tensor table, int32_t first_position,
                                 backend::Rows out, bool with_barrier) {
  BeginCmd();
  const std::array<VkBuffer, 4> bufs = {
      tensors_[x.id].buf.handle(), weights_[norm.weight.index].buf.handle(),
      tensors_[table.id].buf.handle(), tensors_[out.tensor.id].buf.handle()};
  const VkDescriptorSet set = BindBuffers(p_norm_rope_, bufs);
  fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                         p_norm_rope_.handle());
  fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                               p_norm_rope_.layout(), 0, 1, &set, 0, nullptr);
  const NormRopePC pc{uint32_t(x.cols), uint32_t(head_dim),
                      uint32_t(first_position), uint32_t(out.first), norm.eps};
  fns_.vkCmdPushConstants(cmd_, p_norm_rope_.layout(),
                          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
  StampBegin(RowsStamp("norm_rope", ProfileKind::kNorm, n, x.cols));
  fns_.vkCmdDispatch(cmd_, uint32_t(x.cols / head_dim), uint32_t(n), 1);
  StampEnd();
  if (with_barrier) Barrier();
  ++tensors_[out.tensor.id].version;
}

void VkBackend::NormRope(backend::Tensor x, int64_t n, backend::Norm norm,
                         int64_t head_dim, backend::Tensor table,
                         int32_t first_position, backend::Rows out) {
  DispatchNormRope(x, n, norm, head_dim, table, first_position, out, true);
}

void VkBackend::QkvNormRope(const backend::Weight& wq,
                            const backend::Weight& wk,
                            const backend::Weight& wv, backend::Tensor x,
                            int64_t n, backend::Norm input_norm,
                            backend::Norm q_norm, backend::Norm k_norm,
                            int64_t head_dim, backend::Tensor table,
                            int32_t first_position, backend::Tensor q,
                            backend::Tensor k_scratch, backend::Tensor keys,
                            backend::Tensor values) {
  if (!fast_math_) {
    // Exact FP32 KV path (T2 determinism): Q, K, V stay in FP32 end-to-end.
    const InputBinding in = PrepareInput(x.id, 0, n, input_norm);
    if (n < 4 && wq.type == kGgmlQ4K && wk.type == kGgmlQ4K &&
        in.x_first == 0) {
      const bool fuse_v = (wv.type == kGgmlQ4K);
      BeginCmd();
      const std::array<VkBuffer, 7> bufs = {
          weights_[wq.index].buf.handle(),
          weights_[wk.index].buf.handle(),
          weights_[fuse_v ? wv.index : wk.index].buf.handle(),
          in.buffer,
          tensors_[q.id].buf.handle(),
          tensors_[k_scratch.id].buf.handle(),
          tensors_[values.id].buf.handle()};
      const VkDescriptorSet set = BindBuffers(p_qkv_q4k_, bufs);
      fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                             p_qkv_q4k_.handle());
      fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   p_qkv_q4k_.layout(), 0, 1, &set, 0, nullptr);
      const uint32_t v_rows = fuse_v ? uint32_t(wv.rows) : 0u;
      const QkvPC pc{uint32_t(wq.rows), uint32_t(wk.rows), v_rows,
                     uint32_t(wq.cols), uint32_t(first_position)};
      fns_.vkCmdPushConstants(cmd_, p_qkv_q4k_.layout(),
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      StampBegin(QkvStamp("qkv_q4k", wq, wk, wv, fuse_v, n));
      fns_.vkCmdDispatch(
          cmd_,
          uint32_t(MatvecGroups(uint64_t(wq.rows + wk.rows + v_rows),
                                tuning_.matvec_rows)),
          uint32_t(n), 1);
      StampEnd();
      if (fuse_v) {
        Barrier();
        ++tensors_[values.id].version;
      } else {
        DispatchLinear(wv, in, n, backend::Output::kOverwrite,
                       {values, first_position}, true);
      }
      ++tensors_[q.id].version;
      ++tensors_[k_scratch.id].version;
    } else {
      DispatchLinear(wq, in, n, backend::Output::kOverwrite, {q}, false);
      DispatchLinear(wk, in, n, backend::Output::kOverwrite, {k_scratch},
                     false);
      DispatchLinear(wv, in, n, backend::Output::kOverwrite,
                     {values, first_position}, true);
    }
    DispatchNormRope(q, n, q_norm, head_dim, table, first_position, {q}, false);
    DispatchNormRope(k_scratch, n, k_norm, head_dim, table, first_position,
                     {keys, first_position}, true);
    return;
  }

  EnsureVScratch(VkDeviceSize(n * values.cols) * sizeof(float));
  if (n < 4 && wq.type == kGgmlQ4K && wk.type == kGgmlQ4K) {
    const bool fuse_v = (wv.type == kGgmlQ4K);
    const bool use_dp4a = has_int_dot_ && (wq.cols % 256 == 0);
    const VkBuffer q8_buf =
        use_dp4a ? PrepareInputQ8(x.id, 0, n, input_norm) : VK_NULL_HANDLE;
    const InputBinding in = use_dp4a ? InputBinding{q8_buf, 0u}
                                     : PrepareInput(x.id, 0, n, input_norm);
    const VkBuffer x_buf = in.buffer;
    const VkPipelineObj& p = use_dp4a ? p_qkv_q4k_dp4a_ : p_qkv_q4k_;
    BeginCmd();
    const std::array<VkBuffer, 7> bufs = {
        weights_[wq.index].buf.handle(),
        weights_[wk.index].buf.handle(),
        weights_[fuse_v ? wv.index : wk.index].buf.handle(),
        x_buf,
        tensors_[q.id].buf.handle(),
        tensors_[k_scratch.id].buf.handle(),
        v_scratch_.handle()};
    const VkDescriptorSet set = BindBuffers(p, bufs);
    fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
    fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 p.layout(), 0, 1, &set, 0, nullptr);
    const uint32_t v_rows = fuse_v ? uint32_t(wv.rows) : 0u;
    const QkvPC pc{uint32_t(wq.rows), uint32_t(wk.rows), v_rows,
                   uint32_t(wq.cols), 0u};
    fns_.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                            sizeof(pc), &pc);
    StampBegin(
        QkvStamp(use_dp4a ? "qkv_q4k_dp4a" : "qkv_q4k", wq, wk, wv, fuse_v, n));
    fns_.vkCmdDispatch(
        cmd_,
        uint32_t(MatvecGroups(uint64_t(wq.rows + wk.rows + v_rows),
                              tuning_.matvec_rows)),
        uint32_t(n), 1);
    StampEnd();
    if (fuse_v) {
      Barrier();
    } else {
      DispatchLinear(wv, in, n, backend::Output::kOverwrite, {values, 0}, true,
                     q8_buf, v_scratch_.handle());
    }
    ++tensors_[q.id].version;
    ++tensors_[k_scratch.id].version;
  } else if (UseMmq(wq, n)) {
    // One Q8_1 quantization feeds the three MMQ GEMMs.
    const VkBuffer q8_buf = PrepareInputQ8(x.id, 0, n, input_norm);
    const InputBinding in{q8_buf, 0u};
    DispatchLinear(wq, in, n, backend::Output::kOverwrite, {q}, false, q8_buf);
    DispatchLinear(wk, in, n, backend::Output::kOverwrite, {k_scratch}, false,
                   q8_buf);
    DispatchLinear(wv, in, n, backend::Output::kOverwrite, {values, 0}, true,
                   q8_buf, v_scratch_.handle());
  } else {
    const InputBinding in = PrepareInput(x.id, 0, n, input_norm);
    DispatchLinear(wq, in, n, backend::Output::kOverwrite, {q}, false);
    DispatchLinear(wk, in, n, backend::Output::kOverwrite, {k_scratch}, false);
    DispatchLinear(wv, in, n, backend::Output::kOverwrite, {values, 0}, true,
                   VK_NULL_HANDLE, v_scratch_.handle());
  }
  BeginCmd();
  const std::array<VkBuffer, 8> nr_bufs = {
      tensors_[q.id].buf.handle(),
      tensors_[k_scratch.id].buf.handle(),
      v_scratch_.handle(),
      weights_[q_norm.weight.index].buf.handle(),
      weights_[k_norm.weight.index].buf.handle(),
      tensors_[table.id].buf.handle(),
      tensors_[keys.id].buf.handle(),
      tensors_[values.id].buf.handle()};
  const VkDescriptorSet nr_set = BindBuffers(p_qk_norm_rope_kv16_, nr_bufs);
  fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                         p_qk_norm_rope_kv16_.handle());
  fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                               p_qk_norm_rope_kv16_.layout(), 0, 1, &nr_set, 0,
                               nullptr);
  // Guard against writing FP16 K/V into smaller Q8/Turbo4 KV buffers.
  if (tensors_[keys.id].kv_fmt != TensorRecord::KvFormat::kF16 ||
      tensors_[values.id].kv_fmt != TensorRecord::KvFormat::kF16) {
    std::fprintf(stderr,
                 "vulkan: QkvNormRope fast path requires FP16 KV (got %d/%d)\n",
                 int(tensors_[keys.id].kv_fmt),
                 int(tensors_[values.id].kv_fmt));
    std::abort();
  }
  const uint32_t q_heads = uint32_t(q.cols / head_dim);
  const uint32_t kv_heads = uint32_t(keys.cols / head_dim);
  const QkNormRopeKv16PC nr_pc{
      q_heads,    kv_heads,  uint32_t(head_dim), uint32_t(first_position),
      q_norm.eps, k_norm.eps};
  fns_.vkCmdPushConstants(cmd_, p_qk_norm_rope_kv16_.layout(),
                          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(nr_pc),
                          &nr_pc);
  StampBegin(RowsStamp("qk_norm_rope_kv16", ProfileKind::kNorm, n,
                       q.cols + 2 * keys.cols));
  fns_.vkCmdDispatch(cmd_, q_heads + 2u * kv_heads, uint32_t(n), 1);
  StampEnd();
  Barrier();
  ++tensors_[q.id].version;
  ++tensors_[keys.id].version;
  ++tensors_[values.id].version;
}

void VkBackend::Attention(backend::Tensor q, int64_t n, backend::Tensor keys,
                          backend::Tensor values,
                          const backend::AttentionShape& shape,
                          int32_t first_position, backend::Tensor out) {
  const uint32_t group = uint32_t(shape.heads / shape.kv_heads);
  const uint32_t head_wgs = uint32_t(shape.heads);
  const int64_t total_kv = int64_t(first_position) + n;
  const auto kv_fmt = tensors_[keys.id].kv_fmt;
  if (kv_fmt != tensors_[values.id].kv_fmt) {
    std::fprintf(stderr,
                 "vulkan: Attention keys/values kv_fmt mismatch (%d vs %d)\n",
                 int(kv_fmt), int(tensors_[values.id].kv_fmt));
    std::abort();
  }
  const bool compressed_kv = kv_fmt != TensorRecord::KvFormat::kF32;
  const bool is_q8 = kv_fmt == TensorRecord::KvFormat::kQ8;
  const bool is_d4 = kv_fmt == TensorRecord::KvFormat::kTurboD4;
  const bool is_turbo = kv_fmt == TensorRecord::KvFormat::kTurbo4 || is_d4;
  const double kv_bytes_per_elem =
      is_turbo ? 0.53125
               : (is_q8 ? 1.125
                        : (kv_fmt == TensorRecord::KvFormat::kF16 ? 2.0 : 4.0));
  const bool wide = shape.head_dim == kFaHeadDimWide;
  const VkPipelineObj& dec_pipe =
      is_d4 ? (wide ? p_attention_dec_turbo_d4_d256_ : p_attention_dec_turbo_d4_)
            : (is_turbo
                   ? (wide ? p_attention_dec_turbo_d256_ : p_attention_dec_turbo_)
                   : (is_q8 ? (wide ? p_attention_dec_kv8_d256_
                                    : p_attention_dec_kv8_)
                            : (wide ? p_attention_dec_f16_d256_
                                    : p_attention_dec_f16_)));
  const bool dec_pipe_ready =
      (is_q8 ? has_int_dot_ : has_fp16_) && dec_pipe.handle() != VK_NULL_HANDLE;
  const bool special_attn = shape.window > 0 || shape.logit_softcap > 0.0f ||
                            shape.bidir_end > shape.bidir_start ||
                            shape.head_dim > kFaHeadDimWide;
  const bool dec = !special_attn && compressed_kv && dec_pipe_ready &&
                   UseDecodeAttention(shape, n, kv_fmt);
  // Decode workgroups per KV head (kv_split slices of up to kDecMaxGroup heads).
  const uint32_t kv_split =
      (group + uint32_t(kDecMaxGroup) - 1u) / uint32_t(kDecMaxGroup);
  const uint32_t splits =
      special_attn ? 1u
      : dec ? DecodeSplits(total_kv, shape.kv_heads * kv_split, kDecMinSlice,
                           int64_t(tuning_.dec_slice))
      : (!is_q8 && !is_turbo && n == 1 && total_kv >= 24)
          ? std::min<uint32_t>(32u, uint32_t((total_kv + 11) / 12))
          : 1u;
  if (splits > 1u || dec) {
    const uint32_t head4 = uint32_t(shape.head_dim / 4);
    const VkDeviceSize scratch_bytes =
        VkDeviceSize(n * shape.heads) * splits * (head4 + 1u) * 16u;
    EnsureAttnScratch(scratch_bytes);
    BeginCmd();
    const std::array<VkBuffer, 4> split_bufs = {
        tensors_[q.id].buf.handle(), tensors_[keys.id].buf.handle(),
        tensors_[values.id].buf.handle(), attn_scratch_.handle()};
    const VkPipelineObj& p_split =
        dec ? dec_pipe
            : (compressed_kv ? p_attention_split_f16_ : p_attention_split_);
    const VkDescriptorSet split_set = BindBuffers(p_split, split_bufs);
    fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                           p_split.handle());
    fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 p_split.layout(), 0, 1, &split_set, 0,
                                 nullptr);
    const AttentionSplitPC spc{uint32_t(shape.heads),
                               group,
                               uint32_t(shape.head_dim),
                               uint32_t(keys.cols),
                               uint32_t(first_position),
                               splits,
                               shape.scale};
    const AttentionDecPC dpc{uint32_t(shape.heads), group,
                             uint32_t(keys.cols),   uint32_t(first_position),
                             splits,                shape.scale,
                             kv_split};
    if (dec) {
      fns_.vkCmdPushConstants(cmd_, p_split.layout(),
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc),
                              &dpc);
    } else {
      fns_.vkCmdPushConstants(cmd_, p_split.layout(),
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc),
                              &spc);
    }
    const char* skernel =
        dec ? (is_d4 ? "attention_dec_turbo_d4"
                     : (is_turbo ? "attention_dec_turbo"
                                 : (is_q8 ? "attention_dec_kv8"
                                          : "attention_dec_f16")))
            : (compressed_kv ? "attention_split_f16" : "attention_split");
    StampBegin(AttentionStamp(skernel, shape, n, first_position, keys.cols,
                              kv_bytes_per_elem));
    if (dec) {
      // One workgroup per KV head slice and key slice.
      fns_.vkCmdDispatch(cmd_, uint32_t(shape.kv_heads) * kv_split, splits, 1);
    } else {
      fns_.vkCmdDispatch(cmd_, head_wgs, uint32_t(n), splits);
    }
    StampEnd();
    Barrier();

    const std::array<VkBuffer, 2> red_bufs = {attn_scratch_.handle(),
                                              tensors_[out.id].buf.handle()};
    const VkDescriptorSet red_set = BindBuffers(p_attention_reduce_, red_bufs);
    fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                           p_attention_reduce_.handle());
    fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 p_attention_reduce_.layout(), 0, 1, &red_set,
                                 0, nullptr);
    const AttentionReducePC rpc{uint32_t(shape.heads), uint32_t(shape.head_dim),
                                splits};
    fns_.vkCmdPushConstants(cmd_, p_attention_reduce_.layout(),
                            VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
    StampBegin(RowsStamp("attention_reduce", ProfileKind::kAttention, n,
                         int64_t(splits) * shape.heads * shape.head_dim));
    fns_.vkCmdDispatch(cmd_, uint32_t(shape.heads), uint32_t(n), 1);
    StampEnd();
    Barrier();
    if (is_turbo) DispatchTurboUnrotate(out, n);
    ++tensors_[out.id].version;
    return;
  }

  BeginCmd();
  const std::array<VkBuffer, 4> bufs = {
      tensors_[q.id].buf.handle(), tensors_[keys.id].buf.handle(),
      tensors_[values.id].buf.handle(), tensors_[out.id].buf.handle()};
  if (!special_attn && compressed_kv && UseFlashAttention(shape, n, kv_fmt)) {
    DispatchFlashAttention(bufs, shape, n, first_position, keys.cols, kv_fmt);
    if (is_turbo) DispatchTurboUnrotate(out, n);
    ++tensors_[out.id].version;
    return;
  }
  const VkPipelineObj& p_attn =
      is_d4 ? p_attention_turbo_d4_
            : (is_turbo ? p_attention_turbo_
                        : (is_q8 ? p_attention_kv8_
                                 : (kv_fmt == TensorRecord::KvFormat::kF16
                                        ? p_attention_f16_
                                        : p_attention_)));
  const char* akernel =
      is_d4 ? "attention_turbo_d4"
            : (is_turbo ? "attention_turbo"
                        : (is_q8 ? "attention_kv8"
                                 : (kv_fmt == TensorRecord::KvFormat::kF16
                                        ? "attention_f16"
                                        : "attention")));
  const VkDescriptorSet set = BindBuffers(p_attn, bufs);
  fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p_attn.handle());
  fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                               p_attn.layout(), 0, 1, &set, 0, nullptr);
  const AttentionPC pc{uint32_t(shape.heads),
                       group,
                       uint32_t(shape.head_dim),
                       uint32_t(keys.cols),
                       uint32_t(first_position),
                       shape.scale,
                       uint32_t(shape.window > 0 ? shape.window : 0),
                       shape.logit_softcap,
                       shape.bidir_start,
                       shape.bidir_end};
  fns_.vkCmdPushConstants(cmd_, p_attn.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(pc), &pc);
  StampBegin(AttentionStamp(akernel, shape, n, first_position, keys.cols,
                            kv_bytes_per_elem));
  fns_.vkCmdDispatch(cmd_, head_wgs, uint32_t(n), 1);
  StampEnd();
  Barrier();
  ++tensors_[out.id].version;
}

bool VkBackend::UseFlashAttention(const backend::AttentionShape& shape,
                                  int64_t n,
                                  TensorRecord::KvFormat kv_fmt) const {
  const bool wide = shape.head_dim == kFaHeadDimWide;
  const bool is_q8 = kv_fmt == TensorRecord::KvFormat::kQ8;
  const bool is_d4 = kv_fmt == TensorRecord::KvFormat::kTurboD4;
  const bool is_turbo = kv_fmt == TensorRecord::KvFormat::kTurbo4 || is_d4;
  OpKey key{};
  key.op = Op::kAttention;
  key.layout = is_turbo ? Layout::kKvTurbo4
                        : (is_q8 ? Layout::kKvQ8 : Layout::kKvF16);
  key.n = n;
  key.group = shape.heads / shape.kv_heads;
  key.head_dim = shape.head_dim;
  key.fast_math = fast_math_;
  key.force_serial_attn = ForceSerialAttn();
  const Choice choice = SelectWithDb(key, facts_, tuning_, ActivePerfDb());
  LogFallbackOnce(key, choice);
  const VkPipelineObj& pipe =
      is_d4 ? (wide ? p_attention_fa_turbo_d4_d256_ : p_attention_fa_turbo_d4_)
            : (is_turbo
                   ? (wide ? p_attention_fa_turbo_d256_ : p_attention_fa_turbo_)
                   : (is_q8 ? (wide ? p_attention_fa_kv8_d256_
                                    : p_attention_fa_kv8_)
                            : (wide ? p_attention_fa_f16_d256_
                                    : p_attention_fa_f16_)));
  return choice.variant == Variant::kAttentionFa &&
         pipe.handle() != VK_NULL_HANDLE;
}

bool VkBackend::UseDecodeAttention(const backend::AttentionShape& shape,
                                   int64_t n,
                                   TensorRecord::KvFormat kv_fmt) const {
  OpKey key{};
  key.op = Op::kAttention;
  key.layout = (kv_fmt == TensorRecord::KvFormat::kTurbo4 ||
                kv_fmt == TensorRecord::KvFormat::kTurboD4)
                   ? Layout::kKvTurbo4
                   : (kv_fmt == TensorRecord::KvFormat::kQ8 ? Layout::kKvQ8
                                                            : Layout::kKvF16);
  key.n = n;
  key.group = shape.heads / shape.kv_heads;
  key.head_dim = shape.head_dim;
  key.fast_math = fast_math_;
  key.force_serial_attn = ForceSerialAttn();
  const Choice choice = SelectWithDb(key, facts_, tuning_, ActivePerfDb());
  LogFallbackOnce(key, choice);
  return choice.variant == Variant::kAttentionDec;
}

void VkBackend::DispatchFlashAttention(std::span<const VkBuffer> bufs,
                                       const backend::AttentionShape& shape,
                                       int64_t n, int32_t first_position,
                                       int64_t kv_cols,
                                       TensorRecord::KvFormat kv_fmt) {
  const uint32_t group = uint32_t(shape.heads / shape.kv_heads);
  const uint32_t tokens_per_group = tuning_.fa_rows / group;
  const bool wide = shape.head_dim == kFaHeadDimWide;
  const bool is_q8 = kv_fmt == TensorRecord::KvFormat::kQ8;
  const bool is_d4 = kv_fmt == TensorRecord::KvFormat::kTurboD4;
  const bool is_turbo = kv_fmt == TensorRecord::KvFormat::kTurbo4 || is_d4;
  const VkPipelineObj& p =
      is_d4 ? (wide ? p_attention_fa_turbo_d4_d256_ : p_attention_fa_turbo_d4_)
            : (is_turbo
                   ? (wide ? p_attention_fa_turbo_d256_ : p_attention_fa_turbo_)
                   : (is_q8 ? (wide ? p_attention_fa_kv8_d256_
                                    : p_attention_fa_kv8_)
                            : (wide ? p_attention_fa_f16_d256_
                                    : p_attention_fa_f16_)));
  const VkDescriptorSet set = BindBuffers(p, bufs);
  fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
  fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(),
                               0, 1, &set, 0, nullptr);
  const AttentionFaPC pc{uint32_t(shape.heads), group,
                         uint32_t(kv_cols),     uint32_t(first_position),
                         uint32_t(n),           shape.scale};
  fns_.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(pc), &pc);
  StampBegin(AttentionStamp(
      is_d4 ? "attention_fa_turbo_d4"
            : (is_turbo ? "attention_fa_turbo"
                        : (is_q8 ? "attention_fa_kv8" : "attention_fa_f16")),
      shape, n, first_position, kv_cols,
      is_turbo ? 0.53125 : (is_q8 ? 1.125 : 2.0)));
  fns_.vkCmdDispatch(cmd_, uint32_t(shape.kv_heads),
                     uint32_t((n + tokens_per_group - 1) / tokens_per_group),
                     1);
  StampEnd();
  Barrier();
}

// ---- Qwen3.5 operations (Feature::kRecurrent, ARCHITECTURE 5.3.6) ----------

void VkBackend::DispatchSimple(const VkPipelineObj& p,
                               std::span<const VkBuffer> bufs,
                               std::span<const std::byte> pc,
                               const Stamp& stamp, uint32_t gx, uint32_t gy,
                               uint32_t gz, bool with_barrier) {
  BeginCmd();
  const VkDescriptorSet set = BindBuffers(p, bufs);
  fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
  fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(),
                               0, 1, &set, 0, nullptr);
  fns_.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          uint32_t(pc.size()), pc.data());
  StampBegin(stamp);
  fns_.vkCmdDispatch(cmd_, gx, gy, gz);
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

void VkBackend::HeadNormRopeQKV(backend::Heads q, backend::Norm q_norm,
                                backend::Rows q_out, backend::Heads k,
                                backend::Norm k_norm, backend::Rows k_out,
                                backend::Tensor v, backend::Rows v_out,
                                int64_t n, int64_t head_dim, int64_t rope_dims,
                                backend::Tensor table, int32_t first_position) {
  // The cache rows must be the ones Attention reads: k_out and v_out start at
  // first_position (the kernel addresses the cache by position).
  const TensorRecord::KvFormat kv_fmt = tensors_[k_out.tensor.id].kv_fmt;
  if (kv_fmt != tensors_[v_out.tensor.id].kv_fmt) {
    std::fprintf(
        stderr,
        "vulkan: HeadNormRopeQKV keys/values kv_fmt mismatch (%d vs %d)\n",
        int(kv_fmt), int(tensors_[v_out.tensor.id].kv_fmt));
    std::abort();
  }
  const VkPipelineObj& p =
      kv_fmt == TensorRecord::KvFormat::kTurboD4
          ? p_head_norm_rope_turbo_d4_
          : (kv_fmt == TensorRecord::KvFormat::kTurbo4
                 ? p_head_norm_rope_turbo_
                 : (kv_fmt == TensorRecord::KvFormat::kQ8
                        ? p_head_norm_rope_kv8_
                        : (kv_fmt == TensorRecord::KvFormat::kF16
                               ? p_head_norm_rope_kv16_
                               : p_head_norm_rope_kv_)));
  const char* hname =
      kv_fmt == TensorRecord::KvFormat::kTurboD4
          ? "head_norm_rope_turbo_d4"
          : (kv_fmt == TensorRecord::KvFormat::kTurbo4
                 ? "head_norm_rope_turbo"
                 : (kv_fmt == TensorRecord::KvFormat::kQ8
                        ? "head_norm_rope_kv8"
                        : (kv_fmt == TensorRecord::KvFormat::kF16
                               ? "head_norm_rope_kv16"
                               : "head_norm_rope_kv")));
  const std::array<VkBuffer, 9> bufs = {
      tensors_[q.tensor.id].buf.handle(),
      weights_[q_norm.weight.index].buf.handle(),
      tensors_[k.tensor.id].buf.handle(),
      weights_[k_norm.weight.index].buf.handle(),
      tensors_[v.id].buf.handle(),
      tensors_[table.id].buf.handle(),
      tensors_[q_out.tensor.id].buf.handle(),
      tensors_[k_out.tensor.id].buf.handle(),
      tensors_[v_out.tensor.id].buf.handle()};
  const uint32_t q_heads = uint32_t(q_out.tensor.cols / head_dim);
  const uint32_t kv_heads = uint32_t(k_out.tensor.cols / head_dim);
  const HeadNormRopeKvPC pc{uint32_t(q.tensor.cols),
                            uint32_t(q.offset),
                            uint32_t(q.stride),
                            uint32_t(k.tensor.cols),
                            uint32_t(k.offset),
                            uint32_t(k.stride),
                            q_heads,
                            kv_heads,
                            uint32_t(head_dim),
                            uint32_t(rope_dims),
                            uint32_t(k_out.first),
                            uint32_t(q_out.first),
                            q_norm.eps,
                            k_norm.eps,
                            uint32_t(first_position)};
  DispatchSimple(p, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp(hname, ProfileKind::kNorm, n,
                           q_out.tensor.cols + 2 * k_out.tensor.cols),
                 q_heads + 2u * kv_heads, uint32_t(n), 1);
  tensors_[k_out.tensor.id].kv_fmt = kv_fmt;
  tensors_[v_out.tensor.id].kv_fmt = kv_fmt;
  ++tensors_[q_out.tensor.id].version;
  ++tensors_[k_out.tensor.id].version;
  ++tensors_[v_out.tensor.id].version;
}

void VkBackend::RecordHeadNormRope(backend::Heads x, int64_t n,
                                   backend::Norm norm, int64_t head_dim,
                                   int64_t rope_dims, backend::Tensor table,
                                   int32_t first_position, backend::Rows out,
                                   bool with_barrier) {
  const bool has_w = norm.weight.rows > 0;
  const std::array<VkBuffer, 4> bufs = {
      tensors_[x.tensor.id].buf.handle(),
      has_w ? weights_[norm.weight.index].buf.handle()
            : tensors_[x.tensor.id].buf.handle(),
      table.valid() ? tensors_[table.id].buf.handle()
                    : tensors_[x.tensor.id].buf.handle(),
      tensors_[out.tensor.id].buf.handle()};
  const HeadNormRopePC pc{
      uint32_t(x.tensor.cols),   uint32_t(x.offset),  uint32_t(x.stride),
      uint32_t(head_dim),        uint32_t(rope_dims), uint32_t(first_position),
      uint32_t(out.tensor.cols), uint32_t(out.first), norm.eps,
      has_w ? 1u : 0u};
  const int64_t heads = out.tensor.cols / head_dim;
  DispatchSimple(
      p_head_norm_rope_, bufs, std::as_bytes(std::span{&pc, 1}),
      RowsStamp("head_norm_rope", ProfileKind::kNorm, n, out.tensor.cols),
      uint32_t(heads), uint32_t(n), 1, with_barrier);
  ++tensors_[out.tensor.id].version;
}

void VkBackend::SigmoidGate(backend::Tensor y, int64_t n, backend::Heads gate,
                            int64_t head_dim) {
  // The kernel also writes the Q8_1 form of y for the output projection
  // (q8_shadow_) when y.cols is a multiple of 32.
  constexpr int64_t kQ8Block = 32;
  const bool writes_q8 =
      y.cols % kQ8Block == 0 &&
      EnsureQ8Shadow(VkDeviceSize(n * (y.cols / kQ8Block) * 9) *
                     sizeof(uint32_t));
  const std::array<VkBuffer, 3> bufs = {tensors_[y.id].buf.handle(),
                                        tensors_[gate.tensor.id].buf.handle(),
                                        q8_shadow_.handle()};
  const SigmoidGatePC pc{uint32_t(n),           uint32_t(y.cols),
                         uint32_t(head_dim),    uint32_t(gate.tensor.cols),
                         uint32_t(gate.offset), uint32_t(gate.stride)};
  const int64_t elements = n * y.cols;
  DispatchSimple(
      p_sigmoid_gate_, bufs, std::as_bytes(std::span{&pc, 1}),
      RowsStamp("sigmoid_gate", ProfileKind::kOther, n, y.cols),
      uint32_t((elements + kElementwiseThreads - 1) / kElementwiseThreads), 1,
      1);
  ++tensors_[y.id].version;
  q8_shadow_key_ = {y.id, tensors_[y.id].version, 0, n, 0, 0.0f, writes_q8};
}

void VkBackend::CausalConvSilu(backend::Tensor x, int64_t n,
                               const backend::Weight& kernel,
                               backend::Tensor state, backend::Tensor out) {
  if (kernel.cols > int64_t(kConvMaxTaps)) {
    std::fprintf(stderr, "causal_conv_silu: %lld taps > %u\n",
                 static_cast<long long>(kernel.cols), kConvMaxTaps);
    return;
  }
  const std::array<VkBuffer, 4> bufs = {
      tensors_[x.id].buf.handle(), weights_[kernel.index].buf.handle(),
      tensors_[state.id].buf.handle(), tensors_[out.id].buf.handle()};
  const CausalConvPC pc{uint32_t(x.cols), uint32_t(n), uint32_t(kernel.cols)};
  DispatchSimple(
      p_causal_conv_silu_, bufs, std::as_bytes(std::span{&pc, 1}),
      RowsStamp("causal_conv_silu", ProfileKind::kOther, n, x.cols),
      uint32_t((x.cols + kElementwiseThreads - 1) / kElementwiseThreads), 1, 1);
  ++tensors_[state.id].version;
  ++tensors_[out.id].version;
}

void VkBackend::GatedDeltaNet(backend::Tensor qkv, backend::Tensor alpha,
                              backend::Tensor beta, int64_t n,
                              const backend::Weight& dt_bias,
                              const backend::Weight& decay,
                              const backend::DeltaNetShape& shape,
                              backend::Tensor state, backend::Tensor out) {
  if (shape.k_dim > kDeltaNetMaxKeyDim) {
    std::fprintf(stderr, "gated_delta_net: k_dim %lld > %lld\n",
                 static_cast<long long>(shape.k_dim),
                 static_cast<long long>(kDeltaNetMaxKeyDim));
    return;
  }
  const std::array<VkBuffer, 7> bufs = {
      tensors_[qkv.id].buf.handle(),      tensors_[alpha.id].buf.handle(),
      tensors_[beta.id].buf.handle(),     weights_[dt_bias.index].buf.handle(),
      weights_[decay.index].buf.handle(), tensors_[state.id].buf.handle(),
      tensors_[out.id].buf.handle()};
  // ggml gated_delta_net scales the output by 1 / sqrt(state size).
  const GatedDeltaNetPC pc{uint32_t(shape.k_heads),
                           uint32_t(shape.v_heads),
                           uint32_t(shape.k_dim),
                           uint32_t(shape.v_dim),
                           uint32_t(n),
                           uint32_t(qkv.cols),
                           shape.eps,
                           float(1.0 / std::sqrt(double(shape.k_dim))),
                           shape.contiguous_heads ? 1u : 0u,
                           uint32_t(shape.decay_stride > 1 ? shape.decay_stride
                                                           : 1)};
  DispatchSimple(
      p_gated_delta_net_, bufs, std::as_bytes(std::span{&pc, 1}),
      RowsStamp("gated_delta_net", ProfileKind::kOther, n,
                shape.v_heads * shape.k_dim * shape.v_dim),
      uint32_t(shape.v_heads),
      uint32_t((shape.v_dim + kDeltaNetColumns - 1) / kDeltaNetColumns), 1);
  ++tensors_[state.id].version;
  ++tensors_[out.id].version;
}

void VkBackend::GatedRmsNorm(backend::Tensor x, int64_t n, backend::Norm norm,
                             int64_t head_dim, backend::Tensor z) {
  // The kernel also writes the Q8_1 form of x (when head_dim and cols are
  // multiples of 32) for the next matvec (ssm_out): see q8_shadow_key_.
  constexpr int64_t kQ8Block = 32;
  const bool writes_q8 =
      head_dim % kQ8Block == 0 && x.cols % kQ8Block == 0 &&
      EnsureQ8Shadow(VkDeviceSize(n * (x.cols / kQ8Block) * 9) *
                     sizeof(uint32_t));
  const std::array<VkBuffer, 4> bufs = {
      tensors_[x.id].buf.handle(), weights_[norm.weight.index].buf.handle(),
      tensors_[z.id].buf.handle(), q8_shadow_.handle()};
  const GatedRmsNormPC pc{uint32_t(x.cols), uint32_t(head_dim), norm.eps};
  DispatchSimple(p_gated_rms_norm_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("gated_rms_norm", ProfileKind::kNorm, n, x.cols),
                 uint32_t(x.cols / head_dim), uint32_t(n), 1);
  ++tensors_[x.id].version;
  q8_shadow_key_ = {x.id, tensors_[x.id].version, 0, n, 0, 0.0f, writes_q8};
}

void VkBackend::HadamardTransform(backend::Tensor x, int64_t n,
                                  int64_t block_size,
                                  const backend::Weight* signs,
                                  backend::Tensor out) {
  if (n <= 0 || x.cols <= 0 || x.cols % block_size != 0) return;
  const VkPipelineObj* pipe = block_size == 128   ? &p_hadamard_128_
                              : block_size == 512 ? &p_hadamard_512_
                                                  : nullptr;
  if (pipe == nullptr || pipe->handle() == VK_NULL_HANDLE) {
    std::fprintf(stderr, "hadamard: unsupported block_size %lld\n",
                 static_cast<long long>(block_size));
    return;
  }
  const bool has_signs = signs != nullptr && signs->rows > 0;
  const VkBuffer sign_buf =
      has_signs ? weights_[signs->index].buf.handle() : tensors_[x.id].buf.handle();
  const std::array<VkBuffer, 3> bufs = {tensors_[x.id].buf.handle(), sign_buf,
                                        tensors_[out.id].buf.handle()};
  const HadamardPC pc{uint32_t(x.cols), has_signs ? 1u : 0u};
  DispatchSimple(*pipe, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("hadamard", ProfileKind::kNorm, n, x.cols),
                 uint32_t(x.cols / block_size), uint32_t(n), 1);
  ++tensors_[out.id].version;
}

bool VkBackend::RunJitFusedPointwise(uint32_t flags, std::span<float> inout,
                                     std::span<const float> bias,
                                     std::span<const float> residual,
                                     float scale, float softcap,
                                     uint64_t* out_compiles) {
  if (inout.empty()) return false;
  const uint64_t before = shader_jit_.stats().compiles;
  struct FusedPointwisePC {
    uint32_t count;
    float scale;
    float softcap;
  };
  const ShaderJitKey key = MakeFusedPointwiseKey(flags);
  VkPipelineObj* pipe = GetOrJitPipeline(key, 3, sizeof(FusedPointwisePC));
  if (pipe == nullptr || pipe->handle() == VK_NULL_HANDLE) return false;
  const int64_t n = int64_t(inout.size());
  const backend::Tensor t_io = Allocate(1, n);
  const backend::Tensor t_bias = Allocate(1, n);
  const backend::Tensor t_res = Allocate(1, n);
  if (!t_io.valid() || !t_bias.valid() || !t_res.valid()) return false;

  Upload(t_io, {inout.data(), uint64_t(n)});
  if (bias.size() == size_t(n)) {
    Upload(t_bias, {bias.data(), uint64_t(n)});
  }
  if (residual.size() == size_t(n)) {
    Upload(t_res, {residual.data(), uint64_t(n)});
  }
  const std::array<VkBuffer, 3> bufs = {tensors_[t_io.id].buf.handle(),
                                        tensors_[t_bias.id].buf.handle(),
                                        tensors_[t_res.id].buf.handle()};
  const FusedPointwisePC pc{uint32_t(n), scale, softcap};
  const uint32_t groups = uint32_t((n + 255) / 256);
  DispatchSimple(*pipe, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("jit_fused_pointwise", ProfileKind::kOther, 1, n),
                 groups, 1, 1);
  ++tensors_[t_io.id].version;
  Read(t_io, 0, {inout.data(), uint64_t(n)});
  if (out_compiles != nullptr) {
    *out_compiles = shader_jit_.stats().compiles - before;
  }
  return true;
}

}  // namespace odana::vulkan
