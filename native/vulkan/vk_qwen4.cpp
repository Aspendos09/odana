// Vulkan recordings of the Qwen4 operations (Backend Feature::kQwen4,
// ARCHITECTURE 4.10.1): hyper-connection mixers (hc_norm.comp,
// qwen4_rows.comp), the PLE gate and dilated convolution, the sigmoid-gated
// DeltaNet output norm, softmax-gated MoE with separate gate / up experts
// (moe_route.comp softmax mode + moe_iq.comp MOE_PROJ / MOE_DOWN), and QSA
// (indexer_pool.comp, qsa_score.comp, qsa_select.comp, then
// qsa_attention.comp for prompt rows or qsa_gather.comp + the dense decode
// attention for one row).
//
// Inputs/outputs: backend::Tensor float rows as backend.h documents each
// operation; weights wherever Init placed them (device or host memory: the
// kernels do not care, ARCHITECTURE 4.10.1 decision 1).
//
// Leaves to others: the dense attention (VkBackend::Attention, used while
// every row's selection is the whole causal past), linears, DeltaNet.
//
// Extending: speed steps (a prompt GEMM for split experts, fused mixers,
// split-K QSA attention) replace a recording here and keep its test
// (tests/test_vk_qwen4.py).

#include <algorithm>
#include <array>
#include <cstdio>

#include "vulkan/vk_backend.h"
#include "vulkan/vk_internal.h"
#include "vulkan/vk_select.h"

namespace odana::vulkan {

using namespace internal;

namespace {

/// Workgroups of kElementwiseThreads covering `elements` invocations.
uint32_t ElementGroups(int64_t elements) {
  return uint32_t((elements + kElementwiseThreads - 1) / kElementwiseThreads);
}

/// ceil(a / b) for positive b.
constexpr int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
static_assert(CeilDiv(513, 32) == 17 && CeilDiv(512, 32) == 16);

/// Bytes of one cache row of `cols` values (AllocateKv's layouts: FP16, Q8
/// blocks of 128 values in 144 bytes, else float).
constexpr VkDeviceSize KvRowBytes(bool f16, bool q8, int64_t cols) {
  constexpr VkDeviceSize kQ8BlockBytes = 144, kQ8BlockValues = 128;
  if (f16) return VkDeviceSize(cols) * 2;
  if (q8) return VkDeviceSize(cols) / kQ8BlockValues * kQ8BlockBytes;
  return VkDeviceSize(cols) * sizeof(float);
}
static_assert(KvRowBytes(false, true, 512) == 576);

}  // namespace

void VkBackend::DispatchQwen4Rows(const VkPipelineObj& p, const char* name,
                                  backend::Tensor a, backend::Tensor b,
                                  backend::Tensor c, std::array<uint32_t, 5> pc,
                                  int64_t elements, backend::Tensor written) {
  const std::array<VkBuffer, 3> bufs = {tensors_[a.id].buf.handle(),
                                        tensors_[b.id].buf.handle(),
                                        tensors_[c.id].buf.handle()};
  DispatchSimple(p, bufs, std::as_bytes(std::span{pc}),
                 RowsStamp(name, ProfileKind::kOther, int64_t(pc[0]),
                           elements / std::max<int64_t>(1, pc[0])),
                 ElementGroups(elements), 1, 1);
  ++tensors_[written.id].version;
}

void VkBackend::CopyColumns(backend::Tensor src, int64_t n, int64_t first_col,
                            backend::Tensor dst) {
  DispatchQwen4Rows(p_copy_columns_, "copy_columns", src, src, dst,
                    {uint32_t(n), uint32_t(src.cols), uint32_t(dst.cols),
                     uint32_t(first_col), 0u},
                    n * dst.cols, dst);
}

void VkBackend::HcLowRank(backend::Tensor v, int64_t n, int64_t hc,
                          backend::Tensor lo, backend::Tensor weights) {
  const bool has_weights = weights.valid();
  DispatchQwen4Rows(p_hc_low_rank_, "hc_low_rank", v, lo,
                    has_weights ? weights : lo,
                    {uint32_t(n), uint32_t(v.cols), uint32_t(lo.cols),
                     uint32_t(hc), has_weights ? 1u : 0u},
                    n * (lo.cols + (has_weights ? hc : 0)), lo);
  if (has_weights) ++tensors_[weights.id].version;
}

void VkBackend::HcMixMean(backend::Tensor xn, backend::Tensor gate, int64_t n,
                          int64_t hc, backend::Tensor out) {
  DispatchQwen4Rows(p_hc_mix_mean_, "hc_mix_mean", xn, gate, out,
                    {uint32_t(n), 0u, uint32_t(out.cols), uint32_t(hc), 0u},
                    n * out.cols, out);
}

void VkBackend::HcCombine(backend::Tensor res, backend::Tensor block,
                          backend::Tensor weights, int64_t n, int64_t hc) {
  DispatchQwen4Rows(p_hc_combine_, "hc_combine", res, block, weights,
                    {uint32_t(n), 0u, uint32_t(block.cols), uint32_t(hc), 0u},
                    n * hc * block.cols, res);
}

void VkBackend::ScaleRowsBySigmoid(backend::Tensor y, int64_t n,
                                   backend::Tensor s) {
  DispatchQwen4Rows(p_scale_rows_sigmoid_, "scale_rows_sigmoid", y, s, y,
                    {uint32_t(n), uint32_t(y.cols), uint32_t(s.cols), 0u, 0u},
                    n * y.cols, y);
}

void VkBackend::HcNorm(backend::Tensor x, int64_t n, int64_t hc,
                       backend::Norm norm, backend::Tensor out) {
  const int64_t dim = x.cols / hc;
  const std::array<VkBuffer, 4> bufs = {
      tensors_[x.id].buf.handle(), weights_[norm.weight.index].buf.handle(),
      tensors_[out.id].buf.handle(), tensors_[out.id].buf.handle()};
  const HcNormPC pc{uint32_t(dim), uint32_t(hc), norm.eps};
  DispatchSimple(p_hc_norm_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("hc_norm", ProfileKind::kNorm, n, x.cols),
                 uint32_t(hc), uint32_t(n), 1);
  ++tensors_[out.id].version;
}

void VkBackend::PleGate(backend::Tensor key, backend::Tensor query,
                        backend::Tensor value, int64_t n, int64_t hc,
                        backend::Tensor out) {
  const std::array<VkBuffer, 4> bufs = {
      tensors_[key.id].buf.handle(), tensors_[query.id].buf.handle(),
      tensors_[value.id].buf.handle(), tensors_[out.id].buf.handle()};
  const HcNormPC pc{uint32_t(value.cols), uint32_t(hc), 0.0f};
  DispatchSimple(p_ple_gate_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("ple_gate", ProfileKind::kOther, n, key.cols),
                 uint32_t(hc), uint32_t(n), 1);
  ++tensors_[out.id].version;
}

void VkBackend::DilatedConvSiluAdd(backend::Tensor x, int64_t n,
                                   const backend::Weight& kernel,
                                   int64_t dilation, backend::Tensor state,
                                   backend::Tensor add, backend::Tensor out) {
  const int64_t window = (kernel.cols - 1) * dilation + 1;
  if (window > int64_t(kDilatedConvMaxWindow) || weights_[kernel.index].type != kGgmlF32) {
    std::fprintf(stderr, "dilated_conv_silu_add: window %lld or type %u\n",
                 static_cast<long long>(window), weights_[kernel.index].type);
    return;
  }
  const std::array<VkBuffer, 5> bufs = {
      tensors_[x.id].buf.handle(), weights_[kernel.index].buf.handle(),
      tensors_[state.id].buf.handle(), tensors_[add.id].buf.handle(),
      tensors_[out.id].buf.handle()};
  const DilatedConvPC pc{uint32_t(x.cols), uint32_t(n), uint32_t(kernel.cols),
                         uint32_t(dilation)};
  DispatchSimple(p_dilated_conv_silu_add_, bufs,
                 std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("dilated_conv_silu_add", ProfileKind::kOther, n,
                           x.cols),
                 ElementGroups(x.cols), 1, 1);
  ++tensors_[state.id].version;
  ++tensors_[out.id].version;
}

void VkBackend::SigmoidGatedRmsNorm(backend::Tensor x, int64_t n,
                                    backend::Norm norm, int64_t head_dim,
                                    backend::Tensor z) {
  // Same kernel as GatedRmsNorm (sigmoid instead of SiLU), so it also
  // writes the Q8_1 form of x for the next matvec: see q8_shadow_key_.
  constexpr int64_t kQ8Block = 32;
  const bool writes_q8 =
      head_dim % kQ8Block == 0 && x.cols % kQ8Block == 0 &&
      EnsureQ8Shadow(VkDeviceSize(n * (x.cols / kQ8Block) * 9) *
                     sizeof(uint32_t));
  const std::array<VkBuffer, 4> bufs = {
      tensors_[x.id].buf.handle(), weights_[norm.weight.index].buf.handle(),
      tensors_[z.id].buf.handle(), q8_shadow_.handle()};
  const GatedRmsNormPC pc{uint32_t(x.cols), uint32_t(head_dim), norm.eps};
  DispatchSimple(p_sigmoid_gated_rms_norm_, bufs,
                 std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("sigmoid_gated_rms_norm", ProfileKind::kNorm, n,
                           x.cols),
                 uint32_t(x.cols / head_dim), uint32_t(n), 1);
  ++tensors_[x.id].version;
  q8_shadow_key_ = {x.id, tensors_[x.id].version, 0, n, 0, 0.0f, writes_q8};
}

void VkBackend::DispatchMoeProj(const backend::Weight& w, int64_t experts,
                                VkBuffer x_buf, uint32_t x_first, int64_t n,
                                int64_t used, bool up) {
  const int64_t ff = w.rows / experts;
  const VkBuffer wts_buf = tensors_[moe_weights_.id].buf.handle();
  const std::array<VkBuffer, 7> bufs = {weights_[w.index].buf.handle(),
                                        x_buf,
                                        tensors_[moe_h_.id].buf.handle(),
                                        iq_grid_.handle(),
                                        tensors_[moe_ids_.id].buf.handle(),
                                        wts_buf,
                                        wts_buf};
  const MoePC pc{uint32_t(ff), uint32_t(w.cols), uint32_t(used), 0u,
                 x_first,      0u,               up ? 1u : 0u, 0.0f, 0.0f};
  const backend::MoeShape shape{experts, used, ff, 1.0f, 0.0f, 0.0f};
  DispatchMoe(p_moe_proj_[size_t(MoeSlot(w.type))], bufs, &pc, sizeof(pc),
              uint32_t(MatvecGroups(uint64_t(ff), tuning_.matvec_rows)),
              uint32_t(used), uint32_t(n),
              MoeStamp(up ? "moe_proj_up" : "moe_proj_gate", w, shape, n));
}

void VkBackend::MoeSplitPrompt(const InputBinding& in, int64_t n,
                               const backend::Weight& gate,
                               const backend::Weight& up,
                               const backend::Weight& down, int64_t experts,
                               int64_t used, backend::Output mode,
                               backend::Rows out, bool use_f16) {
  const int64_t ff = gate.rows / experts;
  const int64_t rows = down.rows / experts;
  const int64_t entries = n * used;
  EnsureScratch(moe_offsets_, 1, 2 * (experts + 1));
  EnsureScratch(moe_order_, 1, entries);
  EnsureScratch(moe_d_, entries, rows);
  const VkBuffer ids_buf = tensors_[moe_ids_.id].buf.handle();
  const VkBuffer wts_buf = tensors_[moe_weights_.id].buf.handle();
  const VkBuffer h_buf = tensors_[moe_h_.id].buf.handle();
  const VkBuffer d_buf = tensors_[moe_d_.id].buf.handle();
  const VkBuffer offsets_buf = tensors_[moe_offsets_.id].buf.handle();
  const VkBuffer order_buf = tensors_[moe_order_.id].buf.handle();
  // Upper bound of the tiles: every expert's last tile may be partial.
  const uint32_t tiles =
      uint32_t((entries + kMoeTileEntries - 1) / kMoeTileEntries + experts);
  {
    const std::array<VkBuffer, 3> bufs = {ids_buf, offsets_buf, order_buf};
    const MoeSortPC pc{uint32_t(entries), uint32_t(experts)};
    DispatchSimple(p_moe_sort_, bufs, std::as_bytes(std::span{&pc, 1}),
                   RowsStamp("moe_sort", ProfileKind::kOther, 1, entries), 1, 1,
                   1);
  }
  const backend::MoeShape shape{experts, used, ff, 1.0f, 0.0f, 0.0f};
  // Honor selector choice (kMoeMmF16 vs kMoeMmF32) instead of forcing FP16.
  const bool f16 = use_f16 && has_fp16_;
  const auto& proj_pipes = f16 ? p_moe_mm_proj_f16_ : p_moe_mm_proj_;
  const auto& down_pipes = f16 ? p_moe_mm_split_down_f16_ : p_moe_mm_split_down_;
  // Gate pass writes H = gate_e x; the up pass H = silu(H) * up_e x.
  for (const bool up_pass : {false, true}) {
    const backend::Weight& w = up_pass ? up : gate;
    const std::array<VkBuffer, 7> bufs = {
        weights_[w.index].buf.handle(), in.buffer, h_buf, iq_grid_.handle(),
        order_buf, offsets_buf, wts_buf};
    MoeMmPC pc{uint32_t(ff),    uint32_t(w.cols),    uint32_t(used), 0u,
               in.x_first,      uint32_t(experts),   0.0f,           0.0f};
    pc.add = up_pass ? 1u : 0u;
    DispatchSimple(proj_pipes[size_t(MoeSlot(w.type))], bufs,
                   std::as_bytes(std::span{&pc, 1}),
                   MoeStamp(up_pass ? "moe_mm_proj_up" : "moe_mm_proj_gate", w,
                            shape, n),
                   uint32_t((ff + kMoeTileRows - 1) / kMoeTileRows), tiles, 1);
  }
  {
    const std::array<VkBuffer, 7> bufs = {weights_[down.index].buf.handle(),
                                          h_buf,
                                          d_buf,
                                          iq_grid_.handle(),
                                          order_buf,
                                          offsets_buf,
                                          wts_buf};
    const MoeMmPC pc{uint32_t(rows), uint32_t(ff),       uint32_t(used), 0u,
                     0u,             uint32_t(experts), 0.0f,           0.0f};
    DispatchSimple(down_pipes[size_t(MoeSlot(down.type))], bufs,
                   std::as_bytes(std::span{&pc, 1}),
                   MoeStamp("moe_mm_split_down", down, shape, n),
                   uint32_t((rows + kMoeTileRows - 1) / kMoeTileRows), tiles, 1);
  }
  {
    const std::array<VkBuffer, 5> bufs = {
        d_buf, tensors_[out.tensor.id].buf.handle(), ids_buf, wts_buf, wts_buf};
    const MoeCombinePC pc{uint32_t(rows), uint32_t(used), 0u,
                          uint32_t(out.first),
                          mode == backend::Output::kAdd ? 1u : 0u};
    DispatchSimple(
        p_moe_combine_, bufs, std::as_bytes(std::span{&pc, 1}),
        RowsStamp("moe_combine", ProfileKind::kOther, n, rows),
        uint32_t((rows + kMoeCombineThreads - 1) / kMoeCombineThreads),
        uint32_t(n), 1);
  }
  ++tensors_[moe_d_.id].version;
}

void VkBackend::MoeSoftmaxFfn(backend::Tensor x, int64_t n,
                              const backend::Weight& router,
                              const backend::Weight& gate,
                              const backend::Weight& up,
                              const backend::Weight& down, int64_t used,
                              backend::Output mode, backend::Rows out) {
  const int64_t experts = router.rows;
  const int64_t ff = gate.rows / experts;
  OpKey moe_key{};
  moe_key.op = Op::kMoeExperts;
  moe_key.ggml_type = gate.type;
  moe_key.ggml_type2 = down.type;
  moe_key.layout = Layout::kSplitGateUp;
  moe_key.rows = ff;
  moe_key.cols = gate.cols;
  moe_key.n = n;
  moe_key.experts = experts;
  moe_key.used = used;
  moe_key.fast_math = fast_math_;
  const Choice moe_choice =
      SelectWithDb(moe_key, facts_, tuning_, ActivePerfDb());
  LogFallbackOnce(moe_key, moe_choice);
  if (MoeSlot(gate.type) < 0 || MoeSlot(up.type) < 0 ||
      MoeSlot(down.type) < 0 || experts > kMaxMoeExperts ||
      gate.cols % 256 != 0 || ff % 256 != 0 ||
      moe_choice.variant == Variant::kUnsupported) {
    std::fprintf(stderr, "MoeSoftmaxFfn: unsupported expert types or shapes\n");
    return;
  }
  EnsureScratch(moe_logits_, n, experts);
  EnsureScratch(moe_ids_, n, used);
  EnsureScratch(moe_weights_, n, used);
  EnsureScratch(moe_h_, n * used, ff);

  // 1. Router logits.
  const InputBinding in = PrepareInput(x.id, 0, n, backend::Norm::None());
  DispatchLinear(router, in, n, backend::Output::kOverwrite, {moe_logits_, 0},
                 true);
  // 2. Softmax top-k and normalized weights.
  {
    const VkBuffer logits = tensors_[moe_logits_.id].buf.handle();
    const std::array<VkBuffer, 4> bufs = {
        logits, logits, tensors_[moe_ids_.id].buf.handle(),
        tensors_[moe_weights_.id].buf.handle()};
    MoeRoutePC pc{uint32_t(experts), uint32_t(used), 0u, 1.0f, 1u};
    if (moe_debug_hook_ != nullptr && moe_debug_hook_->mask.size == 8) {
      for (int w = 0; w < 8; ++w) pc.mask[w] = moe_debug_hook_->mask[uint64_t(w)];
    }
    DispatchSimple(p_moe_route_, bufs, std::as_bytes(std::span{&pc, 1}),
                   RowsStamp("moe_route_softmax", ProfileKind::kOther, n,
                             experts),
                   uint32_t(n), 1, 1);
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
  // Prompt: expert weights once per tile.
  if (moe_choice.variant == Variant::kMoeMmF16 ||
      moe_choice.variant == Variant::kMoeMmF32) {
    MoeSplitPrompt(in, n, gate, up, down, experts, used, mode, out,
                   moe_choice.variant == Variant::kMoeMmF16);
    ++tensors_[moe_h_.id].version;
    ++tensors_[out.tensor.id].version;
    return;
  }
  // 3. H = silu(gate_e x) * up_e x for the selected experts.
  DispatchMoeProj(gate, experts, in.buffer, in.x_first, n, used, false);
  DispatchMoeProj(up, experts, in.buffer, in.x_first, n, used, true);
  // 4. out (+)= sum of the weighted down projections.
  {
    const VkBuffer wts_buf = tensors_[moe_weights_.id].buf.handle();
    const std::array<VkBuffer, 7> bufs = {
        weights_[down.index].buf.handle(), tensors_[moe_h_.id].buf.handle(),
        tensors_[out.tensor.id].buf.handle(), iq_grid_.handle(),
        tensors_[moe_ids_.id].buf.handle(), wts_buf, wts_buf};
    const int64_t rows = down.rows / experts;
    const MoePC pc{uint32_t(rows),
                   uint32_t(ff),
                   uint32_t(used),
                   0u,
                   0u,
                   uint32_t(out.first),
                   mode == backend::Output::kAdd ? 1u : 0u,
                   0.0f,
                   0.0f};
    const backend::MoeShape shape{experts, used, ff, 1.0f, 0.0f, 0.0f};
    DispatchMoe(p_moe_split_down_[size_t(MoeSlot(down.type))], bufs, &pc,
                sizeof(pc),
                uint32_t(MatvecGroups(uint64_t(rows), tuning_.matvec_rows)), 1,
                uint32_t(n), MoeStamp("moe_down", down, shape, n));
  }
  ++tensors_[moe_h_.id].version;
  ++tensors_[out.tensor.id].version;
}

void VkBackend::IndexerPool(backend::Tensor raw, int64_t first_block,
                            int64_t blocks, int64_t ratio, backend::Norm norm,
                            int64_t rope_dims, backend::Tensor table,
                            backend::Tensor pooled) {
  if (raw.cols > int64_t(kIndexerMaxDim)) {
    std::fprintf(stderr, "indexer_pool: %lld values > %u\n",
                 static_cast<long long>(raw.cols), kIndexerMaxDim);
    return;
  }
  const std::array<VkBuffer, 4> bufs = {
      tensors_[raw.id].buf.handle(), weights_[norm.weight.index].buf.handle(),
      tensors_[table.id].buf.handle(), tensors_[pooled.id].buf.handle()};
  const IndexerPoolPC pc{uint32_t(first_block), uint32_t(ratio),
                         uint32_t(raw.cols), uint32_t(rope_dims), norm.eps};
  DispatchSimple(p_indexer_pool_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("indexer_pool", ProfileKind::kNorm, blocks * ratio,
                           raw.cols),
                 uint32_t(blocks), 1, 1);
  ++tensors_[pooled.id].version;
}

void VkBackend::QsaAttention(backend::Tensor q, int64_t n,
                             backend::Tensor keys, backend::Tensor values,
                             const backend::AttentionShape& shape,
                             int32_t first_position, backend::Tensor index_q,
                             backend::Tensor pooled,
                             const backend::QsaShape& qsa,
                             backend::Tensor out) {
  // While even the last row sees no more blocks than it selects, every row
  // attends to its whole causal past: the dense kernels are exact for that.
  const int64_t last_visible = (first_position + n) / qsa.ratio;
  if (last_visible <= qsa.top_blocks) {
    Attention(q, n, keys, values, shape, first_position, out);
    return;
  }
  const auto kv_fmt = tensors_[keys.id].kv_fmt;
  if (kv_fmt != tensors_[values.id].kv_fmt) {
    std::fprintf(stderr,
                 "vulkan: QsaAttention keys/values kv_fmt mismatch (%d vs %d)\n",
                 int(kv_fmt), int(tensors_[values.id].kv_fmt));
    std::abort();
  }
  OpKey qsa_key{};
  qsa_key.op = Op::kQsaAttention;
  qsa_key.layout = (kv_fmt == TensorRecord::KvFormat::kTurbo4 ||
                    kv_fmt == TensorRecord::KvFormat::kTurboD4)
                       ? Layout::kKvTurbo4
                       : (kv_fmt == TensorRecord::KvFormat::kQ8
                              ? Layout::kKvQ8
                              : (kv_fmt == TensorRecord::KvFormat::kF16
                                     ? Layout::kKvF16
                                     : Layout::kKvF32));
  qsa_key.n = n;
  qsa_key.group = shape.heads / shape.kv_heads;
  qsa_key.head_dim = shape.head_dim;
  qsa_key.index_heads = qsa.index_heads;
  qsa_key.index_dim = qsa.index_dim;
  qsa_key.fast_math = fast_math_;
  const Choice qsa_choice =
      SelectWithDb(qsa_key, facts_, tuning_, ActivePerfDb());
  LogFallbackOnce(qsa_key, qsa_choice);
  if (qsa_choice.variant == Variant::kUnsupported) {
    std::fprintf(stderr, "qsa_attention: %s\n", qsa_choice.reason);
    return;
  }
  const int64_t max_positions = qsa.top_blocks * qsa.ratio + qsa.ratio;
  EnsureScratch(qsa_keys_, n, last_visible);
  EnsureScratch(qsa_positions_, n, max_positions);
  EnsureScratch(qsa_counts_, n, 1);
  {
    const std::array<VkBuffer, 3> bufs = {tensors_[index_q.id].buf.handle(),
                                          tensors_[pooled.id].buf.handle(),
                                          tensors_[qsa_keys_.id].buf.handle()};
    const QsaScorePC pc{uint32_t(first_position),  uint32_t(qsa.ratio),
                        uint32_t(qsa.index_heads), uint32_t(qsa.index_dim),
                        uint32_t(qsa.top_blocks),  uint32_t(last_visible)};
    DispatchSimple(p_qsa_score_, bufs, std::as_bytes(std::span{&pc, 1}),
                   RowsStamp("qsa_score", ProfileKind::kAttention, n,
                             last_visible),
                   uint32_t(CeilDiv(last_visible, int64_t(kQsaScoreBlocks))),
                   uint32_t(n), 1);
  }
  {
    const std::array<VkBuffer, 3> bufs = {
        tensors_[qsa_keys_.id].buf.handle(),
        tensors_[qsa_positions_.id].buf.handle(),
        tensors_[qsa_counts_.id].buf.handle()};
    const QsaSelectPC pc{uint32_t(first_position), uint32_t(qsa.ratio),
                         uint32_t(qsa.top_blocks), uint32_t(last_visible),
                         uint32_t(max_positions)};
    DispatchSimple(p_qsa_select_, bufs, std::as_bytes(std::span{&pc, 1}),
                   RowsStamp("qsa_select", ProfileKind::kAttention, n,
                             last_visible),
                   uint32_t(n), 1, 1);
  }
  if (n == 1) {
    QsaDecodeAttention(q, keys, values, shape, first_position, qsa,
                       max_positions, out);
    return;
  }
  {
    const std::array<VkBuffer, 6> bufs = {
        tensors_[q.id].buf.handle(),
        tensors_[keys.id].buf.handle(),
        tensors_[values.id].buf.handle(),
        tensors_[qsa_positions_.id].buf.handle(),
        tensors_[qsa_counts_.id].buf.handle(),
        tensors_[out.id].buf.handle()};
    const QsaAttentionPC pc{uint32_t(shape.heads), uint32_t(shape.kv_heads),
                            uint32_t(shape.head_dim), uint32_t(max_positions),
                            shape.scale};
    const bool kv16 = kv_fmt == TensorRecord::KvFormat::kF16;
    const bool kv8 = kv_fmt == TensorRecord::KvFormat::kQ8;
    const VkPipelineObj& qsa_pipe =
        kv8 ? p_qsa_attention_kv8_
            : (kv16 ? p_qsa_attention_kv16_ : p_qsa_attention_);
    if (qsa_pipe.handle() == VK_NULL_HANDLE) {
      // Device shared memory cannot hold the batched qsa_attention shader;
      // run each query row through the single-row gather + dense decode path.
      // Order r = 0..n-1 preserves row 0 of qsa_positions_ for r == 0, then
      // overwrites it from each subsequent non-overlapping row r >= 1.
      EnsureScratch(qsa_row_q_, 1, q.cols);
      EnsureScratch(qsa_row_out_, 1, out.cols);
      const VkDeviceSize q_row_bytes = VkDeviceSize(q.cols) * sizeof(float);
      const VkDeviceSize out_row_bytes = VkDeviceSize(out.cols) * sizeof(float);
      const VkDeviceSize pos_row_bytes =
          VkDeviceSize(max_positions) * sizeof(int32_t);
      for (int64_t r = 0; r < n; ++r) {
        TransferBarrier();
        const VkBufferCopy q_copy{VkDeviceSize(r) * q_row_bytes, 0,
                                  q_row_bytes};
        fns_.vkCmdCopyBuffer(cmd_, tensors_[q.id].buf.handle(),
                             tensors_[qsa_row_q_.id].buf.handle(), 1, &q_copy);
        if (r != 0) {
          const VkBufferCopy pos_copy{VkDeviceSize(r) * pos_row_bytes, 0,
                                      pos_row_bytes};
          fns_.vkCmdCopyBuffer(cmd_, tensors_[qsa_positions_.id].buf.handle(),
                               tensors_[qsa_positions_.id].buf.handle(), 1,
                               &pos_copy);
        }
        TransferBarrier();
        QsaDecodeAttention(qsa_row_q_, keys, values, shape,
                           int32_t(first_position + r), qsa, max_positions,
                           qsa_row_out_);
        TransferBarrier();
        const VkBufferCopy out_copy{0, VkDeviceSize(r) * out_row_bytes,
                                    out_row_bytes};
        fns_.vkCmdCopyBuffer(cmd_, tensors_[qsa_row_out_.id].buf.handle(),
                             tensors_[out.id].buf.handle(), 1, &out_copy);
        TransferBarrier();
      }
      ++tensors_[out.id].version;
      return;
    }
    // A workgroup serves up to kQsaHeadsPerGroup query heads of one KV head.
    const int64_t head_chunks =
        CeilDiv(shape.heads / shape.kv_heads, int64_t(kQsaHeadsPerGroup));
    DispatchSimple(qsa_pipe, bufs,
                   std::as_bytes(std::span{&pc, 1}),
                   AttentionStamp("qsa_attention", shape, n, first_position,
                                  keys.cols, kv8 ? 1.125 : (kv16 ? 2.0 : 4.0)),
                   uint32_t(shape.kv_heads * head_chunks), uint32_t(n), 1);
  }
  ++tensors_[out.id].version;
}

void VkBackend::QsaDecodeAttention(backend::Tensor q, backend::Tensor keys,
                                   backend::Tensor values,
                                   const backend::AttentionShape& shape,
                                   int32_t first_position,
                                   const backend::QsaShape& qsa,
                                   int64_t max_positions, backend::Tensor out) {
  // The row selects top_blocks whole blocks plus its incomplete tail block:
  // the same count qsa_select.comp writes, known here without a readback.
  const int64_t p = first_position;
  const int64_t visible = (p + 1) / qsa.ratio;
  const int64_t count = qsa.top_blocks * qsa.ratio + (p + 1 - visible * qsa.ratio);
  // A copy, not a reference: allocating scratch below grows tensors_.
  const TensorRecord::KvFormat kv_fmt = tensors_[keys.id].kv_fmt;
  if (kv_fmt != tensors_[values.id].kv_fmt) {
    std::fprintf(
        stderr,
        "vulkan: QsaDecodeAttention keys/values kv_fmt mismatch (%d vs %d)\n",
        int(kv_fmt), int(tensors_[values.id].kv_fmt));
    std::abort();
  }
  const VkDeviceSize row_bytes =
      KvRowBytes(kv_fmt == TensorRecord::KvFormat::kF16,
                 kv_fmt == TensorRecord::KvFormat::kQ8, keys.cols);
  const uint32_t row_words = uint32_t(row_bytes / sizeof(uint32_t));
  // Scratch caches in the cache's own format, so Attention picks the same
  // kernels (and reads Q8 / FP16 rows as it does the real cache).
  const auto ensure = [&](backend::Tensor& t) {
    if (t.valid() && t.rows >= max_positions &&
        tensors_[t.id].kv_fmt == kv_fmt && t.cols == keys.cols) {
      return;
    }
    if (t.id != 0 && t.id < tensors_.size()) {
      if (recording_) Flush();
      ClearDescCache();
      tensor_bytes_ -= int64_t(tensors_[t.id].buf.size());
      tensors_[t.id].buf.Reset();
    }
    t = AllocateBytes(max_positions, keys.cols,
                      row_bytes * VkDeviceSize(max_positions), kv_fmt);
  };
  ensure(qsa_gather_k_);
  ensure(qsa_gather_v_);
  const std::array<VkBuffer, 5> bufs = {
      tensors_[qsa_positions_.id].buf.handle(), tensors_[keys.id].buf.handle(),
      tensors_[values.id].buf.handle(), tensors_[qsa_gather_k_.id].buf.handle(),
      tensors_[qsa_gather_v_.id].buf.handle()};
  const QsaGatherPC pc{uint32_t(count), row_words};
  DispatchSimple(p_qsa_gather_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("qsa_gather", ProfileKind::kOther, count,
                           int64_t(row_words)),
                 uint32_t(CeilDiv(count * int64_t(row_words),
                                  int64_t(kQsaGatherThreads))),
                 1, 1);
  ++tensors_[qsa_gather_k_.id].version;
  ++tensors_[qsa_gather_v_.id].version;
  // Causal over the `count` gathered rows: the last one is "position" count-1.
  Attention(q, 1, qsa_gather_k_, qsa_gather_v_, shape, int32_t(count - 1), out);
}

}  // namespace odana::vulkan
