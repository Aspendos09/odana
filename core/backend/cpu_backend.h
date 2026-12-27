// CPU reference backend: implements backend::Backend in host memory and
// defines the exact meaning of every operation (docs/ARCHITECTURE.md 4.5).
// Other backends are tested against it.
//
// Inputs: the parsed GGUF file and its tensor data section (e.g. part of an
// mmap); an Allocator for tensors and scratch. Weights are read in place:
// Linear dequantizes one weight row (core/quants) and reuses it for all n
// token rows. RMSNorm sums squares in double; every other sum is float32 in
// index order. Single thread; no libc (shared by WASM and native).
//
// What it leaves to others: speed (SIMD, threads); this is the reference.
//
// Extending: a new operation in backend.h gets its reference here first.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/heap.h"
#include "gguf/gguf.h"

namespace odana::backend {

class CpuBackend final : public Backend {
 public:
  /// Uses file's tensor table; tensor bytes are data.Sub(offset, ...).
  void Attach(const gguf::File& file, Bytes data, Allocator& allocator);

  [[nodiscard]] Tensor Allocate(int64_t rows, int64_t cols) override;
  void Upload(Tensor t, Span<const float> values) override;
  void UploadRows(Tensor t, int64_t first_row,
                  Span<const float> values) override;
  void Read(Tensor t, int64_t row, Span<float> out) override;
  void ReadRows(Tensor t, int64_t first_row, int64_t rows,
                Span<float> out) override;
  [[nodiscard]] bool ReadBytesAt(Tensor t, uint64_t offset,
                                 Span<uint8_t> out) override;
  [[nodiscard]] bool UploadBytesAt(Tensor t, uint64_t offset,
                                   Span<const uint8_t> src) override;
  [[nodiscard]] int32_t Argmax(Tensor t, int64_t row) override;
  void Embed(const Weight& w, Span<const int32_t> tokens, Tensor out) override;
  void Linear(const Weight& w, Rows x, int64_t n, Norm norm, Output mode,
              Rows y) override;
  void GateUp(const Weight& gate, const Weight& up, Tensor x, int64_t n,
              Norm norm, Tensor out) override;
  void NormRope(Tensor x, int64_t n, Norm norm, int64_t head_dim, Tensor table,
                int32_t first_position, Rows out) override;
  void Attention(Tensor q, int64_t n, Tensor keys, Tensor values,
                 const AttentionShape& shape, int32_t first_position,
                 Tensor out) override;

  [[nodiscard]] bool Supports(Feature feature) const override {
    return feature == Feature::kRecurrent || feature == Feature::kVision ||
           feature == Feature::kQwen4;
  }
  void HeadNormRope(Heads x, int64_t n, Norm norm, int64_t head_dim,
                    int64_t rope_dims, Tensor table, int32_t first_position,
                    Rows out) override;
  void CopyRows(Tensor src, int64_t n, Rows dst) override;
  void CopyRowRange(Rows src, int64_t n, Rows dst) override;
  void Copy2D(Tensor src, int64_t src_stride, int64_t src_offset, Tensor dst,
              int64_t dst_stride, int64_t dst_offset, int64_t rows,
              int64_t cols) override;
  void SigmoidGate(Tensor y, int64_t n, Heads gate, int64_t head_dim) override;
  void CausalConvSilu(Tensor x, int64_t n, const Weight& kernel, Tensor state,
                      Tensor out) override;
  void GatedDeltaNet(Tensor qkv, Tensor alpha, Tensor beta, int64_t n,
                     const Weight& dt_bias, const Weight& decay,
                     const DeltaNetShape& shape, Tensor state,
                     Tensor out) override;
  void GatedRmsNorm(Tensor x, int64_t n, Norm norm, int64_t head_dim,
                    Tensor z) override;
  void RmsNormRows(Tensor x, int64_t n, Norm norm, Rows out) override;

  // Feature::kQwen4.
  void CopyColumns(Tensor src, int64_t n, int64_t first_col,
                   Tensor dst) override;
  void HcNorm(Tensor x, int64_t n, int64_t hc, Norm norm, Tensor out) override;
  void HcLowRank(Tensor v, int64_t n, int64_t hc, Tensor lo,
                 Tensor weights) override;
  void HcMixMean(Tensor xn, Tensor gate, int64_t n, int64_t hc,
                 Tensor out) override;
  void HcCombine(Tensor res, Tensor block, Tensor weights, int64_t n,
                 int64_t hc) override;
  void PleGate(Tensor key, Tensor query, Tensor value, int64_t n, int64_t hc,
               Tensor out) override;
  void DilatedConvSiluAdd(Tensor x, int64_t n, const Weight& kernel,
                          int64_t dilation, Tensor state, Tensor add,
                          Tensor out) override;
  void SigmoidGatedRmsNorm(Tensor x, int64_t n, Norm norm, int64_t head_dim,
                           Tensor z) override;
  void MoeSoftmaxFfn(Tensor x, int64_t n, const Weight& router,
                     const Weight& gate, const Weight& up, const Weight& down,
                     int64_t used, Output mode, Rows out) override;
  void ScaleRowsBySigmoid(Tensor y, int64_t n, Tensor s) override;
  void IndexerPool(Tensor raw, int64_t first_block, int64_t blocks,
                   int64_t ratio, Norm norm, int64_t rope_dims, Tensor table,
                   Tensor pooled) override;
  void QsaAttention(Tensor q, int64_t n, Tensor keys, Tensor values,
                    const AttentionShape& shape, int32_t first_position,
                    Tensor index_q, Tensor pooled, const QsaShape& qsa,
                    Tensor out) override;
  void SetMoeDebugHook(const MoeDebugHook* hook) override {
    moe_debug_hook_ = hook;
  }

  // Feature::kVision.
  void LayerNorm(Tensor x, int64_t n, const Weight& w, const Weight& b,
                 float eps, Rows out) override;
  void AddBias(Rows y, int64_t n, const Weight& bias) override;
  void AddScaled(Tensor x, int64_t n, const Weight& scale, Rows y) override;
  void Gelu(Tensor x, int64_t n, GeluKind kind) override;
  void EmbedBlend(const Weight& table, Span<const int32_t> index,
                  Span<const float> weights, int64_t taps, Tensor out) override;
  void Rope(Heads x, int64_t n, int64_t head_dim, int64_t rope_dims,
            Tensor table, int64_t table_first, Rows out,
            bool normal_pairs = false) override;
  void FullAttention(Heads q, Heads k, Heads v, int64_t n,
                     const AttentionShape& shape, Tensor out) override;
  void HadamardTransform(Tensor x, int64_t n, int64_t block_size,
                         const Weight* signs, Tensor out) override;
  void Softcap(Tensor x, int64_t count, float cap) override;
  void Clamp(Tensor x, int64_t count, float lo, float hi) override;
  void ElemBinary(Tensor a, int64_t a_offset, Tensor b, int64_t b_offset,
                  int64_t count, uint32_t op, float scale_a = 1.0f,
                  float scale_b = 1.0f, int64_t b_wrap = 0) override;

 private:
  // Tensor ids per model: Qwen3 needs 2 per layer (KV cache) plus about 12;
  // Qwen3.5 2 per layer plus about 20; Dory2 (124 virtual layers) ~265.
  static constexpr uint32_t kMaxTensors = 512;

  /// One token of GatedDeltaNet for value head h: decays and updates its
  /// state row and writes v_dim outputs (q, k already L2-normalized).
  static void DeltaRuleStep(Span<float> s, Span<const float> q,
                            Span<const float> k, Span<const float> v,
                            float decay, float beta, float scale,
                            Span<float> delta, Span<float> out);

  /// A scratch buffer that only grows (bump heap: the old one is abandoned,
  /// so it reaches the largest batch once and stays).
  struct Scratch {
    Span<float> values;
    [[nodiscard]] Span<float> Get(Allocator& allocator, int64_t size);
  };

  [[nodiscard]] Span<float> Row(Tensor t, int64_t row) const {
    return tensors_[t.id].Sub(uint64_t(row * t.cols), uint64_t(t.cols));
  }
  [[nodiscard]] Bytes WeightBytes(const Weight& w) const;
  [[nodiscard]] Span<const float> F32(const Weight& w) const;
  /// n rows of x from `first`, normalized into scratch (x itself if no norm).
  [[nodiscard]] Span<const float> Normalized(Tensor x, int64_t first, int64_t n,
                                             Norm norm);
  /// y row t (stride y_stride) = or += W x row t, for t < n.
  void Matmul(const Weight& w, Span<const float> x, int64_t n, Span<float> y,
              int64_t y_stride, Output mode);
  /// out[i] = (rows first_row .. first_row + out.size - 1 of w) . x: a
  /// slice of a (possibly 3D) weight times one input vector.
  void MatvecRows(const Weight& w, int64_t first_row, Span<const float> x,
                  Span<float> out);
  /// Attention of one query row over the listed cache rows (row r of q).
  void AttendRows(Tensor q, int64_t r, Tensor keys, Tensor values,
                  const AttentionShape& shape, Span<const int32_t> rows,
                  Tensor out);

  const gguf::File* file_ = nullptr;  // non-owning; set once by Attach
  Bytes data_;
  Allocator* allocator_ = nullptr;  // non-owning; set once by Attach
  Span<float> tensors_[kMaxTensors] = {};
  uint32_t count_ = 1;  // id 0 is reserved for "no tensor"
  Scratch norm_, gate_up_, weight_row_, scores_, conv_window_, delta_net_;
  Scratch moe_, qsa_, hadamard_;
  Span<int32_t> qsa_rows_;  // QsaAttention's row list, grows like Scratch
  const MoeDebugHook* moe_debug_hook_ = nullptr;
};

}  // namespace odana::backend
