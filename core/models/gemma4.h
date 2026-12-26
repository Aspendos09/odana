// Gemma 4 hybrid decoder graph (GGUF architecture "gemma4"), float32, over
// batches of tokens. Shared by every backend (docs/ARCHITECTURE.md 2.3, 4.8).
//
// Features:
//   - Interleaved sliding-window (SWA) and global full-attention layers with
//     distinct head dimensions, RoPE bases, and RoPE dimensions.
//   - Per-head Q/K RMSNorm + unweighted V RMSNorm; optional K=V projection
//     sharing (when blk.L.attn_v.weight is absent) and KV cache sharing across
//     trailing layers (gemma4.attention.shared_kv_layers).
//   - Optional attention logit softcapping and final logit softcapping.
//   - Post-attention and post-FFN RMSNorms; GeGLU FFN (gelu_tanh(gate) * up).
//   - Optional Per-Layer Embeddings (PLE, embedding_length_per_layer_input > 0)
//     and optional per-layer scalar layer_output_scale.
//   - Bidirectional attention support inside ForwardEmbeddings (images).
//
// No libc/STL: math from core/base/math.h, so WASM and native agree.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/model.h"

namespace odana::models {

class Gemma4 final : public Model {
 public:
  [[nodiscard]] InitStatus Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int32_t max_context, int32_t max_batch);
  [[nodiscard]] int32_t Forward(Span<const int32_t> tokens,
                                int32_t first_position) override;
  [[nodiscard]] bool ForwardGreedyAll(Span<const int32_t> tokens,
                                      int32_t first_position,
                                      Span<int32_t> out_tokens) override;
  [[nodiscard]] bool ForwardNoHead(Span<const int32_t> tokens,
                                   int32_t first_position) override;
  [[nodiscard]] int32_t ForwardEmbeddings(const EmbeddingInput& input,
                                          int32_t first_position) override;
  [[nodiscard]] Span<const float> Logits() override;
  [[nodiscard]] int64_t vocab() const override { return output_.rows; }
  [[nodiscard]] int64_t max_context() const override { return max_context_; }
  [[nodiscard]] int64_t KvRowBytes() const override;
  [[nodiscard]] bool SaveKvRows(int64_t first, int64_t count,
                                Span<uint8_t> dst) override;
  [[nodiscard]] bool SliceKvRows(Span<const uint8_t> src, int64_t src_count,
                                 int64_t first, int64_t count,
                                 Span<uint8_t> dst) const override;
  [[nodiscard]] bool RestoreKvRows(int64_t first, int64_t count,
                                   Span<const uint8_t> src) override;

 private:
  struct Layer {  // trivial, so the array comes from AllocateSpan
    bool is_swa;
    bool kv_shared;
    bool has_v;
    bool has_ple;
    int32_t kv_source;  // index of layer owning KV cache
    float output_scale;
    backend::Weight attn_norm, q, k, v, q_norm, k_norm, out, post_attn_norm;
    backend::Weight ffn_norm, gate, up, down, post_ffn_norm;
    backend::Weight ple_inp_gate, ple_proj, ple_post_norm;
    backend::Tensor keys, values;  // non-shared layers allocate FP32 KV caches
  };

  [[nodiscard]] InitStatus FindWeights(const gguf::File& file,
                                       Allocator& allocator);
  [[nodiscard]] InitStatus AllocateTensors(Allocator& allocator);
  [[nodiscard]] InitStatus ComputeRopeTable(backend::Tensor table,
                                            int64_t rope_dims, double freq_base,
                                            Allocator& allocator);
  void ComputePle(Span<const int32_t> tokens, bool has_tokens, int64_t n);
  void RunLayers(int64_t n, int32_t first_position, bool has_ple_tok,
                 bool bidirectional);
  void ChunkTokens(Span<const int32_t> tokens, int32_t first_position,
                   bool run_head, bool all_rows);
  [[nodiscard]] backend::Norm NormOf(const backend::Weight& w) const {
    return backend::Norm::With(w, eps_);
  }

  backend::Backend* backend_ = nullptr;  // non-owning; set by Init
  Span<Layer> layers_;
  backend::Weight embed_{}, output_norm_{}, output_{};
  backend::Weight ple_tok_embd_{}, ple_model_proj_{}, ple_proj_norm_{};
  int64_t dim_ = 0, ffn_ = 0, heads_ = 0, kv_heads_ = 0;
  int64_t head_dim_global_ = 0, head_dim_swa_ = 0;
  int64_t rope_dims_global_ = 0, rope_dims_swa_ = 0;
  int64_t sliding_window_ = 0, shared_kv_layers_ = 0, ple_dim_ = 0;
  double rope_base_global_ = 1000000.0, rope_base_swa_ = 10000.0;
  float eps_ = 1e-6f, attn_scale_ = 1.0f;
  float attn_softcap_ = 0.0f, final_softcap_ = 0.0f;
  float embed_scale_ = 1.0f;
  int32_t max_context_ = 0, max_batch_ = 0;
  // Activations (max_batch rows).
  backend::Tensor x_{}, h_{}, q_{}, k_raw_{}, v_raw_{}, attention_{}, proj_{};
  backend::Tensor gate_{}, up_{}, ffn_out_{};
  backend::Tensor ple_all_{}, ple_proj_{}, ple_g_{}, ple_p_{};
  backend::Tensor logits_{};
  backend::Tensor rope_global_{}, rope_swa_{};
  Span<float> logits_host_;
  int32_t last_row_ = 0;
  int64_t logits_rows_ = 1;
};

}  // namespace odana::models
