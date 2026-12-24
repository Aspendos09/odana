// Qwen3 decoder graph (GGUF architecture "qwen3"), float32, over batches of
// tokens. Shared by every backend (docs/ARCHITECTURE.md sections 4.3-4.5).
//
// Layer: h = RMSNorm(x); q, k, v = Wq h, Wk h, Wv h; per-head RMSNorm of q and
// k, NEOX RoPE; grouped-query causal attention over the KV cache;
// x += Wo attn. Then h = RMSNorm(x); x += Wdown(silu(Wgate h) * Wup h).
// End: logits = W_out RMSNorm(x), W_out = token_embd when output.weight is
// absent. Sizes from qwen3.* GGUF keys; weights are named as in llama.cpp.
//
// Inputs: a parsed gguf::File (header only), a Backend holding the weights
// and every activation (section 4.5), an Allocator for the graph's own small
// tables. Forward(tokens, first_position) processes any number of tokens at
// positions first_position, first_position + 1, ... (prefill or one decode
// step) in chunks of max_batch, and returns the greedy next token after the
// last one; only that token's logits are computed. Logits() reads them back
// on demand. No libc: math from core/base/math.h, so WASM and native agree.
//
// Extending: another architecture is another class with the same shape;
// moving more work to the GPU means new Backend operations, not changes here.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/model.h"

namespace odana::models {

class Qwen3 final : public Model {
 public:
  [[nodiscard]] InitStatus Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int32_t max_context, int32_t max_batch);
  /// Runs tokens at positions first_position...; returns the greedy next
  /// token after the last one, or kInvalidInput.
  [[nodiscard]] int32_t Forward(Span<const int32_t> tokens,
                                int32_t first_position) override;
  [[nodiscard]] bool ForwardGreedyAll(Span<const int32_t> tokens,
                                      int32_t first_position,
                                      Span<int32_t> out_tokens) override;
  [[nodiscard]] bool ForwardNoHead(Span<const int32_t> tokens,
                                   int32_t first_position) override;
  /// The last Forward's logits (vocab floats), read from the backend.
  [[nodiscard]] Span<const float> Logits() override;
  [[nodiscard]] int64_t vocab() const override { return output_.rows; }
  [[nodiscard]] int64_t max_context() const override { return max_context_; }

 private:
  struct Layer {
    backend::Weight attn_norm, q, k, v, q_norm, k_norm, out, ffn_norm, gate, up,
        down;
    backend::Tensor keys, values;  // KV cache: max_context x kv_dim
  };
  [[nodiscard]] InitStatus FindWeights(const gguf::File& file);
  [[nodiscard]] InitStatus AllocateTensors(Allocator& allocator,
                                           double rope_base);
  /// One chunk of at most max_batch tokens.
  void Chunk(Span<const int32_t> tokens, int32_t first_position);
  void Attention(const Layer& l, int64_t n, int32_t first_position);
  void FeedForward(const Layer& l, int64_t n);
  [[nodiscard]] backend::Norm NormOf(const backend::Weight& w) const {
    return backend::Norm::With(w, eps_);
  }

  backend::Backend* backend_ = nullptr;  // non-owning; set by Init
  Span<Layer> layers_;
  backend::Weight embed_{}, output_norm_{}, output_{};
  int64_t dim_ = 0, ffn_ = 0, heads_ = 0, kv_heads_ = 0, head_dim_ = 0;
  int32_t max_context_ = 0, max_batch_ = 0;
  float eps_ = 0;
  // Activations on the backend, max_batch rows each.
  backend::Tensor x_{}, q_{}, k_{}, attention_{}, ffn_hidden_{};
  backend::Tensor logits_{};  // one row: the last token
  backend::Tensor rope_{};    // max_context x head_dim: cosines, then sines
  Span<float> logits_host_;   // filled by Logits()
  int32_t last_row_ = 0;      // row of x_ holding the last token
};

}  // namespace odana::models
