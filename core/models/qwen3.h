// Qwen3 decoder graph (GGUF architecture "qwen3"), one token per Step,
// float32. Shared by every backend (docs/ARCHITECTURE.md sections 4.3, 4.4).
//
// Layer: h = RMSNorm(x); q, k, v = Wq h, Wk h, Wv h; per-head RMSNorm of q and
// k, NEOX RoPE; grouped-query causal attention over the KV cache;
// x += Wo attn. Then h = RMSNorm(x); x += Wdown(silu(Wgate h) * Wup h).
// End: logits = W_out RMSNorm(x), W_out = token_embd when output.weight is
// absent. Sizes from qwen3.* GGUF keys; weights are named as in llama.cpp.
//
// Inputs: a parsed gguf::File (header only), a Backend holding the weights,
// an Allocator for activations and the KV cache (layers x max_context x kv
// dim floats, twice). Step(token, position) needs positions 0, 1, 2, ... and
// returns the greedy next token; Logits() the last logits (vocab floats).
// No libc: math from core/base/math.h, so WASM and native agree.
//
// Extending: another architecture is another class with the same shape;
// moving more work to the GPU means new Backend operations, not changes here.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/heap.h"
#include "gguf/gguf.h"

namespace odana::models {

enum class InitStatus : int32_t {
  kOk,
  kMissingKey,     // a qwen3.* size is missing or not positive
  kMissingTensor,  // a weight is not in the file
  kOutOfMemory,
};

class Qwen3 {
 public:
  InitStatus Init(const gguf::File& file, backend::Backend& backend,
                  Allocator& allocator, int32_t max_context);
  /// Processes token at position; returns the greedy next token, or -1 when
  /// position is out of range.
  int32_t Step(int32_t token, int32_t position);
  const float* Logits() const { return logits_; }
  int64_t vocab() const { return output_.rows; }

 private:
  struct Layer {
    backend::Weight attn_norm, q, k, v, q_norm, k_norm, out, ffn_norm, gate, up,
        down;
  };
  void Attention(const Layer& l, int64_t layer, int32_t position);
  void FeedForward(const Layer& l);
  void RmsNorm(const float* x, const backend::Weight& w, int64_t n, float* y);
  void Rope(float* head, int32_t position) const;

  backend::Backend* backend_ = nullptr;
  Layer* layers_ = nullptr;
  int64_t n_layers_ = 0;
  backend::Weight embed_, output_norm_, output_;
  int64_t dim_ = 0, ffn_ = 0, heads_ = 0, kv_heads_ = 0, head_dim_ = 0;
  int32_t max_context_ = 0;
  float eps_ = 0;
  double* inv_freq_ = nullptr;  // RoPE frequencies, head_dim / 2
  float *x_ = nullptr, *h_ = nullptr, *q_ = nullptr, *k_ = nullptr,
        *v_ = nullptr, *att_ = nullptr, *gate_ = nullptr, *up_ = nullptr,
        *scores_ = nullptr, *logits_ = nullptr;
  float *key_cache_ = nullptr, *value_cache_ = nullptr;
};

}  // namespace odana::models
