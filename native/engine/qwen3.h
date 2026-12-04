// Qwen3 decoder (GGUF architecture "qwen3"), one token at a time, float32,
// single thread (ARCHITECTURE 4.3).
//
// Layer: x += Wo * Attention(RoPE(RMSNorm_head(Wq h)), RoPE(RMSNorm_head(Wk
// h)), Wv h) with h = RMSNorm(x); then x += Wdown(silu(Wgate h) * Wup h) with
// h = RMSNorm(x). NEOX RoPE (pairs i, i + head_dim/2), grouped-query attention,
// output layer tied to token_embd when output.weight is absent. Sizes come
// from qwen3.* GGUF keys. Weights stay in the memory-mapped file and are
// dequantized row by row (quants.h).
//
// Step(token, position) appends the token to the KV cache and returns the
// greedy next token. Positions must be 0, 1, 2, ... (kMaxContext at most).
//
// Extending: other architectures get their own class with the same Load/Step
// shape; a faster path replaces Matvec only.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engine/tokenizer.h"
#include "gguf/gguf.h"

namespace odana::engine {

inline constexpr int32_t kMaxContext = 2048;  // KV cache positions

struct Matrix {
  const uint8_t* data = nullptr;
  uint32_t type = 0;
  int64_t cols = 0;  // ne[0], values per row
  int64_t rows = 0;
};

class Qwen3 {
 public:
  /// Maps the file and reads sizes, weights and tokenizer. Returns an empty
  /// string on success, else what went wrong.
  std::string Load(const char* path);
  int32_t Step(int32_t token, int32_t position);
  const Tokenizer& tokenizer() const { return tokenizer_; }

 private:
  struct Layer {
    Matrix attn_norm, q, k, v, q_norm, k_norm, out, ffn_norm, gate, up, down;
  };
  void Matvec(const Matrix& w, const float* x, float* y);
  void Attention(int layer, int32_t position);
  void FeedForward(const Layer& l);

  gguf::File file_;
  Tokenizer tokenizer_;
  std::vector<Layer> layers_;
  Matrix embed_, output_norm_, output_;
  int64_t dim_ = 0, ffn_ = 0, heads_ = 0, kv_heads_ = 0, head_dim_ = 0;
  float eps_ = 1e-6f, rope_base_ = 1e6f;
  std::vector<float> x_, h_, q_, k_, v_, att_, ffn_a_, ffn_b_, row_, logits_;
  std::vector<float> key_cache_, value_cache_;  // [layer][position][kv dim]
};

}  // namespace odana::engine
