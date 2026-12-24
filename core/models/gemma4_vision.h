// Gemma 4 vision encoder (mmproj GGUF, clip.projector_type "gemma4v" /
// "gemma4uv"): ViT with learned 2D position embeddings (EmbedBlend), optional
// ClampLinear bounds, pre/post RMSNorm, Q/K RMSNorm + unweighted V RMSNorm,
// 2D NEOX RoPE, non-causal FullAttention (scale = 1.0), GeGLU FFN,
// merge x merge spatial average pooling, optional soft_emb_norm, and
// input_projection into the language model's embedding width.
//
// No libc/STL: math from core/base/math.h, so WASM and native agree.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/model.h"
#include "models/qwen35_vision.h"

namespace odana::models {

class Gemma4Vision {
 public:
  [[nodiscard]] InitStatus Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int64_t max_patches);
  [[nodiscard]] const Qwen35VisionConfig& config() const { return config_; }
  [[nodiscard]] int64_t max_patches() const { return max_patches_; }
  [[nodiscard]] bool Encode(Span<const float> patches, int32_t grid_h,
                            int32_t grid_w, Span<float> out);

 private:
  struct ClampBounds {  // trivial; AllocateSpan zero-fills
    bool has_in;
    bool has_out;
    float in_lo, in_hi;
    float out_lo, out_hi;
  };
  struct Block {  // trivial, so the array comes from AllocateSpan
    backend::Weight attn_norm, q, k, v, q_norm, k_norm, out, post_attn_norm;
    backend::Weight ffn_norm, gate, up, down, post_ffn_norm;
    ClampBounds q_clamp, k_clamp, v_clamp, out_clamp;
    ClampBounds gate_clamp, up_clamp, down_clamp;
  };

  [[nodiscard]] InitStatus FindWeights(const gguf::File& file,
                                       Allocator& allocator);
  void Embed(Span<const float> patches, int64_t n, int32_t grid_h,
             int32_t grid_w);
  void ClampLinear(const backend::Weight& w, const ClampBounds& cb,
                   backend::Tensor x, int64_t n, backend::Tensor out);
  void RunBlock(const Block& b, int64_t n);
  void PoolAndProject(int64_t n);

  backend::Backend* backend_ = nullptr;  // non-owning; set by Init
  Qwen35VisionConfig config_;
  double rope_base_ = 100.0;
  Span<Block> blocks_;
  backend::Weight patch_w_{}, patch_b_{}, pos_embd_{};
  backend::Weight soft_emb_norm_{}, proj_w_{};
  bool has_patch_b_ = false, has_soft_norm_ = false;
  int64_t max_patches_ = 0;
  // Activations.
  backend::Tensor patches_{}, x_{}, h_{}, tmp_in_{};
  backend::Tensor q_{}, k_{}, v_{}, attn_{}, proj_{};
  backend::Tensor gate_{}, up_{}, ffn_out_{};
  backend::Tensor rope_{}, pooled_{}, out_{};
  // Host staging.
  Span<float> rope_host_, tap_weight_;
  Span<int32_t> rows_, cols_, tap_index_;
};

}  // namespace odana::models
