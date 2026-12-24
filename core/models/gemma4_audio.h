// Gemma 4 audio Conformer encoder (mmproj GGUF, clip.projector_type
// "gemma4a" / "gemma4ua"): 2-layer strided Conv2D subsampling on log-mel frames
// (core/audio/audio_input), Conformer blocks (0.5x GeGLU FFN1, MHSA with Q/K
// RMSNorm + unweighted V RMSNorm + 1D RoPE + FullAttention, causal depthwise
// Conv1D module with GLU/RMSNorm/SiLU, 0.5x GeGLU FFN2, block RMSNorm), and
// audio projector into the language model's embedding width.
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

struct Gemma4AudioConfig {
  int64_t hidden = 0, ffn = 0, heads = 0, blocks = 0;
  int64_t mel_bins = 128, projection = 0;
  int64_t conv_kernel = 5, sub_channels = 128;
  double eps = 1e-6, rope_base = 10000.0;

  [[nodiscard]] constexpr int64_t head_dim() const { return hidden / heads; }
  [[nodiscard]] static constexpr int64_t SubsampledFrames(int64_t frames) {
    if (frames <= 0) return 0;
    const int64_t t1 = (frames + 1) / 2;
    return (t1 + 1) / 2;
  }
  [[nodiscard]] constexpr int64_t SubsampledBins() const {
    const int64_t f1 = (mel_bins + 1) / 2;
    return (f1 + 1) / 2;
  }
};

class Gemma4Audio {
 public:
  [[nodiscard]] InitStatus Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int64_t max_frames);
  [[nodiscard]] const Gemma4AudioConfig& config() const { return config_; }
  [[nodiscard]] int64_t max_frames() const { return max_frames_; }
  [[nodiscard]] int64_t OutputFrames(int64_t frames) const {
    return Gemma4AudioConfig::SubsampledFrames(frames);
  }
  /// Encodes `frames` rows of `config.mel_bins` log-mel floats into `out`
  /// (`OutputFrames(frames) * config.projection` floats).
  [[nodiscard]] bool Encode(Span<const float> mel, int64_t frames,
                            Span<float> out);

 private:
  struct Block {  // trivial, so the array comes from AllocateSpan
    backend::Weight ffn1_norm, ffn1_gate, ffn1_up, ffn1_down, ffn1_post_norm;
    backend::Weight attn_norm, q, k, v, q_norm, k_norm, attn_out, attn_post_norm;
    backend::Weight conv_norm, conv_pw1, conv_dw, conv_dw_norm, conv_pw2,
        conv_post_norm;
    backend::Weight ffn2_norm, ffn2_gate, ffn2_up, ffn2_down, ffn2_post_norm;
    backend::Weight norm;
  };

  [[nodiscard]] InitStatus FindWeights(const gguf::File& file);
  void RunSubsampling(Span<const float> mel, int64_t frames, int64_t t_sub);
  void RunBlock(const Block& b, int64_t t_sub);
  void RunGeGluFfn(const backend::Weight& norm, const backend::Weight& gate,
                   const backend::Weight& up, const backend::Weight& down,
                   const backend::Weight& post_norm, int64_t t_sub, float scale);
  void RunCausalDepthwiseConv(const backend::Weight& dw, int64_t t_sub);

  const gguf::File* file_ = nullptr;     // non-owning; set by Init
  backend::Backend* backend_ = nullptr;  // non-owning; set by Init
  Gemma4AudioConfig config_;
  Span<Block> blocks_;
  backend::Weight sub_c0_{}, sub_b0_{}, sub_n0_{};
  backend::Weight sub_c1_{}, sub_b1_{}, sub_n1_{};
  backend::Weight sub_out_{}, sub_out_b_{}, sub_norm_{};
  backend::Weight post_norm_{}, proj_{}, proj_b_{};
  bool has_sub_b0_ = false, has_sub_n0_ = false;
  bool has_sub_b1_ = false, has_sub_n1_ = false;
  bool has_sub_out_b_ = false, has_sub_norm_ = false;
  bool has_post_norm_ = false, has_proj_b_ = false;
  int64_t max_frames_ = 0, max_t_sub_ = 0, sub_flat_dim_ = 0;
  // Backend activations.
  backend::Tensor sub_flat_{}, x_{}, h_{};
  backend::Tensor q_{}, k_{}, v_{}, attn_{}, proj_t_{};
  backend::Tensor gate_{}, up_{}, ffn_out_{};
  backend::Tensor pw1_{}, conv_act_{}, conv_out_{};
  backend::Tensor rope_{}, out_{};
  // Host scratch for Conv2D subsampling and causal depthwise Conv1D.
  Span<float> conv_buf0_, conv_buf1_, conv_flat_host_;
  Span<float> dw_host_in_, dw_host_out_, rope_host_;
};

}  // namespace odana::models
