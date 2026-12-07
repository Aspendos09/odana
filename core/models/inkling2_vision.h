// Inkling 2 vision encoder (mmproj GGUF, clip.projector_type "inkling2v"):
// ViT with a CLS token, non-align-corners bilinear position embeddings,
// pre-LayerNorm, 2D normal-pair RoPE, full attention, LayerScale, GELU (erf),
// and a 2 x 2 patch merger without biases into the language model's width.
// Math: docs/ARCHITECTURE.md 4.9 C; oracle: tests/inkling2_vision_reference.py.
//
// Inputs: a parsed mmproj gguf::File, a Backend that Supports(kVision), an
// Allocator for host tables, and merge-ordered patch rows of a grid_h x
// grid_w patch grid. Output: (grid_h * grid_w / merge^2) rows of
// projection_dim floats on the host.
//
// What it leaves to others: decoding and resizing images (image_prep), prompt
// layout and Inkling2::ForwardEmbeddings.
//
// Extending: Qwen3.5 uses Qwen35Vision; Gemma 4 encoders get their own classes.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/model.h"
#include "models/qwen35_vision.h"

namespace odana::models {

class Inkling2Vision {
 public:
  /// Reads the config and weights; allocates activations for up to
  /// max_patches patches per image (a multiple of merge^2) plus one CLS row.
  [[nodiscard]] InitStatus Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int64_t max_patches);
  [[nodiscard]] const Qwen35VisionConfig& config() const { return config_; }
  [[nodiscard]] int64_t max_patches() const { return max_patches_; }
  /// Encodes patches (grid_h * grid_w rows of patch_values floats) into out
  /// (tokens * projection floats).
  [[nodiscard]] bool Encode(Span<const float> patches, int32_t grid_h,
                            int32_t grid_w, Span<float> out);

 private:
  struct Block {  // trivial, allocated via AllocateSpan
    backend::Weight ln1_w, ln1_b, q, q_b, k, k_b, v, v_b, out, out_b, ls1;
    backend::Weight ln2_w, ln2_b, up, up_b, down, down_b, ls2;
  };
  [[nodiscard]] InitStatus FindWeights(const gguf::File& file,
                                       Allocator& allocator);
  [[nodiscard]] InitStatus CheckShapes() const;
  void Embed(Span<const float> patches, int64_t n, int32_t grid_h,
             int32_t grid_w);
  void RunBlock(const Block& l, int64_t m);
  void Merge(int64_t n);

  backend::Backend* backend_ = nullptr;
  Qwen35VisionConfig config_;
  Span<Block> blocks_;
  backend::Weight patch_{}, class_embd_{}, class_pos_{}, position_{};
  backend::Weight pre_w_{}, pre_b_{}, mm1_{}, mm2_{};
  int64_t max_patches_ = 0;
  // Activations: patches_ holds max_patches_ rows; block tensors hold
  // max_patches_ + 1 rows (including the trailing CLS token).
  backend::Tensor patches_{}, x_{}, h_{}, q_in_{}, k_in_{}, q_{}, k_{}, v_{};
  backend::Tensor attention_{}, ffn_{}, rope_{}, merged_{}, out_{};
  Span<float> cls_host_, rope_host_, tap_weight_;
  Span<int32_t> rows_, cols_, tap_index_;
};

}  // namespace odana::models
