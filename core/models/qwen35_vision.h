// Qwen3.5 vision encoder (mmproj GGUF, clip.projector_type
// "qwen3vl_merger"): ViT with a learned, interpolated position table, 2D RoPE,
// full attention, and a 2 x 2 patch merger into the language model's width.
// Math: docs/ARCHITECTURE.md 4.8; oracle: tests/qwen35_vision_reference.py.
//
// Inputs: a parsed mmproj gguf::File, a Backend that Supports(kVision)
// attached to that file, an Allocator for host buffers, and per call
// merge-ordered patch rows (core/vision/image_prep MergedPatches) of a
// grid_h x grid_w patch grid. Output: (grid_h * grid_w / merge^2) rows of
// projection_dim floats on the host, the language model's input embeddings
// for the image tokens, row-major in merged-grid order.
//
// What it leaves to others: decoding and resizing images (image_prep), the
// prompt layout and M-RoPE positions in the language model (qwen35), speed.
//
// Extending: Qwen3.5-9B and Bonsai use the same graph (sizes from keys);
// deepstack taps (Qwen3-VL) would read block outputs; Gemma 4 and Inkling
// encoders are their own classes.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/model.h"

namespace odana::models {

/// Encoder sizes and preprocessing constants (clip.vision.* keys).
struct Qwen35VisionConfig {
  int64_t hidden = 0, heads = 0, ffn = 0, blocks = 0;
  int64_t patch = 0, merge = 0, projection = 0;
  int64_t side = 0;  // position table: side x side entries
  double eps = 0;
  float mean[3] = {}, std[3] = {};

  [[nodiscard]] constexpr int64_t head_dim() const { return hidden / heads; }
  /// Values of one patch row: 3 channels x patch x patch.
  [[nodiscard]] constexpr int64_t patch_values() const {
    return 3 * patch * patch;
  }
  /// Pixels per merged token side (the resize factor).
  [[nodiscard]] constexpr int64_t factor() const { return patch * merge; }
};

class Qwen35Vision {
 public:
  /// Reads the config and weights; allocates activations for up to
  /// max_patches patches per image (a multiple of merge^2).
  [[nodiscard]] InitStatus Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int64_t max_patches);
  [[nodiscard]] const Qwen35VisionConfig& config() const { return config_; }
  [[nodiscard]] int64_t max_patches() const { return max_patches_; }
  /// Encodes patches (grid_h * grid_w rows of patch_values floats) into out
  /// (tokens * projection floats). False, and out untouched, when the grid is
  /// empty, not a multiple of merge, larger than max_patches, or the spans
  /// have the wrong sizes.
  [[nodiscard]] bool Encode(Span<const float> patches, int32_t grid_h,
                            int32_t grid_w, Span<float> out);

 private:
  struct Block {  // trivial, so the array comes from AllocateSpan
    backend::Weight ln1_w, ln1_b, qkv, qkv_b, out, out_b;
    backend::Weight ln2_w, ln2_b, up, up_b, down, down_b;
  };
  [[nodiscard]] InitStatus FindWeights(const gguf::File& file,
                                       Allocator& allocator);
  [[nodiscard]] InitStatus CheckShapes() const;
  void Embed(Span<const float> patches, int64_t n, int32_t grid_h,
             int32_t grid_w);
  void RunBlock(const Block& b, int64_t n);
  void Merge(int64_t n);

  backend::Backend* backend_ = nullptr;  // non-owning; set by Init
  Qwen35VisionConfig config_;
  Span<Block> blocks_;
  backend::Weight patch0_{}, patch1_{}, patch_b_{}, position_{};
  backend::Weight post_w_{}, post_b_{}, fc1_{}, fc1_b_{}, fc2_{}, fc2_b_{};
  int64_t max_patches_ = 0;
  // Activations, max_patches rows (merged ones: max_patches / merge^2 rows).
  backend::Tensor patches_{}, x_{}, h_{}, qkv_{}, q_{}, k_{}, attention_{};
  backend::Tensor ffn_{}, rope_{}, merged_{}, out_{};
  // Host staging for the current image's RoPE angles and position taps.
  Span<float> rope_host_, tap_weight_;
  Span<int32_t> rows_, cols_, tap_index_;
};

}  // namespace odana::models
