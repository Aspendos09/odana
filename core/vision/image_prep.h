// Image preprocessing for vision encoders (docs/ARCHITECTURE.md 4.8): target
// size, resampling, normalized patch rows and patch positions. Model-agnostic:
// the encoder passes its patch size, merge size, mean / std and table side.
//
// Inputs: RGB8 images, row-major, 3 bytes per pixel (no alpha, no stride).
// Outputs: uint8 resized images; float32 patch rows; int32 positions; float32
// tap weights. Matches the Hugging Face Qwen2VLImageProcessor (Pillow bicubic
// resize, then (v / 255 - mean) / std) and Qwen3-VL's position-table
// interpolation; tests/image_reference.py is the independent oracle.
//
// What it leaves to others: decoding image files (PNG / JPEG / PPM), the
// encoder graph (core/models/*_vision), the prompt layout.
//
// Extending: Gemma 4 (3 x 3 pooling, no mean / std) and Inkling (40 px
// tokens) reuse SmartResize / ResizeBicubic with their own factor; a new
// patch order is a new function next to MergedPatches.

#pragma once

#include <stdint.h>

#include "base/bytes.h"

namespace odana::vision {

struct ImageSize {
  int32_t width = 0;
  int32_t height = 0;
};

/// Qwen smart_resize: width and height rounded (half to even) to multiples of
/// `factor` (patch x merge pixels), then scaled, keeping the aspect ratio, so
/// that the area lies in [min_pixels, max_pixels]. Each side is at least
/// `factor`. {0, 0} for non-positive inputs.
[[nodiscard]] ImageSize SmartResize(ImageSize in, int32_t factor,
                                    int64_t min_pixels, int64_t max_pixels);

/// Pillow-style bicubic resize (a = -0.5) of rgb (in.width x in.height x 3)
/// into out (size.width x size.height x 3): horizontal pass, then vertical,
/// each rounded and clipped to uint8; when shrinking, the filter support
/// widens by the scale (antialiasing). scratch holds the horizontal pass
/// (ResizeScratchBytes). False when a size is not positive, scratch is too
/// small or the shrink is beyond the tap limit (~60x per side).
[[nodiscard]] bool ResizeBicubic(Span<const uint8_t> rgb, ImageSize in,
                                 Span<uint8_t> out, ImageSize size,
                                 Span<uint8_t> scratch);

/// Bytes of ResizeBicubic's scratch: in.height rows of size.width RGB pixels.
[[nodiscard]] constexpr uint64_t ResizeScratchBytes(ImageSize in,
                                                    ImageSize size) {
  return uint64_t(in.height) * uint64_t(size.width) * 3;
}

/// Normalized patch rows of rgb (size: multiples of patch * merge): one row
/// of 3 * patch * patch floats per patch, channel-major then y then x,
/// value (v / 255 - mean[c]) / std[c]. Rows in merge-block order: blocks of
/// merge x merge patches row-major, patches inside a block row-major, so a
/// merger reads merge * merge consecutive rows as one token.
void MergedPatches(Span<const uint8_t> rgb, ImageSize size, int32_t patch,
                   int32_t merge, const float mean[3], const float std[3],
                   Span<float> out);

/// For each patch of a grid_h x grid_w patch grid, in merge-block order:
/// its grid row and column (2D RoPE), and the 4 bilinear taps (indices into a
/// side x side table, row-major, and weights) of the learned position table
/// interpolated to the grid. `align_corners` true matches Qwen3-VL's
/// fast_pos_embed_interpolate; false matches PyTorch/ggml bilinear resize
/// (Inkling 2). Taps: (r0, c0), (r0, c1), (r1, c0), (r1, c1).
void PatchPositions(int32_t grid_h, int32_t grid_w, int32_t side,
                    int32_t merge, Span<int32_t> rows, Span<int32_t> cols,
                    Span<int32_t> tap_index, Span<float> tap_weight,
                    bool align_corners = true);

/// Number of position-table taps per patch.
inline constexpr int32_t kPositionTaps = 4;

}  // namespace odana::vision
