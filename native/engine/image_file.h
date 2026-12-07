// Native image file decoding (PNG, JPEG, PPM) for CLI and server: wraps
// core/vision/image_decode (PNG, binary PPM) with stb_image (JPEG-only) so
// core/ stays libc-free for WASM.
//
// Inputs: raw encoded image file bytes in memory. Outputs: RGB8 pixels
// (row-major, 3 bytes per pixel) and image dimensions.
//
// What it leaves to others: resizing and normalization (core/vision/image_prep).
//
// Extending: more native-only formats (e.g. WebP) plug into DecodeImageFile.

#pragma once

#include <cstdint>
#include <vector>

#include "base/bytes.h"
#include "vision/image_prep.h"

namespace odana::engine {

/// Decodes a PNG, JPEG, or binary PPM (P6) file into row-major RGB8 pixels;
/// false on unknown format, oversize dimensions, or corruption.
[[nodiscard]] bool DecodeImageFile(Bytes file, vision::ImageSize* size,
                                   std::vector<uint8_t>* rgb);

}  // namespace odana::engine
