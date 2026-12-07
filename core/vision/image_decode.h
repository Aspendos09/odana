// Image file decoding for vision input (docs/ARCHITECTURE.md 4.8): PNG and
// binary PPM (P6) files to RGB8, without libc (shared by WASM and native).
//
// Inputs: the whole file in memory. Outputs: RGB8 pixels, row-major, 3 bytes
// per pixel. Supported PNG: color types gray, RGB, palette, gray + alpha,
// RGBA; bit depth 8 (16 for non-palette types: the high byte is kept);
// non-interlaced; zlib / deflate with stored, fixed and dynamic Huffman
// blocks (checksums are not verified). Alpha is dropped, as Pillow's
// convert("RGB"). PPM: P6 with maxval <= 255 (scaled to 255).
//
// What it leaves to others: JPEG and other formats; resizing (image_prep).
//
// Extending: a new format is a sniffing case in ReadImageInfo and a decoder
// function; Adam7 interlacing would be a pass loop in the PNG unfilter.

#pragma once

#include <stdint.h>

#include "base/bytes.h"
#include "vision/image_prep.h"

namespace odana::vision {

enum class ImageFormat : uint8_t { kUnknown, kPng, kPpm };

struct ImageInfo {
  ImageSize size;
  ImageFormat format = ImageFormat::kUnknown;
  uint64_t scratch_bytes = 0;  // what DecodeImage needs as scratch
};

/// Largest accepted side and pixel count (bounds every size computation).
inline constexpr int32_t kMaxImageSide = 16384;
inline constexpr uint64_t kMaxImagePixels = 64ull << 20;

/// Sniffs the format and reads the size; false for unknown, unsupported
/// (e.g. interlaced PNG) or malformed headers.
[[nodiscard]] bool ReadImageInfo(Bytes file, ImageInfo* info);

/// Decodes file (described by info) into rgb (size.width * size.height * 3
/// bytes) using scratch (info.scratch_bytes); false on any corruption.
[[nodiscard]] bool DecodeImage(Bytes file, const ImageInfo& info,
                               Span<uint8_t> scratch, Span<uint8_t> rgb);

}  // namespace odana::vision
