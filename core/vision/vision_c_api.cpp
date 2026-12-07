// C API of image preprocessing (core/vision/image_prep; ARCHITECTURE 4.8),
// the same in the WASM and native builds (tests through ctypes, later the
// browser page). Sizes are int32 pixels; pixel areas cross as doubles (exact
// below 2^53). Every function returns 0 on success, 1 on bad input or out of
// memory. odana_image_resize takes its scratch from Heap() (freed by
// odana_reset(); a test and browser entry point, the engine resizes with its
// own buffers).
//
//   odana_image_smart_resize(w, h, factor, min_px, max_px, out[2] = {w, h})
//   odana_image_resize(rgb, w, h, out, ow, oh)      bicubic, uint8 RGB
//   odana_image_patches(rgb, w, h, patch, merge, mean[3], std[3], out)
//                                                   merge-ordered patch rows
//   odana_image_position_taps(gh, gw, side, merge, idx[4n], wts[4n], rows[n],
//                             cols[n])              n = gh * gw patches
//   odana_image_info(file, bytes, out[2] = {w, h})  PNG / PPM header
//   odana_image_decode(file, bytes, rgb, capacity)  to RGB8 (scratch from
//                                                   Heap(), as resize)
//
// Extending: encoder entry points (odana_vision_*) live with the engine,
// which owns the backends; this file stays model-free.

#include "base/export.h"
#include "base/heap.h"
#include "vision/image_decode.h"
#include "vision/image_prep.h"

namespace {

using odana::Span;
using odana::vision::ImageSize;

constexpr int32_t kOk = 0;
constexpr int32_t kError = 1;
constexpr uint64_t kChannels = 3;

uint64_t Pixels(int32_t w, int32_t h) { return uint64_t(w) * uint64_t(h); }

}  // namespace

ODANA_EXPORT(odana_image_smart_resize)
int32_t odana_image_smart_resize(int32_t w, int32_t h, int32_t factor,
                                 double min_pixels, double max_pixels,
                                 int32_t* out) {
  const ImageSize size = odana::vision::SmartResize(
      {w, h}, factor, int64_t(min_pixels), int64_t(max_pixels));
  if (size.width == 0) return kError;
  out[0] = size.width;
  out[1] = size.height;
  return kOk;
}

ODANA_EXPORT(odana_image_resize)
int32_t odana_image_resize(const uint8_t* rgb, int32_t w, int32_t h,
                           uint8_t* out, int32_t ow, int32_t oh) {
  if (w <= 0 || h <= 0 || ow <= 0 || oh <= 0) return kError;
  const ImageSize in{w, h}, size{ow, oh};
  const odana::Span<uint8_t> scratch = odana::AllocateSpan<uint8_t>(
      odana::Heap(), odana::vision::ResizeScratchBytes(in, size));
  if (scratch.empty()) return kError;
  const bool ok = odana::vision::ResizeBicubic(
      {rgb, Pixels(w, h) * kChannels}, in, {out, Pixels(ow, oh) * kChannels},
      size, scratch);
  return ok ? kOk : kError;
}

ODANA_EXPORT(odana_image_patches)
int32_t odana_image_patches(const uint8_t* rgb, int32_t w, int32_t h,
                            int32_t patch, int32_t merge, const float* mean,
                            const float* std, float* out) {
  const int32_t block = patch * merge;
  if (patch <= 0 || merge <= 0 || w % block != 0 || h % block != 0) {
    return kError;
  }
  odana::vision::MergedPatches(
      {rgb, Pixels(w, h) * kChannels}, {w, h}, patch, merge, mean, std,
      {out, Pixels(w, h) * kChannels});
  return kOk;
}

ODANA_EXPORT(odana_image_position_taps)
int32_t odana_image_position_taps(int32_t gh, int32_t gw, int32_t side,
                                  int32_t merge, int32_t* idx, float* wts,
                                  int32_t* rows, int32_t* cols) {
  if (gh <= 0 || gw <= 0 || side <= 0 || merge <= 0 || gh % merge != 0 ||
      gw % merge != 0) {
    return kError;
  }
  const uint64_t n = Pixels(gw, gh);
  const uint64_t taps = n * uint64_t(odana::vision::kPositionTaps);
  odana::vision::PatchPositions(gh, gw, side, merge, {rows, n}, {cols, n},
                                {idx, taps}, {wts, taps});
  return kOk;
}

ODANA_EXPORT(odana_image_info)
int32_t odana_image_info(const uint8_t* file, double bytes, int32_t* out) {
  odana::vision::ImageInfo info;
  if (!odana::vision::ReadImageInfo({file, uint64_t(bytes)}, &info)) {
    return kError;
  }
  out[0] = info.size.width;
  out[1] = info.size.height;
  return kOk;
}

ODANA_EXPORT(odana_image_decode)
int32_t odana_image_decode(const uint8_t* file, double bytes, uint8_t* rgb,
                           double capacity) {
  const odana::Bytes data{file, uint64_t(bytes)};
  odana::vision::ImageInfo info;
  if (!odana::vision::ReadImageInfo(data, &info)) return kError;
  const odana::Span<uint8_t> scratch =
      odana::AllocateSpan<uint8_t>(odana::Heap(), info.scratch_bytes);
  if (info.scratch_bytes > 0 && scratch.empty()) return kError;
  return odana::vision::DecodeImage(data, info, scratch,
                                    {rgb, uint64_t(capacity)})
             ? kOk
             : kError;
}
