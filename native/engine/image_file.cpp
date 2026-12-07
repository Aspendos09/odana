// Native image file decoding (see image_file.h; ARCHITECTURE 4.8, 4.9 A).

#include "engine/image_file.h"

#include <cstring>

#include "vision/image_decode.h"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STB_IMAGE_IMPLEMENTATION
#include "third_party/stb_image.h"
#pragma clang diagnostic pop

namespace odana::engine {
namespace {

constexpr uint64_t kMaxStbBytes = 0x7fffffffull;  // stbi_load_from_memory len

/// True when w x h stays within core/vision's accepted pixel limits.
bool ValidSize(int w, int h) {
  return w > 0 && h > 0 && w <= vision::kMaxImageSide &&
         h <= vision::kMaxImageSide &&
         uint64_t(w) * uint64_t(h) <= vision::kMaxImagePixels;
}

/// Decodes JPEG bytes with stb_image; false on invalid header or OOM.
bool DecodeJpeg(Bytes file, vision::ImageSize* size,
                std::vector<uint8_t>* rgb) {
  if (file.size < 2 || file.size > kMaxStbBytes || file.data[0] != 0xff ||
      file.data[1] != 0xd8) {
    return false;
  }
  int w = 0, h = 0, comp = 0;
  if (!stbi_info_from_memory(file.data, int(file.size), &w, &h, &comp) ||
      !ValidSize(w, h)) {
    return false;
  }
  uint8_t* pixels =
      stbi_load_from_memory(file.data, int(file.size), &w, &h, &comp, 3);
  if (pixels == nullptr) return false;
  const size_t bytes = size_t(w) * size_t(h) * 3;
  rgb->resize(bytes);
  std::memcpy(rgb->data(), pixels, bytes);
  stbi_image_free(pixels);
  *size = {w, h};
  return true;
}

}  // namespace

bool DecodeImageFile(Bytes file, vision::ImageSize* size,
                     std::vector<uint8_t>* rgb) {
  if (file.size == 0 || size == nullptr || rgb == nullptr) return false;
  vision::ImageInfo info;
  if (vision::ReadImageInfo(file, &info)) {
    std::vector<uint8_t> scratch(info.scratch_bytes);
    rgb->resize(size_t(info.size.width) * size_t(info.size.height) * 3);
    if (!vision::DecodeImage(file, info, {scratch.data(), scratch.size()},
                             {rgb->data(), rgb->size()})) {
      return false;
    }
    *size = info.size;
    return true;
  }
  return DecodeJpeg(file, size, rgb);
}

}  // namespace odana::engine
