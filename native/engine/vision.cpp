// Native vision encoder host (see vision.h; ARCHITECTURE 4.8).

#include "engine/vision.h"

#include "models/gguf_lookup.h"

namespace odana::engine {
namespace {

/// The clip.projector_type or clip.vision.projector_type value, or empty.
Str ProjectorType(const gguf::File& file) {
  const gguf::Kv* kv = gguf::FindKey(file, "clip.projector_type"_str);
  if (kv == nullptr) kv = gguf::FindKey(file, "clip.vision.projector_type"_str);
  uint64_t at = 0, size = 0;
  if (kv == nullptr ||
      !gguf::ReadString(file.bytes, kv->type, kv->value_offset, &at, &size)) {
    return {};
  }
  return {reinterpret_cast<const char*>(file.bytes.data + at), size};
}

}  // namespace

std::string VisionEngine::Load(const char* path, bool use_vulkan,
                               bool fast_math) {
  if (!map_.Open(path)) return "cannot open or map mmproj file";
  const Bytes bytes = map_.bytes();
  const auto status = gguf::Parse(bytes, bytes.size, Heap(), &file_);
  if (status != gguf::Status::kOk) {
    return std::string("GGUF: ") + gguf::StatusName(status);
  }
  const Str projector = ProjectorType(file_);
  is_inkling_ = models::SameText(projector, "inkling2v"_str);
  is_gemma4_ = models::SameText(projector, "gemma4v"_str) ||
               models::SameText(projector, "gemma4uv"_str);
  if (!is_inkling_ && !is_gemma4_ &&
      !models::SameText(projector, "qwen3vl_merger"_str)) {
    return "unsupported projector type \"" +
           std::string(projector.data, projector.size) + "\"";
  }
  const Bytes tensor_data{bytes.data + file_.data_offset,
                          bytes.size - file_.data_offset};
  backend::Backend* chosen = &cpu_backend_;
  if (use_vulkan) {
#ifdef ODANA_WITH_VULKAN
    vk_backend_.emplace();
    const std::string err =
        vk_backend_->Init(file_, tensor_data, fast_math);
    if (!err.empty()) {
      vk_backend_.reset();
      return "Vulkan: " + err;
    }
    chosen = &*vk_backend_;
#else
    (void)fast_math;
    return "built without Vulkan support";
#endif
  } else if (fast_math) {
    cpu_fast_backend_.emplace();
    cpu_fast_backend_->Attach(file_, tensor_data);
    chosen = &*cpu_fast_backend_;
  } else {
    cpu_backend_.Attach(file_, tensor_data, Heap());
  }
  const models::InitStatus init =
      is_gemma4_ ? gemma4_.Init(file_, *chosen, Heap(), kMaxVisionPatches)
      : is_inkling_ ? inkling2_.Init(file_, *chosen, Heap(), kMaxVisionPatches)
                    : encoder_.Init(file_, *chosen, Heap(), kMaxVisionPatches);
  if (init != models::InitStatus::kOk) {
    return "vision encoder init failed (" + std::to_string(int(init)) + ")";
  }
  return "";
}

int64_t VisionEngine::EncodePatches(Span<const float> patches, int32_t grid_h,
                                    int32_t grid_w, Span<float> out) {
  const bool ok =
      is_gemma4_ ? gemma4_.Encode(patches, grid_h, grid_w, out)
      : is_inkling_ ? inkling2_.Encode(patches, grid_h, grid_w, out)
                    : encoder_.Encode(patches, grid_h, grid_w, out);
  return ok ? int64_t(out.size) : -1;
}

/// SmartResize with the encoder's factor, max_pixels capped by what the
/// encoder holds.
static vision::ImageSize Target(const models::Qwen35VisionConfig& c,
                                int64_t max_patches, vision::ImageSize size,
                                int64_t min_pixels, int64_t max_pixels) {
  const int64_t cap = max_patches * c.patch * c.patch;
  return vision::SmartResize(size, int32_t(c.factor()), min_pixels,
                             max_pixels < cap ? max_pixels : cap);
}

int64_t VisionEngine::ImageTokens(vision::ImageSize size, int64_t min_pixels,
                                  int64_t max_pixels) const {
  const models::Qwen35VisionConfig& c = config();
  const int64_t cap = is_gemma4_ ? gemma4_.max_patches()
                      : is_inkling_ ? inkling2_.max_patches()
                                    : encoder_.max_patches();
  const vision::ImageSize t = Target(c, cap, size, min_pixels, max_pixels);
  if (t.width == 0) return -1;
  return int64_t(t.width / c.factor()) * (t.height / c.factor());
}

int64_t VisionEngine::EncodeImage(Span<const uint8_t> rgb,
                                  vision::ImageSize size, int64_t min_pixels,
                                  int64_t max_pixels, Span<float> out) {
  const models::Qwen35VisionConfig& c = config();
  const int64_t max_p = is_gemma4_ ? gemma4_.max_patches()
                        : is_inkling_ ? inkling2_.max_patches()
                                      : encoder_.max_patches();
  const vision::ImageSize target =
      Target(c, max_p, size, min_pixels, max_pixels);
  if (target.width == 0 ||
      int64_t(target.width) * target.height > max_p * c.patch * c.patch ||
      rgb.size != uint64_t(size.width) * uint64_t(size.height) * 3) {
    return -1;
  }
  resized_.resize(uint64_t(target.width) * uint64_t(target.height) * 3);
  scratch_.resize(vision::ResizeScratchBytes(size, target));
  if (!vision::ResizeBicubic(rgb, size, {resized_.data(), resized_.size()},
                             target, {scratch_.data(), scratch_.size()})) {
    return -1;
  }
  const int32_t gh = int32_t(target.height / c.patch);
  const int32_t gw = int32_t(target.width / c.patch);
  patches_.resize(uint64_t(gh) * uint64_t(gw) * uint64_t(c.patch_values()));
  vision::MergedPatches({resized_.data(), resized_.size()}, target,
                        int32_t(c.patch), int32_t(c.merge), c.mean, c.std,
                        {patches_.data(), patches_.size()});
  const uint64_t floats = uint64_t(gh) * uint64_t(gw) /
                          uint64_t(c.merge * c.merge) * uint64_t(c.projection);
  if (out.size < floats) return -1;
  last_grid_ = {int32_t(gw / c.merge), int32_t(gh / c.merge)};
  return EncodePatches({patches_.data(), patches_.size()}, gh, gw,
                       out.Sub(0, floats));
}

}  // namespace odana::engine
