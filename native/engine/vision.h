// Native vision encoder host (docs/ARCHITECTURE.md 4.8): memory-maps an
// mmproj GGUF, attaches its own backend (the encoder's weights live in their
// own file, so it cannot share the language model's backend), and runs the
// encoder named by clip.projector_type on images.
//
// VisionEngine::Load(path, use_vulkan) -> "" on success, else the reason.
// EncodePatches(patches, grid_h, grid_w, out) runs the encoder on prepared
// patch rows; EncodeImage(rgb, size, min_pixels, max_pixels, out) also
// resizes and patchifies an RGB8 image (core/vision/image_prep). Both return
// the floats written (tokens * projection_dim), or -1.
//
// What it leaves to others: decoding image files, inserting the embeddings
// into a prompt (the language model's ForwardEmbeddings).
//
// Backends: the CPU reference, or Vulkan (exact math: --fast vision kernels
// come with the speed work, ARCHITECTURE 4.8).
//
// Extending: Gemma 4 and Inkling encoders are more members and cases in
// Load.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "backend/cpu_backend.h"
#include "cpu/cpu_fast_backend.h"
#include "engine/engine.h"
#include "gguf/gguf.h"
#include "models/gemma4_vision.h"
#include "models/inkling2_vision.h"
#include "models/qwen35_vision.h"
#include "vision/image_prep.h"

namespace odana::engine {

// Patches per image the encoder holds activations for: 16384 patches is
// 4096 merged tokens (Qwen's llama.cpp limit), about 4.2 MP.
inline constexpr int64_t kMaxVisionPatches = 16384;

class VisionEngine {
 public:
  [[nodiscard]] std::string Load(const char* path, bool use_vulkan = false,
                                 bool fast_math = false);
  [[nodiscard]] const models::Qwen35VisionConfig& config() const {
    return is_gemma4_ ? gemma4_.config()
                      : (is_inkling_ ? inkling2_.config() : encoder_.config());
  }
  [[nodiscard]] int64_t EncodePatches(Span<const float> patches,
                                      int32_t grid_h, int32_t grid_w,
                                      Span<float> out);
  [[nodiscard]] int64_t EncodeImage(Span<const uint8_t> rgb,
                                    vision::ImageSize size, int64_t min_pixels,
                                    int64_t max_pixels, Span<float> out);
  /// Merged tokens EncodeImage will produce for an image of this size (the
  /// min_pixels clamp rounds up, so it may exceed max_pixels slightly); -1
  /// for a bad size.
  [[nodiscard]] int64_t ImageTokens(vision::ImageSize size, int64_t min_pixels,
                                    int64_t max_pixels) const;
  /// Merged-token grid (columns x rows) of the last EncodeImage.
  [[nodiscard]] vision::ImageSize last_grid() const { return last_grid_; }
  /// Vulkan per-kernel timestamp profiling (no-op on the CPU backend).
  void EnableProfiling(bool enable) {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) vk_backend_->EnableProfiling(enable);
#else
    (void)enable;
#endif
  }
  void PrintProfile(int steps) const {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) vk_backend_->PrintProfile(steps);
#else
    (void)steps;
#endif
  }

 private:
  MappedFile map_;
  gguf::File file_;
  backend::CpuBackend cpu_backend_;
  std::optional<cpu::CpuFastBackend> cpu_fast_backend_;
#ifdef ODANA_WITH_VULKAN
  std::optional<vulkan::VkBackend> vk_backend_;
#endif
  models::Qwen35Vision encoder_;
  models::Inkling2Vision inkling2_;
  models::Gemma4Vision gemma4_;
  bool is_inkling_ = false;
  bool is_gemma4_ = false;
  std::vector<uint8_t> resized_, scratch_;
  std::vector<float> patches_;
  vision::ImageSize last_grid_;
};

}  // namespace odana::engine
