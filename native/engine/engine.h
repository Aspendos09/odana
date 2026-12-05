// Native engine: memory-maps a GGUF file and runs core/models/qwen3 on the
// CPU reference backend (core/backend/cpu_backend), with the native tokenizer
// (docs/ARCHITECTURE.md 4.3-4.5).
//
// Engine::Load(path) -> "" on success, else the reason. Forward(tokens,
// first_position) runs a prompt or one decode step and returns the greedy
// next token; Logits() the last token's vocab floats. The mapping is released
// by the destructor (RAII).
//
// Extending: a faster CPU path is another backend::Backend; other
// architectures add a model member chosen by general.architecture.

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>

#include "backend/cpu_backend.h"
#include "engine/tokenizer.h"
#include "gguf/gguf.h"
#include "models/qwen3.h"
#ifdef ODANA_WITH_VULKAN
#include "vulkan/vk_backend.h"
#endif

namespace odana::engine {

// KV cache positions per backend (ARCHITECTURE 5.3.4), capped by the model's
// context_length; ODANA_MAX_CONTEXT overrides. CPU: FP32 KV (~0.9 GB for
// Qwen3-1.7B at 4096). Vulkan --fast: FP16 KV (~3.8 GB at 32768). Vulkan
// exact: FP32 KV, half the positions for the same memory.
inline constexpr int32_t kMaxContextCpu = 4096;
inline constexpr int32_t kMaxContextVulkanFast = 32768;
inline constexpr int32_t kMaxContextVulkanExact = 16384;
inline constexpr int32_t kMaxBatchCpu = 64;      // CPU prompt tokens/chunk
inline constexpr int32_t kMaxBatchVulkan = 512;  // Vulkan tiled GEMM chunk

/// A read-only memory mapping of a whole file; unmapped on destruction.
class MappedFile {
 public:
  MappedFile() = default;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile();
  /// Maps path; false when it cannot be opened or mapped.
  [[nodiscard]] bool Open(const char* path);
  [[nodiscard]] Bytes bytes() const { return bytes_; }

 private:
  Bytes bytes_;
#ifdef _WIN32
  uintptr_t file_handle_ = 0;
  uintptr_t map_handle_ = 0;
#endif
};

class Engine {
 public:
  [[nodiscard]] std::string Load(const char* path, bool use_vulkan = false,
                                 bool fast_math = false);
  [[nodiscard]] std::string backend_info() const { return backend_info_; }
  void EnableProfiling(bool enable) {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) vk_backend_->EnableProfiling(enable);
#else
    (void)enable;
#endif
  }
  void ResetProfile() {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) vk_backend_->ResetProfile();
#endif
  }
  void PrintProfile(int steps) const {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) vk_backend_->PrintProfile(steps);
#else
    (void)steps;
#endif
  }
  /// The backend's per-kernel profile as CSV (VkBackend::ProfileCsv); empty
  /// on the CPU backend, which has no profiler.
  [[nodiscard]] std::string ProfileCsv() const {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) return vk_backend_->ProfileCsv();
#endif
    return "";
  }
  /// The Vulkan device's measured ceilings as CSV (VkBackend::RooflineCsv);
  /// empty on the CPU backend.
  [[nodiscard]] std::string RooflineCsv() {
#ifdef ODANA_WITH_VULKAN
    if (vk_backend_) return vk_backend_->RooflineCsv();
#endif
    return "";
  }
  [[nodiscard]] int32_t Forward(std::span<const int32_t> tokens,
                                int32_t first_position) {
    return model_.Forward({tokens.data(), tokens.size()}, first_position);
  }
  [[nodiscard]] int32_t Step(int32_t token, int32_t position) {
    return model_.Step(token, position);
  }
  [[nodiscard]] std::span<const float> Logits() {
    const Span<const float> logits = model_.Logits();
    return {logits.data, logits.size};
  }
  [[nodiscard]] int64_t vocab() const { return model_.vocab(); }
  [[nodiscard]] const Tokenizer& tokenizer() const { return tokenizer_; }

 private:
  MappedFile map_;
  gguf::File file_;
  backend::CpuBackend cpu_backend_;
#ifdef ODANA_WITH_VULKAN
  std::optional<vulkan::VkBackend> vk_backend_;
#endif
  models::Qwen3 model_;
  Tokenizer tokenizer_;
  std::string backend_info_ = "cpu";
};

}  // namespace odana::engine
