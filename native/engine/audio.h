// Native audio encoder host (docs/ARCHITECTURE.md 4.8): memory-maps an audio
// mmproj GGUF, attaches its own backend (CPU reference, CpuFastBackend, or
// Vulkan), and runs the Gemma 4 Conformer encoder (gemma4a / gemma4ua) on
// log-mel frames or 16 kHz WAV files (core/audio/audio_input).

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "backend/cpu_backend.h"
#include "cpu/cpu_fast_backend.h"
#include "engine/engine.h"
#include "gguf/gguf.h"
#include "models/gemma4_audio.h"

namespace odana::engine {

inline constexpr int64_t kMaxAudioFrames = 3000;  // 30 s at 10 ms/frame

class AudioEngine {
 public:
  [[nodiscard]] std::string Load(const char* path, bool use_vulkan = false,
                                 bool fast_math = false);
  [[nodiscard]] const models::Gemma4AudioConfig& config() const {
    return encoder_.config();
  }
  [[nodiscard]] int64_t OutputFrames(int64_t frames) const {
    return encoder_.OutputFrames(frames);
  }
  [[nodiscard]] int64_t EncodeMel(Span<const float> mel, int64_t frames,
                                  Span<float> out);
  [[nodiscard]] int64_t EncodeWav(Bytes wav, Span<float> out);

 private:
  MappedFile map_;
  gguf::File file_;
  backend::CpuBackend cpu_backend_;
  std::optional<cpu::CpuFastBackend> cpu_fast_backend_;
#ifdef ODANA_WITH_VULKAN
  std::optional<vulkan::VkBackend> vk_backend_;
#endif
  models::Gemma4Audio encoder_;
  std::vector<float> samples_, mel_;
};

}  // namespace odana::engine
