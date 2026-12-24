// Native audio encoder host (see audio.h; ARCHITECTURE 4.8).

#include "engine/audio.h"

#include "audio/audio_input.h"
#include "models/gguf_lookup.h"

namespace odana::engine {
namespace {

Str ProjectorType(const gguf::File& file) {
  const gguf::Kv* kv = gguf::FindKey(file, "clip.projector_type"_str);
  if (kv == nullptr) kv = gguf::FindKey(file, "clip.audio.projector_type"_str);
  uint64_t at = 0, size = 0;
  if (kv == nullptr ||
      !gguf::ReadString(file.bytes, kv->type, kv->value_offset, &at, &size)) {
    return {};
  }
  return {reinterpret_cast<const char*>(file.bytes.data + at), size};
}

}  // namespace

std::string AudioEngine::Load(const char* path, bool use_vulkan,
                              bool fast_math) {
  if (!map_.Open(path)) return "cannot open or map audio mmproj file";
  const Bytes bytes = map_.bytes();
  const auto status = gguf::Parse(bytes, bytes.size, Heap(), &file_);
  if (status != gguf::Status::kOk) {
    return std::string("GGUF: ") + gguf::StatusName(status);
  }
  const Str projector = ProjectorType(file_);
  if (!models::SameText(projector, "gemma4a"_str) &&
      !models::SameText(projector, "gemma4ua"_str)) {
    return "unsupported audio projector type \"" +
           std::string(projector.data, projector.size) + "\"";
  }
  const Bytes tensor_data{bytes.data + file_.data_offset,
                          bytes.size - file_.data_offset};
  backend::Backend* chosen = &cpu_backend_;
  if (use_vulkan) {
#ifdef ODANA_WITH_VULKAN
    vk_backend_.emplace();
    const std::string err = vk_backend_->Init(file_, tensor_data, fast_math);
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
      encoder_.Init(file_, *chosen, Heap(), kMaxAudioFrames);
  if (init != models::InitStatus::kOk) {
    return "audio encoder init failed (" + std::to_string(int(init)) + ")";
  }
  return "";
}

int64_t AudioEngine::EncodeMel(Span<const float> mel, int64_t frames,
                               Span<float> out) {
  const int64_t t_sub = encoder_.OutputFrames(frames);
  if (t_sub <= 0) return -1;
  const int64_t floats = t_sub * encoder_.config().projection;
  if (int64_t(out.size) < floats) return -1;
  return encoder_.Encode(mel, frames, out.Sub(0, uint64_t(floats))) ? floats
                                                                    : -1;
}

int64_t AudioEngine::EncodeWav(Bytes wav, Span<float> out) {
  const int64_t n_samples = audio::WavSamples(wav);
  if (n_samples <= 0) return -1;
  samples_.resize(uint64_t(n_samples));
  if (!audio::DecodeWav(wav, {samples_.data(), samples_.size()})) return -1;
  const audio::MelShape shape = audio::LogMelShape(n_samples);
  if (shape.frames <= 0 || shape.frames > kMaxAudioFrames) return -1;
  mel_.resize(uint64_t(shape.frames * audio::kMelBins));
  if (!audio::LogMel({samples_.data(), samples_.size()},
                     {mel_.data(), mel_.size()})) {
    return -1;
  }
  return EncodeMel({mel_.data(), mel_.size()}, shape.frames, out);
}

}  // namespace odana::engine
