// C API of the audio frontend (core/audio/audio_input; ARCHITECTURE 4.8),
// the same in the WASM and native builds (tests through ctypes, later the
// server). Counts cross as int64 (samples, frames), file sizes as doubles.
//
//   odana_audio_mel_frames(samples, valid*) -> frames (and valid frames)
//   odana_audio_log_mel(samples, n, out, capacity) -> frames written, -1
//   odana_audio_wav_samples(file, bytes) -> mono samples, -1
//   odana_audio_wav_decode(file, bytes, out, capacity) -> samples, -1
//
// Extending: the audio encoder entry points live with the engine.

#include "audio/audio_input.h"
#include "base/export.h"

namespace {
constexpr int64_t kError = -1;
}  // namespace

ODANA_EXPORT(odana_audio_mel_frames)
int64_t odana_audio_mel_frames(int64_t samples, int64_t* valid) {
  const odana::audio::MelShape shape = odana::audio::LogMelShape(samples);
  *valid = shape.valid;
  return shape.frames;
}

ODANA_EXPORT(odana_audio_log_mel)
int64_t odana_audio_log_mel(const float* samples, int64_t n, float* out,
                            int64_t capacity) {
  const odana::audio::MelShape shape = odana::audio::LogMelShape(n);
  const int64_t floats = shape.frames * odana::audio::kMelBins;
  if (n <= 0 || floats > capacity) return kError;
  return odana::audio::LogMel({samples, uint64_t(n)}, {out, uint64_t(floats)})
             ? shape.frames
             : kError;
}

ODANA_EXPORT(odana_audio_wav_samples)
int64_t odana_audio_wav_samples(const uint8_t* file, double bytes) {
  return odana::audio::WavSamples({file, uint64_t(bytes)});
}

ODANA_EXPORT(odana_audio_wav_decode)
int64_t odana_audio_wav_decode(const uint8_t* file, double bytes, float* out,
                               int64_t capacity) {
  const odana::Bytes data{file, uint64_t(bytes)};
  const int64_t n = odana::audio::WavSamples(data);
  if (n < 0 || n > capacity) return kError;
  return odana::audio::DecodeWav(data, {out, uint64_t(n)}) ? n : kError;
}
