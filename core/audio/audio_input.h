// Audio input for audio encoders (docs/ARCHITECTURE.md 4.8): WAV files to
// mono float samples, and Gemma 4's log-mel features. No libc (shared by
// WASM and native).
//
// Inputs: a WAV file in memory (RIFF, PCM 16-bit or IEEE float 32-bit, any
// channel count, 16 kHz), or 16 kHz mono samples in [-1, 1].
// Outputs: mono float samples (channels averaged); log-mel rows of kMelBins
// floats, one per 10 ms frame.
//
// Log-mel (transformers Gemma4AudioFeatureExtractor, RESEARCH 25): pad the
// samples with zeros to a multiple of kPadMultiple and prepend kFrame / 2
// zeros; frame i covers padded samples [kHop i, kHop i + kFrame), times a
// periodic Hann window; magnitude of a kFft-point real FFT (257 bins); HTK
// mel triangles over 0 .. 8000 Hz without area normalization; ln(mel +
// kMelFloor). Frames whose next sample (kHop i + kFrame) is padding are all
// zero (the extractor's mask). Sums in double.
//
// What it leaves to others: resampling (other rates are refused), the audio
// encoder, prompt layout.
//
// Extending: another model's frontend is another config of the same steps
// (pre-emphasis, power spectrum, Slaney mels are small switches here).

#pragma once

#include <stdint.h>

#include "base/bytes.h"

namespace odana::audio {

inline constexpr int32_t kSampleRate = 16000;  // Hz, Gemma 4 audio
inline constexpr int64_t kFrame = 320;         // samples: 20 ms window
inline constexpr int64_t kHop = 160;           // samples: 10 ms step
inline constexpr int64_t kFft = 512;           // next power of two >= kFrame
inline constexpr int64_t kMelBins = 128;
inline constexpr double kMelMaxHz = 8000;      // Nyquist at 16 kHz
inline constexpr double kMelFloor = 1e-3;      // added before the log
inline constexpr int64_t kPadMultiple = 128;   // extractor pad_to_multiple_of

/// Frame counts of the features of `samples` samples.
struct MelShape {
  int64_t frames = 0;  // rows LogMel writes
  int64_t valid = 0;   // leading rows computed from real audio (rest zero)
};
[[nodiscard]] MelShape LogMelShape(int64_t samples);

/// Writes LogMelShape(samples.size).frames rows of kMelBins floats to out
/// (exactly that size). False on a size mismatch or no samples.
[[nodiscard]] bool LogMel(Span<const float> samples, Span<float> out);

/// Mono samples in a WAV file (channels averaged), or -1 when the file is
/// malformed, not PCM16 / float32, or not kSampleRate.
[[nodiscard]] int64_t WavSamples(Bytes file);
/// Decodes them into out (WavSamples floats in [-1, 1]); false on error.
[[nodiscard]] bool DecodeWav(Bytes file, Span<float> out);

}  // namespace odana::audio
