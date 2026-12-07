// Audio input (see audio_input.h; ARCHITECTURE 4.8).

#include "audio/audio_input.h"

#include "base/math.h"

namespace odana::audio {
namespace {

constexpr int64_t kBins = kFft / 2 + 1;  // rfft outputs
constexpr int kFftLog2 = 9;              // 2^9 = kFft
static_assert((int64_t{1} << kFftLog2) == kFft);
constexpr double kLn10 = 2.30258509299404568402;
constexpr double kHtkScale = 2595;  // HTK mel: 2595 log10(1 + f / 700)
constexpr double kHtkBreak = 700;

constexpr double HzToMel(double f) {
  return kHtkScale * Log(1 + f / kHtkBreak) / kLn10;
}
constexpr double MelToHz(double m) {
  return kHtkBreak * (Pow(10, m / kHtkScale) - 1);
}

/// In-place iterative radix-2 FFT of kFft complex values.
void Fft(double re[], double im[], const double cos_t[], const double sin_t[]) {
  for (int64_t i = 1, j = 0; i < kFft; ++i) {  // bit-reversal permutation
    int64_t bit = kFft >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const double tr = re[i], ti = im[i];
      re[i] = re[j], im[i] = im[j];
      re[j] = tr, im[j] = ti;
    }
  }
  for (int64_t len = 2; len <= kFft; len <<= 1) {
    const int64_t step = kFft / len;
    for (int64_t start = 0; start < kFft; start += len) {
      for (int64_t k = 0; k < len / 2; ++k) {
        const double wr = cos_t[k * step], wi = -sin_t[k * step];
        const int64_t a = start + k, b = a + len / 2;
        const double xr = re[b] * wr - im[b] * wi;
        const double xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr, im[b] = im[a] - xi;
        re[a] += xr, im[a] += xi;
      }
    }
  }
}

uint32_t Le32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 |
         uint32_t(p[3]) << 24;
}
uint16_t Le16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }

constexpr uint16_t kFormatPcm = 1;
constexpr uint16_t kFormatFloat = 3;
constexpr uint16_t kFormatExtensible = 0xfffe;
constexpr double kPcm16Scale = 32768;

/// The fmt and data chunks of a WAV file.
struct WavLayout {
  uint16_t format = 0, channels = 0, bits = 0;
  uint32_t rate = 0;
  uint64_t data_at = 0, data_bytes = 0;
  [[nodiscard]] uint64_t frame_bytes() const {
    return uint64_t(channels) * bits / 8;
  }
};

bool ReadWav(Bytes file, WavLayout* w) {
  constexpr uint64_t kHeader = 12, kChunkHeader = 8;
  if (file.size < kHeader || !BytesEqual(file.data, 4, "RIFF"_str) ||
      !BytesEqual(file.data + 8, 4, "WAVE"_str)) {
    return false;
  }
  bool fmt = false;
  for (uint64_t at = kHeader; at + kChunkHeader <= file.size;) {
    const uint64_t len = Le32(file.data + at + 4);
    const uint8_t* body = file.data + at + kChunkHeader;
    if (at + kChunkHeader + len > file.size) return false;
    if (BytesEqual(file.data + at, 4, "fmt "_str) && len >= 16) {
      w->format = Le16(body);
      w->channels = Le16(body + 2);
      w->rate = Le32(body + 4);
      w->bits = Le16(body + 14);
      if (w->format == kFormatExtensible && len >= 26) {
        w->format = Le16(body + 24);  // sub-format GUID starts with the tag
      }
      fmt = true;
    } else if (BytesEqual(file.data + at, 4, "data"_str)) {
      w->data_at = at + kChunkHeader;
      w->data_bytes = len;
      break;
    }
    at += kChunkHeader + len + (len & 1);  // chunks are word aligned
  }
  const bool pcm16 = w->format == kFormatPcm && w->bits == 16;
  const bool f32 = w->format == kFormatFloat && w->bits == 32;
  return fmt && (pcm16 || f32) && w->channels > 0 &&
         w->rate == uint32_t(kSampleRate) && w->data_at > 0;
}

}  // namespace

MelShape LogMelShape(int64_t samples) {
  if (samples <= 0) return {};
  const int64_t padded = (samples + kPadMultiple - 1) / kPadMultiple * kPadMultiple;
  // Python floor division: no frame when the padded audio is shorter than
  // one 321-sample window minus the hop.
  if (padded + kHop < kFrame + 1) return {};
  const int64_t frames = (padded + kHop - (kFrame + 1)) / kHop + 1;
  // Frame i is valid when padded-and-shifted sample kHop i + kFrame, i.e.
  // input sample kHop i + kFrame / 2, is real audio.
  int64_t valid = 0;
  while (valid < frames && kHop * valid + kFrame / 2 < samples) ++valid;
  return {frames, valid};
}

bool LogMel(Span<const float> samples, Span<float> out) {
  const int64_t n = int64_t(samples.size);
  const MelShape shape = LogMelShape(n);
  if (shape.frames == 0 || out.size != uint64_t(shape.frames * kMelBins)) {
    return false;
  }
  double cos_t[kFft / 2], sin_t[kFft / 2], window[kFrame];
  for (int64_t k = 0; k < kFft / 2; ++k) {
    cos_t[k] = Cos(kTwoPi * double(k) / double(kFft));
    sin_t[k] = Sin(kTwoPi * double(k) / double(kFft));
  }
  for (int64_t i = 0; i < kFrame; ++i) {  // periodic Hann
    window[i] = 0.5 - 0.5 * Cos(kTwoPi * double(i) / double(kFrame));
  }
  // Mel band edges in Hz (linspace in mel space, kMelBins + 2 points).
  double edge[kMelBins + 2];
  const double top = HzToMel(kMelMaxHz);
  for (int64_t m = 0; m < kMelBins + 2; ++m) {
    edge[m] = MelToHz(top * double(m) / double(kMelBins + 1));
  }
  double re[kFft], im[kFft], mag[kBins];
  for (int64_t f = 0; f < shape.frames; ++f) {
    float* row = out.data + f * kMelBins;
    if (f >= shape.valid) {
      for (int64_t m = 0; m < kMelBins; ++m) row[m] = 0;
      continue;
    }
    for (int64_t i = 0; i < kFft; ++i) {
      // Sample i of the frame in input coordinates (kFrame / 2 zeros first).
      const int64_t s = kHop * f + i - kFrame / 2;
      re[i] = i < kFrame && s >= 0 && s < n ? samples[uint64_t(s)] * window[i]
                                            : 0.0;
      im[i] = 0;
    }
    Fft(re, im, cos_t, sin_t);
    for (int64_t k = 0; k < kBins; ++k) {
      mag[k] = Sqrt(re[k] * re[k] + im[k] * im[k]);
    }
    for (int64_t m = 0; m < kMelBins; ++m) {
      double sum = 0;
      for (int64_t k = 0; k < kBins; ++k) {
        const double hz = double(k) * (kMelMaxHz / double(kBins - 1));
        const double down = (hz - edge[m]) / (edge[m + 1] - edge[m]);
        const double up = (edge[m + 2] - hz) / (edge[m + 2] - edge[m + 1]);
        const double w = down < up ? down : up;
        if (w > 0) sum += w * mag[k];
      }
      row[m] = float(Log(sum + kMelFloor));
    }
  }
  return true;
}

int64_t WavSamples(Bytes file) {
  WavLayout w;
  if (!ReadWav(file, &w)) return -1;
  return int64_t(w.data_bytes / w.frame_bytes());
}

bool DecodeWav(Bytes file, Span<float> out) {
  WavLayout w;
  if (!ReadWav(file, &w)) return false;
  const uint64_t frames = w.data_bytes / w.frame_bytes();
  if (out.size != frames) return false;
  const uint8_t* p = file.data + w.data_at;
  for (uint64_t i = 0; i < frames; ++i) {
    double sum = 0;
    for (uint16_t c = 0; c < w.channels; ++c, p += w.bits / 8) {
      sum += w.format == kFormatPcm ? double(int16_t(Le16(p))) / kPcm16Scale
                                    : double(BitCast<float>(Le32(p)));
    }
    out[i] = float(sum / w.channels);
  }
  return true;
}

}  // namespace odana::audio
