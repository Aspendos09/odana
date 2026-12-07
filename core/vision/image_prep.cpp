// Image preprocessing (see image_prep.h; ARCHITECTURE 4.8).

#include "vision/image_prep.h"

#include "base/math.h"

namespace odana::vision {
namespace {

constexpr double kBicubicA = -0.5;     // Pillow's bicubic filter parameter
constexpr double kBicubicSupport = 2;  // filter radius in source pixels
constexpr int32_t kChannels = 3;       // RGB
constexpr double kMaxLevel = 255;      // uint8 white
// Most source samples one output sample reads: 2 x support x scale, so 256
// covers shrinking by up to ~60x per side (a 60 000 px side to 1024).
constexpr int32_t kMaxTaps = 256;

/// Python round() of x >= 0 (image sizes): nearest integer, ties to even.
constexpr int64_t RoundHalfEven(double x) {
  const int64_t base = int64_t(x);
  const double fraction = x - double(base);
  if (fraction > 0.5) return base + 1;
  if (fraction < 0.5) return base;
  return base % 2 == 0 ? base : base + 1;
}
static_assert(RoundHalfEven(1.5) == 2 && RoundHalfEven(2.5) == 2);
static_assert(RoundHalfEven(3.5) == 4 && RoundHalfEven(2.4) == 2);

constexpr int64_t Floor(double x) {
  const int64_t i = int64_t(x);
  return double(i) > x ? i - 1 : i;
}
constexpr int64_t Ceil(double x) {
  const int64_t i = int64_t(x);
  return double(i) < x ? i + 1 : i;
}
static_assert(Floor(2.7) == 2 && Ceil(2.1) == 3 && Ceil(3.0) == 3);

/// Pillow's bicubic kernel at distance x.
constexpr double Cubic(double x) {
  if (x < 0) x = -x;
  if (x < 1) return ((kBicubicA + 2) * x - (kBicubicA + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * kBicubicA;
  return 0;
}
static_assert(Cubic(0) == 1 && Cubic(1) == 0 && Cubic(2) == 0);

/// A value rounded half up and clipped to [0, 255], as Pillow stores 8 bits.
constexpr uint8_t ToLevel(double v) {
  const double r = v + 0.5;
  if (r <= 0) return 0;
  if (r >= kMaxLevel) return uint8_t(kMaxLevel);
  return uint8_t(Floor(r));
}

/// Pillow's normalized taps of output sample i of a pass from in to out
/// samples: writes the weights of source samples first .. first + count - 1
/// into weights (at least kMaxTaps); returns false when they do not fit.
bool SampleTaps(int32_t in, int32_t out, int32_t i, double weights[],
                int32_t* first, int32_t* count) {
  const double scale = double(in) / double(out);
  const double filter_scale = scale > 1 ? scale : 1;
  const double support = kBicubicSupport * filter_scale;
  const double center = (i + 0.5) * scale;
  int64_t lo = int64_t(center - support + 0.5);
  int64_t hi = int64_t(center + support + 0.5);
  if (lo < 0) lo = 0;
  if (hi > in) hi = in;
  if (hi - lo > kMaxTaps) return false;
  double total = 0;
  for (int64_t j = lo; j < hi; ++j) {
    weights[j - lo] = Cubic((double(j) - center + 0.5) / filter_scale);
    total += weights[j - lo];
  }
  for (int64_t j = lo; j < hi && total != 0; ++j) weights[j - lo] /= total;
  *first = int32_t(lo);
  *count = int32_t(hi - lo);
  return true;
}

}  // namespace

ImageSize SmartResize(ImageSize in, int32_t factor, int64_t min_pixels,
                      int64_t max_pixels) {
  if (in.width <= 0 || in.height <= 0 || factor <= 0) return {};
  const double h = in.height, w = in.width, f = factor;
  int64_t hb = RoundHalfEven(h / f) * factor;
  int64_t wb = RoundHalfEven(w / f) * factor;
  if (hb < factor) hb = factor;
  if (wb < factor) wb = factor;
  if (hb * wb > max_pixels) {
    const double beta = Sqrt(h * w / double(max_pixels));
    hb = Floor(h / beta / f) * factor;
    wb = Floor(w / beta / f) * factor;
    if (hb < factor) hb = factor;
    if (wb < factor) wb = factor;
  } else if (hb * wb < min_pixels) {
    const double beta = Sqrt(double(min_pixels) / (h * w));
    hb = Ceil(h * beta / f) * factor;
    wb = Ceil(w * beta / f) * factor;
  }
  return {int32_t(wb), int32_t(hb)};
}

bool ResizeBicubic(Span<const uint8_t> rgb, ImageSize in, Span<uint8_t> out,
                   ImageSize size, Span<uint8_t> scratch) {
  if (in.width <= 0 || in.height <= 0 || size.width <= 0 ||
      size.height <= 0 || scratch.size < ResizeScratchBytes(in, size)) {
    return false;
  }
  double w[kMaxTaps];
  int32_t first = 0, count = 0;
  // Horizontal pass into scratch: in.height rows of size.width pixels.
  for (int64_t x = 0; x < size.width; ++x) {
    if (!SampleTaps(in.width, size.width, int32_t(x), w, &first, &count)) {
      return false;
    }
    for (int64_t y = 0; y < in.height; ++y) {
      for (int64_t c = 0; c < kChannels; ++c) {
        double sum = 0;
        for (int32_t k = 0; k < count; ++k) {
          sum += w[k] * rgb[uint64_t((y * in.width + first + k) * kChannels + c)];
        }
        scratch[uint64_t((y * size.width + x) * kChannels + c)] = ToLevel(sum);
      }
    }
  }
  for (int64_t y = 0; y < size.height; ++y) {
    if (!SampleTaps(in.height, size.height, int32_t(y), w, &first, &count)) {
      return false;
    }
    for (int64_t x = 0; x < size.width; ++x) {
      for (int64_t c = 0; c < kChannels; ++c) {
        double sum = 0;
        for (int32_t k = 0; k < count; ++k) {
          sum += w[k] *
                 scratch[uint64_t(((first + k) * size.width + x) * kChannels + c)];
        }
        out[uint64_t((y * size.width + x) * kChannels + c)] = ToLevel(sum);
      }
    }
  }
  return true;
}

void MergedPatches(Span<const uint8_t> rgb, ImageSize size, int32_t patch,
                   int32_t merge, const float mean[3], const float std[3],
                   Span<float> out) {
  const int64_t gh = size.height / patch, gw = size.width / patch;
  const int64_t row_len = int64_t(kChannels) * patch * patch;
  int64_t row = 0;
  for (int64_t by = 0; by < gh / merge; ++by) {
    for (int64_t bx = 0; bx < gw / merge; ++bx) {
      for (int64_t dy = 0; dy < merge; ++dy) {
        for (int64_t dx = 0; dx < merge; ++dx, ++row) {
          const int64_t y0 = (by * merge + dy) * patch;
          const int64_t x0 = (bx * merge + dx) * patch;
          float* dst = out.data + row * row_len;
          for (int64_t c = 0; c < kChannels; ++c) {
            for (int64_t py = 0; py < patch; ++py) {
              for (int64_t px = 0; px < patch; ++px) {
                const uint8_t v = rgb[uint64_t(
                    ((y0 + py) * size.width + x0 + px) * kChannels + c)];
                *dst++ = (float(v) / float(kMaxLevel) - mean[c]) / std[c];
              }
            }
          }
        }
      }
    }
  }
}

void PatchPositions(int32_t grid_h, int32_t grid_w, int32_t side,
                    int32_t merge, Span<int32_t> rows, Span<int32_t> cols,
                    Span<int32_t> tap_index, Span<float> tap_weight,
                    bool align_corners) {
  // align_corners: torch.linspace(0, side - 1, n) in float32.
  // !align_corners: (i + 0.5) * side / n - 0.5 clamped to [0, side - 1].
  const auto grid_at = [side, align_corners](int32_t i, int32_t n) {
    if (!align_corners) {
      float coord = (float(i) + 0.5f) * float(side) / float(n) - 0.5f;
      if (coord < 0.0f) return 0.0f;
      const float end = float(side - 1);
      return coord > end ? end : coord;
    }
    if (n == 1) return 0.0f;
    const float end = float(side - 1);
    const float step = end / float(n - 1);
    return i < n / 2 ? step * float(i) : end - step * float(n - 1 - i);
  };
  uint64_t p = 0;
  for (int32_t by = 0; by < grid_h / merge; ++by) {
    for (int32_t bx = 0; bx < grid_w / merge; ++bx) {
      for (int32_t dy = 0; dy < merge; ++dy) {
        for (int32_t dx = 0; dx < merge; ++dx, ++p) {
          const int32_t r = by * merge + dy, c = bx * merge + dx;
          rows[p] = r;
          cols[p] = c;
          const float hf = grid_at(r, grid_h), wf = grid_at(c, grid_w);
          const int32_t h0 = int32_t(hf), w0 = int32_t(wf);
          const int32_t h1 = h0 + 1 < side ? h0 + 1 : side - 1;
          const int32_t w1 = w0 + 1 < side ? w0 + 1 : side - 1;
          const float dh = hf - float(h0), dw = wf - float(w0);
          const uint64_t t = p * kPositionTaps;
          tap_index[t + 0] = h0 * side + w0;
          tap_index[t + 1] = h0 * side + w1;
          tap_index[t + 2] = h1 * side + w0;
          tap_index[t + 3] = h1 * side + w1;
          tap_weight[t + 0] = (1 - dh) * (1 - dw);
          tap_weight[t + 1] = (1 - dh) * dw;
          tap_weight[t + 2] = dh * (1 - dw);
          tap_weight[t + 3] = dh * dw;
        }
      }
    }
  }
}

}  // namespace odana::vision
