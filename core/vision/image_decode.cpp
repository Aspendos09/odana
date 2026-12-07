// Image file decoding (see image_decode.h; ARCHITECTURE 4.8). Inflate
// follows RFC 1951 (canonical Huffman decoding as in zlib's puff.c), PNG the
// W3C PNG specification (chunks, filters 0-4, color types).

#include "vision/image_decode.h"

namespace odana::vision {
namespace {

// ---------------------------------------------------------------- inflate

constexpr int kMaxCodeBits = 15;       // deflate code lengths are 1..15
constexpr int kLiteralCodes = 288;     // literal/length alphabet
constexpr int kDistanceCodes = 30;     // distance alphabet
constexpr int kCodeLengthCodes = 19;   // code-length alphabet
constexpr int kEndOfBlock = 256;

/// Bits from a byte span, least significant first; `failed` once past the
/// end (every caller checks it before trusting results).
class BitReader {
 public:
  explicit BitReader(Span<const uint8_t> data) : data_(data) {}
  /// The next `count` (<= 16) bits as an integer.
  uint32_t Bits(int count) {
    uint32_t value = 0;
    for (int i = 0; i < count; ++i) value |= uint32_t(Bit()) << i;
    return value;
  }
  uint32_t Bit() {
    if (pos_ >= data_.size) {
      failed_ = true;
      return 0;
    }
    const uint32_t bit = (data_[pos_] >> bit_) & 1u;
    if (++bit_ == 8) {
      bit_ = 0;
      ++pos_;
    }
    return bit;
  }
  /// Skips to the next byte boundary (stored blocks).
  void Align() {
    if (bit_ != 0) {
      bit_ = 0;
      ++pos_;
    }
  }
  [[nodiscard]] uint64_t pos() const { return pos_; }
  void Skip(uint64_t bytes) { pos_ += bytes; }
  [[nodiscard]] bool failed() const { return failed_ || pos_ > data_.size; }
  [[nodiscard]] Span<const uint8_t> data() const { return data_; }

 private:
  Span<const uint8_t> data_;
  uint64_t pos_ = 0;
  int bit_ = 0;
  bool failed_ = false;
};

/// A canonical Huffman code: codes per length and symbols in code order.
struct Huffman {
  int16_t count[kMaxCodeBits + 1] = {};
  int16_t symbol[kLiteralCodes] = {};

  /// Builds from code lengths; false when over-subscribed.
  bool Build(const uint8_t* lengths, int n) {
    for (int16_t& c : count) c = 0;
    for (int i = 0; i < n; ++i) ++count[lengths[i]];
    count[0] = 0;
    int left = 1;
    for (int len = 1; len <= kMaxCodeBits; ++len) {
      left = left * 2 - count[len];
      if (left < 0) return false;
    }
    int16_t offset[kMaxCodeBits + 1] = {};
    for (int len = 1; len < kMaxCodeBits; ++len) {
      offset[len + 1] = int16_t(offset[len] + count[len]);
    }
    for (int i = 0; i < n; ++i) {
      if (lengths[i] != 0) symbol[offset[lengths[i]]++] = int16_t(i);
    }
    return true;
  }

  /// Decodes one symbol; -1 on an invalid code.
  int Decode(BitReader& in) const {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= kMaxCodeBits; ++len) {
      code |= int(in.Bit());
      const int n = count[len];
      if (code - n < first) return symbol[index + (code - first)];
      index += n;
      first = (first + n) << 1;
      code <<= 1;
      if (in.failed()) return -1;
    }
    return -1;
  }
};

constexpr int16_t kLengthBase[29] = {3,  4,  5,  6,   7,   8,   9,   10,
                                     11, 13, 15, 17,  19,  23,  27,  31,
                                     35, 43, 51, 59,  67,  83,  99,  115,
                                     131, 163, 195, 227, 258};
constexpr int8_t kLengthExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
                                     1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                                     4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr int32_t kDistanceBase[30] = {
    1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,
    97,  129, 193, 257, 385, 513,  769,  1025, 1537, 2049, 3073, 4097,
    6145, 8193, 12289, 16385, 24577};
constexpr int8_t kDistanceExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,
                                       4, 4, 5, 5, 6, 6, 7, 7,  8,  8,
                                       9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
// Order of the code-length code lengths in a dynamic block header.
constexpr uint8_t kCodeLengthOrder[kCodeLengthCodes] = {
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

/// Inflater output: a span filled from the front.
struct Output {
  Span<uint8_t> data;
  uint64_t size = 0;
};

/// Decodes one Huffman-coded block's symbols until end-of-block.
bool Codes(BitReader& in, const Huffman& lit, const Huffman& dist,
           Output& out) {
  for (;;) {
    const int sym = lit.Decode(in);
    if (sym < 0 || in.failed()) return false;
    if (sym < kEndOfBlock) {
      if (out.size >= out.data.size) return false;
      out.data[out.size++] = uint8_t(sym);
      continue;
    }
    if (sym == kEndOfBlock) return true;
    const int li = sym - kEndOfBlock - 1;
    if (li >= 29) return false;
    const uint64_t len = uint64_t(kLengthBase[li] + int(in.Bits(kLengthExtra[li])));
    const int di = dist.Decode(in);
    if (di < 0 || di >= kDistanceCodes) return false;
    const uint64_t back =
        uint64_t(kDistanceBase[di] + int(in.Bits(kDistanceExtra[di])));
    if (in.failed() || back > out.size || out.size + len > out.data.size) {
      return false;
    }
    for (uint64_t i = 0; i < len; ++i, ++out.size) {
      out.data[out.size] = out.data[out.size - back];
    }
  }
}

bool StoredBlock(BitReader& in, Output& out) {
  in.Align();
  const Span<const uint8_t> d = in.data();
  const uint64_t at = in.pos();
  if (at + 4 > d.size) return false;
  const uint32_t len = uint32_t(d[at]) | uint32_t(d[at + 1]) << 8;
  const uint32_t nlen = uint32_t(d[at + 2]) | uint32_t(d[at + 3]) << 8;
  if ((len ^ 0xffffu) != nlen || at + 4 + len > d.size ||
      out.size + len > out.data.size) {
    return false;
  }
  for (uint32_t i = 0; i < len; ++i) out.data[out.size++] = d[at + 4 + i];
  in.Skip(4 + len);
  return true;
}

bool FixedBlock(BitReader& in, Output& out) {
  uint8_t lengths[kLiteralCodes];
  for (int i = 0; i < kLiteralCodes; ++i) {
    lengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
  }
  Huffman lit, dist;
  if (!lit.Build(lengths, kLiteralCodes)) return false;
  for (int i = 0; i < kDistanceCodes; ++i) lengths[i] = 5;
  if (!dist.Build(lengths, kDistanceCodes)) return false;
  return Codes(in, lit, dist, out);
}

bool DynamicBlock(BitReader& in, Output& out) {
  const int nlen = int(in.Bits(5)) + 257;
  const int ndist = int(in.Bits(5)) + 1;
  const int ncode = int(in.Bits(4)) + 4;
  if (in.failed() || nlen > 286 || ndist > kDistanceCodes) return false;
  uint8_t lengths[kLiteralCodes + kDistanceCodes] = {};
  for (int i = 0; i < ncode; ++i) {
    lengths[kCodeLengthOrder[i]] = uint8_t(in.Bits(3));
  }
  Huffman code_lengths;
  if (!code_lengths.Build(lengths, kCodeLengthCodes)) return false;
  for (int i = 0; i < kCodeLengthCodes; ++i) lengths[i] = 0;
  for (int i = 0; i < nlen + ndist;) {
    const int sym = code_lengths.Decode(in);
    if (sym < 0 || in.failed()) return false;
    if (sym < 16) {
      lengths[i++] = uint8_t(sym);
      continue;
    }
    int repeat = 0;
    uint8_t value = 0;
    if (sym == 16) {
      if (i == 0) return false;
      value = lengths[i - 1];
      repeat = 3 + int(in.Bits(2));
    } else if (sym == 17) {
      repeat = 3 + int(in.Bits(3));
    } else {
      repeat = 11 + int(in.Bits(7));
    }
    if (i + repeat > nlen + ndist) return false;
    while (repeat-- > 0) lengths[i++] = value;
  }
  if (lengths[kEndOfBlock] == 0) return false;
  Huffman lit, dist;
  if (!lit.Build(lengths, nlen) || !dist.Build(lengths + nlen, ndist)) {
    return false;
  }
  return Codes(in, lit, dist, out);
}

/// Inflates a zlib stream into out; returns the bytes written or -1.
int64_t Inflate(Span<const uint8_t> zlib, Span<uint8_t> out) {
  constexpr uint8_t kDeflate = 8;  // CM in the zlib header
  if (zlib.size < 2 || (zlib[0] & 0x0f) != kDeflate ||
      ((uint32_t(zlib[0]) << 8) | zlib[1]) % 31 != 0 || (zlib[1] & 0x20)) {
    return -1;  // not deflate, bad check bits, or a preset dictionary
  }
  BitReader in(zlib.Sub(2, zlib.size - 2));
  Output o{out, 0};
  for (bool last = false; !last;) {
    last = in.Bit() != 0;
    const uint32_t type = in.Bits(2);
    bool ok = false;
    if (type == 0) ok = StoredBlock(in, o);
    if (type == 1) ok = FixedBlock(in, o);
    if (type == 2) ok = DynamicBlock(in, o);
    if (!ok || in.failed()) return -1;
  }
  return int64_t(o.size);
}

// ---------------------------------------------------------------- PNG

constexpr uint8_t kPngSignature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a,
                                      '\n'};
constexpr uint64_t kChunkOverhead = 12;  // length, type, CRC

uint32_t Be32(const uint8_t* p) {
  return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 |
         uint32_t(p[3]);
}

bool IsType(const uint8_t* p, const char* type) {
  return p[0] == type[0] && p[1] == type[1] && p[2] == type[2] &&
         p[3] == type[3];
}

/// PNG header facts gathered by one pass over the chunks.
struct PngLayout {
  uint32_t width = 0, height = 0;
  uint8_t depth = 0, color = 0;
  uint64_t idat_bytes = 0;
  uint64_t palette_at = 0, palette_entries = 0;
  [[nodiscard]] int channels() const {
    switch (color) {
      case 0: return 1;
      case 2: return 3;
      case 3: return 1;
      case 4: return 2;
      case 6: return 4;
      default: return 0;
    }
  }
  [[nodiscard]] uint64_t bytes_per_pixel() const {
    return uint64_t(channels()) * depth / 8;
  }
  [[nodiscard]] uint64_t row_bytes() const {
    return uint64_t(width) * bytes_per_pixel();
  }
  [[nodiscard]] uint64_t raw_bytes() const {
    return uint64_t(height) * (1 + row_bytes());
  }
};

/// Walks the chunks; false on a malformed or unsupported file.
bool ReadPngLayout(Bytes file, PngLayout* png) {
  if (file.size < 8) return false;
  for (int i = 0; i < 8; ++i) {
    if (file.data[i] != kPngSignature[i]) return false;
  }
  bool header = false, end = false;
  for (uint64_t at = 8; at + kChunkOverhead <= file.size && !end;) {
    const uint64_t len = Be32(file.data + at);
    const uint8_t* type = file.data + at + 4;
    const uint8_t* body = file.data + at + 8;
    if (at + kChunkOverhead + len > file.size) return false;
    if (IsType(type, "IHDR")) {
      if (len != 13) return false;
      png->width = Be32(body);
      png->height = Be32(body + 4);
      png->depth = body[8];
      png->color = body[9];
      if (body[10] != 0 || body[11] != 0 || body[12] != 0) return false;
      header = true;
    } else if (IsType(type, "PLTE")) {
      png->palette_at = uint64_t(body - file.data);
      png->palette_entries = len / 3;
    } else if (IsType(type, "IDAT")) {
      png->idat_bytes += len;
    } else if (IsType(type, "IEND")) {
      end = true;
    }
    at += kChunkOverhead + len;
  }
  const bool depth_ok = png->color == 3 ? png->depth == 8
                                        : png->depth == 8 || png->depth == 16;
  return header && end && png->channels() > 0 && depth_ok &&
         png->width > 0 && png->height > 0 &&
         png->width <= uint32_t(kMaxImageSide) &&
         png->height <= uint32_t(kMaxImageSide) &&
         uint64_t(png->width) * png->height <= kMaxImagePixels &&
         png->idat_bytes > 0 && (png->color != 3 || png->palette_entries > 0);
}

/// Reverses the scanline filters in place (raw: height rows of 1 filter
/// byte + row_bytes); false on an unknown filter type.
bool Unfilter(Span<uint8_t> raw, const PngLayout& png) {
  const uint64_t row = png.row_bytes(), bpp = png.bytes_per_pixel();
  for (uint64_t y = 0; y < png.height; ++y) {
    uint8_t* cur = raw.data + y * (row + 1) + 1;
    const uint8_t* prev = y == 0 ? nullptr : cur - (row + 1);
    const uint8_t filter = cur[-1];
    if (filter > 4) return false;
    for (uint64_t i = 0; i < row; ++i) {
      const int a = i >= bpp ? cur[i - bpp] : 0;
      const int b = prev != nullptr ? prev[i] : 0;
      const int c = prev != nullptr && i >= bpp ? prev[i - bpp] : 0;
      int pred = 0;
      if (filter == 1) pred = a;
      if (filter == 2) pred = b;
      if (filter == 3) pred = (a + b) / 2;
      if (filter == 4) {
        const int p = a + b - c;
        const int pa = p > a ? p - a : a - p;
        const int pb = p > b ? p - b : b - p;
        const int pc = p > c ? p - c : c - p;
        pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      }
      cur[i] = uint8_t(cur[i] + pred);
    }
  }
  return true;
}

bool DecodePng(Bytes file, Span<uint8_t> scratch, Span<uint8_t> rgb) {
  PngLayout png;
  if (!ReadPngLayout(file, &png)) return false;
  if (scratch.size < png.idat_bytes + png.raw_bytes()) return false;
  // Concatenate the IDAT payloads into one zlib stream.
  const Span<uint8_t> stream = scratch.Sub(0, png.idat_bytes);
  uint64_t filled = 0;
  for (uint64_t at = 8; at + kChunkOverhead <= file.size;) {
    const uint64_t len = Be32(file.data + at);
    if (IsType(file.data + at + 4, "IDAT")) {
      for (uint64_t i = 0; i < len; ++i) {
        stream[filled++] = file.data[at + 8 + i];
      }
    }
    at += kChunkOverhead + len;
  }
  const Span<uint8_t> raw = scratch.Sub(png.idat_bytes, png.raw_bytes());
  if (Inflate(stream, raw) != int64_t(raw.size) || !Unfilter(raw, png)) {
    return false;
  }
  const uint64_t row = png.row_bytes(), step = png.depth / 8;
  const int ch = png.channels();
  const uint8_t* palette = file.data + png.palette_at;
  for (uint64_t y = 0; y < png.height; ++y) {
    const uint8_t* src = raw.data + y * (row + 1) + 1;
    for (uint64_t x = 0; x < png.width; ++x) {
      // Sample s of this pixel: its high byte (big-endian for 16 bits).
      const auto sample = [&](int s) {
        return src[(x * uint64_t(ch) + uint64_t(s)) * step];
      };
      uint8_t* dst = rgb.data + (y * png.width + x) * 3;
      if (png.color == 3) {
        const uint8_t index = sample(0);
        if (index >= png.palette_entries) return false;
        for (int c = 0; c < 3; ++c) dst[c] = palette[index * 3 + c];
      } else if (ch <= 2) {  // gray, gray + alpha
        dst[0] = dst[1] = dst[2] = sample(0);
      } else {  // RGB, RGBA
        for (int c = 0; c < 3; ++c) dst[c] = sample(c);
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------- PPM

constexpr uint32_t kPpmMaxValue = 255;

bool IsSpace(uint8_t c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
         c == '\f';
}

/// Reads the next decimal header field (skipping whitespace and # comments).
bool PpmNumber(Bytes file, uint64_t* at, uint32_t* out) {
  for (;;) {
    while (*at < file.size && IsSpace(file.data[*at])) ++*at;
    if (*at < file.size && file.data[*at] == '#') {
      while (*at < file.size && file.data[*at] != '\n') ++*at;
      continue;
    }
    break;
  }
  uint64_t value = 0;
  const uint64_t start = *at;
  while (*at < file.size && file.data[*at] >= '0' && file.data[*at] <= '9') {
    value = value * 10 + (file.data[*at] - '0');
    if (value > kMaxImagePixels) return false;
    ++*at;
  }
  *out = uint32_t(value);
  return *at > start;
}

/// Header of a P6 file: size, maxval and the offset of the pixel data.
bool ReadPpmHeader(Bytes file, ImageSize* size, uint32_t* maxval,
                   uint64_t* data_at) {
  if (file.size < 2 || file.data[0] != 'P' || file.data[1] != '6') {
    return false;
  }
  uint64_t at = 2;
  uint32_t w = 0, h = 0;
  if (!PpmNumber(file, &at, &w) || !PpmNumber(file, &at, &h) ||
      !PpmNumber(file, &at, maxval) || at >= file.size ||
      !IsSpace(file.data[at])) {
    return false;
  }
  *data_at = at + 1;  // exactly one whitespace byte after maxval
  if (w == 0 || h == 0 || w > uint32_t(kMaxImageSide) ||
      h > uint32_t(kMaxImageSide) || *maxval == 0 || *maxval > kPpmMaxValue ||
      *data_at + uint64_t(w) * h * 3 > file.size) {
    return false;
  }
  *size = {int32_t(w), int32_t(h)};
  return true;
}

}  // namespace

bool ReadImageInfo(Bytes file, ImageInfo* info) {
  *info = {};
  PngLayout png;
  if (ReadPngLayout(file, &png)) {
    *info = {{int32_t(png.width), int32_t(png.height)},
             ImageFormat::kPng,
             png.idat_bytes + png.raw_bytes()};
    return true;
  }
  ImageSize size;
  uint32_t maxval = 0;
  uint64_t data_at = 0;
  if (ReadPpmHeader(file, &size, &maxval, &data_at)) {
    *info = {size, ImageFormat::kPpm, 0};
    return true;
  }
  return false;
}

bool DecodeImage(Bytes file, const ImageInfo& info, Span<uint8_t> scratch,
                 Span<uint8_t> rgb) {
  if (rgb.size < uint64_t(info.size.width) * uint64_t(info.size.height) * 3) {
    return false;
  }
  if (info.format == ImageFormat::kPng) return DecodePng(file, scratch, rgb);
  if (info.format != ImageFormat::kPpm) return false;
  ImageSize size;
  uint32_t maxval = 0;
  uint64_t at = 0;
  if (!ReadPpmHeader(file, &size, &maxval, &at)) return false;
  const uint64_t count = uint64_t(size.width) * uint64_t(size.height) * 3;
  for (uint64_t i = 0; i < count; ++i) {
    rgb[i] = uint8_t(uint32_t(file.data[at + i]) * kPpmMaxValue / maxval);
  }
  return true;
}

}  // namespace odana::vision
