// Extended codec registry for Od Ana custom/non-GGUF quantization formats
// (ARCHITECTURE 16.11, RESEARCH 38). Standard ggml type ids 0..63 remain
// untouched; Od Ana codecs use ids >= 1000. Libc-free (WASM-safe).
//
// Extending: assign a new id >= 1000, register its traits in CodecTraitsOf(),
// and implement its decoder in core/quants/ternary.cpp + quant_decode.glsl.

#pragma once

#include <stdint.h>

namespace odana::quants {

// Custom codec ids (standard ggml types occupy 0..63).
inline constexpr uint32_t kCodecPtq1_0 = 1001;      // Bonsai ternary 1.58-bit
inline constexpr uint32_t kCodecQ1_0_G128 = 1002;   // Bonsai 1-bit (+/-1 * scale)
inline constexpr uint32_t kCodecPupTernary = 1003;  // Pack of Pups ternary+step
inline constexpr uint32_t kCodecPupInt8 = 1004;     // Pack of Pups 8-bit
inline constexpr uint32_t kCodecPupEngram = 1005;   // Pack of Pups PLE ternary

/// Input activation transform required before multiplying by a rotated weight.
enum class InputTransform : uint8_t {
  kNone = 0,
  kFwht128 = 1,          // Bonsai: normalized Walsh-Hadamard block 128
  kHadamard512Sign = 2,  // Pack of Pups: sign * (H_512 * x) (Hadamard FIRST)
};

struct CodecTraits {
  uint32_t id;
  const char* name;
  int64_t block_values;
  int64_t block_bytes;
  InputTransform transform;
};

// Pack of Pups ternary block: 256 values = 52 bytes of base-3 trits (5 per
// byte, ceil(256/5)=52) + 2 bytes FP16 scale + 16 bytes of 2-bit step codes
// (64 groups of 4 values * 2 bits = 128 bits = 16 bytes) = 70 bytes total.
inline constexpr int64_t kPupTernaryBlockValues = 256;
inline constexpr int64_t kPupTernaryTritBytes = 52;
inline constexpr int64_t kPupTernaryStepBytes = 16;
inline constexpr int64_t kPupTernaryBlockBytes =
    kPupTernaryTritBytes + 2 + kPupTernaryStepBytes;

// Pack of Pups 8-bit block: 128 values = 128 bytes uint8 (code - 127) + 2
// bytes FP16 scale = 130 bytes.
inline constexpr int64_t kPupInt8BlockValues = 128;
inline constexpr int64_t kPupInt8BlockBytes = 130;

// Pack of Pups Engram/PLE row block (128 values): ceil(128/5)=26 trit bytes +
// 2 bytes FP16 scale = 28 bytes.
inline constexpr int64_t kPupEngramBlockValues = 128;
inline constexpr int64_t kPupEngramTritBytes = 26;
inline constexpr int64_t kPupEngramBlockBytes = kPupEngramTritBytes + 2;

// Bonsai PTQ1_0: 128 values = 26 base-3 trit bytes (5 trits/byte) + 2 bytes
// FP16 scale = 28 bytes.
inline constexpr int64_t kPtq1_0BlockValues = 128;
inline constexpr int64_t kPtq1_0TritBytes = 26;
inline constexpr int64_t kPtq1_0BlockBytes = kPtq1_0TritBytes + 2;

// Bonsai Q1_0_g128: 128 values = 16 packed sign-bit bytes + 2 bytes FP16 scale
// = 18 bytes.
inline constexpr int64_t kQ1_0G128BlockValues = 128;
inline constexpr int64_t kQ1_0G128BlockBytes = 18;

inline constexpr CodecTraits kCodecTable[] = {
    {kCodecPtq1_0, "PTQ1_0", kPtq1_0BlockValues, kPtq1_0BlockBytes,
     InputTransform::kFwht128},
    {kCodecQ1_0_G128, "Q1_0_g128", kQ1_0G128BlockValues, kQ1_0G128BlockBytes,
     InputTransform::kFwht128},
    {kCodecPupTernary, "PUP_TERNARY", kPupTernaryBlockValues,
     kPupTernaryBlockBytes, InputTransform::kHadamard512Sign},
    {kCodecPupInt8, "PUP_INT8", kPupInt8BlockValues, kPupInt8BlockBytes,
     InputTransform::kNone},
    {kCodecPupEngram, "PUP_ENGRAM", kPupEngramBlockValues, kPupEngramBlockBytes,
     InputTransform::kNone},
};

constexpr const CodecTraits* CodecTraitsOf(uint32_t id) {
  for (const CodecTraits& t : kCodecTable) {
    if (t.id == id) return &t;
  }
  return nullptr;
}

static_assert(CodecTraitsOf(kCodecPupTernary)->block_bytes == 70);
static_assert(CodecTraitsOf(kCodecPtq1_0)->block_bytes == 28);
static_assert(CodecTraitsOf(kCodecQ1_0_G128)->block_bytes == 18);
static_assert(CodecTraitsOf(kCodecPupTernary)->transform ==
              InputTransform::kHadamard512Sign);

}  // namespace odana::quants
