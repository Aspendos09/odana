// ggml tensor types: block size and block bytes of every type a GGUF tensor
// can have (enum ggml_type, llama.cpp ggml/include/ggml.h, commit 8b8de44).
//
// What it provides: GgmlType (strong enum), kGgmlTypes (constexpr table indexed
// by type id: name, values per block, bytes per block) and TraitsOf(). Types
// whose support was removed from GGUF have block size 0 and are rejected by
// the reader. Sizes come from ggml.c type_traits / ggml-common.h; tests compare
// the table with gguf-py and those sources (tests/test_gguf.py), and the
// static_asserts below check order and key values at compile time.
//
// What it leaves to others: the data layout inside a block (kernels).
//
// Extending: a new ggml type is one row at its id (keep ids contiguous; update
// kGgmlTypeCount) plus, when it should run, kernels for it
// (docs/ARCHITECTURE.md section 7).

#pragma once

#include <stdint.h>

namespace odana::gguf {

enum class GgmlType : uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ4_0 = 2,
  kQ4_1 = 3,
  kQ5_0 = 6,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ8_1 = 9,
  kQ2_K = 10,
  kQ3_K = 11,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kQ8_K = 15,
  kIQ2_XXS = 16,
  kIQ2_XS = 17,
  kIQ3_XXS = 18,
  kIQ1_S = 19,
  kIQ4_NL = 20,
  kIQ3_S = 21,
  kIQ2_S = 22,
  kIQ4_XS = 23,
  kI8 = 24,
  kI16 = 25,
  kI32 = 26,
  kI64 = 27,
  kF64 = 28,
  kIQ1_M = 29,
  kBF16 = 30,
  kTQ1_0 = 34,
  kTQ2_0 = 35,
  kMXFP4 = 39,
  kNVFP4 = 40,
  kQ1_0 = 41,
  kQ2_0 = 42,
  kF8_E4M3 = 43,
};

inline constexpr uint32_t kGgmlTypeCount = 44;  // GGML_TYPE_COUNT

struct GgmlTypeTraits {
  const char* name;
  uint32_t block_size;  // values per block; 0 = not allowed in GGUF
  uint32_t type_size;   // bytes per block
};

inline constexpr GgmlTypeTraits kRemoved = {"removed", 0, 0};

/// Indexed by type id.
inline constexpr GgmlTypeTraits kGgmlTypes[kGgmlTypeCount] = {
    {"f32", 1, 4},         // 0
    {"f16", 1, 2},         // 1
    {"q4_0", 32, 18},      // 2: half d + 16 bytes
    {"q4_1", 32, 20},      // 3: half d, half m + 16 bytes
    kRemoved,              // 4: Q4_2
    kRemoved,              // 5: Q4_3
    {"q5_0", 32, 22},      // 6
    {"q5_1", 32, 24},      // 7
    {"q8_0", 32, 34},      // 8: half d + 32 x int8
    {"q8_1", 32, 36},      // 9: half d, half s + 32 x int8
    {"q2_K", 256, 84},     // 10
    {"q3_K", 256, 110},    // 11
    {"q4_K", 256, 144},    // 12
    {"q5_K", 256, 176},    // 13
    {"q6_K", 256, 210},    // 14
    {"q8_K", 256, 292},    // 15
    {"iq2_xxs", 256, 66},  // 16
    {"iq2_xs", 256, 74},   // 17
    {"iq3_xxs", 256, 98},  // 18
    {"iq1_s", 256, 50},    // 19
    {"iq4_nl", 32, 18},    // 20
    {"iq3_s", 256, 110},   // 21
    {"iq2_s", 256, 82},    // 22
    {"iq4_xs", 256, 136},  // 23
    {"i8", 1, 1},          // 24
    {"i16", 1, 2},         // 25
    {"i32", 1, 4},         // 26
    {"i64", 1, 8},         // 27
    {"f64", 1, 8},         // 28
    {"iq1_m", 256, 56},    // 29
    {"bf16", 1, 2},        // 30
    kRemoved,              // 31: Q4_0_4_4
    kRemoved,              // 32: Q4_0_4_8
    kRemoved,              // 33: Q4_0_8_8
    {"tq1_0", 256, 54},    // 34
    {"tq2_0", 256, 66},    // 35
    kRemoved,              // 36: IQ4_NL_4_4
    kRemoved,              // 37: IQ4_NL_4_8
    kRemoved,              // 38: IQ4_NL_8_8
    {"mxfp4", 32, 17},     // 39
    {"nvfp4", 64, 36},     // 40
    {"q1_0", 128, 18},     // 41: half d + 16 bytes
    {"q2_0", 64, 18},      // 42: half d + 16 bytes (Ternary Bonsai)
    {"f8_e4m3", 1, 1},     // 43
};

/// Traits of a type id; nullptr when the id is out of range.
constexpr const GgmlTypeTraits* TraitsOf(uint32_t type) {
  return type < kGgmlTypeCount ? &kGgmlTypes[type] : nullptr;
}

/// Traits of a named type.
constexpr const GgmlTypeTraits& TraitsOf(GgmlType type) {
  return kGgmlTypes[uint32_t(type)];
}

// Compile-time checks: enum ids point at the right rows, block sizes and
// bytes agree with the C structs quoted above.
static_assert(TraitsOf(GgmlType::kQ4_0).type_size == 2 + 32 / 2);
static_assert(TraitsOf(GgmlType::kQ8_0).type_size == 2 + 32);
static_assert(TraitsOf(GgmlType::kQ8_1).type_size == 2 + 2 + 32);
static_assert(TraitsOf(GgmlType::kQ4_K).block_size == 256 &&
              TraitsOf(GgmlType::kQ4_K).type_size == 144);
static_assert(TraitsOf(GgmlType::kQ2_0).block_size == 64 &&
              TraitsOf(GgmlType::kQ2_0).type_size == 2 + 64 / 4);
static_assert(TraitsOf(GgmlType::kF8_E4M3).type_size == 1);
static_assert(TraitsOf(kGgmlTypeCount) == nullptr);

/// Every row is either removed (0, 0) or has both sizes set.
consteval bool RowsConsistent() {
  for (const GgmlTypeTraits& traits : kGgmlTypes) {
    if ((traits.block_size == 0) != (traits.type_size == 0)) return false;
  }
  return true;
}
static_assert(RowsConsistent());

}  // namespace odana::gguf
