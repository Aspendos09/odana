// Small constexpr building blocks for reading binary data without a standard
// library (WASM builds have none; docs/ARCHITECTURE.md section 14).
//
// What it provides:
//   Bytes        read-only byte range {data, size}
//   Str          character slice {data, size}; "text"_str makes one at compile
//                time (consteval)
//   Span<T>      mutable array view {data, size}
//   LoadLe<T>    little-endian unsigned integer from bytes (any host order)
//   BitCast<T>   bit reinterpretation (__builtin_bit_cast), constexpr
//   AlignUp, IsPowerOfTwo, Fnv1a, BytesEqual: helpers with overflow-safe use
// Everything here is constexpr, so code built on it can be tested with
// static_assert (see core/gguf/gguf_static_tests.cpp).
//
// What it leaves to others: memory ownership (core/base/heap.h).
//
// Extending: add helpers only when two modules need them; keep them constexpr
// and free of library calls (no memcpy/memcmp: they are not linked in WASM).

#pragma once

#include <stddef.h>
#include <stdint.h>

namespace odana {

template <class T>
concept UnsignedInteger = __is_integral(T) && __is_unsigned(T);

template <class T>
concept TriviallyCopyable = __is_trivially_copyable(T);

/// Reinterprets the bits of `from` as To (same size, both trivially copyable).
template <class To, class From>
  requires(sizeof(To) == sizeof(From) && TriviallyCopyable<To> &&
           TriviallyCopyable<From>)
constexpr To BitCast(const From& from) {
  return __builtin_bit_cast(To, from);
}

/// Read-only bytes; `data` may be null when `size` is 0.
struct Bytes {
  const uint8_t* data = nullptr;
  uint64_t size = 0;
};

/// A character slice (not NUL-terminated).
struct Str {
  const char* data = nullptr;
  uint64_t size = 0;
};

/// A compile-time Str from a string literal: "general.alignment"_str.
consteval Str operator""_str(const char* text, size_t size) {
  return {text, size};
}

/// A mutable array view.
template <class T>
struct Span {
  T* data = nullptr;
  uint64_t size = 0;

  constexpr T& operator[](uint64_t i) const { return data[i]; }
  constexpr T* begin() const { return data; }
  constexpr T* end() const { return data + size; }
  [[nodiscard]] constexpr bool empty() const { return size == 0; }
  /// count elements starting at offset (the caller keeps them in range).
  [[nodiscard]] constexpr Span Sub(uint64_t offset, uint64_t count) const {
    return {data + offset, count};
  }
  /// A read-only view of the same elements (Span<T> -> Span<const T>).
  constexpr operator Span<const T>() const
    requires(!__is_const(T))
  {
    return {data, size};
  }
};

namespace span_tests {
constexpr int kValues[] = {1, 2, 3, 4, 5};
constexpr Span<const int> kAll{kValues, 5};
static_assert(kAll.Sub(1, 3)[0] == 2 && kAll.Sub(1, 3).size == 3);
static_assert(kAll.Sub(5, 0).empty() && !kAll.empty());
}  // namespace span_tests

/// Little-endian unsigned integer of sizeof(T) bytes at p.
template <UnsignedInteger T>
constexpr T LoadLe(const uint8_t* p) {
  T value = 0;
  for (size_t i = 0; i < sizeof(T); ++i) value |= T(p[i]) << (8 * i);
  return value;
}

/// Writes an unsigned integer as sizeof(T) little-endian bytes at p.
template <UnsignedInteger T>
constexpr void StoreLe(uint8_t* p, T value) {
  for (size_t i = 0; i < sizeof(T); ++i) p[i] = uint8_t(value >> (8 * i));
}

/// True when float x is neither NaN nor infinite (no libm).
constexpr bool IsFiniteF32(float x) {
  return (BitCast<uint32_t>(x) & 0x7F800000u) != 0x7F800000u;
}

/// True when double x is neither NaN nor infinite (no libm).
constexpr bool IsFiniteF64(double x) {
  return (BitCast<uint64_t>(x) & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

/// a + b into *out; false on signed 64-bit overflow.
constexpr bool CheckedAddI64(int64_t a, int64_t b, int64_t* out) {
  if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return false;
  *out = a + b;
  return true;
}

/// True for 1, 2, 4, ...; false for 0.
constexpr bool IsPowerOfTwo(uint64_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

/// value rounded up to a multiple of alignment (a power of two). The caller
/// makes sure value + alignment - 1 does not overflow.
constexpr uint64_t AlignUp(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}

/// a * b into *out; false on 64-bit overflow. Built from 32-bit halves so the
/// compiler does not emit a 128-bit multiply (__multi3), which freestanding
/// WASM cannot link.
constexpr bool CheckedMul(uint64_t a, uint64_t b, uint64_t* out) {
  constexpr uint64_t kLow = 0xFFFFFFFFull;
  const uint64_t a_high = a >> 32;
  const uint64_t b_high = b >> 32;
  if (a_high != 0 && b_high != 0) return false;
  const uint64_t cross = a_high * (b & kLow) + (a & kLow) * b_high;
  if (cross > kLow) return false;
  const uint64_t low = (a & kLow) * (b & kLow);
  const uint64_t product = low + (cross << 32);
  if (product < low) return false;
  *out = product;
  return true;
}

/// 64-bit FNV-1a hash of n bytes; good enough for duplicate detection.
constexpr uint64_t Fnv1a(const uint8_t* p, uint64_t n) {
  constexpr uint64_t kOffsetBasis = 14695981039346656037ull;
  constexpr uint64_t kPrime = 1099511628211ull;
  uint64_t hash = kOffsetBasis;
  for (uint64_t i = 0; i < n; ++i) hash = (hash ^ p[i]) * kPrime;
  return hash;
}

/// True when bytes [a, a + n) and [b, b + n) are equal.
constexpr bool BytesEqual(const uint8_t* a, const uint8_t* b, uint64_t n) {
  for (uint64_t i = 0; i < n; ++i) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

/// True when n bytes at p spell the characters of text.
constexpr bool BytesEqual(const uint8_t* p, uint64_t n, Str text) {
  if (n != text.size) return false;
  for (uint64_t i = 0; i < n; ++i) {
    if (p[i] != uint8_t(text.data[i])) return false;
  }
  return true;
}

// Compile-time checks of the helpers above.
static_assert(BitCast<uint32_t>(1.0f) == 0x3f800000u);
static_assert(IsPowerOfTwo(32) && !IsPowerOfTwo(48) && !IsPowerOfTwo(0));
static_assert(AlignUp(33, 32) == 64 && AlignUp(64, 32) == 64);
static_assert("general"_str.size == 7);
inline constexpr uint8_t kLeSample[8] = {1, 2, 0, 0, 0, 0, 0, 0x80};
static_assert(LoadLe<uint64_t>(kLeSample) == 0x8000000000000201ull);
static_assert(LoadLe<uint16_t>(kLeSample) == 0x0201);
static_assert(IsFiniteF32(0.0f) && IsFiniteF32(-1.5f) &&
              !IsFiniteF32(__builtin_inff()) &&
              !IsFiniteF32(__builtin_nanf("")));
static_assert(IsFiniteF64(0.0) && !IsFiniteF64(__builtin_inf()) &&
              !IsFiniteF64(__builtin_nan("")));

consteval bool StoreLeRoundTrips() {
  uint8_t buf[8] = {};
  StoreLe<uint64_t>(buf, 0x8000000000000201ull);
  return LoadLe<uint64_t>(buf) == 0x8000000000000201ull &&
         LoadLe<uint16_t>(buf) == 0x0201;
}
static_assert(StoreLeRoundTrips());

consteval bool CheckedAddI64Works() {
  int64_t out = 0;
  return CheckedAddI64(10, 20, &out) && out == 30 &&
         !CheckedAddI64(INT64_MAX, 1, &out) &&
         !CheckedAddI64(INT64_MIN, -1, &out);
}
static_assert(CheckedAddI64Works());

/// CheckedMul agrees with plain multiplication and catches overflow.
consteval bool CheckedMulWorks() {
  uint64_t out = 0;
  return CheckedMul(1ull << 31, 1ull << 32, &out) && out == 1ull << 63 &&
         CheckedMul(0xFFFFFFFFull, 0xFFFFFFFFull, &out) &&
         out == 0xFFFFFFFE00000001ull && CheckedMul(0, ~0ull, &out) &&
         out == 0 && !CheckedMul(1ull << 32, 1ull << 32, &out) &&
         !CheckedMul(~0ull, 2, &out) && !CheckedMul(3ull << 62, 2, &out);
}
static_assert(CheckedMulWorks());

}  // namespace odana
