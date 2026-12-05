// Memory for the core: one process-wide heap with bulk reset.
//
// What it provides: Allocator (the interface modules allocate through) and
// Heap(), the allocator of this build:
//   WASM    a bump allocator over memory.grow (no libc); ResetHeap() frees all
//   native  malloc'd blocks tracked in a list; ResetHeap() frees all
// AllocateArray<T> sizes and aligns an array of trivial T, with overflow
// checks. Sizes are bytes; alignment is a power of two.
//
// What it leaves to others: lifetimes. Callers that keep data across
// ResetHeap() must not.
//
// Extending: a module needing a separate pool (e.g. per-model weights) gets
// its own Allocator implementation; the interface stays.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "base/bytes.h"

namespace odana {

/// Where modules get memory from.
class Allocator {
 public:
  /// bytes of storage aligned to alignment, or nullptr when out of memory.
  virtual void* Allocate(uint64_t bytes, uint64_t alignment) = 0;

 protected:
  ~Allocator() = default;
};

/// The build's heap (see the file comment).
Allocator& Heap();

/// Frees everything Heap() handed out.
void ResetHeap();

/// count elements of trivial T from allocator, value-initialized; nullptr on
/// overflow or when out of memory. Implicit-lifetime types need no
/// constructor call (C++20).
template <class T>
  requires(__is_trivially_copyable(T) && __is_trivially_constructible(T))
T* AllocateArray(Allocator& allocator, uint64_t count) {
  if (count > UINT64_MAX / sizeof(T)) return nullptr;
  T* array = static_cast<T*>(allocator.Allocate(count * sizeof(T), alignof(T)));
  if (array == nullptr) return nullptr;
  for (uint64_t i = 0; i < count; ++i) array[i] = T{};
  return array;
}

/// AllocateArray as a Span; empty when out of memory (count > 0).
template <class T>
  requires(__is_trivially_copyable(T) && __is_trivially_constructible(T))
[[nodiscard]] Span<T> AllocateSpan(Allocator& allocator, uint64_t count) {
  T* array = AllocateArray<T>(allocator, count);
  return {array, array == nullptr ? 0 : count};
}

}  // namespace odana
