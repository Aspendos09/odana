// Copies position ranges of full-attention KV caches to and from the host
// (Model::SaveKvRows / RestoreKvRows, ARCHITECTURE 4.7.2), shared by the
// architectures that have such caches.
//
// Inputs: the backend, the model's full-attention cache tensors (each
// max_context rows, in the backend's cache format), a position range.
// Host layout: for each tensor in order, its `count` rows' raw bytes
// (count * TensorBytes(t) / t.rows). Every backend cache format stores whole
// rows one after another (backend.h, ReadBytesAt), so a row range is one byte
// range.
//
// Leaves to the model: which tensors are full-attention caches (sliding
// rings and recurrent states go through SaveState instead).
//
// Extending: a backend whose cache format interleaves rows (e.g. a tiled
// layout) must give ReadBytesAt / UploadBytesAt row semantics or refuse.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"

namespace odana::models {

/// Rotates bytes left by `by` (0 <= by <= size) in place: byte i becomes the
/// old byte (i + by) % size. Three reversals, so it needs no scratch memory.
constexpr void RotateLeft(Span<uint8_t> bytes, uint64_t by) {
  const auto reverse = [&](uint64_t from, uint64_t to) {
    while (from + 1 < to) {
      const uint8_t kept = bytes[from];
      bytes[from++] = bytes[--to];
      bytes[to] = kept;
    }
  };
  reverse(0, by);
  reverse(by, bytes.size);
  reverse(0, bytes.size);
}

/// Raw bytes of one row of cache t.
inline int64_t KvTensorRowBytes(const backend::Backend& b, backend::Tensor t) {
  return t.rows > 0 ? b.TensorBytes(t) / t.rows : 0;
}

/// Sum of KvTensorRowBytes over caches (Model::KvRowBytes).
inline int64_t KvRowBytesOf(const backend::Backend& b,
                            Span<const backend::Tensor> caches) {
  int64_t total = 0;
  for (const backend::Tensor& t : caches) total += KvTensorRowBytes(b, t);
  return total;
}

/// Walks rows [first, first + count) of every cache in host order, calling
/// copy(tensor, device_offset, host_offset, bytes); false on a bad range, a
/// host size other than count * KvRowBytesOf, or a failed copy.
template <class Copy>
bool ForEachKvRange(const backend::Backend& b,
                    Span<const backend::Tensor> caches, int64_t first,
                    int64_t count, uint64_t host_size, Copy&& copy) {
  if (first < 0 || count < 0 ||
      host_size != uint64_t(count * KvRowBytesOf(b, caches))) {
    return false;
  }
  uint64_t off = 0;
  for (const backend::Tensor& t : caches) {
    if (first + count > t.rows) return false;
    const int64_t row = KvTensorRowBytes(b, t);
    const uint64_t bytes = uint64_t(count * row);
    if (!copy(t, uint64_t(first * row), off, bytes)) return false;
    off += bytes;
  }
  return true;
}

/// Model::SaveKvRows over the given caches.
inline bool SaveKvRowsOf(backend::Backend& b,
                         Span<const backend::Tensor> caches, int64_t first,
                         int64_t count, Span<uint8_t> dst) {
  return ForEachKvRange(
      b, caches, first, count, dst.size,
      [&](backend::Tensor t, uint64_t at, uint64_t off, uint64_t bytes) {
        return b.ReadBytesAt(t, at, dst.Sub(off, bytes));
      });
}

/// Model::SliceKvRows over the given caches: no device access, both sides
/// are host bytes in the SaveKvRows layout.
inline bool SliceKvRowsOf(const backend::Backend& b,
                          Span<const backend::Tensor> caches,
                          Span<const uint8_t> src, int64_t src_count,
                          int64_t first, int64_t count, Span<uint8_t> dst) {
  if (first + count > src_count ||
      src.size != uint64_t(src_count * KvRowBytesOf(b, caches))) {
    return false;
  }
  uint64_t tensor_at = 0;  // where this cache's rows start in src
  return ForEachKvRange(
      b, caches, first, count, dst.size,
      [&](backend::Tensor t, uint64_t at, uint64_t off, uint64_t bytes) {
        for (uint64_t i = 0; i < bytes; ++i) {
          dst[off + i] = src[tensor_at + at + i];
        }
        tensor_at += uint64_t(src_count * KvTensorRowBytes(b, t));
        return true;
      });
}

/// Model::RestoreKvRows over the given caches.
inline bool RestoreKvRowsOf(backend::Backend& b,
                            Span<const backend::Tensor> caches, int64_t first,
                            int64_t count, Span<const uint8_t> src) {
  return ForEachKvRange(
      b, caches, first, count, src.size,
      [&](backend::Tensor t, uint64_t at, uint64_t off, uint64_t bytes) {
        return b.UploadBytesAt(t, at, src.Sub(off, bytes));
      });
}

}  // namespace odana::models
