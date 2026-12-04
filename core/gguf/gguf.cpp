// Runtime entry point of the GGUF reader: sizes and allocates the arrays that
// ParseInto (gguf.h, constexpr) fills. See gguf.h for the format and rules.
//
// Inputs: file prefix bytes, total file size, an Allocator. Output: Status and
// File. Memory: n_kv Kv entries, n_tensors TensorInfo entries and the
// duplicate-name slots, all from the allocator (freed with it).
//
// Extending: nothing here should know about keys or tensor meaning; add rules
// to ParseInto so compile-time tests cover them.

#include "gguf/gguf.h"

namespace odana::gguf {

Status Parse(Bytes bytes, uint64_t file_size, Allocator& allocator,
             File* file) {
  const Counts counts = ReadCounts(bytes, file_size);
  if (counts.status != Status::kOk) {
    *file = File{};
    file->bytes = bytes;
    file->version = counts.version;
    file->need = counts.need;
    return counts.status;
  }
  const uint64_t most =
      counts.n_kv > counts.n_tensors ? counts.n_kv : counts.n_tensors;
  // At least one element each, so an empty file still gets valid pointers.
  const uint64_t n_kv = counts.n_kv > 0 ? counts.n_kv : 1;
  const uint64_t n_tensors = counts.n_tensors > 0 ? counts.n_tensors : 1;
  Kv* kvs = AllocateArray<Kv>(allocator, n_kv);
  TensorInfo* tensors = AllocateArray<TensorInfo>(allocator, n_tensors);
  const uint64_t n_slots = HashSlotCount(most);
  uint32_t* slots = AllocateArray<uint32_t>(allocator, n_slots);
  if (kvs == nullptr || tensors == nullptr || slots == nullptr) {
    return Status::kOutOfMemory;
  }
  return ParseInto(bytes, file_size, {kvs, n_kv}, {tensors, n_tensors},
                   {slots, n_slots}, file);
}

}  // namespace odana::gguf
