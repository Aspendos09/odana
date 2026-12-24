// GGUF reader: header, metadata (KV pairs) and tensor table of a GGUF file.
//
// Format: docs/external/gguf_spec.md (GGUF v3, little-endian). Behaviour
// follows llama.cpp's reader (ggml/src/gguf.cpp, commit 8b8de44) where it is
// stricter or looser than the spec: we load what llama.cpp loads and reject
// what it rejects, with a named Status (docs/ARCHITECTURE.md section 4.2).
//
// Inputs: the first bytes of a file (Bytes) and the file's total size. The
// reader never copies: Kv and TensorInfo hold offsets into those bytes, so the
// bytes must outlive the File. When the bytes end before the tensor table
// does, the result is kNeedMore and File::need says how many bytes to supply
// (re-parse from the start with more; headers are a few MB at most).
// Outputs: File {version, alignment, kvs, tensors, header_size (end of the
// tensor table), data_offset (file offset of tensor data), data_size (bytes
// from data_offset to the end of the last tensor)}. Tensor dims are ggml's ne
// (ne[0] = values per row), padded with 1 to four entries; TensorInfo::offset
// is relative to data_offset.
//
// Everything in this header is constexpr: ReadCounts and ParseInto run at
// compile time in core/gguf/gguf_static_tests.cpp. The runtime entry point
// Parse() (gguf.cpp) only adds memory from an Allocator.
//
// What it leaves to others: reading tensor data (loader), meaning of keys
// (config, docs/ARCHITECTURE.md section 4.1).
//
// Extending: a new metadata value type is a ValueType entry plus a case in
// ScalarBytes and the Read* accessors; a new reader rule is a Status (append
// it before kCount and to kStatusNames) and one check in ParseInto, with a
// test in tests/test_gguf.py.

#pragma once

#include <stdint.h>

#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/ggml_types.h"
#include "quants/codec.h"

namespace odana::gguf {

// Format constants (spec and llama.cpp gguf.h / gguf.cpp).
inline constexpr uint8_t kMagic[4] = {'G', 'G', 'U', 'F'};
inline constexpr uint32_t kOldestVersion = 2;  // v1 is no longer supported
inline constexpr uint32_t kNewestVersion = 3;
inline constexpr uint32_t kVersionLowMask = 0xFFFF;  // 0 => byte-swapped file
inline constexpr uint32_t kDefaultAlignment = 32;
inline constexpr uint64_t kMaxStringBytes = 1ull
                                            << 30;  // GGUF_MAX_STRING_LENGTH
inline constexpr uint64_t kMaxArrayElements = 1ull
                                              << 30;  // GGUF_MAX_ARRAY_ELEMENTS
inline constexpr uint32_t kMaxDims = 4;               // GGML_MAX_DIMS
inline constexpr uint64_t kMaxTensorNameBytes =
    63;  // GGML_MAX_NAME 64 incl. NUL
inline constexpr uint64_t kHeaderBytes =
    4 + 4 + 8 + 8;  // magic, version, counts
// Smallest possible KV pair: key length, 1 key byte, type, 1 value byte.
inline constexpr uint64_t kMinKvBytes = 8 + 1 + 4 + 1;
// Smallest possible tensor info: name length, n_dims, type, offset.
inline constexpr uint64_t kMinTensorBytes = 8 + 4 + 4 + 8;
inline constexpr uint64_t kMaxEntries =
    0xFFFFFFFEull;  // indices fit uint32 slots
inline constexpr uint64_t kInt64Max = 0x7FFFFFFFFFFFFFFFull;
inline constexpr Str kAlignmentKey = "general.alignment"_str;

enum class Status : int32_t {
  kOk,
  kNeedMore,   // the bytes end early; File::need says how many
  kTruncated,  // the header claims more bytes than the file has
  kBadMagic,
  kBadVersion,          // version 0
  kWrongEndianness,     // big-endian (byte-swapped) file
  kUnsupportedVersion,  // version 1 or newer than 3
  kBadCount,            // tensor or KV count negative or beyond our indices
  kStringTooLong,
  kArrayTooLong,
  kEmptyKey,
  kNulInKey,
  kDuplicateKey,
  kBadValueType,
  kNestedArray,       // array of arrays (llama.cpp rejects them)
  kBadAlignmentType,  // general.alignment not uint32
  kBadAlignment,      // general.alignment not a power of two
  kNulInTensorName,
  kTensorNameTooLong,
  kDuplicateTensorName,
  kTooManyDims,
  kNegativeDim,
  kElementCountOverflow,
  kBadTensorType,        // unknown or removed ggml type
  kRowNotBlockMultiple,  // ne[0] not a multiple of the type's block size
  kTensorTooLarge,
  kBadTensorOffset,  // tensors not packed in order at aligned offsets
  kDataTruncated,    // tensor data ends after the file does
  kOutOfMemory,
  kCount,
};

inline constexpr const char* kStatusNames[] = {
    "kOk",
    "kNeedMore",
    "kTruncated",
    "kBadMagic",
    "kBadVersion",
    "kWrongEndianness",
    "kUnsupportedVersion",
    "kBadCount",
    "kStringTooLong",
    "kArrayTooLong",
    "kEmptyKey",
    "kNulInKey",
    "kDuplicateKey",
    "kBadValueType",
    "kNestedArray",
    "kBadAlignmentType",
    "kBadAlignment",
    "kNulInTensorName",
    "kTensorNameTooLong",
    "kDuplicateTensorName",
    "kTooManyDims",
    "kNegativeDim",
    "kElementCountOverflow",
    "kBadTensorType",
    "kRowNotBlockMultiple",
    "kTensorTooLarge",
    "kBadTensorOffset",
    "kDataTruncated",
    "kOutOfMemory",
};
static_assert(sizeof(kStatusNames) / sizeof(kStatusNames[0]) ==
              uint64_t(Status::kCount));

/// Name of a status ("kOk", ...), or "unknown".
constexpr const char* StatusName(Status status) {
  const auto index = uint64_t(status);
  return index < uint64_t(Status::kCount) ? kStatusNames[index] : "unknown";
}

/// gguf_metadata_value_type.
enum class ValueType : uint32_t {
  kU8,
  kI8,
  kU16,
  kI16,
  kU32,
  kI32,
  kF32,
  kBool,
  kString,
  kArray,
  kU64,
  kI64,
  kF64,
  kCount,
};

/// Bytes of one scalar value; 0 for strings and arrays (variable size).
constexpr uint64_t ScalarBytes(ValueType type) {
  switch (type) {
    case ValueType::kU8:
    case ValueType::kI8:
    case ValueType::kBool:
      return 1;
    case ValueType::kU16:
    case ValueType::kI16:
      return 2;
    case ValueType::kU32:
    case ValueType::kI32:
    case ValueType::kF32:
      return 4;
    case ValueType::kU64:
    case ValueType::kI64:
    case ValueType::kF64:
      return 8;
    default:
      return 0;
  }
}

/// One KV pair. Scalars and strings: value_offset is where the value starts
/// (a string's length prefix), element_type == type, count == 1. Arrays:
/// value_offset is the first element, element_type and count describe them.
struct Kv {
  uint64_t key_offset;
  uint64_t key_size;
  ValueType type;
  ValueType element_type;
  uint64_t count;
  uint64_t value_offset;
};

/// One tensor info (see the file comment for dims and offset).
struct TensorInfo {
  uint64_t name_offset;
  uint64_t name_size;
  uint32_t n_dims;
  uint32_t type;  // ggml type id (TraitsOf)
  int64_t dims[kMaxDims];
  uint64_t offset;
  uint64_t nbytes;
  uint64_t info_offset;  // where this tensor info starts in the file
  // Null for tensors read from the file. A model's layout rewrite (e.g.
  // models/qwen35_layout) sets it for tensors it synthesizes: their name is
  // then alias[0 .. name_size), not file bytes at name_offset.
  const uint8_t* alias;
};

static_assert(__is_trivially_copyable(Kv) && __is_trivially_constructible(Kv));
static_assert(__is_trivially_copyable(TensorInfo) &&
              __is_trivially_constructible(TensorInfo));

/// A parsed file (see the file comment).
struct File {
  Bytes bytes;
  uint32_t version = 0;
  uint32_t alignment = kDefaultAlignment;
  Span<Kv> kvs;
  Span<TensorInfo> tensors;
  uint64_t header_size = 0;
  uint64_t data_offset = 0;
  uint64_t data_size = 0;
  uint64_t need = 0;          // with kNeedMore: bytes to supply next time
  int64_t error_index = -1;   // KV or tensor index of an error, -1 if none
  uint64_t error_offset = 0;  // file offset of the failing item
};

/// Header fields known after the first 24 bytes.
struct Counts {
  Status status = Status::kOk;
  uint32_t version = 0;
  uint64_t n_tensors = 0;
  uint64_t n_kv = 0;
  uint64_t need = 0;
};

/// Slots of the duplicate-name table for n names: a power of two >= 2n.
constexpr uint64_t HashSlotCount(uint64_t n) {
  uint64_t slots = 2;
  while (slots < 2 * n) slots *= 2;
  return slots;
}

namespace detail {

/// Reads little-endian fields from a file prefix, tracking why it stopped.
struct Cursor {
  Bytes bytes;
  uint64_t file_size = 0;  // >= bytes.size
  uint64_t pos = 0;        // <= bytes.size
  Status status = Status::kOk;
  uint64_t need = 0;

  /// True when n bytes follow pos. Otherwise records kTruncated (the file is
  /// too short) or kNeedMore (they are in the file, not yet in bytes).
  constexpr bool Has(uint64_t n) {
    if (n <= bytes.size - pos) return true;
    if (n > file_size - pos) return Fail(Status::kTruncated);
    status = Status::kNeedMore;
    need = pos + n;
    return false;
  }

  constexpr bool Fail(Status why) {
    status = why;
    return false;
  }

  template <UnsignedInteger T>
  constexpr bool Read(T* out) {
    if (!Has(sizeof(T))) return false;
    *out = LoadLe<T>(bytes.data + pos);
    pos += sizeof(T);
    return true;
  }

  constexpr bool Skip(uint64_t n) {
    if (!Has(n)) return false;
    pos += n;
    return true;
  }

  /// A GGUF string: sets its byte offset and size, moves past it.
  constexpr bool ReadString(uint64_t* offset, uint64_t* size) {
    uint64_t length = 0;
    if (!Read(&length)) return false;
    if (length > kMaxStringBytes) return Fail(Status::kStringTooLong);
    if (!Has(length)) return false;
    *offset = pos;
    *size = length;
    pos += length;
    return true;
  }
};

/// True when any of n bytes at p is NUL.
constexpr bool HasNul(const uint8_t* p, uint64_t n) {
  for (uint64_t i = 0; i < n; ++i) {
    if (p[i] == 0) return true;
  }
  return false;
}

/// Open-addressing set of names (stored as entry index + 1; 0 = empty).
struct NameSet {
  Span<uint32_t> slots;  // size is a power of two

  constexpr void Clear() {
    for (uint32_t& slot : slots) slot = 0;
  }

  /// Adds entry `index`; false when same_name(other index) finds a duplicate.
  template <class SameName>
  constexpr bool Insert(uint64_t hash, uint64_t index, SameName same_name) {
    const uint64_t mask = slots.size - 1;
    for (uint64_t i = hash & mask;; i = (i + 1) & mask) {
      if (slots[i] == 0) {
        slots[i] = uint32_t(index + 1);
        return true;
      }
      if (same_name(uint64_t(slots[i] - 1))) return false;
    }
  }
};

/// Reads a KV pair's type and value (after its key).
constexpr bool ReadValue(Cursor& c, Kv* kv) {
  uint32_t raw_type = 0;
  if (!c.Read(&raw_type)) return false;
  if (raw_type >= uint32_t(ValueType::kCount)) {
    return c.Fail(Status::kBadValueType);
  }
  kv->type = ValueType(raw_type);
  kv->element_type = kv->type;
  kv->count = 1;
  if (kv->type == ValueType::kArray) {
    uint32_t raw_element = 0;
    if (!c.Read(&raw_element) || !c.Read(&kv->count)) return false;
    if (raw_element >= uint32_t(ValueType::kCount)) {
      return c.Fail(Status::kBadValueType);
    }
    if (raw_element == uint32_t(ValueType::kArray)) {
      return c.Fail(Status::kNestedArray);
    }
    if (kv->count > kMaxArrayElements) return c.Fail(Status::kArrayTooLong);
    kv->element_type = ValueType(raw_element);
  }
  kv->value_offset = c.pos;
  if (kv->element_type != ValueType::kString) {
    return c.Skip(kv->count * ScalarBytes(kv->element_type));
  }
  for (uint64_t i = 0; i < kv->count; ++i) {
    uint64_t offset = 0;
    uint64_t size = 0;
    if (!c.ReadString(&offset, &size)) return false;
  }
  return true;
}

/// Reads a tensor's dims (ne, padded with 1) and checks their product fits
/// int64, as llama.cpp does.
constexpr bool ReadDims(Cursor& c, TensorInfo* t) {
  if (!c.Read(&t->n_dims)) return false;
  if (t->n_dims > kMaxDims) return c.Fail(Status::kTooManyDims);
  for (uint32_t j = 0; j < kMaxDims; ++j) {
    t->dims[j] = 1;
    if (j >= t->n_dims) continue;
    uint64_t raw = 0;
    if (!c.Read(&raw)) return false;
    if (raw > kInt64Max) return c.Fail(Status::kNegativeDim);
    t->dims[j] = int64_t(raw);
  }
  uint64_t elements = uint64_t(t->dims[0]);
  for (uint32_t j = 1; j < kMaxDims; ++j) {
    if (!CheckedMul(elements, uint64_t(t->dims[j]), &elements) ||
        elements > kInt64Max) {
      return c.Fail(Status::kElementCountOverflow);
    }
  }
  return true;
}

/// Reads a tensor's ggml type and offset; computes its size in bytes.
constexpr bool ReadTypeAndOffset(Cursor& c, TensorInfo* t) {
  if (!c.Read(&t->type)) return false;
  uint64_t block_size = 0;
  uint64_t type_size = 0;
  if (t->type >= 1000u) {
    const quants::CodecTraits* ext = quants::CodecTraitsOf(t->type);
    if (ext == nullptr || ext->block_values <= 0 || ext->block_bytes <= 0) {
      return c.Fail(Status::kBadTensorType);
    }
    block_size = uint64_t(ext->block_values);
    type_size = uint64_t(ext->block_bytes);
  } else {
    const GgmlTypeTraits* traits = TraitsOf(t->type);
    if (traits == nullptr || traits->block_size == 0) {
      return c.Fail(Status::kBadTensorType);
    }
    block_size = traits->block_size;
    type_size = traits->type_size;
  }
  if (uint64_t(t->dims[0]) % block_size != 0) {
    return c.Fail(Status::kRowNotBlockMultiple);
  }
  const uint64_t elements =
      uint64_t(t->dims[0]) * t->dims[1] * t->dims[2] * t->dims[3];
  const uint64_t blocks = elements / block_size;
  if (!CheckedMul(blocks, type_size, &t->nbytes)) {
    return c.Fail(Status::kTensorTooLarge);
  }
  return c.Read(&t->offset);
}

/// Records where a failure happened and returns its status.
constexpr Status Fail(const Cursor& c, File* file, int64_t index,
                      uint64_t offset) {
  file->need = c.need;
  file->error_index = index;
  file->error_offset = offset;
  return c.status;
}

/// Same as Fail, for a check that does not come from the cursor.
constexpr Status Reject(Status why, File* file, int64_t index,
                        uint64_t offset) {
  file->error_index = index;
  file->error_offset = offset;
  return why;
}

/// Index of the KV pair with this key, or -1.
constexpr int64_t FindKeyIndex(Bytes bytes, Span<Kv> kvs, Str key) {
  for (uint64_t i = 0; i < kvs.size; ++i) {
    if (BytesEqual(bytes.data + kvs[i].key_offset, kvs[i].key_size, key)) {
      return int64_t(i);
    }
  }
  return -1;
}

}  // namespace detail

/// Version and counts from the first 24 bytes (see Counts). Also rejects
/// counts the file cannot hold, before anything is allocated for them.
constexpr Counts ReadCounts(Bytes bytes, uint64_t file_size) {
  detail::Cursor c{bytes, file_size < bytes.size ? bytes.size : file_size};
  Counts out;
  const auto stop = [&](Status why) {
    out.status = why;
    out.need = c.need;
    return out;
  };
  if (!c.Has(sizeof(kMagic))) return stop(c.status);
  if (!BytesEqual(bytes.data, kMagic, sizeof(kMagic))) {
    return stop(Status::kBadMagic);
  }
  c.pos = sizeof(kMagic);
  if (!c.Read(&out.version)) return stop(c.status);
  if (out.version == 0) return stop(Status::kBadVersion);
  if ((out.version & kVersionLowMask) == 0) {
    return stop(Status::kWrongEndianness);
  }
  if (out.version < kOldestVersion || out.version > kNewestVersion) {
    return stop(Status::kUnsupportedVersion);
  }
  if (!c.Read(&out.n_tensors)) return stop(c.status);
  if (out.n_tensors > kInt64Max) return stop(Status::kBadCount);
  if (!c.Read(&out.n_kv)) return stop(c.status);
  if (out.n_kv > kInt64Max) return stop(Status::kBadCount);
  uint64_t room = c.file_size - kHeaderBytes;
  if (out.n_kv > room / kMinKvBytes) return stop(Status::kTruncated);
  room -= out.n_kv * kMinKvBytes;
  if (out.n_tensors > room / kMinTensorBytes) return stop(Status::kTruncated);
  if (out.n_kv > kMaxEntries || out.n_tensors > kMaxEntries) {
    return stop(Status::kBadCount);
  }
  return out;
}

/// Parses into caller-provided storage: kvs and tensors at least as long as
/// ReadCounts says, slots of HashSlotCount(max(n_kv, n_tensors)) entries.
/// Returns kOk with *file filled in, or the first problem found (see Status;
/// File::need, error_index and error_offset say more).
constexpr Status ParseInto(Bytes bytes, uint64_t file_size, Span<Kv> kvs,
                           Span<TensorInfo> tensors, Span<uint32_t> slots,
                           File* file) {
  *file = File{};
  file->bytes = bytes;
  if (file_size < bytes.size) file_size = bytes.size;
  const Counts counts = ReadCounts(bytes, file_size);
  file->version = counts.version;
  if (counts.status != Status::kOk) {
    file->need = counts.need;
    return counts.status;
  }
  const uint64_t most =
      counts.n_kv > counts.n_tensors ? counts.n_kv : counts.n_tensors;
  if (kvs.size < counts.n_kv || tensors.size < counts.n_tensors ||
      slots.size < HashSlotCount(most)) {
    return Status::kOutOfMemory;
  }
  file->kvs = {kvs.data, counts.n_kv};
  file->tensors = {tensors.data, counts.n_tensors};
  detail::Cursor c{bytes, file_size, kHeaderBytes};
  detail::NameSet names{slots};

  // KV pairs: key rules, then the value.
  names.Clear();
  for (uint64_t i = 0; i < counts.n_kv; ++i) {
    const uint64_t start = c.pos;
    Kv& kv = kvs[i];
    if (!c.ReadString(&kv.key_offset, &kv.key_size)) {
      return detail::Fail(c, file, int64_t(i), start);
    }
    const uint8_t* key = bytes.data + kv.key_offset;
    if (kv.key_size == 0) {
      return detail::Reject(Status::kEmptyKey, file, int64_t(i), start);
    }
    if (detail::HasNul(key, kv.key_size)) {
      return detail::Reject(Status::kNulInKey, file, int64_t(i), start);
    }
    const auto same_key = [&](uint64_t other) {
      return kvs[other].key_size == kv.key_size &&
             BytesEqual(bytes.data + kvs[other].key_offset, key, kv.key_size);
    };
    if (!names.Insert(Fnv1a(key, kv.key_size), i, same_key)) {
      return detail::Reject(Status::kDuplicateKey, file, int64_t(i), start);
    }
    if (!detail::ReadValue(c, &kv)) {
      return detail::Fail(c, file, int64_t(i), start);
    }
  }

  // general.alignment, if present: uint32, power of two.
  const int64_t align_index =
      detail::FindKeyIndex(bytes, file->kvs, kAlignmentKey);
  if (align_index >= 0) {
    const Kv& kv = kvs[uint64_t(align_index)];
    if (kv.type != ValueType::kU32) {
      return detail::Reject(Status::kBadAlignmentType, file, align_index,
                            kv.key_offset);
    }
    file->alignment = LoadLe<uint32_t>(bytes.data + kv.value_offset);
    if (!IsPowerOfTwo(file->alignment)) {
      return detail::Reject(Status::kBadAlignment, file, align_index,
                            kv.key_offset);
    }
  }

  // Tensor infos: name rules, dims, type, offset.
  names.Clear();
  for (uint64_t i = 0; i < counts.n_tensors; ++i) {
    const uint64_t start = c.pos;
    TensorInfo& t = tensors[i];
    t.info_offset = start;
    t.alias = nullptr;
    if (!c.ReadString(&t.name_offset, &t.name_size)) {
      return detail::Fail(c, file, int64_t(i), start);
    }
    const uint8_t* name = bytes.data + t.name_offset;
    if (detail::HasNul(name, t.name_size)) {
      return detail::Reject(Status::kNulInTensorName, file, int64_t(i), start);
    }
    if (t.name_size > kMaxTensorNameBytes) {
      return detail::Reject(Status::kTensorNameTooLong, file, int64_t(i),
                            start);
    }
    const auto same_name = [&](uint64_t other) {
      return tensors[other].name_size == t.name_size &&
             BytesEqual(bytes.data + tensors[other].name_offset, name,
                        t.name_size);
    };
    if (!names.Insert(Fnv1a(name, t.name_size), i, same_name)) {
      return detail::Reject(Status::kDuplicateTensorName, file, int64_t(i),
                            start);
    }
    if (!detail::ReadDims(c, &t) || !detail::ReadTypeAndOffset(c, &t)) {
      return detail::Fail(c, file, int64_t(i), start);
    }
  }
  file->header_size = c.pos;
  file->data_offset =
      counts.n_tensors > 0 ? AlignUp(c.pos, file->alignment) : c.pos;

  // Tensors must be packed in file order, each padded to the alignment.
  uint64_t expected = 0;
  for (uint64_t i = 0; i < counts.n_tensors; ++i) {
    const TensorInfo& t = tensors[i];
    if (t.offset != expected) {
      return detail::Reject(Status::kBadTensorOffset, file, int64_t(i),
                            t.info_offset);
    }
    if (t.nbytes > UINT64_MAX - (file->alignment - 1) ||
        AlignUp(t.nbytes, file->alignment) > UINT64_MAX - expected) {
      return detail::Reject(Status::kTensorTooLarge, file, int64_t(i),
                            t.info_offset);
    }
    file->data_size = t.offset + t.nbytes;
    expected += AlignUp(t.nbytes, file->alignment);
  }
  if (file->data_offset > file_size ||
      file->data_size > file_size - file->data_offset) {
    return detail::Reject(Status::kDataTruncated, file, -1, file->data_offset);
  }
  return Status::kOk;
}

/// Runtime entry point: allocates the arrays ParseInto needs from allocator
/// (gguf.cpp).
Status Parse(Bytes bytes, uint64_t file_size, Allocator& allocator, File* file);

// Value access. Each returns false when the value has another type.

/// The KV pair with this key, or nullptr.
constexpr const Kv* FindKey(const File& file, Str key) {
  const int64_t index = detail::FindKeyIndex(file.bytes, file.kvs, key);
  return index < 0 ? nullptr : &file.kvs[uint64_t(index)];
}

/// Unsigned integer of type `type` at offset, widened to 64 bits.
constexpr bool ReadUint(Bytes bytes, ValueType type, uint64_t offset,
                        uint64_t* out) {
  const uint8_t* p = bytes.data + offset;
  switch (type) {
    case ValueType::kU8:
      *out = p[0];
      return true;
    case ValueType::kU16:
      *out = LoadLe<uint16_t>(p);
      return true;
    case ValueType::kU32:
      *out = LoadLe<uint32_t>(p);
      return true;
    case ValueType::kU64:
      *out = LoadLe<uint64_t>(p);
      return true;
    default:
      return false;
  }
}

/// Signed integer of type `type` at offset, widened to 64 bits.
constexpr bool ReadInt(Bytes bytes, ValueType type, uint64_t offset,
                       int64_t* out) {
  const uint8_t* p = bytes.data + offset;
  switch (type) {
    case ValueType::kI8:
      *out = int8_t(p[0]);
      return true;
    case ValueType::kI16:
      *out = int16_t(LoadLe<uint16_t>(p));
      return true;
    case ValueType::kI32:
      *out = int32_t(LoadLe<uint32_t>(p));
      return true;
    case ValueType::kI64:
      *out = int64_t(LoadLe<uint64_t>(p));
      return true;
    default:
      return false;
  }
}

/// Float of type `type` at offset (f32 widened to double).
constexpr bool ReadFloat(Bytes bytes, ValueType type, uint64_t offset,
                         double* out) {
  const uint8_t* p = bytes.data + offset;
  if (type == ValueType::kF32) {
    *out = BitCast<float>(LoadLe<uint32_t>(p));
    return true;
  }
  if (type == ValueType::kF64) {
    *out = BitCast<double>(LoadLe<uint64_t>(p));
    return true;
  }
  return false;
}

/// Bool at offset: any nonzero byte is true (as llama.cpp reads it).
constexpr bool ReadBool(Bytes bytes, ValueType type, uint64_t offset,
                        bool* out) {
  if (type != ValueType::kBool) return false;
  *out = bytes.data[offset] != 0;
  return true;
}

/// String whose length prefix is at offset: sets the text's offset and size.
constexpr bool ReadString(Bytes bytes, ValueType type, uint64_t offset,
                          uint64_t* text_offset, uint64_t* size) {
  if (type != ValueType::kString) return false;
  *size = LoadLe<uint64_t>(bytes.data + offset);
  *text_offset = offset + 8;
  return true;
}

/// Offset of element i of a fixed-size array (not strings).
constexpr uint64_t ElementOffset(const Kv& kv, uint64_t i) {
  return kv.value_offset + i * ScalarBytes(kv.element_type);
}

/// Offset just past the string whose length prefix is at offset (walks
/// string arrays element by element).
constexpr uint64_t NextStringOffset(Bytes bytes, uint64_t offset) {
  return offset + 8 + LoadLe<uint64_t>(bytes.data + offset);
}

}  // namespace odana::gguf
