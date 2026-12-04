// Compile-time tests of the GGUF reader: small GGUF files are built in
// constexpr code and parsed with ParseInto inside static_assert, so every
// build (WASM and native) fails to compile if a basic rule breaks. The full
// test suite is tests/test_gguf.py; these cover the core paths and give fast
// feedback without a browser or Python.
//
// Inputs: none at run time (this file emits no code). Outputs: compile errors
// on failure.
//
// Extending: a new rule gets one static_assert here when it can be shown with
// a file under kBlobCapacity bytes.

#include "gguf/gguf.h"

namespace odana::gguf {
namespace {

constexpr uint64_t kBlobCapacity = 512;  // bytes of a test file
constexpr uint64_t kRoom = 4;            // KV pairs / tensors a test may hold
constexpr uint32_t kF32 = uint32_t(GgmlType::kF32);
constexpr uint32_t kQ4_0 = uint32_t(GgmlType::kQ4_0);
constexpr uint64_t kTensorValues = 32;
constexpr uint64_t kTensorBytes = kTensorValues * 4;

/// A GGUF file under construction.
struct Blob {
  uint8_t data[kBlobCapacity] = {};
  uint64_t size = 0;

  constexpr Blob& Byte(uint8_t value) {
    data[size++] = value;
    return *this;
  }
  constexpr Blob& U32(uint32_t value) {
    for (int i = 0; i < 4; ++i) Byte(uint8_t(value >> (8 * i)));
    return *this;
  }
  constexpr Blob& U64(uint64_t value) {
    for (int i = 0; i < 8; ++i) Byte(uint8_t(value >> (8 * i)));
    return *this;
  }
  constexpr Blob& Text(Str text) {
    for (uint64_t i = 0; i < text.size; ++i) Byte(uint8_t(text.data[i]));
    return *this;
  }
  constexpr Blob& String(Str text) { return U64(text.size).Text(text); }
  constexpr Blob& Header(uint32_t version, uint64_t n_tensors, uint64_t n_kv) {
    return Text("GGUF"_str).U32(version).U64(n_tensors).U64(n_kv);
  }
  constexpr Blob& KvU32(Str key, uint32_t value) {
    return String(key).U32(uint32_t(ValueType::kU32)).U32(value);
  }
  constexpr Blob& Tensor(Str name, uint64_t ne0, uint32_t type,
                         uint64_t offset) {
    return String(name).U32(1).U64(ne0).U32(type).U64(offset);
  }
  constexpr Blob& PadTo(uint64_t alignment) {
    while (size % alignment != 0) Byte(0);
    return *this;
  }
  constexpr Bytes View() const { return {data, size}; }
};

/// Parses blob[0, prefix) of a file of blob.size + extra bytes; true when the
/// status is `expected` and check(file) holds.
template <class Check>
constexpr bool Parses(const Blob& blob, uint64_t prefix, uint64_t extra,
                      Status expected, Check check) {
  Kv kvs[kRoom] = {};
  TensorInfo tensors[kRoom] = {};
  uint32_t slots[HashSlotCount(kRoom)] = {};
  File file;
  const Status status =
      ParseInto({blob.data, prefix}, blob.size + extra, {kvs, kRoom},
                {tensors, kRoom}, {slots, HashSlotCount(kRoom)}, &file);
  return status == expected && check(file);
}

/// The whole blob parses to `expected`.
constexpr bool ParsesTo(const Blob& blob, Status expected, uint64_t extra = 0) {
  return Parses(blob, blob.size, extra, expected,
                [](const File&) { return true; });
}

/// Two KV pairs (alignment 64, a string) and one F32 tensor; data follows.
constexpr Blob SmallFile() {
  Blob blob;
  blob.Header(3, 1, 2).KvU32("general.alignment"_str, 64);
  blob.String("a.s"_str).U32(uint32_t(ValueType::kString)).String("hi"_str);
  blob.Tensor("t"_str, kTensorValues, kF32, 0);
  return blob.PadTo(64);
}

static_assert(Parses(SmallFile(), SmallFile().size, kTensorBytes, Status::kOk,
                     [](const File& file) {
                       const Kv* text = FindKey(file, "a.s"_str);
                       uint64_t offset = 0;
                       uint64_t size = 0;
                       return file.version == 3 && file.alignment == 64 &&
                              file.kvs.size == 2 && file.tensors.size == 1 &&
                              file.data_offset % 64 == 0 &&
                              file.data_size == kTensorBytes &&
                              file.tensors[0].nbytes == kTensorBytes &&
                              text != nullptr &&
                              ReadString(file.bytes, text->type,
                                         text->value_offset, &offset, &size) &&
                              size == 2 && file.bytes.data[offset] == 'h';
                     }));

/// Every prefix shorter than the tensor table asks for more, and for at
/// least one more byte than it has.
constexpr bool EveryPrefixNeedsMore() {
  const Blob blob = SmallFile();
  uint64_t header_size = 0;
  Parses(blob, blob.size, kTensorBytes, Status::kOk, [&](const File& file) {
    header_size = file.header_size;
    return true;
  });
  for (uint64_t prefix = 0; prefix < header_size; ++prefix) {
    const bool ok =
        Parses(blob, prefix, kTensorBytes, Status::kNeedMore,
               [&](const File& file) { return file.need > prefix; });
    if (!ok) return false;
  }
  return header_size > kHeaderBytes;
}
static_assert(EveryPrefixNeedsMore());

// Header rules.
static_assert(ParsesTo(Blob().Text("GGUX"_str).U32(3).U64(0).U64(0),
                       Status::kBadMagic));
static_assert(ParsesTo(Blob().Header(1, 0, 0), Status::kUnsupportedVersion));
static_assert(ParsesTo(Blob().Header(0x03000000, 0, 0),
                       Status::kWrongEndianness));
static_assert(ParsesTo(Blob().Header(3, 0, 1ull << 40), Status::kTruncated));

// KV rules.
static_assert(
    ParsesTo(Blob().Header(3, 0, 2).KvU32("a"_str, 1).KvU32("a"_str, 2),
             Status::kDuplicateKey));
static_assert(ParsesTo(Blob()
                           .Header(3, 0, 1)
                           .String("a"_str)
                           .U32(uint32_t(ValueType::kArray))
                           .U32(uint32_t(ValueType::kArray))
                           .U64(0),
                       Status::kNestedArray));
static_assert(ParsesTo(Blob().Header(3, 0, 1).KvU32("general.alignment"_str,
                                                    48),
                       Status::kBadAlignment));

// Tensor rules.
static_assert(ParsesTo(Blob().Header(3, 1, 0).Tensor("t"_str, 32, 44, 0),
                       Status::kBadTensorType));
static_assert(ParsesTo(Blob().Header(3, 1, 0).Tensor("t"_str, 16, kQ4_0, 0),
                       Status::kRowNotBlockMultiple));
static_assert(ParsesTo(Blob()
                           .Header(3, 2, 0)
                           .Tensor("t"_str, kTensorValues, kF32, 0)
                           .Tensor("u"_str, kTensorValues, kF32,
                                   2 * kTensorBytes)
                           .PadTo(32),
                       Status::kBadTensorOffset, 4 * kTensorBytes));
static_assert(ParsesTo(
    Blob().Header(3, 1, 0).Tensor("t"_str, kTensorValues, kF32, 0).PadTo(32),
    Status::kDataTruncated));

// Value readers.
constexpr uint8_t kValues[] = {0x80, 0x00, 0x00, 0xC0, 0x3F, 0x02};
constexpr Bytes kValueBytes = {kValues, sizeof(kValues)};
constexpr bool ValueReadersWork() {
  int64_t i8 = 0;
  double f32 = 0;
  bool flag = false;
  uint64_t u16 = 0;
  return ReadInt(kValueBytes, ValueType::kI8, 0, &i8) && i8 == -128 &&
         ReadFloat(kValueBytes, ValueType::kF32, 1, &f32) && f32 == 1.5 &&
         ReadBool(kValueBytes, ValueType::kBool, 5, &flag) && flag &&
         ReadUint(kValueBytes, ValueType::kU16, 0, &u16) && u16 == 0x0080 &&
         !ReadUint(kValueBytes, ValueType::kI8, 0, &u16);
}
static_assert(ValueReadersWork());

}  // namespace
}  // namespace odana::gguf
