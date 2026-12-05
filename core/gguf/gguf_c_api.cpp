// C API of the GGUF reader, the same in the WASM and native builds (JS glue,
// tests through ctypes, later the local server).
//
// State: one parsed file at a time (the last odana_gguf_parse). Memory comes
// from Heap(); odana_reset() frees it, including what odana_alloc() gave out.
// Units: 64-bit sizes and offsets cross the API as doubles (exact below 2^53;
// JS numbers), offsets relative to the parsed buffer. Indices are int32.
// Functions that write text, `(..., out, capacity) -> needed`, return the
// bytes needed and write only when capacity is enough; call again with a
// larger buffer.
//
// Canonical value dump (odana_gguf_dump_kv), shared with tests/gguf_oracle.py:
//   scalar "<type>:<decimal>;" (floats as IEEE bit patterns, bool 0/1),
//   string "8:<len>:<bytes>;", array "9:<subtype>,<count>[<elements>];".
// odana_gguf_dump_all writes the header, every KV pair and every tensor info,
// one per line, for whole-file comparisons between builds.
//
// What it leaves to others: the parsing itself (gguf.h).
//
// Extending: new accessors follow the same shapes (index in, number out; text
// through out/capacity).

#include "gguf/gguf_c_api.h"

#include "base/export.h"
#include "base/heap.h"
#include "gguf/gguf.h"

namespace odana::gguf {
namespace {

constexpr uint64_t kHeapAlignment = 16;  // matches the kernels' v128 loads

File g_file;
Status g_status = Status::kNeedMore;

/// Counts and writes bytes into a caller buffer (see the file comment).
class Writer {
 public:
  Writer(uint8_t* out, uint64_t capacity) : out_(out), capacity_(capacity) {}

  void Byte(uint8_t value) {
    if (size_ < capacity_) out_[size_] = value;
    ++size_;
  }
  void Bytes(const uint8_t* data, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) Byte(data[i]);
  }
  void Text(const char* text) {
    while (*text != 0) Byte(uint8_t(*text++));
  }
  void Uint(uint64_t value) {
    char digits[20];
    int count = 0;
    do {
      digits[count++] = char('0' + value % 10);
      value /= 10;
    } while (value != 0);
    while (count > 0) Byte(uint8_t(digits[--count]));
  }
  void Int(int64_t value) {
    if (value < 0) {
      Byte('-');
      Uint(~uint64_t(value) + 1);  // also right for INT64_MIN
    } else {
      Uint(uint64_t(value));
    }
  }
  /// Bytes needed (written when <= capacity).
  double Needed() const { return double(size_); }

 private:
  uint8_t* out_;
  uint64_t capacity_;
  uint64_t size_ = 0;
};

/// A non-negative double as uint64 (clamped; inputs come from JS or ctypes).
uint64_t ToU64(double value) {
  if (!(value > 0)) return 0;
  if (value >= 18446744073709551615.0) return UINT64_MAX;
  return uint64_t(value);
}

bool Parsed() { return g_status == Status::kOk; }

bool ValidKv(int32_t i) {
  return Parsed() && i >= 0 && uint64_t(i) < g_file.kvs.size;
}

bool ValidTensor(int32_t i) {
  return Parsed() && i >= 0 && uint64_t(i) < g_file.tensors.size;
}

/// One scalar or string element at offset in canonical form; returns the
/// offset after it.
uint64_t DumpElement(Writer& w, ValueType type, uint64_t offset) {
  const Bytes bytes = g_file.bytes;
  w.Uint(uint64_t(type));
  w.Byte(':');
  uint64_t unsigned_value = 0;
  int64_t signed_value = 0;
  bool flag = false;
  if (type == ValueType::kString) {
    uint64_t text = 0;
    uint64_t size = 0;
    ReadString(bytes, type, offset, &text, &size);
    w.Uint(size);
    w.Byte(':');
    w.Bytes(bytes.data + text, size);
    w.Byte(';');
    return text + size;
  }
  if (ReadUint(bytes, type, offset, &unsigned_value)) {
    w.Uint(unsigned_value);
  } else if (ReadInt(bytes, type, offset, &signed_value)) {
    w.Int(signed_value);
  } else if (ReadBool(bytes, type, offset, &flag)) {
    w.Uint(flag ? 1 : 0);
  } else if (type == ValueType::kF32) {
    w.Uint(LoadLe<uint32_t>(bytes.data + offset));  // bit pattern
  } else {
    w.Uint(LoadLe<uint64_t>(bytes.data + offset));  // f64 bit pattern
  }
  w.Byte(';');
  return offset + ScalarBytes(type);
}

/// A KV pair's value in canonical form.
void DumpValue(Writer& w, const Kv& kv) {
  if (kv.type != ValueType::kArray) {
    DumpElement(w, kv.type, kv.value_offset);
    return;
  }
  w.Text("9:");
  w.Uint(uint64_t(kv.element_type));
  w.Byte(',');
  w.Uint(kv.count);
  w.Byte('[');
  uint64_t offset = kv.value_offset;
  for (uint64_t i = 0; i < kv.count; ++i) {
    offset = DumpElement(w, kv.element_type, offset);
  }
  w.Text("];");
}

/// "<size>:<bytes>" for a key or tensor name.
void DumpName(Writer& w, uint64_t offset, uint64_t size) {
  w.Uint(size);
  w.Byte(':');
  w.Bytes(g_file.bytes.data + offset, size);
}

}  // namespace

bool IsParsed() { return Parsed(); }
const File& ParsedFile() { return g_file; }
}  // namespace odana::gguf

using odana::gguf::g_file;
using odana::gguf::g_status;
using odana::gguf::Status;
using odana::gguf::ToU64;
using odana::gguf::Writer;

ODANA_EXPORT(odana_alloc) uint8_t* odana_alloc(uint32_t bytes) {
  return static_cast<uint8_t*>(
      odana::Heap().Allocate(bytes, odana::gguf::kHeapAlignment));
}

/// Frees all heap memory and forgets the parsed file.
ODANA_EXPORT(odana_reset) void odana_reset() {
  odana::ResetHeap();
  g_file = odana::gguf::File{};
  g_status = Status::kNeedMore;
}

/// Parses `size` bytes at `bytes`, the start of a `file_size`-byte file.
ODANA_EXPORT(odana_gguf_parse)
int32_t odana_gguf_parse(const uint8_t* bytes, double size, double file_size) {
  g_status = odana::gguf::Parse({bytes, ToU64(size)}, ToU64(file_size),
                                odana::Heap(), &g_file);
  return int32_t(g_status);
}

ODANA_EXPORT(odana_gguf_status_name)
double odana_gguf_status_name(int32_t code, uint8_t* out, double capacity) {
  Writer w(out, ToU64(capacity));
  w.Text(odana::gguf::StatusName(Status(code)));
  return w.Needed();
}

ODANA_EXPORT(odana_gguf_need) double odana_gguf_need() {
  return double(g_file.need);
}

ODANA_EXPORT(odana_gguf_error_index) int32_t odana_gguf_error_index() {
  return int32_t(g_file.error_index);
}

ODANA_EXPORT(odana_gguf_error_offset) double odana_gguf_error_offset() {
  return double(g_file.error_offset);
}

ODANA_EXPORT(odana_gguf_version) uint32_t odana_gguf_version() {
  return g_file.version;
}

ODANA_EXPORT(odana_gguf_alignment) uint32_t odana_gguf_alignment() {
  return g_file.alignment;
}

ODANA_EXPORT(odana_gguf_kv_count) double odana_gguf_kv_count() {
  return odana::gguf::Parsed() ? double(g_file.kvs.size) : 0;
}

ODANA_EXPORT(odana_gguf_tensor_count) double odana_gguf_tensor_count() {
  return odana::gguf::Parsed() ? double(g_file.tensors.size) : 0;
}

ODANA_EXPORT(odana_gguf_header_size) double odana_gguf_header_size() {
  return double(g_file.header_size);
}

ODANA_EXPORT(odana_gguf_data_offset) double odana_gguf_data_offset() {
  return double(g_file.data_offset);
}

ODANA_EXPORT(odana_gguf_data_size) double odana_gguf_data_size() {
  return double(g_file.data_size);
}

ODANA_EXPORT(odana_gguf_kv_key_offset)
double odana_gguf_kv_key_offset(int32_t i) {
  return odana::gguf::ValidKv(i) ? double(g_file.kvs[i].key_offset) : -1;
}

ODANA_EXPORT(odana_gguf_kv_key_size) double odana_gguf_kv_key_size(int32_t i) {
  return odana::gguf::ValidKv(i) ? double(g_file.kvs[i].key_size) : -1;
}

ODANA_EXPORT(odana_gguf_kv_type) uint32_t odana_gguf_kv_type(int32_t i) {
  return odana::gguf::ValidKv(i) ? uint32_t(g_file.kvs[i].type) : UINT32_MAX;
}

ODANA_EXPORT(odana_gguf_dump_kv)
double odana_gguf_dump_kv(int32_t i, uint8_t* out, double capacity) {
  Writer w(out, ToU64(capacity));
  if (odana::gguf::ValidKv(i)) odana::gguf::DumpValue(w, g_file.kvs[i]);
  return w.Needed();
}

ODANA_EXPORT(odana_gguf_tensor_name_offset)
double odana_gguf_tensor_name_offset(int32_t i) {
  return odana::gguf::ValidTensor(i) ? double(g_file.tensors[i].name_offset)
                                     : -1;
}

ODANA_EXPORT(odana_gguf_tensor_name_size)
double odana_gguf_tensor_name_size(int32_t i) {
  return odana::gguf::ValidTensor(i) ? double(g_file.tensors[i].name_size) : -1;
}

ODANA_EXPORT(odana_gguf_tensor_n_dims)
uint32_t odana_gguf_tensor_n_dims(int32_t i) {
  return odana::gguf::ValidTensor(i) ? g_file.tensors[i].n_dims : 0;
}

ODANA_EXPORT(odana_gguf_tensor_dim)
double odana_gguf_tensor_dim(int32_t i, int32_t d) {
  if (!odana::gguf::ValidTensor(i) || d < 0 ||
      uint32_t(d) >= odana::gguf::kMaxDims) {
    return -1;
  }
  return double(g_file.tensors[i].dims[d]);
}

ODANA_EXPORT(odana_gguf_tensor_type)
uint32_t odana_gguf_tensor_type(int32_t i) {
  return odana::gguf::ValidTensor(i) ? g_file.tensors[i].type : UINT32_MAX;
}

ODANA_EXPORT(odana_gguf_tensor_offset)
double odana_gguf_tensor_offset(int32_t i) {
  return odana::gguf::ValidTensor(i) ? double(g_file.tensors[i].offset) : -1;
}

ODANA_EXPORT(odana_gguf_tensor_size) double odana_gguf_tensor_size(int32_t i) {
  return odana::gguf::ValidTensor(i) ? double(g_file.tensors[i].nbytes) : -1;
}

/// Header, KV pairs and tensor infos as text (see the file comment).
ODANA_EXPORT(odana_gguf_dump_all)
double odana_gguf_dump_all(uint8_t* out, double capacity) {
  using odana::gguf::DumpName;
  Writer w(out, ToU64(capacity));
  w.Text("status ");
  w.Text(odana::gguf::StatusName(g_status));
  w.Text("\nversion ");
  w.Uint(g_file.version);
  w.Text(" alignment ");
  w.Uint(g_file.alignment);
  w.Text(" data_offset ");
  w.Uint(g_file.data_offset);
  w.Text(" data_size ");
  w.Uint(g_file.data_size);
  w.Byte('\n');
  if (!odana::gguf::Parsed()) return w.Needed();
  for (const odana::gguf::Kv& kv : g_file.kvs) {
    w.Text("K ");
    DumpName(w, kv.key_offset, kv.key_size);
    w.Byte(' ');
    odana::gguf::DumpValue(w, kv);
    w.Byte('\n');
  }
  for (const odana::gguf::TensorInfo& t : g_file.tensors) {
    w.Text("T ");
    DumpName(w, t.name_offset, t.name_size);
    w.Byte(' ');
    w.Uint(t.type);
    for (uint32_t d = 0; d < t.n_dims; ++d) {
      w.Byte(d == 0 ? ' ' : ',');
      w.Int(t.dims[d]);
    }
    w.Byte(' ');
    w.Uint(t.offset);
    w.Byte(' ');
    w.Uint(t.nbytes);
    w.Byte('\n');
  }
  return w.Needed();
}

ODANA_EXPORT(odana_ggml_type_count) uint32_t odana_ggml_type_count() {
  return odana::gguf::kGgmlTypeCount;
}

ODANA_EXPORT(odana_ggml_block_size)
uint32_t odana_ggml_block_size(uint32_t type) {
  const auto* traits = odana::gguf::TraitsOf(type);
  return traits != nullptr ? traits->block_size : 0;
}

ODANA_EXPORT(odana_ggml_type_size)
uint32_t odana_ggml_type_size(uint32_t type) {
  const auto* traits = odana::gguf::TraitsOf(type);
  return traits != nullptr ? traits->type_size : 0;
}
