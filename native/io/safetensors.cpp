// Zero-copy safetensors reader (see safetensors.h).

#include "io/safetensors.h"

#include <cstring>
#include <string>

#include "gguf/ggml_types.h"
#include "models/gguf_lookup.h"
#include "quants/codec.h"

namespace odana::io {
namespace {

constexpr uint64_t kMaxHeaderBytes = 64ull << 20;  // 64 MiB sanity cap

}  // namespace

uint32_t SafetensorsDtypeToCodec(std::string_view dtype) {
  if (dtype == "F32") return uint32_t(gguf::GgmlType::kF32);
  if (dtype == "F16") return uint32_t(gguf::GgmlType::kF16);
  if (dtype == "BF16") return uint32_t(gguf::GgmlType::kBF16);
  if (dtype == "U8" || dtype == "I8") return quants::kCodecPupInt8;
  return UINT32_MAX;
}

std::string SafetensorsSource::AddShard(Bytes file_bytes,
                                        uint32_t shard_index) {
  if (file_bytes.size < 8) return "safetensors: truncated file (< 8 bytes)";
  const uint64_t header_len = LoadLe<uint64_t>(file_bytes.data);
  if (header_len == 0 || header_len > kMaxHeaderBytes ||
      8 + header_len > file_bytes.size) {
    return "safetensors: invalid header length";
  }
  const std::string_view header_json(
      reinterpret_cast<const char*>(file_bytes.data + 8), size_t(header_len));
  std::string err;
  const auto root = server::json::Parse(header_json, &err);
  if (!root || !root->IsObject()) {
    return "safetensors: invalid JSON header: " + err;
  }
  const uint64_t data_offset = 8 + header_len;
  const uint64_t data_size = file_bytes.size - data_offset;
  if (shards_.size() <= shard_index) shards_.resize(shard_index + 1);
  shards_[shard_index] = SafetensorsShard{file_bytes, data_offset};

  for (const auto& [name, val] : root->members) {
    if (name == "__metadata__") continue;
    if (!val.IsObject()) return "safetensors: tensor entry is not an object";
    const auto* dtype_v = val.Find("dtype");
    const auto* shape_v = val.Find("shape");
    const auto* offs_v = val.Find("data_offsets");
    if (!dtype_v || !dtype_v->IsString() || !shape_v || !shape_v->IsArray() ||
        !offs_v || !offs_v->IsArray() || offs_v->items.size() != 2) {
      return "safetensors: malformed tensor entry '" + name + "'";
    }
    const uint32_t codec = SafetensorsDtypeToCodec(dtype_v->text);
    if (codec == UINT32_MAX) {
      return "safetensors: unsupported dtype '" + dtype_v->text + "' in '" +
             name + "'";
    }
    const uint64_t begin = uint64_t(offs_v->items[0].number);
    const uint64_t end = uint64_t(offs_v->items[1].number);
    if (end < begin || end > data_size) {
      return "safetensors: out-of-range data_offsets in '" + name + "'";
    }
    if (shape_v->items.size() > 4) {
      return "safetensors: rank > 4 in '" + name + "'";
    }
    SafetensorsEntry e{};
    e.name = name;
    e.codec_id = codec;
    e.n_dims = uint32_t(shape_v->items.size());
    // Safetensors stores row-major outer->inner; ggml dims[0] is innermost.
    for (size_t i = 0; i < shape_v->items.size(); ++i) {
      const size_t rev = shape_v->items.size() - 1 - i;
      e.dims[rev] = int64_t(shape_v->items[i].number);
    }
    e.offset = begin;
    e.nbytes = end - begin;
    e.shard_index = shard_index;
    tensors_.push_back(std::move(e));
  }
  return "";
}

std::string SafetensorsSource::LoadConfigJson(std::string_view json_text) {
  std::string err;
  auto parsed = server::json::Parse(json_text, &err);
  if (!parsed || !parsed->IsObject()) {
    return "config.json: " + err;
  }
  config_ = std::move(parsed);
  return "";
}

void SafetensorsSource::SetString(std::string key, std::string value) {
  for (auto& [k, v] : strings_) {
    if (k == key) {
      v = std::move(value);
      return;
    }
  }
  strings_.emplace_back(std::move(key), std::move(value));
}

void SafetensorsSource::SetNumber(std::string key, double value) {
  for (auto& [k, v] : numbers_) {
    if (k == key) {
      v = value;
      return;
    }
  }
  numbers_.emplace_back(std::move(key), value);
}

bool SafetensorsSource::TensorAt(uint64_t index, TensorMeta* out) const {
  if (index >= tensors_.size() || out == nullptr) return false;
  const SafetensorsEntry& e = tensors_[index];
  out->name = {e.name.data(), e.name.size()};
  out->codec_id = e.codec_id;
  for (int d = 0; d < 4; ++d) out->dims[d] = e.dims[d];
  out->n_dims = e.n_dims;
  out->nbytes = e.nbytes;
  out->offset = e.offset;
  out->shard_index = e.shard_index;
  return true;
}

bool SafetensorsSource::FindTensor(Str name, TensorMeta* out) const {
  for (uint64_t i = 0; i < tensors_.size(); ++i) {
    TensorMeta m{};
    if (TensorAt(i, &m) && models::SameText(m.name, name)) {
      if (out != nullptr) *out = m;
      return true;
    }
  }
  return false;
}

Bytes SafetensorsSource::TensorBytes(uint64_t index) const {
  if (index >= tensors_.size()) return {};
  const SafetensorsEntry& e = tensors_[index];
  if (e.shard_index >= shards_.size()) return {};
  const SafetensorsShard& s = shards_[e.shard_index];
  if (s.data_offset + e.offset + e.nbytes > s.bytes.size) return {};
  return {s.bytes.data + s.data_offset + e.offset, e.nbytes};
}

bool SafetensorsSource::GetNumber(Str key, double* out) const {
  const std::string_view sv(key.data, key.size);
  for (const auto& [k, v] : numbers_) {
    if (k == sv) {
      if (out != nullptr) *out = v;
      return true;
    }
  }
  return false;
}

bool SafetensorsSource::GetString(Str key, Str* out) const {
  const std::string_view sv(key.data, key.size);
  for (const auto& [k, v] : strings_) {
    if (k == sv) {
      if (out != nullptr) *out = {v.data(), v.size()};
      return true;
    }
  }
  return false;
}

bool SafetensorsSource::GetArrayNumber(Str key, uint64_t idx,
                                       double* out) const {
  (void)key;
  (void)idx;
  (void)out;
  return false;
}

}  // namespace odana::io
