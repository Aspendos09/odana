// Zero-copy TensorSource adapter over a parsed gguf::File (ARCHITECTURE
// 16.11). Libc-free so it builds for WASM.
//
// Inputs: a parsed gguf::File (must outlive the adapter).
// Outputs: TensorSource view reading metadata and tensor slices directly.
// Leaves to others: file mapping and split-part management (native/engine).

#pragma once

#include "gguf/gguf.h"
#include "io/tensor_source.h"
#include "models/gguf_lookup.h"

namespace odana::io {

class GgufSource final : public TensorSource {
 public:
  explicit GgufSource(const gguf::File& file) : file_(file) {}

  [[nodiscard]] uint64_t TensorCount() const override {
    return file_.tensors.size;
  }

  [[nodiscard]] bool TensorAt(uint64_t index, TensorMeta* out) const override {
    if (index >= file_.tensors.size || out == nullptr) return false;
    const gguf::TensorInfo& t = file_.tensors[index];
    const uint8_t* name_ptr =
        t.alias != nullptr ? t.alias : file_.bytes.data + t.name_offset;
    out->name = {reinterpret_cast<const char*>(name_ptr), t.name_size};
    out->codec_id = t.type;
    for (int d = 0; d < 4; ++d) out->dims[d] = t.dims[d];
    out->n_dims = t.n_dims;
    out->nbytes = t.nbytes;
    out->offset = t.offset;
    out->shard_index = 0;
    return true;
  }

  [[nodiscard]] bool FindTensor(Str name, TensorMeta* out) const override {
    for (uint64_t i = 0; i < file_.tensors.size; ++i) {
      TensorMeta m{};
      if (TensorAt(i, &m) && models::SameText(m.name, name)) {
        if (out != nullptr) *out = m;
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] Bytes TensorBytes(uint64_t index) const override {
    if (index >= file_.tensors.size) return {};
    const gguf::TensorInfo& t = file_.tensors[index];
    const uint64_t abs_off = file_.data_offset + t.offset;
    if (abs_off + t.nbytes > file_.bytes.size) return {};
    return {file_.bytes.data + abs_off, t.nbytes};
  }

  [[nodiscard]] bool GetNumber(Str key, double* out) const override {
    return models::Number(file_, key, out);
  }

  [[nodiscard]] bool GetString(Str key, Str* out) const override {
    const gguf::Kv* kv = gguf::FindKey(file_, key);
    if (kv == nullptr || kv->type != gguf::ValueType::kString ||
        out == nullptr) {
      return false;
    }
    const uint64_t len = LoadLe<uint64_t>(file_.bytes.data + kv->value_offset);
    *out = {
        reinterpret_cast<const char*>(file_.bytes.data + kv->value_offset + 8),
        len};
    return true;
  }

  [[nodiscard]] bool GetArrayNumber(Str key, uint64_t idx,
                                    double* out) const override {
    return models::ArrayNumber(file_, key, idx, out);
  }

 private:
  const gguf::File& file_;
};

}  // namespace odana::io
