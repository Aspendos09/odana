// Container-independent tensor source interface (ARCHITECTURE 16.11).
// Abstracts GGUF, safetensors (+ config.json / pack.json), and future model
// containers behind one zero-copy view. Libc-free so it builds for WASM.
//
// Inputs: none directly; implementations wrap mapped container files.
// Outputs: TensorMeta (name, codec id, dims, byte offset/size, shard index),
// zero-copy Bytes view of tensor payloads, and numeric/string metadata.
// Leaves to others: format parsing (core/gguf, native/io/safetensors),
// codec decoding (core/quants/ternary, core/quants/dequant).
//
// Extending: add a new subclass per container format without changing models.

#pragma once

#include <stdint.h>

#include "base/bytes.h"

namespace odana::io {

struct TensorMeta {
  Str name{};
  uint32_t codec_id = 0;  // ggml type id (<1000) or Od Ana codec id (>=1000)
  int64_t dims[4] = {1, 1, 1, 1};  // ne[0] = values per row
  uint32_t n_dims = 0;
  uint64_t nbytes = 0;
  uint64_t offset = 0;
  uint32_t shard_index = 0;
};

class TensorSource {
 public:
  [[nodiscard]] virtual uint64_t TensorCount() const = 0;
  [[nodiscard]] virtual bool TensorAt(uint64_t index,
                                      TensorMeta* out) const = 0;
  [[nodiscard]] virtual bool FindTensor(Str name, TensorMeta* out) const = 0;
  [[nodiscard]] virtual Bytes TensorBytes(uint64_t index) const = 0;
  [[nodiscard]] virtual bool GetNumber(Str key, double* out) const = 0;
  [[nodiscard]] virtual bool GetString(Str key, Str* out) const = 0;
  [[nodiscard]] virtual bool GetArrayNumber(Str key, uint64_t idx,
                                            double* out) const = 0;

 protected:
  ~TensorSource() = default;
};

}  // namespace odana::io
