// Backend interface: what model graphs ask of the hardware
// (docs/ARCHITECTURE.md sections 4 and 4.4). Model code calls only this;
// backends know nothing about models.
//
// Weight: one GGUF tensor (index in the file's tensor table, ggml type, cols =
// values per row (ne[0]), rows = the other dims multiplied).
//   Matvec(w, x, y)  y[rows] = W x[cols], float32
//   Row(w, r, out)   out[cols] = row r of W as float32 (embedding lookup)
//   F32(w)           pointer to an F32 tensor's values on the CPU (norms)
// Implementations: native/engine/cpu_backend (CPU), web/wasm (WebGL2 via JS).
//
// Extending: a new operation (attention, a whole layer on the GPU) is a new
// virtual function with a CPU fallback in a shared base, so graphs can adopt
// it one backend at a time.

#pragma once

#include <stdint.h>

namespace odana::backend {

struct Weight {  // trivial, so arrays of layers come from AllocateArray
  uint32_t index;
  uint32_t type;
  int64_t cols;
  int64_t rows;
};

class Backend {
 public:
  virtual void Matvec(const Weight& w, const float* x, float* y) = 0;
  virtual void Row(const Weight& w, int64_t row, float* out) = 0;
  virtual const float* F32(const Weight& w) = 0;

 protected:
  ~Backend() = default;
};

}  // namespace odana::backend
