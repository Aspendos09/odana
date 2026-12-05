// WASM side of the browser engine: runs core/models/qwen3 with a Backend
// whose operations are JS imports (web/engine.js implements them on WebGL2).
// Docs: docs/ARCHITECTURE.md section 4.4.
//
// Imports (module "env"):
//   odana_backend_matvec(index, x, y)  y = W[index] x (float32 pointers)
//   odana_backend_row(index, row, out) row of W[index] as float32
//   odana_backend_f32(index) -> pointer to an F32 tensor copied into memory
// Exports (besides the GGUF C API of core/gguf):
//   odana_engine_init(max_context) -> 0 ok, else models::InitStatus or -1
//                                    (no parsed file)
//   odana_engine_step(token, position) -> greedy next token
//   odana_engine_logits() -> pointer to vocab floats; odana_engine_vocab()
//   odana_engine_dequantize(type, src, n, dst) rows to float32 (JS uses it
//                                    for embedding rows)
//
// Extending: new Backend operations get an import here and an implementation
// in engine.js.

#include "backend/backend.h"
#include "base/export.h"
#include "base/heap.h"
#include "gguf/gguf_c_api.h"
#include "models/qwen3.h"
#include "quants/dequant.h"

#define ODANA_IMPORT(name) \
  extern "C" __attribute__((import_module("env"), import_name(#name)))

ODANA_IMPORT(odana_backend_matvec)
void odana_backend_matvec(uint32_t index, const float* x, float* y);
ODANA_IMPORT(odana_backend_row)
void odana_backend_row(uint32_t index, double row, float* out);
ODANA_IMPORT(odana_backend_f32)
const float* odana_backend_f32(uint32_t index);

namespace {

/// Backend implemented in JS (web/engine.js).
class JsBackend final : public odana::backend::Backend {
 public:
  void Matvec(const odana::backend::Weight& w, const float* x,
              float* y) override {
    odana_backend_matvec(w.index, x, y);
  }
  void Row(const odana::backend::Weight& w, int64_t row, float* out) override {
    odana_backend_row(w.index, double(row), out);
  }
  const float* F32(const odana::backend::Weight& w) override {
    return odana_backend_f32(w.index);
  }
};

JsBackend g_backend;
odana::models::Qwen3 g_model;

}  // namespace

ODANA_EXPORT(odana_engine_init) int32_t odana_engine_init(double max_context) {
  if (!odana::gguf::IsParsed()) return -1;
  return int32_t(g_model.Init(odana::gguf::ParsedFile(), g_backend,
                              odana::Heap(), int32_t(max_context)));
}

ODANA_EXPORT(odana_engine_step)
int32_t odana_engine_step(int32_t token, int32_t position) {
  return g_model.Step(token, position);
}

ODANA_EXPORT(odana_engine_logits) const float* odana_engine_logits() {
  return g_model.Logits();
}

ODANA_EXPORT(odana_engine_vocab) double odana_engine_vocab() {
  return double(g_model.vocab());
}

ODANA_EXPORT(odana_engine_dequantize)
void odana_engine_dequantize(uint32_t type, const uint8_t* src, double n,
                             float* dst) {
  odana::quants::Dequantize(type, src, int64_t(n), dst);
}
