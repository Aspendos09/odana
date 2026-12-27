// WASM side of the browser engine: runs core/models/qwen3 with a Backend
// whose operations are JS imports (web/engine.js implements them on WebGL2,
// with every tensor on the GPU). Docs: docs/ARCHITECTURE.md sections 4.4, 4.5.
//
// Imports (module "env"; tensors by id, weights by GGUF tensor index, norm
// weight index -1 = no norm, host data by WASM address):
//   odana_gpu_allocate(rows, cols) -> id (0 = out of memory)
//   odana_gpu_upload(id, values)   odana_gpu_read(id, row, out)
//   odana_gpu_argmax(id, row) -> index
//   odana_gpu_embed(weight, tokens, n, out)
//   odana_gpu_linear(weight, x, x_first, n, norm, eps, add, y, y_first)
//   odana_gpu_gate_up(gate, up, x, n, norm, eps, out)
//   odana_gpu_norm_rope(x, n, norm, eps, head_dim, table, first_position,
//                       out, out_first)
//   odana_gpu_attention(q, n, keys, values, heads, kv_heads, head_dim, scale,
//                       first_position, out)
// Exports (besides the GGUF C API of core/gguf):
//   odana_engine_init(max_context, max_batch) -> 0 ok, else
//                     models::InitStatus, or -1 (no parsed file)
//   odana_engine_forward(tokens, n, first_position) -> greedy next token
//   odana_engine_logits() -> address of vocab floats (read from the GPU)
//   odana_engine_vocab(); odana_engine_dequantize(type, src, n, dst)
//
// Extending: a new Backend operation gets an import here and a shader in
// engine.js.

#include "backend/backend.h"
#include "base/export.h"
#include "base/heap.h"
#include "gguf/gguf_c_api.h"
#include "models/graph_model.h"
#include "quants/dequant.h"

#define ODANA_IMPORT(name) \
  extern "C" __attribute__((import_module("env"), import_name(#name)))

// The WASM ABI passes host memory as addresses; these are the only raw
// pointers, and they never leave this file.
ODANA_IMPORT(odana_gpu_allocate) uint32_t odana_gpu_allocate(double rows,
                                                             double cols);
ODANA_IMPORT(odana_gpu_upload) void odana_gpu_upload(uint32_t id,
                                                     const float* values);
ODANA_IMPORT(odana_gpu_read) void odana_gpu_read(uint32_t id, double row,
                                                 float* out);
ODANA_IMPORT(odana_gpu_argmax) int32_t odana_gpu_argmax(uint32_t id,
                                                        double row);
ODANA_IMPORT(odana_gpu_embed)
void odana_gpu_embed(uint32_t weight, const int32_t* tokens, double n,
                     uint32_t out);
ODANA_IMPORT(odana_gpu_linear)
void odana_gpu_linear(uint32_t weight, uint32_t x, double x_first, double n,
                      int32_t norm, float eps, int32_t add, uint32_t y,
                      double y_first);
ODANA_IMPORT(odana_gpu_gate_up)
void odana_gpu_gate_up(uint32_t gate, uint32_t up, uint32_t x, double n,
                       int32_t norm, float eps, uint32_t out);
ODANA_IMPORT(odana_gpu_norm_rope)
void odana_gpu_norm_rope(uint32_t x, double n, int32_t norm, float eps,
                         double head_dim, uint32_t table,
                         int32_t first_position, uint32_t out,
                         double out_first);
ODANA_IMPORT(odana_gpu_attention)
void odana_gpu_attention(uint32_t q, double n, uint32_t keys, uint32_t values,
                         double heads, double kv_heads, double head_dim,
                         float scale, int32_t first_position, uint32_t out);
ODANA_IMPORT(odana_gpu_qkv_norm_rope)
void odana_gpu_qkv_norm_rope(uint32_t wq, uint32_t wk, uint32_t wv, uint32_t x,
                             double n, int32_t input_norm, float input_eps,
                             int32_t q_norm, float q_eps, int32_t k_norm,
                             float k_eps, double head_dim, uint32_t table,
                             int32_t first_position, uint32_t q,
                             uint32_t k_scratch, uint32_t keys,
                             uint32_t values);

namespace {

using odana::Span;
using odana::backend::AttentionShape;
using odana::backend::Norm;
using odana::backend::Output;
using odana::backend::Rows;
using odana::backend::Tensor;
using odana::backend::Weight;

constexpr int32_t kNoNorm = -1;

/// The norm weight's index for JS, or kNoNorm.
constexpr int32_t NormIndex(const Norm& norm) {
  return norm.enabled ? int32_t(norm.weight.index) : kNoNorm;
}

/// Backend implemented in JS (web/engine.js).
class JsBackend final : public odana::backend::Backend {
 public:
  Tensor Allocate(int64_t rows, int64_t cols) override {
    return {odana_gpu_allocate(double(rows), double(cols)), rows, cols};
  }
  void Upload(Tensor t, Span<const float> values) override {
    odana_gpu_upload(t.id, values.data);
  }
  void Read(Tensor t, int64_t row, Span<float> out) override {
    odana_gpu_read(t.id, double(row), out.data);
  }
  int32_t Argmax(Tensor t, int64_t row) override {
    return odana_gpu_argmax(t.id, double(row));
  }
  void Embed(const Weight& w, Span<const int32_t> tokens, Tensor out) override {
    odana_gpu_embed(w.index, tokens.data, double(tokens.size), out.id);
  }
  void Linear(const Weight& w, Rows x, int64_t n, Norm norm, Output mode,
              Rows y) override {
    odana_gpu_linear(w.index, x.tensor.id, double(x.first), double(n),
                     NormIndex(norm), norm.eps, mode == Output::kAdd ? 1 : 0,
                     y.tensor.id, double(y.first));
  }
  void GateUp(const Weight& gate, const Weight& up, Tensor x, int64_t n,
              Norm norm, Tensor out) override {
    odana_gpu_gate_up(gate.index, up.index, x.id, double(n), NormIndex(norm),
                      norm.eps, out.id);
  }
  void NormRope(Tensor x, int64_t n, Norm norm, int64_t head_dim, Tensor table,
                int32_t first_position, Rows out) override {
    odana_gpu_norm_rope(x.id, double(n), NormIndex(norm), norm.eps,
                        double(head_dim), table.id, first_position,
                        out.tensor.id, double(out.first));
  }
  void Attention(Tensor q, int64_t n, Tensor keys, Tensor values,
                 const AttentionShape& shape, int32_t first_position,
                 Tensor out) override {
    odana_gpu_attention(q.id, double(n), keys.id, values.id,
                        double(shape.heads), double(shape.kv_heads),
                        double(shape.head_dim), shape.scale, first_position,
                        out.id);
  }
  void QkvNormRope(const Weight& wq, const Weight& wk, const Weight& wv,
                   Tensor x, int64_t n, Norm input_norm, Norm q_norm,
                   Norm k_norm, int64_t head_dim, Tensor table,
                   int32_t first_position, Tensor q, Tensor k_scratch,
                   Tensor keys, Tensor values) override {
    odana_gpu_qkv_norm_rope(wq.index, wk.index, wv.index, x.id, double(n),
                            NormIndex(input_norm), input_norm.eps,
                            NormIndex(q_norm), q_norm.eps, NormIndex(k_norm),
                            k_norm.eps, double(head_dim), table.id,
                            first_position, q.id, k_scratch.id, keys.id,
                            values.id);
  }
};

JsBackend g_backend;
odana::models::GraphModel g_model;

}  // namespace

ODANA_EXPORT(odana_engine_init)
int32_t odana_engine_init(double max_context, double max_batch) {
  if (!odana::gguf::IsParsed()) return -1;
  return int32_t(g_model.Init(odana::gguf::ParsedFile(), g_backend,
                              odana::Heap(), int32_t(max_context),
                              int32_t(max_batch)));
}

ODANA_EXPORT(odana_engine_forward)
int32_t odana_engine_forward(const int32_t* tokens, double n,
                             int32_t first_position) {
  return g_model.Forward({tokens, uint64_t(n)}, first_position);
}

ODANA_EXPORT(odana_engine_logits) const float* odana_engine_logits() {
  return g_model.Logits().data;
}

ODANA_EXPORT(odana_engine_vocab) double odana_engine_vocab() {
  return double(g_model.vocab());
}

ODANA_EXPORT(odana_engine_dequantize)
void odana_engine_dequantize(uint32_t type, const uint8_t* src, double n,
                             float* dst) {
  odana::quants::Dequantize(type, src, int64_t(n), dst);
}
