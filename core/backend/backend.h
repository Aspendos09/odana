// Backend interface: what model graphs ask of the hardware
// (docs/ARCHITECTURE.md sections 4, 4.4 and 4.5). Model code calls only this;
// backends know nothing about models.
//
// Data lives on the backend's device. A Tensor is a handle to a row-major
// float32 matrix of `rows` x `cols` there (a batch of token rows, or a KV
// cache with one row per position). The graph passes handles; values cross
// to the host only through Read and Argmax (once per forward pass).
//
// Weight: one GGUF tensor (index in the file's tensor table, ggml type, cols =
// values per row (ne[0]), rows = the other dims multiplied).
//
// Operations work on `n` consecutive token rows. Several are fused (an input
// RMSNorm inside Linear and GateUp, the residual add inside Linear, the KV
// cache write inside Linear and NormRope) because at batch 1 the number of
// GPU passes, not their arithmetic, sets the speed (RESEARCH.md section 7).
// The CPU reference (cpu_backend) defines the exact meaning of each one.
//
// Implementations: core/backend/cpu_backend (reference, host memory),
// web/wasm/engine_api.cpp (WebGL2 through web/engine.js).
//
// Extending: a new fused operation is a new virtual function plus its CPU
// reference; a new weight format is a backend-internal kernel, not an
// interface change.

#pragma once

#include <stdint.h>

#include "base/bytes.h"

namespace odana::backend {

struct Weight {  // trivial, so arrays of layers come from AllocateSpan
  uint32_t index;
  uint32_t type;
  int64_t cols;
  int64_t rows;
};

/// Handle to rows x cols floats on the backend; id 0 names no tensor.
struct Tensor {
  uint32_t id;
  int64_t rows;
  int64_t cols;

  [[nodiscard]] constexpr bool valid() const { return id != 0; }
  [[nodiscard]] constexpr int64_t size() const { return rows * cols; }
};

/// Rows starting at `first` of a tensor (an operation says how many).
struct Rows {
  Tensor tensor;
  int64_t first = 0;
};

/// Optional input RMSNorm: x_row * weight / sqrt(mean(x_row^2) + eps).
struct Norm {
  Weight weight{};
  float eps = 0;
  bool enabled = false;

  static constexpr Norm None() { return {}; }
  static constexpr Norm With(const Weight& weight, float eps) {
    return {weight, eps, true};
  }
};

/// Whether Linear overwrites its output rows or adds to them (residual).
enum class Output : uint8_t { kOverwrite, kAdd };

/// Grouped-query attention sizes; scale multiplies q.k (1/sqrt(head_dim)).
struct AttentionShape {
  int64_t heads;
  int64_t kv_heads;
  int64_t head_dim;
  float scale;
};

class Backend {
 public:
  /// A zero-filled rows x cols tensor; !valid() when out of memory.
  [[nodiscard]] virtual Tensor Allocate(int64_t rows, int64_t cols) = 0;
  /// Copies t.size() host floats into t.
  virtual void Upload(Tensor t, Span<const float> values) = 0;
  /// Copies row `row` of t to the host (out.size == t.cols).
  virtual void Read(Tensor t, int64_t row, Span<float> out) = 0;
  /// Index of the largest value in row `row` of t (first one on ties).
  [[nodiscard]] virtual int32_t Argmax(Tensor t, int64_t row) = 0;

  /// Row r of out = row tokens[r] of w as float32.
  virtual void Embed(const Weight& w, Span<const int32_t> tokens,
                     Tensor out) = 0;
  /// For r < n: y row (y.first + r) = (or +=) W norm(x row (x.first + r)).
  virtual void Linear(const Weight& w, Rows x, int64_t n, Norm norm,
                      Output mode, Rows y) = 0;
  /// For r < n: out row r = silu(Wg h) * (Wu h), h = norm(x row r).
  virtual void GateUp(const Weight& gate, const Weight& up, Tensor x,
                      int64_t n, Norm norm, Tensor out) = 0;
  /// Per head of head_dim values in each of n rows of x: RMSNorm with
  /// norm.weight (head_dim values), then NEOX RoPE at position first_position
  /// + r with angles from table (row p: head_dim / 2 cosines, then as many
  /// sines). Writes rows out.first .. out.first + n - 1; out may be x (first 0).
  virtual void NormRope(Tensor x, int64_t n, Norm norm, int64_t head_dim,
                        Tensor table, int32_t first_position, Rows out) = 0;
  /// Causal attention for n query rows of q (row r at position
  /// first_position + r) over cache rows 0 .. first_position + r of keys and
  /// values (rows = positions, cols = kv_heads * head_dim). out: n rows of
  /// heads * head_dim.
  virtual void Attention(Tensor q, int64_t n, Tensor keys, Tensor values,
                         const AttentionShape& shape, int32_t first_position,
                         Tensor out) = 0;
  /// Fused Q, K, V projections + per-head Q/K RMSNorm + NEOX RoPE, writing Q
  /// to `q`, K to `keys` at `first_position`, and V to `values` at
  /// `first_position`. Backends may fuse the three products and reductions;
  /// the default calls Linear and NormRope.
  virtual void QkvNormRope(const Weight& wq, const Weight& wk, const Weight& wv,
                           Tensor x, int64_t n, Norm input_norm, Norm q_norm,
                           Norm k_norm, int64_t head_dim, Tensor table,
                           int32_t first_position, Tensor q, Tensor k_scratch,
                           Tensor keys, Tensor values) {
    Linear(wq, {x}, n, input_norm, Output::kOverwrite, {q});
    Linear(wk, {x}, n, input_norm, Output::kOverwrite, {k_scratch});
    Linear(wv, {x}, n, input_norm, Output::kOverwrite,
           {values, first_position});
    NormRope(q, n, q_norm, head_dim, table, first_position, {q});
    NormRope(k_scratch, n, k_norm, head_dim, table, first_position,
             {keys, first_position});
  }

 protected:
  ~Backend() = default;
};

}  // namespace odana::backend
