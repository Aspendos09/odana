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

/// Heads laid out with a stride inside each row of a tensor: head h of a row
/// starts at column offset + h * stride (e.g. the q part of Qwen3.5's
/// interleaved [q | gate] heads: offset 0, stride 2 * head_dim).
struct Heads {
  Tensor tensor;
  int64_t offset = 0;
  int64_t stride = 0;
};

/// Gated DeltaNet sizes (ARCHITECTURE 2.1): k_heads key heads and v_heads
/// value heads (value head h uses key head h % k_heads), k_dim / v_dim values
/// per head, eps of the q/k L2 norm.
struct DeltaNetShape {
  int64_t k_heads;
  int64_t v_heads;
  int64_t k_dim;
  int64_t v_dim;
  float eps;
};

/// Operation groups beyond the Qwen3 set. A model asks Supports() in Init and
/// refuses a backend that lacks one, instead of computing nonsense.
enum class Feature : uint8_t {
  kRecurrent,  // HeadNormRope, SigmoidGate, CausalConvSilu, GatedDeltaNet,
               // GatedRmsNorm (Qwen3.5, ARCHITECTURE 4.6)
};

class Backend {
 public:
  /// A zero-filled rows x cols tensor; !valid() when out of memory.
  [[nodiscard]] virtual Tensor Allocate(int64_t rows, int64_t cols) = 0;
  /// An attention KV cache of rows positions x cols values, stored in the
  /// backend's cache format (written by HeadNormRopeQKV / QkvNormRope, read by
  /// Attention; never Upload/Read). Default: Allocate's FP32. Vulkan --fast
  /// stores FP16, half the bytes (ARCHITECTURE 5.3.6).
  [[nodiscard]] virtual Tensor AllocateKv(int64_t rows, int64_t cols) {
    return Allocate(rows, cols);
  }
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
  /// For each i: Linear(weights[i], x, n, norm, Output::kOverwrite,
  /// outputs[i]). One input, several products (e.g. Qwen3.5's qkv, z, alpha,
  /// beta): a backend may prepare the input once and skip the barriers
  /// between them (outputs must not alias x or each other).
  virtual void LinearMany(Span<const Weight> weights, Rows x, int64_t n,
                          Norm norm, Span<const Rows> outputs) {
    for (uint64_t i = 0; i < weights.size; ++i) {
      Linear(weights[i], x, n, norm, Output::kOverwrite, outputs[i]);
    }
  }
  /// For r < n: out row r = silu(Wg h) * (Wu h), h = norm(x row r).
  virtual void GateUp(const Weight& gate, const Weight& up, Tensor x, int64_t n,
                      Norm norm, Tensor out) = 0;
  /// Per head of head_dim values in each of n rows of x: RMSNorm with
  /// norm.weight (head_dim values), then NEOX RoPE at position first_position
  /// + r with angles from table (row p: head_dim / 2 cosines, then as many
  /// sines). Writes rows out.first .. out.first + n - 1; out may be x (first
  /// 0).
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

  // --- Feature::kRecurrent (Qwen3.5). Defaults do nothing: a backend that
  // does not override them returns false from Supports(kRecurrent).

  /// Whether every operation of `feature` is implemented.
  [[nodiscard]] virtual bool Supports(Feature feature) const {
    (void)feature;
    return false;
  }
  /// For r < n and each head h of out (out.tensor.cols / head_dim heads):
  /// read head_dim values of x row r at x.offset + h * x.stride, RMSNorm them
  /// with norm.weight, rotate the first rope_dims dims NEOX-style (pairs i,
  /// i + rope_dims / 2) at position first_position + r with angles from table
  /// (row p: rope_dims / 2 cosines, then as many sines), and write them to
  /// out row out.first + r at h * head_dim.
  virtual void HeadNormRope(Heads x, int64_t n, Norm norm, int64_t head_dim,
                            int64_t rope_dims, Tensor table,
                            int32_t first_position, Rows out) {
    (void)x, (void)n, (void)norm, (void)head_dim, (void)rope_dims;
    (void)table, (void)first_position, (void)out;
  }
  /// HeadNormRope of q (into q_out) and of k (into k_out) with the same n,
  /// head_dim, rope_dims, table and positions, and rows 0..n-1 of v (one value
  /// row per token, k_out's width) into v_out rows v_out.first... k_out and
  /// v_out are an attention cache: a backend may keep K and V in its own cache
  /// format (Vulkan --fast: FP16) as long as its Attention reads it back
  /// (ARCHITECTURE 5.3.6). q, k and v are independent, so a backend may run
  /// them without barriers between.
  virtual void HeadNormRopeQKV(Heads q, Norm q_norm, Rows q_out, Heads k,
                               Norm k_norm, Rows k_out, Tensor v, Rows v_out,
                               int64_t n, int64_t head_dim, int64_t rope_dims,
                               Tensor table, int32_t first_position) {
    HeadNormRope(q, n, q_norm, head_dim, rope_dims, table, first_position,
                 q_out);
    HeadNormRope(k, n, k_norm, head_dim, rope_dims, table, first_position,
                 k_out);
    CopyRows(v, n, v_out);
  }
  /// Copies rows 0..n-1 of src into dst rows dst.first... (same width).
  virtual void CopyRows(Tensor src, int64_t n, Rows dst) {
    (void)src, (void)n, (void)dst;
  }
  /// For r < n, each head h of y (y.cols / head_dim heads), i < head_dim:
  /// y[r][h * head_dim + i] *= sigmoid(gate row r at gate.offset + h *
  /// gate.stride + i).
  virtual void SigmoidGate(Tensor y, int64_t n, Heads gate, int64_t head_dim) {
    (void)y, (void)n, (void)gate, (void)head_dim;
  }
  /// Causal depthwise convolution + SiLU over n rows of x (x.cols channels).
  /// kernel: K taps per channel (cols = K, rows = channels), tap 0 multiplies
  /// the oldest input. out[r][c] = silu(sum_j kernel[c][j] * in(r - K + 1 +
  /// j)[c]), where in(t) for t < 0 is state row K - 1 + t (state: K - 1 rows,
  /// oldest first). Afterwards state holds the last K - 1 inputs.
  virtual void CausalConvSilu(Tensor x, int64_t n, const Weight& kernel,
                              Tensor state, Tensor out) {
    (void)x, (void)n, (void)kernel, (void)state, (void)out;
  }
  /// Gated delta rule over n rows, in order (ARCHITECTURE 2.1 steps 3-5).
  /// qkv row: q (k_heads * k_dim) | k (same) | v (v_heads * v_dim), already
  /// convolved. alpha, beta rows: v_heads raw projections. dt_bias, decay:
  /// v_heads floats (decay = ssm_a = -exp(A_log)). state: v_heads rows of
  /// k_dim * v_dim, S[i][j] at i * v_dim + j (updated). out row r: v_heads *
  /// v_dim outputs (before the gated norm).
  virtual void GatedDeltaNet(Tensor qkv, Tensor alpha, Tensor beta, int64_t n,
                             const Weight& dt_bias, const Weight& decay,
                             const DeltaNetShape& shape, Tensor state,
                             Tensor out) {
    (void)qkv, (void)alpha, (void)beta, (void)n, (void)dt_bias, (void)decay;
    (void)shape, (void)state, (void)out;
  }
  /// In place, for r < n and each head of head_dim values of x:
  /// x_h = RMSNorm(x_h) * norm.weight * silu(z_h) (z: same layout as x).
  virtual void GatedRmsNorm(Tensor x, int64_t n, Norm norm, int64_t head_dim,
                            Tensor z) {
    (void)x, (void)n, (void)norm, (void)head_dim, (void)z;
  }

 protected:
  ~Backend() = default;
};

}  // namespace odana::backend
