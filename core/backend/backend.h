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
  int32_t window = 0;          // >0: sliding window of `window` positions
  float logit_softcap = 0.0f;  // >0: cap * tanh(s / cap) after scale
  int32_t bidir_start = -1;    // bidirectional span [bidir_start, bidir_end)
  int32_t bidir_end = -1;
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
/// value heads (value head h uses key head h % k_heads, or
/// h / (v_heads / k_heads) when contiguous_heads is true), k_dim / v_dim values
/// per head, eps of the q/k L2 norm. When decay_stride > 1, decay is applied
/// only on rows where (r % decay_stride) == 0 (else decay = 1.0f).
struct DeltaNetShape {
  int64_t k_heads;
  int64_t v_heads;
  int64_t k_dim;
  int64_t v_dim;
  float eps;
  bool contiguous_heads = false;
  int32_t decay_stride = 1;
};

/// Mixture-of-experts FFN sizes (ARCHITECTURE 5.3.8; llama.cpp
/// build_moe_ffn with sigmoid gating and the SITU activation): `used` of
/// `experts` experts per token, `ff` intermediate values per expert; selected
/// weights are normalized to sum 1, then multiplied by weights_scale; situ(g,
/// u) = beta tanh(g / beta) sigmoid(g) * linear_beta tanh(u / linear_beta).
struct MoeShape {
  int64_t experts;
  int64_t used;
  int64_t ff;
  float weights_scale;
  float situ_beta;
  float situ_linear_beta;
};

/// Inkling 2 Mini attention-input sizes (ClipQKV; RESEARCH 13.1): heads query
/// heads and kv_heads key/value heads of 128 dims, n_rel relative-bias dims per
/// head, the L2 clip thresholds of q/k and r, the V RMSNorm epsilon, and the
/// log-scaled positions tau = 1 + scale_alpha ln(max(1, (p + 1) / scale_floor))
/// applied to q and r when log_scale (full-attention layers).
struct ClipShape {
  int64_t heads;
  int64_t kv_heads;
  int64_t n_rel;
  float qk_clip;
  float r_clip;
  float eps;
  bool log_scale;
  float scale_alpha;
  float scale_floor;
};

/// Inkling 2 Mini attention sizes (RelAttention): heads, kv_heads of 128
/// dims, n_rel bias dims, bias distances 0 .. extent - 1, sliding window in
/// positions (0: full attention) and the q.k scale.
struct RelAttentionShape {
  int64_t heads;
  int64_t kv_heads;
  int64_t n_rel;
  int64_t extent;
  int64_t window;
  float scale;
};

/// Qwen4 sparse-attention (QSA) sizes (ARCHITECTURE 4.10.1): the indexer has
/// index_heads query heads of index_dim values; blocks are `ratio` positions;
/// a query attends to its top_blocks best visible blocks plus its own
/// incomplete block.
struct QsaShape {
  int64_t index_heads;
  int64_t index_dim;
  int64_t ratio;
  int64_t top_blocks;
};

/// Operation groups beyond the Qwen3 set. A model asks Supports() in Init and
/// refuses a backend that lacks one, instead of computing nonsense.
enum class Feature : uint8_t {
  kRecurrent,  // HeadNormRope, SigmoidGate, CausalConvSilu, GatedDeltaNet,
               // GatedRmsNorm (Qwen3.5, ARCHITECTURE 4.6)
  kInkling,    // MoeFfn and the Inkling 2 Mini operations (ARCHITECTURE 5.3.8)
  kDeviceTokens,  // ArgmaxToDevice, EmbedFromDevice, SubmitStep, WaitToken
                  // (chained greedy decode, ARCHITECTURE 5.3.10)
  kVision,        // LayerNorm, AddBias, Gelu, EmbedBlend, Rope, FullAttention
                  // (vision encoders, ARCHITECTURE 4.8)
  kQwen4,  // CopyColumns, Hc*, PleGate, DilatedConvSiluAdd,
           // SigmoidGatedRmsNorm, MoeSoftmaxFfn, ScaleRowsBySigmoid,
           // IndexerPool, QsaAttention (ARCHITECTURE 4.10.1)
};

/// GELU form: tanh approximation (gelu_pytorch_tanh) or exact erf (nn.GELU).
enum class GeluKind : uint8_t { kTanh, kErf };

/// The same row-major floats as t seen as rows x cols (rows * cols ==
/// t.size()): backends address a tensor by id, so this is a new handle, not
/// a copy (e.g. a vision merger reads 4 consecutive rows as one).
[[nodiscard]] constexpr Tensor Reshape(Tensor t, int64_t rows, int64_t cols) {
  return {t.id, rows, cols};
}

/// A submitted decode step (Feature::kDeviceTokens): its command slot, the
/// submission's serial number and the device token ring slot it writes.
struct StepTicket {
  uint32_t cmd_slot;
  uint64_t serial;
  uint32_t token_slot;
};

/// Explicit metadata for KV cache allocation (replaces positional pairing).
enum class KvRole : uint8_t { kUnknown = 0, kKey = 1, kValue = 2 };
enum class KvKind : uint8_t { kUnknown = 0, kFull = 1, kSliding = 2 };
struct KvSlotSpec {
  int32_t layer = -1;
  KvKind kind = KvKind::kUnknown;
  KvRole role = KvRole::kUnknown;
  bool allow_turbo = true;
};

/// Optional MoE debug hook: 256-bit expert mask (8 uint32 words; bit e set
/// masks expert e out of routing) and optional output buffers for the last
/// token's selected expert ids and weights.
struct MoeDebugHook {
  Span<const uint32_t> mask;  // empty or 8 uint32 words
  Span<int32_t> out_ids;
  Span<float> out_weights;
  int32_t* out_count = nullptr;
};

class Backend {
 public:
  /// True for dry-run planning backends (no device buffers or host weight
  /// bytes, ARCHITECTURE 16.3). Models may skip host-only table reads.
  [[nodiscard]] virtual bool IsDryRun() const { return false; }
  /// A zero-filled rows x cols tensor; !valid() when out of memory.
  [[nodiscard]] virtual Tensor Allocate(int64_t rows, int64_t cols) = 0;
  /// An attention KV cache of rows positions x cols values, stored in the
  /// backend's cache format (written by HeadNormRopeQKV / QkvNormRope, read by
  /// Attention; never Upload/Read). Default: Allocate's FP32. Vulkan --fast
  /// stores FP16, half the bytes (ARCHITECTURE 5.3.6).
  [[nodiscard]] virtual Tensor AllocateKv(int64_t rows, int64_t cols) {
    return Allocate(rows, cols);
  }
  /// Backwards-compatible overload passing explicit layer/kind/role metadata.
  [[nodiscard]] virtual Tensor AllocateKv(int64_t rows, int64_t cols,
                                          KvSlotSpec spec) {
    (void)spec;
    return AllocateKv(rows, cols);
  }
  /// Allocates a recurrent state matrix (e.g. GatedDeltaNet state).
  /// Default: Allocate's FP32. Fast CPU with ODANA_GDN_FP16=1 stores FP16
  /// while still computing updates in FP32.
  [[nodiscard]] virtual Tensor AllocateState(int64_t rows, int64_t cols) {
    return Allocate(rows, cols);
  }
  /// Copies t.size() host floats into t.
  virtual void Upload(Tensor t, Span<const float> values) = 0;
  /// Copies host floats into rows of t starting at `first_row`
  /// (first_row * t.cols + values.size <= t.size()).
  virtual void UploadRows(Tensor t, int64_t first_row,
                          Span<const float> values) {
    if (first_row == 0 && values.size == uint64_t(t.size())) Upload(t, values);
  }
  /// Copies row `row` of t to the host (out.size == t.cols).
  virtual void Read(Tensor t, int64_t row, Span<float> out) = 0;
  /// Copies `rows` contiguous rows starting at `first_row` to host `out`
  /// (out.size == rows * t.cols).
  virtual void ReadRows(Tensor t, int64_t first_row, int64_t rows,
                        Span<float> out) {
    for (int64_t r = 0; r < rows; ++r) {
      Read(t, first_row + r, out.Sub(uint64_t(r * t.cols), uint64_t(t.cols)));
    }
  }
  /// Raw backing bytes of t (state snapshots).
  [[nodiscard]] virtual int64_t TensorBytes(Tensor t) const {
    return t.size() * int64_t(sizeof(float));
  }
  /// Copies out.size raw bytes of t, starting `offset` bytes in, to host
  /// `out`; false when the range leaves [0, TensorBytes(t)) or the backend
  /// cannot. Every cache format stores whole rows one after another, so rows
  /// [r, r + n) of t are the bytes [r, r + n) * TensorBytes(t) / t.rows
  /// (saving KV rows of a parked sequence, ARCHITECTURE 4.7.2).
  [[nodiscard]] virtual bool ReadBytesAt(Tensor t, uint64_t offset,
                                         Span<uint8_t> out) {
    (void)t;
    (void)offset;
    (void)out;
    return false;
  }
  /// Copies host `src` into t's raw bytes starting `offset` bytes in.
  [[nodiscard]] virtual bool UploadBytesAt(Tensor t, uint64_t offset,
                                           Span<const uint8_t> src) {
    (void)t;
    (void)offset;
    (void)src;
    return false;
  }
  /// Copies all TensorBytes(t) raw bytes of t to host `out` (state snapshots).
  [[nodiscard]] bool ReadBytes(Tensor t, Span<uint8_t> out) {
    return out.size == uint64_t(TensorBytes(t)) && ReadBytesAt(t, 0, out);
  }
  /// Copies TensorBytes(t) raw bytes from host `src` into t.
  [[nodiscard]] bool UploadBytes(Tensor t, Span<const uint8_t> src) {
    return src.size == uint64_t(TensorBytes(t)) && UploadBytesAt(t, 0, src);
  }
  /// Index of the largest value in row `row` of t (first one on ties).
  [[nodiscard]] virtual int32_t Argmax(Tensor t, int64_t row) = 0;

  /// Row r of out = row tokens[r] of w as float32.
  virtual void Embed(const Weight& w, Span<const int32_t> tokens,
                     Tensor out) = 0;

  // Feature::kDeviceTokens (ARCHITECTURE 5.3.10): the greedy token stays on
  // the device, so a decode step can be queued before the previous one ends.
  /// Records the argmax of row `row` of t into the next slot of the device
  /// token ring; does not wait.
  virtual void ArgmaxToDevice(Tensor t, int64_t row) {
    (void)t;
    (void)row;
  }
  /// Whether EmbedFromDevice handles weights of ggml type `type`.
  [[nodiscard]] virtual bool CanEmbedFromDevice(uint32_t type) const {
    (void)type;
    return false;
  }
  /// Row 0 of out = the row of w named by the token ArgmaxToDevice wrote last.
  virtual void EmbedFromDevice(const Weight& w, Tensor out) {
    (void)w;
    (void)out;
  }
  /// Submits what was recorded without waiting; the ticket names the step.
  [[nodiscard]] virtual StepTicket SubmitStep() { return {}; }
  /// Waits for the step and returns its token (-1 when unsupported).
  [[nodiscard]] virtual int32_t WaitToken(StepTicket ticket) {
    (void)ticket;
    return -1;
  }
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
  /// Copies rows src.first .. src.first + n - 1 into dst rows dst.first...
  /// (same width); the default handles src.first == 0 only.
  virtual void CopyRowRange(Rows src, int64_t n, Rows dst) {
    if (src.first == 0) CopyRows(src.tensor, n, dst);
  }
  /// Strided 2D float copy:
  /// dst[dst_offset + r * dst_stride + c] =
  ///   src[src_offset + r * src_stride + c] for r < rows, c < cols.
  virtual void Copy2D(Tensor src, int64_t src_stride, int64_t src_offset,
                      Tensor dst, int64_t dst_stride, int64_t dst_offset,
                      int64_t rows, int64_t cols) {
    (void)src, (void)src_stride, (void)src_offset;
    (void)dst, (void)dst_stride, (void)dst_offset;
    (void)rows, (void)cols;
  }
  /// Writes n rows of NoPE keys and values (each kv_heads * head_dim) into the
  /// backend's KV cache format at rows first_position .. first_position + n - 1.
  virtual void WriteKv(Tensor k, Tensor v, int64_t n, int64_t head_dim,
                       int32_t first_position, Tensor keys, Tensor values) {
    (void)head_dim;
    CopyRows(k, n, {keys, first_position});
    CopyRows(v, n, {values, first_position});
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
  // --- Feature::kInkling (ARCHITECTURE 5.3.8).

  /// For r < n: out row out.first + r = (or +=, mode) the MoE FFN of
  /// h = norm(x row r): p = sigmoid(router h) (router: experts rows), the
  /// shape.used experts with the largest p + probs_bias (F32, may be absent:
  /// rows 0) and weights w = p / (sum p + 1e-20) * weights_scale; per expert
  /// e: [g | u] = gate_up_e h (2 ff rows: gate first), times gate_up_scale[e]
  /// when present (rows != 0); a = situ(g, u); y_e = down_e a, times
  /// down_scale[e]; out = sum over the selected e of w_e y_e. gate_up and
  /// down are 3D: experts x rows x cols.
  virtual void MoeFfn(Tensor x, int64_t n, Norm norm, const Weight& router,
                      const Weight& probs_bias, const Weight& gate_up,
                      const Weight& gate_up_scale, const Weight& down,
                      const Weight& down_scale, const MoeShape& shape,
                      Output mode, Rows out) {
    (void)x, (void)n, (void)norm, (void)router, (void)probs_bias;
    (void)gate_up, (void)gate_up_scale, (void)down, (void)down_scale;
    (void)shape, (void)mode, (void)out;
  }

  /// out rows out.first + r = RMSNorm(x row r) * norm.weight, r < n.
  virtual void RmsNormRows(Tensor x, int64_t n, Norm norm, Rows out) {
    (void)x, (void)n, (void)norm, (void)out;
  }
  /// Attention over depth (Inkling mix): for r < n the states are rows
  /// b * stack_stride + r of stack (b < blocks) and row r of cur, each
  /// RMS-normed without weight (eps); for each column j of query (F32,
  /// query.rows columns of query.cols = dim values) out row j * out_stride + r
  /// = sum over states of softmax(S . q_j / sqrt(dim)) S.
  virtual void DepthMix(Tensor stack, int64_t blocks, int64_t stack_stride,
                        Tensor cur, int64_t n, const Weight& query, float eps,
                        Tensor out, int64_t out_stride) {
    (void)stack, (void)blocks, (void)stack_stride, (void)cur, (void)n;
    (void)query, (void)eps, (void)out, (void)out_stride;
  }
  /// Short convolution with residual over n rows of x (x.cols channels),
  /// kernel F32 [channels x 4] (tap 3 = current input), optional dynamic taps
  /// dyn (n rows of heads * 4, head = channel / head_size; dyn.id 0 = none):
  /// out row out.first + r = residual row r (when residual.id != 0; it may
  /// be out itself) + (x + conv + dyn) / sqrt(4 m + 1), m = 2 with dyn, else
  /// 1. state: 3 x channels, the previous inputs (oldest first), updated.
  virtual void ShortConv(Tensor x, int64_t n, const Weight& kernel, Tensor dyn,
                         int64_t head_size, Tensor state, Tensor residual,
                         Rows out) {
    (void)x, (void)n, (void)kernel, (void)dyn, (void)head_size, (void)state;
    (void)residual, (void)out;
  }
  /// Inkling attention inputs for n tokens at positions first_position + r:
  /// q (n x heads*128) and r (n x heads*n_rel) scaled by q_clip / r_clip
  /// (F32, per head and dim), L2-clipped per head and times tau when
  /// shape.log_scale, in place; k clipped (no scale) and v RMS-normed into
  /// keys / values (an attention cache in the backend's format, AllocateKv)
  /// at row position % keys.rows (a ring when the cache is shorter than the
  /// context).
  virtual void ClipQKV(Tensor q, Tensor r, Tensor k, Tensor v, int64_t n,
                       const Weight& q_clip, const Weight& r_clip,
                       const ClipShape& shape, int32_t first_position,
                       Tensor keys, Tensor values) {
    (void)q, (void)r, (void)k, (void)v, (void)n, (void)q_clip, (void)r_clip;
    (void)shape, (void)first_position, (void)keys, (void)values;
  }
  /// Inkling attention for n query rows (positions first_position + r) over
  /// the ring cache (ClipQKV): logit = q.k * scale + B[h][d] - sinks[r][h],
  /// d = query position - key position, B[h][d] = rel_bias row d . r_h for
  /// d < extent (else 0), keys within the window, plus a zero-logit sink with
  /// no value. out: n rows of heads * 128.
  virtual void RelAttention(Tensor q, Tensor r, Tensor sinks, int64_t n,
                            Tensor keys, Tensor values, const Weight& rel_bias,
                            const RelAttentionShape& shape,
                            int32_t first_position, Tensor out) {
    (void)q, (void)r, (void)sinks, (void)n, (void)keys, (void)values;
    (void)rel_bias, (void)shape, (void)first_position, (void)out;
  }
  /// Inkling loop controller for n rows: g = down [rms(x); rms(m)] (eps, no
  /// weights), out = x - tanh(forget g) x + tanh(gain g) m. down, gain and
  /// forget are F32 matrices. out may be x.
  virtual void LoopControl(Rows x, Rows m, int64_t n, const Weight& down,
                           const Weight& gain, const Weight& forget, float eps,
                           Rows out) {
    (void)x, (void)m, (void)n, (void)down, (void)gain, (void)forget, (void)eps;
    (void)out;
  }
  /// One loop controller of a LoopControlMany call: LoopControl's
  /// arguments; the weights are not owned.
  struct ControlJob {
    Rows x;
    Rows m;
    const Weight* down = nullptr;
    const Weight* gain = nullptr;
    const Weight* forget = nullptr;
    Rows out;
  };
  /// LoopControl for every job, n rows each (jobs are independent: no job
  /// reads another's out). Backends may run them together.
  virtual void LoopControlMany(Span<const ControlJob> jobs, int64_t n,
                               float eps) {
    for (const ControlJob& j : jobs) {
      LoopControl(j.x, j.m, n, *j.down, *j.gain, *j.forget, eps, j.out);
    }
  }
  /// In place: x = cap * tanh(x / cap) for the first `count` floats of x.
  virtual void Softcap(Tensor x, int64_t count, float cap) {
    (void)x, (void)count, (void)cap;
  }

  /// In place, for r < n and each head of head_dim values of x:
  /// x_h = RMSNorm(x_h) * norm.weight * silu(z_h) (z: same layout as x).
  virtual void GatedRmsNorm(Tensor x, int64_t n, Norm norm, int64_t head_dim,
                            Tensor z) {
    (void)x, (void)n, (void)norm, (void)head_dim, (void)z;
  }

  // --- Feature::kQwen4 (ARCHITECTURE 4.10.1). Hyper-connection tensors hold
  // hc streams of dim values per row, stream-major (stream s at s * dim).

  /// dst row r = src row r, columns first_col .. first_col + dst.cols - 1,
  /// for r < n (splits a merged projection, e.g. qkv | z).
  virtual void CopyColumns(Tensor src, int64_t n, int64_t first_col,
                           Tensor dst) {
    (void)src, (void)n, (void)first_col, (void)dst;
  }
  /// For r < n and stream s < hc: out row r, stream s = RMSNorm(x row r,
  /// stream s) * norm.weight[s * dim ..] (weight: hc * dim floats; dim =
  /// x.cols / hc). out may be x.
  virtual void HcNorm(Tensor x, int64_t n, int64_t hc, Norm norm, Tensor out) {
    (void)x, (void)n, (void)hc, (void)norm, (void)out;
  }
  /// The low-rank step of a mixer. v row r: lo.cols values, then (when
  /// weights is valid) hc inject values. lo row r = silu(v / hc); weights row
  /// r = 2 sigmoid(inject / hc), the combine weights.
  virtual void HcLowRank(Tensor v, int64_t n, int64_t hc, Tensor lo,
                         Tensor weights) {
    (void)v, (void)n, (void)hc, (void)lo, (void)weights;
  }
  /// out row r = (1 / hc) sum over streams s of xn_s * sigmoid(gate_s)
  /// (xn, gate: hc * out.cols per row).
  virtual void HcMixMean(Tensor xn, Tensor gate, int64_t n, int64_t hc,
                         Tensor out) {
    (void)xn, (void)gate, (void)n, (void)hc, (void)out;
  }
  /// res row r, stream s += weights[r][s] * block row r (block: dim values).
  virtual void HcCombine(Tensor res, Tensor block, Tensor weights, int64_t n,
                         int64_t hc) {
    (void)res, (void)block, (void)weights, (void)n, (void)hc;
  }
  /// PLE gate: per row r and stream s, g = key_s . query_s / sqrt(dim);
  /// out row r, stream s = value row r * sigmoid(sign(g) sqrt(max(|g|,
  /// 1e-6))). key, query, out: hc * dim per row; value: dim.
  virtual void PleGate(Tensor key, Tensor query, Tensor value, int64_t n,
                       int64_t hc, Tensor out) {
    (void)key, (void)query, (void)value, (void)n, (void)hc, (void)out;
  }
  /// Dilated causal depthwise convolution + SiLU + residual: out row r +=
  /// add row r + silu(sum_k kernel[c][k] * in(r - (K - 1 - k) dilation)[c])
  /// per channel c (x.cols channels; kernel: K taps per channel, any float
  /// type; in(t < 0) = state row history + t, state: history = (K - 1)
  /// dilation rows, oldest first, afterwards the last `history` inputs).
  virtual void DilatedConvSiluAdd(Tensor x, int64_t n, const Weight& kernel,
                                  int64_t dilation, Tensor state, Tensor add,
                                  Tensor out) {
    (void)x, (void)n, (void)kernel, (void)dilation, (void)state, (void)add;
    (void)out;
  }
  /// GatedRmsNorm with a sigmoid gate: x_h = RMSNorm(x_h) * norm.weight *
  /// sigmoid(z_h).
  virtual void SigmoidGatedRmsNorm(Tensor x, int64_t n, Norm norm,
                                   int64_t head_dim, Tensor z) {
    (void)x, (void)n, (void)norm, (void)head_dim, (void)z;
  }
  /// For r < n: out row out.first + r = (or +=, mode) the MoE FFN of x row
  /// r: p = softmax(router x) over router.rows experts, the `used` largest,
  /// w = p / max(sum of the selected p, 6.1e-5); out = sum of w_e down_e
  /// (silu(gate_e x) * up_e x). gate, up: experts x ff rows of x.cols; down:
  /// experts x x.cols rows of ff (llama.cpp build_moe_ffn, softmax gating).
  virtual void MoeSoftmaxFfn(Tensor x, int64_t n, const Weight& router,
                             const Weight& gate, const Weight& up,
                             const Weight& down, int64_t used, Output mode,
                             Rows out) {
    (void)x, (void)n, (void)router, (void)gate, (void)up, (void)down;
    (void)used, (void)mode, (void)out;
  }
  /// y row r *= sigmoid(s row r, column 0), r < n.
  virtual void ScaleRowsBySigmoid(Tensor y, int64_t n, Tensor s) {
    (void)y, (void)n, (void)s;
  }
  /// QSA block keys for blocks first_block .. first_block + blocks - 1:
  /// pooled row b = RoPE(RMSNorm(mean of raw rows b * ratio .. b * ratio +
  /// ratio - 1) * norm.weight) with the angles of table row b * ratio (NEOX,
  /// first rope_dims dims). raw, pooled: index_dim columns.
  virtual void IndexerPool(Tensor raw, int64_t first_block, int64_t blocks,
                           int64_t ratio, Norm norm, int64_t rope_dims,
                           Tensor table, Tensor pooled) {
    (void)raw, (void)first_block, (void)blocks, (void)ratio, (void)norm;
    (void)rope_dims, (void)table, (void)pooled;
  }
  /// Attention over a selection of the cache (Attention's arguments and
  /// layout) for n query rows at positions p = first_position + r: block b
  /// (positions b * ratio ..) is visible when (b + 1) ratio - 1 <= p; its
  /// score is sum over index heads h of max(index_q row r head h . pooled row
  /// b, 0) / sqrt(index_dim); the row attends to the min(visible,
  /// top_blocks) best visible blocks and to positions visible * ratio .. p.
  /// index_q: n rows of index_heads * index_dim (normed and rotated).
  virtual void QsaAttention(Tensor q, int64_t n, Tensor keys, Tensor values,
                            const AttentionShape& shape,
                            int32_t first_position, Tensor index_q,
                            Tensor pooled, const QsaShape& qsa, Tensor out) {
    (void)q, (void)n, (void)keys, (void)values, (void)shape;
    (void)first_position, (void)index_q, (void)pooled, (void)qsa, (void)out;
  }

  // --- Feature::kVision (ARCHITECTURE 4.8): vision encoder operations.

  /// out row out.first + r = (x row r - mean) / sqrt(var + eps) * w + b for
  /// r < n (biased variance; w, b: F32, x.cols values). out may be x.
  virtual void LayerNorm(Tensor x, int64_t n, const Weight& w, const Weight& b,
                         float eps, Rows out) {
    (void)x, (void)n, (void)w, (void)b, (void)eps, (void)out;
  }
  /// y row y.first + r += bias (F32, y.tensor.cols values) for r < n.
  virtual void AddBias(Rows y, int64_t n, const Weight& bias) {
    (void)y, (void)n, (void)bias;
  }
  /// y row y.first + r += scale * x row r (scale: F32, y.tensor.cols values)
  /// for r < n (LayerScale residual add, ARCHITECTURE 4.9 C).
  virtual void AddScaled(Tensor x, int64_t n, const Weight& scale, Rows y) {
    (void)x, (void)n, (void)scale, (void)y;
  }
  /// In place, the first n rows of x: v = gelu(v) of the given kind.
  virtual void Gelu(Tensor x, int64_t n, GeluKind kind) {
    (void)x, (void)n, (void)kind;
  }
  /// For r < out.rows: out row r = sum over k < taps of weights[r * taps + k]
  /// * row index[r * taps + k] of table (F32). Indices and weights are host
  /// values (e.g. a learned position table interpolated to a patch grid).
  virtual void EmbedBlend(const Weight& table, Span<const int32_t> index,
                          Span<const float> weights, int64_t taps, Tensor out) {
    (void)table, (void)index, (void)weights, (void)taps, (void)out;
  }
  /// HeadNormRope without the norm: for r < n and each head h of out
  /// (out.tensor.cols / head_dim heads), read head_dim values of x row r at
  /// x.offset + h * x.stride, rotate the first rope_dims NEOX-style (or
  /// adjacent pairs (2i, 2i+1) when normal_pairs is true) with the angles of
  /// table row table_first + r, write out row out.first + r.
  virtual void Rope(Heads x, int64_t n, int64_t head_dim, int64_t rope_dims,
                    Tensor table, int64_t table_first, Rows out,
                    bool normal_pairs = false) {
    (void)x, (void)n, (void)head_dim, (void)rope_dims, (void)table;
    (void)table_first, (void)out, (void)normal_pairs;
  }
  /// Non-causal attention among n tokens: query row r, head h (q.offset +
  /// h * q.stride) attends to all n rows of k and v (head h / (heads /
  /// kv_heads) of each, same layout rules). out: n rows of heads * head_dim.
  virtual void FullAttention(Heads q, Heads k, Heads v, int64_t n,
                             const AttentionShape& shape, Tensor out) {
    (void)q, (void)k, (void)v, (void)n, (void)shape, (void)out;
  }
  /// Normalized Walsh-Hadamard transform along each of n rows in blocks of
  /// block_size (128 for Bonsai FWHT, 512 for Pack of Pups), followed by
  /// elementwise multiplication by `signs` when non-null (ARCHITECTURE 16.11).
  virtual void HadamardTransform(Tensor x, int64_t n, int64_t block_size,
                                 const Weight* signs, Tensor out) {
    (void)x, (void)n, (void)block_size, (void)signs, (void)out;
  }
  /// Clamps the first `count` floats of `x` in place to `[lo, hi]`.
  virtual void Clamp(Tensor x, int64_t count, float lo, float hi) {
    (void)x, (void)count, (void)lo, (void)hi;
  }
  /// Elementwise binary/unary op on `count` floats in place in `a`:
  ///   op == 0: a[a_offset + i] *= b[b_offset + i] * scale_b
  ///   op == 1: a[a_offset + i] = scale_a * a[a_offset + i] + scale_b * b[b_offset + i]
  ///   op == 2: a[a_offset + i] *= scale_a  (b may alias a)
  ///   op == 3: a[a_offset + i] *= sigmoid(b[b_offset + i]) (GLU gate)
  ///   op == 4: a[a_offset + i] = silu(a[a_offset + i])  (b may alias a)
  ///   op == 5: a[a_offset + i] = max(a[a_offset + i], 0)^2
  ///   op == 6: a[a_offset + i] = scale_a * a[a_offset + i] + scale_b
  ///   op == 7: a[a_offset + i] = softplus(a[a_offset + i])
  ///   op == 8: a[a_offset + i] = sigmoid(a[a_offset + i])
  /// When b_wrap > 0, b is indexed at b_offset + (i % b_wrap).
  virtual void ElemBinary(Tensor a, int64_t a_offset, Tensor b,
                          int64_t b_offset, int64_t count, uint32_t op,
                          float scale_a = 1.0f, float scale_b = 1.0f,
                          int64_t b_wrap = 0) {
    (void)a, (void)a_offset, (void)b, (void)b_offset, (void)count, (void)op;
    (void)scale_a, (void)scale_b, (void)b_wrap;
  }
  void Mul(Tensor a, Tensor b, int64_t count) {
    ElemBinary(a, 0, b, 0, count, 0u, 1.0f, 1.0f);
  }
  void MulBroadcast(Tensor a, int64_t a_offset, Tensor b, int64_t b_offset,
                    int64_t count, int64_t b_wrap) {
    ElemBinary(a, a_offset, b, b_offset, count, 0u, 1.0f, 1.0f, b_wrap);
  }
  void Axpby(Tensor a, int64_t a_offset, Tensor b, int64_t b_offset,
             int64_t count, float scale_a, float scale_b) {
    ElemBinary(a, a_offset, b, b_offset, count, 1u, scale_a, scale_b);
  }
  void AxpbyBroadcast(Tensor a, int64_t a_offset, Tensor b, int64_t b_offset,
                      int64_t count, float scale_a, float scale_b,
                      int64_t b_wrap) {
    ElemBinary(a, a_offset, b, b_offset, count, 1u, scale_a, scale_b, b_wrap);
  }
  void Scale(Tensor a, int64_t a_offset, int64_t count, float scale) {
    ElemBinary(a, a_offset, a, a_offset, count, 2u, scale, 0.0f);
  }
  void GluSigmoid(Tensor a, int64_t a_offset, Tensor b, int64_t b_offset,
                  int64_t count) {
    ElemBinary(a, a_offset, b, b_offset, count, 3u, 1.0f, 1.0f);
  }
  void SiluInPlace(Tensor a, int64_t a_offset, int64_t count) {
    ElemBinary(a, a_offset, a, a_offset, count, 4u, 1.0f, 0.0f);
  }
  void Relu2InPlace(Tensor a, int64_t a_offset, int64_t count) {
    ElemBinary(a, a_offset, a, a_offset, count, 5u, 1.0f, 0.0f);
  }
  void AddScalar(Tensor a, int64_t a_offset, int64_t count, float bias) {
    ElemBinary(a, a_offset, a, a_offset, count, 6u, 1.0f, bias);
  }
  void SoftplusInPlace(Tensor a, int64_t a_offset, int64_t count) {
    ElemBinary(a, a_offset, a, a_offset, count, 7u, 1.0f, 0.0f);
  }
  void SigmoidInPlace(Tensor a, int64_t a_offset, int64_t count) {
    ElemBinary(a, a_offset, a, a_offset, count, 8u, 1.0f, 0.0f);
  }

  virtual void SetMoeDebugHook(const MoeDebugHook* hook) { (void)hook; }

 protected:
  ~Backend() = default;
};

}  // namespace odana::backend
