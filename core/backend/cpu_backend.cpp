// CPU reference backend (see cpu_backend.h). The arithmetic of each operation
// matches the graph of section 4.3 term by term, so native results do not
// change when the graph moves to Backend operations.

#include "backend/cpu_backend.h"

#include "base/math.h"
#include "quants/codec.h"
#include "quants/dequant.h"
#include "quants/hadamard.h"

namespace odana::backend {
namespace {

/// y = x * scale * weight with scale = 1 / sqrt(mean(x^2) + eps); the sum of
/// squares is double (as in section 4.3). x, weight and y have equal sizes;
/// y may alias x.
void RmsNormRow(Span<const float> x, Span<const float> weight, float eps,
                Span<float> y) {
  double sum = 0;
  for (const float v : x) sum += double(v) * v;
  const float scale = float(1.0 / Sqrt(sum / double(x.size) + eps));
  if (weight.empty()) {
    for (uint64_t i = 0; i < x.size; ++i) y[i] = x[i] * scale;
  } else {
    for (uint64_t i = 0; i < x.size; ++i) y[i] = x[i] * scale * weight[i];
  }
}

/// silu(g) = g / (1 + e^-g).
constexpr float Silu(float g) { return g / (1.0f + float(Exp(-double(g)))); }
static_assert(Silu(0) == 0);
static_assert(Near(Silu(1), 0.7310585786300049, 1e-7));

/// sigmoid(x) = 1 / (1 + e^-x).
constexpr float Sigmoid(float x) {
  return 1.0f / (1.0f + float(Exp(-double(x))));
}
static_assert(Sigmoid(0) == 0.5f);

/// Above this input softplus(x) = x to float precision (ggml uses the same
/// cut-off), and e^x would only lose digits.
constexpr float kSoftplusLinear = 20.0f;

/// softplus(x) = ln(1 + e^x).
constexpr float Softplus(float x) {
  return x > kSoftplusLinear ? x : float(Log(1.0 + Exp(double(x))));
}
static_assert(Near(Softplus(0), 0.6931471805599453, 1e-7));

/// Scales x in place to unit L2 norm: x / sqrt(sum(x^2) + eps), eps inside
/// the root as in llama.cpp build_gdn_l2_norm; the sum is double.
void L2NormalizeRow(Span<float> x, float eps) {
  double sum = 0;
  for (const float v : x) sum += double(v) * v;
  const float scale = float(1.0 / Sqrt(sum + eps));
  for (float& v : x) v *= scale;
}

/// a . b in float, index order.
float Dot(Span<const float> a, Span<const float> b) {
  float sum = 0;
  for (uint64_t i = 0; i < a.size; ++i) sum += a[i] * b[i];
  return sum;
}

}  // namespace

Span<float> CpuBackend::Scratch::Get(Allocator& allocator, int64_t size) {
  if (uint64_t(size) > values.size) {
    values = AllocateSpan<float>(allocator, uint64_t(size));
  }
  return values.Sub(0, values.empty() ? 0 : uint64_t(size));
}

void CpuBackend::Attach(const gguf::File& file, Bytes data,
                        Allocator& allocator) {
  file_ = &file;
  data_ = data;
  allocator_ = &allocator;
}

Bytes CpuBackend::WeightBytes(const Weight& w) const {
  const uint64_t offset = file_->tensors[w.index].offset;
  return {data_.data + offset, data_.size - offset};
}

Span<const float> CpuBackend::F32(const Weight& w) const {
  if (w.rows == 0) return {};
  // GGUF aligns tensor data to 32 bytes, so the cast is aligned.
  return {reinterpret_cast<const float*>(WeightBytes(w).data),
          uint64_t(w.cols * w.rows)};
}

Tensor CpuBackend::Allocate(int64_t rows, int64_t cols) {
  uint64_t count = 0;
  if (count_ >= kMaxTensors || rows <= 0 || cols <= 0 ||
      !CheckedMul(uint64_t(rows), uint64_t(cols), &count)) {
    return {0, rows, cols};
  }
  const Span<float> values = AllocateSpan<float>(*allocator_, count);
  if (values.empty()) return {0, rows, cols};  // AllocateSpan zero-fills
  tensors_[count_] = values;
  return {count_++, rows, cols};
}

void CpuBackend::Upload(Tensor t, Span<const float> values) {
  UploadRows(t, 0, values);
}

void CpuBackend::UploadRows(Tensor t, int64_t first_row,
                            Span<const float> values) {
  uint64_t base = 0;
  if (t.id == 0 || t.id >= count_ || first_row < 0 || t.cols < 0 ||
      !CheckedMul(uint64_t(first_row), uint64_t(t.cols), &base) ||
      base > uint64_t(t.size()) || values.size > uint64_t(t.size()) - base) {
    return;
  }
  const Span<float> data = tensors_[t.id];
  for (uint64_t i = 0; i < values.size; ++i) data[base + i] = values[i];
}

void CpuBackend::Read(Tensor t, int64_t row, Span<float> out) {
  ReadRows(t, row, 1, out);
}

void CpuBackend::ReadRows(Tensor t, int64_t first_row, int64_t rows,
                          Span<float> out) {
  int64_t end = 0;
  uint64_t base = 0, expected = 0;
  if (t.id == 0 || t.id >= count_ || rows <= 0 || first_row < 0 || t.cols < 0 ||
      !CheckedAddI64(first_row, rows, &end) || end > t.rows ||
      !CheckedMul(uint64_t(first_row), uint64_t(t.cols), &base) ||
      !CheckedMul(uint64_t(rows), uint64_t(t.cols), &expected) ||
      out.size != expected) {
    return;
  }
  const Span<float> data = tensors_[t.id];
  for (uint64_t i = 0; i < out.size; ++i) out[i] = data[base + i];
}

bool CpuBackend::ReadBytesAt(Tensor t, uint64_t offset, Span<uint8_t> out) {
  if (t.id == 0 || t.id >= count_) return false;
  const Span<float> data = tensors_[t.id];
  const uint64_t bytes = data.size * sizeof(float);
  if (offset > bytes || out.size > bytes - offset) return false;
  const auto* src = reinterpret_cast<const uint8_t*>(data.data) + offset;
  for (uint64_t i = 0; i < out.size; ++i) out[i] = src[i];
  return true;
}

bool CpuBackend::UploadBytesAt(Tensor t, uint64_t offset,
                               Span<const uint8_t> src) {
  if (t.id == 0 || t.id >= count_) return false;
  const Span<float> data = tensors_[t.id];
  const uint64_t bytes = data.size * sizeof(float);
  if (offset > bytes || src.size > bytes - offset) return false;
  auto* dst = reinterpret_cast<uint8_t*>(data.data) + offset;
  for (uint64_t i = 0; i < src.size; ++i) dst[i] = src[i];
  return true;
}

int32_t CpuBackend::Argmax(Tensor t, int64_t row) {
  const Span<float> data = Row(t, row);
  uint64_t best = 0;
  for (uint64_t i = 1; i < data.size; ++i) {
    if (data[i] > data[best]) best = i;
  }
  return int32_t(best);
}

void CpuBackend::Embed(const Weight& w, Span<const int32_t> tokens,
                       Tensor out) {
  const int64_t row_bytes = quants::RowBytes(w.type, w.cols);
  const Bytes bytes = WeightBytes(w);
  for (uint64_t r = 0; r < tokens.size; ++r) {
    const Span<const uint8_t> src{bytes.data + tokens[r] * row_bytes,
                                  uint64_t(row_bytes)};
    quants::Dequantize(w.type, src, Row(out, int64_t(r)));
  }
}

Span<const float> CpuBackend::Normalized(Tensor x, int64_t first, int64_t n,
                                         Norm norm) {
  const Span<float> rows =
      tensors_[x.id].Sub(uint64_t(first * x.cols), uint64_t(n * x.cols));
  if (!norm.enabled) return rows;
  const Span<float> out = norm_.Get(*allocator_, n * x.cols);
  if (out.empty()) return out;
  const uint64_t cols = uint64_t(x.cols);
  for (uint64_t r = 0; r < uint64_t(n); ++r) {
    RmsNormRow(rows.Sub(r * cols, cols), F32(norm.weight), norm.eps,
               out.Sub(r * cols, cols));
  }
  return out;
}

void CpuBackend::Matmul(const Weight& w, Span<const float> x, int64_t n,
                        Span<float> y, int64_t y_stride, Output mode) {
  const Span<float> row = weight_row_.Get(*allocator_, w.cols);
  if (row.empty()) return;
  Span<const float> input = x;
  if (w.type >= 1000u) {
    const quants::CodecTraits* traits = quants::CodecTraitsOf(w.type);
    if (traits != nullptr &&
        traits->transform == quants::InputTransform::kFwht128) {
      const Span<float> tmp = hadamard_.Get(*allocator_, n * w.cols);
      if (tmp.empty() || !quants::HadamardTransformRows(x.data, n, w.cols, 128,
                                                        nullptr, tmp.data)) {
        return;
      }
      input = tmp;
    }
  }
  const int64_t row_bytes = quants::RowBytes(w.type, w.cols);
  const Bytes bytes = WeightBytes(w);
  const uint64_t cols = uint64_t(w.cols);
  for (int64_t r = 0; r < w.rows; ++r) {
    quants::Dequantize(w.type,
                       {bytes.data + r * row_bytes, uint64_t(row_bytes)}, row);
    for (int64_t t = 0; t < n; ++t) {
      const float sum = Dot(row, input.Sub(uint64_t(t) * cols, cols));
      float& out = y[uint64_t(t * y_stride + r)];
      out = mode == Output::kAdd ? out + sum : sum;
    }
  }
}

void CpuBackend::Linear(const Weight& w, Rows x, int64_t n, Norm norm,
                        Output mode, Rows y) {
  const Span<const float> input = Normalized(x.tensor, x.first, n, norm);
  if (input.empty()) return;
  const Span<float> out = tensors_[y.tensor.id].Sub(
      uint64_t(y.first * y.tensor.cols), uint64_t(n * y.tensor.cols));
  Matmul(w, input, n, out, y.tensor.cols, mode);
}

void CpuBackend::GateUp(const Weight& gate, const Weight& up, Tensor x,
                        int64_t n, Norm norm, Tensor out) {
  const Span<const float> input = Normalized(x, 0, n, norm);
  const Span<float> ups = gate_up_.Get(*allocator_, n * up.rows);
  if (input.empty() || ups.empty()) return;
  Matmul(gate, input, n, tensors_[out.id], out.cols, Output::kOverwrite);
  Matmul(up, input, n, ups, up.rows, Output::kOverwrite);
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> g = Row(out, r);
    const Span<float> u = ups.Sub(uint64_t(r * up.rows), uint64_t(up.rows));
    for (uint64_t i = 0; i < uint64_t(gate.rows); ++i) g[i] = Silu(g[i]) * u[i];
  }
}

void CpuBackend::NormRope(Tensor x, int64_t n, Norm norm, int64_t head_dim,
                          Tensor table, int32_t first_position, Rows out) {
  const uint64_t d = uint64_t(head_dim), half = d / 2;
  const Span<const float> weight = F32(norm.weight);
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> angles = Row(table, first_position + r);  // cos, sin
    const Span<float> src = Row(x, r);
    const Span<float> dst = Row(out.tensor, out.first + r);
    for (uint64_t h = 0; h < src.size / d; ++h) {
      const Span<float> head = dst.Sub(h * d, d);
      RmsNormRow(src.Sub(h * d, d), weight, norm.eps, head);
      for (uint64_t i = 0; i < half; ++i) {
        const float c = angles[i], s = angles[half + i];
        const float a = head[i], b = head[i + half];
        head[i] = a * c - b * s;
        head[i + half] = a * s + b * c;
      }
    }
  }
}

void CpuBackend::Attention(Tensor q, int64_t n, Tensor keys, Tensor values,
                           const AttentionShape& shape, int32_t first_position,
                           Tensor out) {
  int64_t max_len = first_position + n;
  if (shape.bidir_end > max_len) max_len = shape.bidir_end;
  const Span<float> scores = scores_.Get(*allocator_, max_len);
  if (scores.empty()) return;
  const uint64_t d = uint64_t(shape.head_dim);
  const int64_t group = shape.heads / shape.kv_heads;
  for (int64_t r = 0; r < n; ++r) {
    const int64_t pos = first_position + r;
    int64_t t_start = (shape.window > 0 && pos - shape.window + 1 > 0)
                          ? pos - shape.window + 1
                          : 0;
    int64_t t_end = pos;
    if (shape.bidir_end > shape.bidir_start && pos >= shape.bidir_start &&
        pos < shape.bidir_end) {
      if (shape.bidir_start < t_start) t_start = shape.bidir_start;
      t_end = shape.bidir_end - 1;
    }
    for (int64_t h = 0; h < shape.heads; ++h) {
      const uint64_t kv = uint64_t(h / group) * d;
      const Span<const float> qh = Row(q, r).Sub(uint64_t(h) * d, d);
      float max_score = -__builtin_inff();
      for (int64_t t = t_start; t <= t_end; ++t) {
        float s = Dot(qh, Row(keys, t).Sub(kv, d)) * shape.scale;
        if (shape.logit_softcap > 0.0f) {
          s = float(double(shape.logit_softcap) *
                    Tanh(double(s) / double(shape.logit_softcap)));
        }
        scores[uint64_t(t)] = s;
        if (s > max_score) max_score = s;
      }
      float total = 0;
      for (int64_t t = t_start; t <= t_end; ++t) {
        float& s = scores[uint64_t(t)];
        s = float(Exp(double(s - max_score)));
        total += s;
      }
      const Span<float> o = Row(out, r).Sub(uint64_t(h) * d, d);
      for (float& v : o) v = 0;
      for (int64_t t = t_start; t <= t_end; ++t) {
        const Span<float> value = Row(values, t).Sub(kv, d);
        const float p = scores[uint64_t(t)] / total;
        for (uint64_t i = 0; i < d; ++i) o[i] += p * value[i];
      }
    }
  }
}

void CpuBackend::HeadNormRope(Heads x, int64_t n, Norm norm, int64_t head_dim,
                              int64_t rope_dims, Tensor table,
                              int32_t first_position, Rows out) {
  const uint64_t d = uint64_t(head_dim), half = uint64_t(rope_dims) / 2;
  const Span<const float> weight = F32(norm.weight);
  const int64_t heads = out.tensor.cols / head_dim;
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> angles =
        half > 0 ? Row(table, first_position + r) : Span<float>{};  // cos, sin
    const Span<float> src = Row(x.tensor, r);
    const Span<float> dst = Row(out.tensor, out.first + r);
    for (int64_t h = 0; h < heads; ++h) {
      const Span<float> head = dst.Sub(uint64_t(h) * d, d);
      RmsNormRow(src.Sub(uint64_t(x.offset + h * x.stride), d), weight,
                 norm.eps, head);
      for (uint64_t i = 0; i < half; ++i) {
        const float c = angles[i], s = angles[half + i];
        const float a = head[i], b = head[i + half];
        head[i] = a * c - b * s;
        head[i + half] = a * s + b * c;
      }
    }
  }
}

void CpuBackend::CopyRows(Tensor src, int64_t n, Rows dst) {
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> from = Row(src, r);
    const Span<float> to = Row(dst.tensor, dst.first + r);
    for (uint64_t i = 0; i < from.size; ++i) to[i] = from[i];
  }
}

void CpuBackend::CopyRowRange(Rows src, int64_t n, Rows dst) {
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> from = Row(src.tensor, src.first + r);
    const Span<float> to = Row(dst.tensor, dst.first + r);
    for (uint64_t i = 0; i < from.size; ++i) to[i] = from[i];
  }
}

void CpuBackend::Copy2D(Tensor src, int64_t src_stride, int64_t src_offset,
                        Tensor dst, int64_t dst_stride, int64_t dst_offset,
                        int64_t rows, int64_t cols) {
  const Span<const float> s = tensors_[src.id];
  const Span<float> d = tensors_[dst.id];
  for (int64_t r = 0; r < rows; ++r) {
    const uint64_t so = uint64_t(src_offset + r * src_stride);
    const uint64_t doff = uint64_t(dst_offset + r * dst_stride);
    for (int64_t c = 0; c < cols; ++c) {
      d[doff + uint64_t(c)] = s[so + uint64_t(c)];
    }
  }
}

void CpuBackend::SigmoidGate(Tensor y, int64_t n, Heads gate,
                             int64_t head_dim) {
  const int64_t heads = y.cols / head_dim;
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> out = Row(y, r);
    const Span<float> g = Row(gate.tensor, r);
    for (int64_t h = 0; h < heads; ++h) {
      for (int64_t i = 0; i < head_dim; ++i) {
        out[uint64_t(h * head_dim + i)] *=
            Sigmoid(g[uint64_t(gate.offset + h * gate.stride + i)]);
      }
    }
  }
}

void CpuBackend::CausalConvSilu(Tensor x, int64_t n, const Weight& kernel,
                                Tensor state, Tensor out) {
  const int64_t taps = kernel.cols, channels = x.cols, history = taps - 1;
  const Span<const float> w = F32(kernel);
  // window rows: the history (old state), then the n inputs, oldest first.
  const Span<float> window =
      conv_window_.Get(*allocator_, (history + n) * channels);
  if (window.empty()) return;
  for (int64_t t = 0; t < history; ++t) {
    const Span<float> src = Row(state, t);
    for (int64_t c = 0; c < channels; ++c)
      window[uint64_t(t * channels + c)] = src[uint64_t(c)];
  }
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> src = Row(x, r);
    for (int64_t c = 0; c < channels; ++c)
      window[uint64_t((history + r) * channels + c)] = src[uint64_t(c)];
  }
  for (int64_t r = 0; r < n; ++r) {  // output r uses window rows r..r+history
    const Span<float> dst = Row(out, r);
    for (int64_t c = 0; c < channels; ++c) {
      float sum = 0;
      for (int64_t j = 0; j < taps; ++j) {
        sum += w[uint64_t(c * taps + j)] *
               window[uint64_t((r + j) * channels + c)];
      }
      dst[uint64_t(c)] = Silu(sum);
    }
  }
  for (int64_t t = 0; t < history; ++t) {  // keep the last `history` inputs
    const Span<float> dst = Row(state, t);
    for (int64_t c = 0; c < channels; ++c)
      dst[uint64_t(c)] = window[uint64_t((n + t) * channels + c)];
  }
}

void CpuBackend::DeltaRuleStep(Span<float> s, Span<const float> q,
                               Span<const float> k, Span<const float> v,
                               float decay, float beta, float scale,
                               Span<float> delta, Span<float> out) {
  const uint64_t k_dim = k.size, v_dim = v.size;
  for (float& value : s) value *= decay;
  for (uint64_t j = 0; j < v_dim; ++j) {  // delta = (v - S^T k) * beta
    float kv = 0;
    for (uint64_t i = 0; i < k_dim; ++i) kv += s[i * v_dim + j] * k[i];
    delta[j] = (v[j] - kv) * beta;
  }
  for (uint64_t i = 0; i < k_dim; ++i) {  // S += k delta^T
    for (uint64_t j = 0; j < v_dim; ++j) s[i * v_dim + j] += k[i] * delta[j];
  }
  for (uint64_t j = 0; j < v_dim; ++j) {  // o = S^T q * scale
    float sum = 0;
    for (uint64_t i = 0; i < k_dim; ++i) sum += s[i * v_dim + j] * q[i];
    out[j] = sum * scale;
  }
}

void CpuBackend::GatedDeltaNet(Tensor qkv, Tensor alpha, Tensor beta, int64_t n,
                               const Weight& dt_bias, const Weight& decay,
                               const DeltaNetShape& shape, Tensor state,
                               Tensor out) {
  const uint64_t k_dim = uint64_t(shape.k_dim), v_dim = uint64_t(shape.v_dim);
  const uint64_t key_width = uint64_t(shape.k_heads) * k_dim;
  // q and k of one token (normalized copies), then delta (v_dim).
  const Span<float> scratch =
      delta_net_.Get(*allocator_, int64_t(2 * key_width + v_dim));
  if (scratch.empty()) return;
  const Span<float> q = scratch.Sub(0, key_width);
  const Span<float> k = scratch.Sub(key_width, key_width);
  const Span<float> delta = scratch.Sub(2 * key_width, v_dim);
  const Span<const float> bias = F32(dt_bias), a = F32(decay);
  // ggml gated_delta_net scales the output by 1 / sqrt(state size).
  const float scale = float(1.0 / Sqrt(double(shape.k_dim)));
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> row = Row(qkv, r);
    for (uint64_t i = 0; i < key_width; ++i) {
      q[i] = row[i];
      k[i] = row[key_width + i];
    }
    for (uint64_t h = 0; h < uint64_t(shape.k_heads); ++h) {
      L2NormalizeRow(q.Sub(h * k_dim, k_dim), shape.eps);
      L2NormalizeRow(k.Sub(h * k_dim, k_dim), shape.eps);
    }
    const Span<float> v =
        row.Sub(2 * key_width, uint64_t(shape.v_heads) * v_dim);
    for (int64_t h = 0; h < shape.v_heads; ++h) {
      const uint64_t kh =
          uint64_t(shape.contiguous_heads
                       ? (h / (shape.v_heads / shape.k_heads))
                       : (h % shape.k_heads)) *
          k_dim;
      const bool apply_decay =
          shape.decay_stride <= 1 || (r % shape.decay_stride) == 0;
      const float decay_val =
          apply_decay
              ? float(Exp(double(Softplus(Row(alpha, r)[uint64_t(h)] +
                                          bias[uint64_t(h)]) *
                                 a[uint64_t(h)])))
              : 1.0f;
      DeltaRuleStep(Row(state, h), q.Sub(kh, k_dim), k.Sub(kh, k_dim),
                    v.Sub(uint64_t(h) * v_dim, v_dim), decay_val,
                    Sigmoid(Row(beta, r)[uint64_t(h)]), scale, delta,
                    Row(out, r).Sub(uint64_t(h) * v_dim, v_dim));
    }
  }
}

void CpuBackend::GatedRmsNorm(Tensor x, int64_t n, Norm norm, int64_t head_dim,
                              Tensor z) {
  const uint64_t d = uint64_t(head_dim);
  const Span<const float> weight = F32(norm.weight);
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> row = Row(x, r);
    const Span<float> gate = Row(z, r);
    for (uint64_t h = 0; h < row.size / d; ++h) {
      const Span<float> head = row.Sub(h * d, d);
      RmsNormRow(head, weight, norm.eps, head);
      for (uint64_t i = 0; i < d; ++i) head[i] *= Silu(gate[h * d + i]);
    }
  }
}

// --- Feature::kQwen4 (ARCHITECTURE 4.10.1).

namespace {

/// build_ple: |g| is clamped to this before its square root.
constexpr float kPleGateMin = 1e-6f;
/// build_moe_ffn: the selected weights' sum is clamped to the smallest
/// normal fp16 before the division.
constexpr float kMoeSumMin = 6.103515625e-5f;

}  // namespace

void CpuBackend::CopyColumns(Tensor src, int64_t n, int64_t first_col,
                             Tensor dst) {
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> from = Row(src, r).Sub(uint64_t(first_col),
                                             uint64_t(dst.cols));
    const Span<float> to = Row(dst, r);
    for (uint64_t i = 0; i < to.size; ++i) to[i] = from[i];
  }
}

void CpuBackend::HcNorm(Tensor x, int64_t n, int64_t hc, Norm norm,
                        Tensor out) {
  const uint64_t dim = uint64_t(x.cols / hc);
  const Span<const float> weight = F32(norm.weight);
  for (int64_t r = 0; r < n; ++r) {
    for (uint64_t s = 0; s < uint64_t(hc); ++s) {
      RmsNormRow(Row(x, r).Sub(s * dim, dim), weight.Sub(s * dim, dim),
                 norm.eps, Row(out, r).Sub(s * dim, dim));
    }
  }
}

void CpuBackend::HcLowRank(Tensor v, int64_t n, int64_t hc, Tensor lo,
                           Tensor weights) {
  const float inv = 1.0f / float(hc);
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> src = Row(v, r);
    const Span<float> low = Row(lo, r);
    for (uint64_t i = 0; i < low.size; ++i) low[i] = Silu(src[i] * inv);
    if (!weights.valid()) continue;
    const Span<float> w = Row(weights, r);
    for (uint64_t s = 0; s < uint64_t(hc); ++s) {
      w[s] = 2.0f * Sigmoid(src[low.size + s] * inv);
    }
  }
}

void CpuBackend::HcMixMean(Tensor xn, Tensor gate, int64_t n, int64_t hc,
                           Tensor out) {
  const uint64_t dim = uint64_t(out.cols);
  const float inv = 1.0f / float(hc);
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> x = Row(xn, r), g = Row(gate, r), o = Row(out, r);
    for (uint64_t i = 0; i < dim; ++i) {
      float sum = 0;
      for (uint64_t s = 0; s < uint64_t(hc); ++s) {
        sum += x[s * dim + i] * Sigmoid(g[s * dim + i]);
      }
      o[i] = sum * inv;
    }
  }
}

void CpuBackend::HcCombine(Tensor res, Tensor block, Tensor weights, int64_t n,
                           int64_t hc) {
  const uint64_t dim = uint64_t(block.cols);
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> x = Row(res, r), b = Row(block, r), w = Row(weights, r);
    for (uint64_t s = 0; s < uint64_t(hc); ++s) {
      for (uint64_t i = 0; i < dim; ++i) x[s * dim + i] += w[s] * b[i];
    }
  }
}

void CpuBackend::PleGate(Tensor key, Tensor query, Tensor value, int64_t n,
                         int64_t hc, Tensor out) {
  const uint64_t dim = uint64_t(value.cols);
  const float inv_sqrt = float(1.0 / Sqrt(double(dim)));
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> v = Row(value, r), o = Row(out, r);
    for (uint64_t s = 0; s < uint64_t(hc); ++s) {
      const float g =
          Dot(Row(key, r).Sub(s * dim, dim), Row(query, r).Sub(s * dim, dim)) *
          inv_sqrt;
      const float abs_g = g < 0 ? -g : g;
      const float mag =
          float(Sqrt(double(abs_g > kPleGateMin ? abs_g : kPleGateMin)));
      const float sign = g > 0 ? 1.0f : (g < 0 ? -1.0f : 0.0f);
      const float gate = Sigmoid(sign * mag);
      for (uint64_t i = 0; i < dim; ++i) o[s * dim + i] = v[i] * gate;
    }
  }
}

void CpuBackend::DilatedConvSiluAdd(Tensor x, int64_t n, const Weight& kernel,
                                    int64_t dilation, Tensor state, Tensor add,
                                    Tensor out) {
  const int64_t taps = kernel.cols, channels = x.cols;
  const int64_t history = (taps - 1) * dilation;
  // window rows: the history (old state), then the n inputs, oldest first;
  // then the kernel as floats.
  const Span<float> scratch = conv_window_.Get(
      *allocator_, (history + n) * channels + taps * channels);
  if (scratch.empty()) return;
  const Span<float> window = scratch.Sub(0, uint64_t((history + n) * channels));
  const Span<float> w = scratch.Sub(window.size, uint64_t(taps * channels));
  const int64_t row_bytes = quants::RowBytes(kernel.type, taps);
  const Bytes bytes = WeightBytes(kernel);
  for (int64_t c = 0; c < channels; ++c) {
    quants::Dequantize(kernel.type,
                       {bytes.data + c * row_bytes, uint64_t(row_bytes)},
                       w.Sub(uint64_t(c * taps), uint64_t(taps)));
  }
  for (int64_t t = 0; t < history; ++t) {
    const Span<float> src = Row(state, t);
    for (int64_t c = 0; c < channels; ++c)
      window[uint64_t(t * channels + c)] = src[uint64_t(c)];
  }
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> src = Row(x, r);
    for (int64_t c = 0; c < channels; ++c)
      window[uint64_t((history + r) * channels + c)] = src[uint64_t(c)];
  }
  for (int64_t r = 0; r < n; ++r) {  // input r is window row history + r
    const Span<float> dst = Row(out, r), extra = Row(add, r);
    for (int64_t c = 0; c < channels; ++c) {
      float sum = 0;
      for (int64_t k = 0; k < taps; ++k) {
        const int64_t at = history + r - (taps - 1 - k) * dilation;
        sum += w[uint64_t(c * taps + k)] * window[uint64_t(at * channels + c)];
      }
      dst[uint64_t(c)] += extra[uint64_t(c)] + Silu(sum);
    }
  }
  for (int64_t t = 0; t < history; ++t) {  // keep the last `history` inputs
    const Span<float> dst = Row(state, t);
    for (int64_t c = 0; c < channels; ++c)
      dst[uint64_t(c)] = window[uint64_t((n + t) * channels + c)];
  }
}

void CpuBackend::SigmoidGatedRmsNorm(Tensor x, int64_t n, Norm norm,
                                     int64_t head_dim, Tensor z) {
  const uint64_t d = uint64_t(head_dim);
  const Span<const float> weight = F32(norm.weight);
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> row = Row(x, r);
    const Span<float> gate = Row(z, r);
    for (uint64_t h = 0; h < row.size / d; ++h) {
      const Span<float> head = row.Sub(h * d, d);
      RmsNormRow(head, weight, norm.eps, head);
      for (uint64_t i = 0; i < d; ++i) head[i] *= Sigmoid(gate[h * d + i]);
    }
  }
}

void CpuBackend::MatvecRows(const Weight& w, int64_t first_row,
                            Span<const float> x, Span<float> out) {
  const Span<float> row = weight_row_.Get(*allocator_, w.cols);
  if (row.empty()) return;
  const int64_t row_bytes = quants::RowBytes(w.type, w.cols);
  const Bytes bytes = WeightBytes(w);
  for (uint64_t i = 0; i < out.size; ++i) {
    const int64_t r = first_row + int64_t(i);
    quants::Dequantize(w.type, {bytes.data + r * row_bytes, uint64_t(row_bytes)},
                       row);
    out[i] = Dot(row, x);
  }
}

void CpuBackend::MoeSoftmaxFfn(Tensor x, int64_t n, const Weight& router,
                               const Weight& gate, const Weight& up,
                               const Weight& down, int64_t used, Output mode,
                               Rows out) {
  const int64_t experts = router.rows, ff = gate.rows / experts;
  const uint64_t dim = uint64_t(x.cols);
  // probs (experts), chosen flags (experts), gate (ff), up (ff), y (dim).
  const Span<float> scratch =
      moe_.Get(*allocator_, 2 * experts + 2 * ff + int64_t(dim));
  if (scratch.empty()) return;
  const Span<float> probs = scratch.Sub(0, uint64_t(experts));
  const Span<float> chosen = scratch.Sub(uint64_t(experts), uint64_t(experts));
  const Span<float> g = scratch.Sub(uint64_t(2 * experts), uint64_t(ff));
  const Span<float> u = scratch.Sub(uint64_t(2 * experts + ff), uint64_t(ff));
  const Span<float> y = scratch.Sub(uint64_t(2 * experts + 2 * ff), dim);
  const auto is_masked = [&](int64_t e) {
    if (moe_debug_hook_ == nullptr || moe_debug_hook_->mask.size != 8) {
      return false;
    }
    const uint32_t w = moe_debug_hook_->mask[uint64_t(e >> 5)];
    return (w & (1u << (e & 31))) != 0u;
  };
  for (int64_t r = 0; r < n; ++r) {
    const Span<const float> h = Row(x, r);
    Matmul(router, h, 1, probs, experts, Output::kOverwrite);
    float max_logit = -1e38f;
    bool any_unmasked = false;
    for (int64_t e = 0; e < experts; ++e) {
      if (is_masked(e)) continue;
      if (!any_unmasked || probs[uint64_t(e)] > max_logit) {
        max_logit = probs[uint64_t(e)];
        any_unmasked = true;
      }
    }
    if (!any_unmasked) continue;
    float total = 0;
    for (int64_t e = 0; e < experts; ++e) {
      if (is_masked(e)) {
        probs[uint64_t(e)] = 0.0f;
        continue;
      }
      probs[uint64_t(e)] = float(Exp(double(probs[uint64_t(e)] - max_logit)));
      total += probs[uint64_t(e)];
    }
    if (!(total > 0.0f) || !IsFiniteF32(total)) continue;
    for (float& p : probs) p /= total;
    // The `used` largest, ties to the lower index (top-k order is free).
    for (float& c : chosen) c = 0;
    float picked = 0;
    const int64_t k_top = used < experts ? used : experts;
    int32_t captured = 0;
    const bool capture = (r == n - 1 && moe_debug_hook_ != nullptr &&
                          moe_debug_hook_->out_count != nullptr);
    for (int64_t k = 0; k < k_top; ++k) {
      int64_t best = -1;
      for (int64_t e = 0; e < experts; ++e) {
        if (is_masked(e)) continue;
        if (chosen[uint64_t(e)] == 0 &&
            (best < 0 || probs[uint64_t(e)] > probs[uint64_t(best)]))
          best = e;
      }
      if (best < 0) break;
      chosen[uint64_t(best)] = 1;
      picked += probs[uint64_t(best)];
      if (capture && uint64_t(captured) < moe_debug_hook_->out_ids.size &&
          uint64_t(captured) < moe_debug_hook_->out_weights.size) {
        moe_debug_hook_->out_ids[uint64_t(captured)] = int32_t(best);
        moe_debug_hook_->out_weights[uint64_t(captured)] = probs[uint64_t(best)];
        ++captured;
      }
    }
    const float norm = picked > kMoeSumMin ? picked : kMoeSumMin;
    if (capture) {
      for (int32_t k = 0; k < captured; ++k) {
        moe_debug_hook_->out_weights[uint64_t(k)] /= norm;
      }
      *moe_debug_hook_->out_count = captured;
    }
    for (float& v : y) v = 0;
    for (int64_t e = 0; e < experts; ++e) {
      if (chosen[uint64_t(e)] == 0) continue;
      MatvecRows(gate, e * ff, h, g);
      MatvecRows(up, e * ff, h, u);
      for (uint64_t i = 0; i < uint64_t(ff); ++i) g[i] = Silu(g[i]) * u[i];
      const float weight = probs[uint64_t(e)] / norm;
      const Span<float> row = weight_row_.Get(*allocator_, down.cols);
      const int64_t row_bytes = quants::RowBytes(down.type, down.cols);
      const Bytes bytes = WeightBytes(down);
      for (uint64_t i = 0; i < dim; ++i) {  // y += weight * down_e g
        const int64_t dr = e * int64_t(dim) + int64_t(i);
        quants::Dequantize(down.type,
                           {bytes.data + dr * row_bytes, uint64_t(row_bytes)},
                           row);
        y[i] += weight * Dot(row, g);
      }
    }
    const Span<float> dst = Row(out.tensor, out.first + r);
    for (uint64_t i = 0; i < dim; ++i) {
      dst[i] = mode == Output::kAdd ? dst[i] + y[i] : y[i];
    }
  }
}

void CpuBackend::ScaleRowsBySigmoid(Tensor y, int64_t n, Tensor s) {
  for (int64_t r = 0; r < n; ++r) {
    const float scale = Sigmoid(Row(s, r)[0]);
    for (float& v : Row(y, r)) v *= scale;
  }
}

void CpuBackend::IndexerPool(Tensor raw, int64_t first_block, int64_t blocks,
                             int64_t ratio, Norm norm, int64_t rope_dims,
                             Tensor table, Tensor pooled) {
  const uint64_t d = uint64_t(raw.cols), half = uint64_t(rope_dims) / 2;
  const Span<const float> weight = F32(norm.weight);
  for (int64_t b = first_block; b < first_block + blocks; ++b) {
    const Span<float> dst = Row(pooled, b);
    for (uint64_t i = 0; i < d; ++i) {
      float sum = 0;
      for (int64_t m = 0; m < ratio; ++m) sum += Row(raw, b * ratio + m)[i];
      dst[i] = sum / float(ratio);
    }
    RmsNormRow(dst, weight, norm.eps, dst);
    const Span<float> angles = Row(table, b * ratio);  // cos, sin
    for (uint64_t i = 0; i < half; ++i) {
      const float c = angles[i], s = angles[half + i];
      const float a = dst[i], v = dst[i + half];
      dst[i] = a * c - v * s;
      dst[i + half] = a * s + v * c;
    }
  }
}

void CpuBackend::AttendRows(Tensor q, int64_t r, Tensor keys, Tensor values,
                            const AttentionShape& shape,
                            Span<const int32_t> rows, Tensor out) {
  const Span<float> scores = scores_.Get(*allocator_, int64_t(rows.size));
  if (scores.empty()) return;
  const uint64_t d = uint64_t(shape.head_dim);
  const int64_t group = shape.heads / shape.kv_heads;
  for (int64_t h = 0; h < shape.heads; ++h) {
    const uint64_t kv = uint64_t(h / group) * d;
    const Span<const float> qh = Row(q, r).Sub(uint64_t(h) * d, d);
    float max_score = -__builtin_inff();
    for (uint64_t i = 0; i < rows.size; ++i) {
      scores[i] = Dot(qh, Row(keys, rows[i]).Sub(kv, d)) * shape.scale;
      if (scores[i] > max_score) max_score = scores[i];
    }
    float total = 0;
    for (uint64_t i = 0; i < rows.size; ++i) {
      scores[i] = float(Exp(double(scores[i] - max_score)));
      total += scores[i];
    }
    const Span<float> o = Row(out, r).Sub(uint64_t(h) * d, d);
    for (float& v : o) v = 0;
    for (uint64_t i = 0; i < rows.size; ++i) {
      const Span<float> value = Row(values, rows[i]).Sub(kv, d);
      const float p = scores[i] / total;
      for (uint64_t j = 0; j < d; ++j) o[j] += p * value[j];
    }
  }
}

void CpuBackend::QsaAttention(Tensor q, int64_t n, Tensor keys, Tensor values,
                              const AttentionShape& shape,
                              int32_t first_position, Tensor index_q,
                              Tensor pooled, const QsaShape& qsa, Tensor out) {
  const int64_t last = first_position + n - 1;
  const int64_t max_blocks = (last + 1) / qsa.ratio;
  // block scores (max_blocks), then chosen flags (max_blocks).
  const Span<float> scratch = qsa_.Get(*allocator_, 2 * max_blocks + 1);
  if (uint64_t(last + 1) > qsa_rows_.size) {
    qsa_rows_ = AllocateSpan<int32_t>(*allocator_, uint64_t(last + 1));
  }
  if (scratch.empty() || qsa_rows_.empty()) return;
  const uint64_t d = uint64_t(qsa.index_dim);
  const float scale = float(1.0 / Sqrt(double(qsa.index_dim)));
  for (int64_t r = 0; r < n; ++r) {
    const int64_t p = first_position + r;
    const int64_t visible = (p + 1) / qsa.ratio;
    const Span<float> score = scratch.Sub(0, uint64_t(visible));
    const Span<float> chosen = scratch.Sub(uint64_t(max_blocks), uint64_t(visible));
    for (int64_t b = 0; b < visible; ++b) {
      float sum = 0;
      for (int64_t h = 0; h < qsa.index_heads; ++h) {
        const float dot = Dot(Row(index_q, r).Sub(uint64_t(h) * d, d),
                              Row(pooled, b));
        sum += dot > 0 ? dot : 0;
      }
      score[uint64_t(b)] = sum * scale;
      chosen[uint64_t(b)] = 0;
    }
    const int64_t top = visible < qsa.top_blocks ? visible : qsa.top_blocks;
    for (int64_t k = 0; k < top; ++k) {  // ties to the lower block
      int64_t best = -1;
      for (int64_t b = 0; b < visible; ++b) {
        if (chosen[uint64_t(b)] == 0 &&
            (best < 0 || score[uint64_t(b)] > score[uint64_t(best)]))
          best = b;
      }
      chosen[uint64_t(best)] = 1;
    }
    uint64_t count = 0;
    for (int64_t b = 0; b < visible; ++b) {
      if (chosen[uint64_t(b)] == 0) continue;
      for (int64_t m = 0; m < qsa.ratio; ++m)
        qsa_rows_[count++] = int32_t(b * qsa.ratio + m);
    }
    for (int64_t t = visible * qsa.ratio; t <= p; ++t)
      qsa_rows_[count++] = int32_t(t);
    AttendRows(q, r, keys, values, shape, qsa_rows_.Sub(0, count), out);
  }
}

// --- Feature::kVision (ARCHITECTURE 4.8).

void CpuBackend::LayerNorm(Tensor x, int64_t n, const Weight& w,
                           const Weight& b, float eps, Rows out) {
  const Span<const float> weight = F32(w), bias = F32(b);
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> src = Row(x, r);
    const Span<float> dst = Row(out.tensor, out.first + r);
    double mean = 0, var = 0;
    for (const float v : src) mean += v;
    mean /= double(src.size);
    for (const float v : src) var += (v - mean) * (v - mean);
    var /= double(src.size);
    const double scale = 1.0 / Sqrt(var + eps);
    for (uint64_t i = 0; i < src.size; ++i) {
      dst[i] = float((src[i] - mean) * scale) * weight[i] + bias[i];
    }
  }
}

void CpuBackend::AddBias(Rows y, int64_t n, const Weight& bias) {
  const Span<const float> b = F32(bias);
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> row = Row(y.tensor, y.first + r);
    for (uint64_t i = 0; i < row.size; ++i) row[i] += b[i];
  }
}

void CpuBackend::AddScaled(Tensor x, int64_t n, const Weight& scale, Rows y) {
  const Span<const float> s = F32(scale);
  for (int64_t r = 0; r < n; ++r) {
    const Span<const float> src = Row(x, r);
    const Span<float> dst = Row(y.tensor, y.first + r);
    for (uint64_t i = 0; i < dst.size; ++i) dst[i] += s[i] * src[i];
  }
}

void CpuBackend::Gelu(Tensor x, int64_t n, GeluKind kind) {
  // gelu_tanh: 0.5 v (1 + tanh(sqrt(2/pi) (v + 0.044715 v^3)));
  // gelu_erf: 0.5 v (1 + erf(v / sqrt 2)).
  constexpr double kSqrtTwoOverPi = 0.79788456080286535588;
  constexpr double kCubic = 0.044715;
  constexpr double kInvSqrtTwo = 0.70710678118654752440;
  const Span<float> values = tensors_[x.id].Sub(0, uint64_t(n * x.cols));
  for (float& v : values) {
    const double d = v;
    const double inner = kind == GeluKind::kTanh
                             ? Tanh(kSqrtTwoOverPi * (d + kCubic * d * d * d))
                             : Erf(d * kInvSqrtTwo);
    v = float(0.5 * d * (1 + inner));
  }
}

void CpuBackend::EmbedBlend(const Weight& table, Span<const int32_t> index,
                            Span<const float> weights, int64_t taps,
                            Tensor out) {
  const Span<const float> t = F32(table);
  const uint64_t cols = uint64_t(table.cols);
  for (int64_t r = 0; r < out.rows; ++r) {
    const Span<float> dst = Row(out, r);
    for (float& v : dst) v = 0;
    for (int64_t k = 0; k < taps; ++k) {
      const uint64_t at = uint64_t(r * taps + k);
      const Span<const float> src = t.Sub(uint64_t(index[at]) * cols, cols);
      for (uint64_t i = 0; i < cols; ++i) dst[i] += weights[at] * src[i];
    }
  }
}

void CpuBackend::Rope(Heads x, int64_t n, int64_t head_dim, int64_t rope_dims,
                      Tensor table, int64_t table_first, Rows out,
                      bool normal_pairs) {
  const uint64_t d = uint64_t(head_dim), half = uint64_t(rope_dims) / 2;
  const int64_t heads = out.tensor.cols / head_dim;
  for (int64_t r = 0; r < n; ++r) {
    const Span<float> angles = Row(table, table_first + r);  // cos, sin
    const Span<float> src = Row(x.tensor, r);
    const Span<float> dst = Row(out.tensor, out.first + r);
    for (int64_t h = 0; h < heads; ++h) {
      const Span<float> in = src.Sub(uint64_t(x.offset + h * x.stride), d);
      const Span<float> head = dst.Sub(uint64_t(h) * d, d);
      for (uint64_t i = 0; i < d; ++i) head[i] = in[i];
      for (uint64_t i = 0; i < half; ++i) {
        const float c = angles[i], s = angles[half + i];
        const uint64_t i0 = normal_pairs ? 2 * i : i;
        const uint64_t i1 = normal_pairs ? 2 * i + 1 : i + half;
        const float a = head[i0], b = head[i1];
        head[i0] = a * c - b * s;
        head[i1] = a * s + b * c;
      }
    }
  }
}

void CpuBackend::FullAttention(Heads q, Heads k, Heads v, int64_t n,
                               const AttentionShape& shape, Tensor out) {
  const Span<float> scores = scores_.Get(*allocator_, n);
  if (scores.empty()) return;
  const uint64_t d = uint64_t(shape.head_dim);
  const int64_t group = shape.heads / shape.kv_heads;
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t h = 0; h < shape.heads; ++h) {
      const int64_t g = h / group;
      const Span<const float> qh =
          Row(q.tensor, r).Sub(uint64_t(q.offset + h * q.stride), d);
      float max_score = -__builtin_inff();
      for (int64_t t = 0; t < n; ++t) {
        const Span<const float> kh =
            Row(k.tensor, t).Sub(uint64_t(k.offset + g * k.stride), d);
        scores[uint64_t(t)] = Dot(qh, kh) * shape.scale;
        if (scores[uint64_t(t)] > max_score) max_score = scores[uint64_t(t)];
      }
      float total = 0;
      for (int64_t t = 0; t < n; ++t) {
        float& s = scores[uint64_t(t)];
        s = float(Exp(double(s - max_score)));
        total += s;
      }
      const Span<float> o = Row(out, r).Sub(uint64_t(h) * d, d);
      for (float& value : o) value = 0;
      if (!(total > 0.0f) || !IsFiniteF32(total)) continue;
      for (int64_t t = 0; t < n; ++t) {
        const Span<float> vh =
            Row(v.tensor, t).Sub(uint64_t(v.offset + g * v.stride), d);
        const float p = scores[uint64_t(t)] / total;
        for (uint64_t i = 0; i < d; ++i) o[i] += p * vh[i];
      }
    }
  }
}

void CpuBackend::HadamardTransform(Tensor x, int64_t n, int64_t block_size,
                                   const Weight* signs, Tensor out) {
  const float* sign_ptr = signs != nullptr ? F32(*signs).data : nullptr;
  quants::HadamardTransformRows(tensors_[x.id].data, n, x.cols, block_size,
                                sign_ptr, tensors_[out.id].data);
}

void CpuBackend::Softcap(Tensor x, int64_t count, float cap) {
  if (cap <= 0.0f) return;
  const Span<float> data = tensors_[x.id].Sub(0, uint64_t(count));
  for (float& v : data) v = float(double(cap) * Tanh(double(v) / double(cap)));
}

void CpuBackend::Clamp(Tensor x, int64_t count, float lo, float hi) {
  const Span<float> data = tensors_[x.id].Sub(0, uint64_t(count));
  for (float& v : data) {
    if (v < lo) v = lo;
    if (v > hi) v = hi;
  }
}

void CpuBackend::ElemBinary(Tensor a, int64_t a_offset, Tensor b,
                            int64_t b_offset, int64_t count, uint32_t op,
                            float scale_a, float scale_b, int64_t b_wrap) {
  const uint64_t b_len = uint64_t(b_wrap > 0 ? b_wrap : count);
  const Span<float> da = tensors_[a.id].Sub(uint64_t(a_offset), uint64_t(count));
  const Span<const float> db = tensors_[b.id].Sub(uint64_t(b_offset), b_len);
  const uint64_t wrap = uint64_t(b_wrap);
  if (op == 0u) {
    for (uint64_t i = 0; i < uint64_t(count); ++i)
      da[i] *= db[wrap > 0 ? (i % wrap) : i] * scale_b;
  } else if (op == 1u) {
    for (uint64_t i = 0; i < uint64_t(count); ++i)
      da[i] = scale_a * da[i] + scale_b * db[wrap > 0 ? (i % wrap) : i];
  } else if (op == 2u) {
    for (uint64_t i = 0; i < uint64_t(count); ++i) da[i] *= scale_a;
  } else if (op == 3u) {
    for (uint64_t i = 0; i < uint64_t(count); ++i)
      da[i] *= Sigmoid(db[wrap > 0 ? (i % wrap) : i]);
  } else if (op == 4u) {
    for (uint64_t i = 0; i < uint64_t(count); ++i) da[i] = Silu(da[i]);
  } else if (op == 5u) {
    for (uint64_t i = 0; i < uint64_t(count); ++i) {
      const float r = da[i] > 0.0f ? da[i] : 0.0f;
      da[i] = r * r;
    }
  } else if (op == 6u) {
    for (uint64_t i = 0; i < uint64_t(count); ++i)
      da[i] = scale_a * da[i] + scale_b;
  } else if (op == 7u) {
    for (uint64_t i = 0; i < uint64_t(count); ++i) da[i] = Softplus(da[i]);
  } else if (op == 8u) {
    for (uint64_t i = 0; i < uint64_t(count); ++i) da[i] = Sigmoid(da[i]);
  }
}

void CpuBackend::RmsNormRows(Tensor x, int64_t n, Norm norm, Rows out) {
  const Span<const float> w = F32(norm.weight);
  for (int64_t r = 0; r < n; ++r) {
    RmsNormRow(Row(x, r), w, norm.eps, Row(out.tensor, out.first + r));
  }
}

}  // namespace odana::backend
