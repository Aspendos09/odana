// CPU reference backend (see cpu_backend.h). The arithmetic of each operation
// matches the graph of section 4.3 term by term, so native results do not
// change when the graph moves to Backend operations.

#include "backend/cpu_backend.h"

#include "base/math.h"
#include "quants/dequant.h"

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
  for (uint64_t i = 0; i < x.size; ++i) y[i] = x[i] * scale * weight[i];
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
  // GGUF aligns tensor data to 32 bytes, so the cast is aligned.
  return {reinterpret_cast<const float*>(WeightBytes(w).data),
          uint64_t(w.cols * w.rows)};
}

Tensor CpuBackend::Allocate(int64_t rows, int64_t cols) {
  if (count_ >= kMaxTensors) return {0, rows, cols};
  const Span<float> values =
      AllocateSpan<float>(*allocator_, uint64_t(rows * cols));
  if (values.empty()) return {0, rows, cols};  // AllocateSpan zero-fills
  tensors_[count_] = values;
  return {count_++, rows, cols};
}

void CpuBackend::Upload(Tensor t, Span<const float> values) {
  UploadRows(t, 0, values);
}

void CpuBackend::UploadRows(Tensor t, int64_t first_row,
                            Span<const float> values) {
  if (first_row < 0 ||
      uint64_t(first_row * t.cols) + values.size > uint64_t(t.size())) {
    return;
  }
  const Span<float> data = tensors_[t.id];
  const uint64_t base = uint64_t(first_row * t.cols);
  for (uint64_t i = 0; i < values.size; ++i) data[base + i] = values[i];
}

void CpuBackend::Read(Tensor t, int64_t row, Span<float> out) {
  ReadRows(t, row, 1, out);
}

void CpuBackend::ReadRows(Tensor t, int64_t first_row, int64_t rows,
                          Span<float> out) {
  if (rows <= 0 || first_row < 0 || first_row + rows > t.rows ||
      out.size != uint64_t(rows * t.cols)) {
    return;
  }
  const Span<float> data = tensors_[t.id];
  const uint64_t base = uint64_t(first_row * t.cols);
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
  const int64_t row_bytes = quants::RowBytes(w.type, w.cols);
  const Bytes bytes = WeightBytes(w);
  const uint64_t cols = uint64_t(w.cols);
  for (int64_t r = 0; r < w.rows; ++r) {
    quants::Dequantize(w.type,
                       {bytes.data + r * row_bytes, uint64_t(row_bytes)}, row);
    for (int64_t t = 0; t < n; ++t) {
      const float sum = Dot(row, x.Sub(uint64_t(t) * cols, cols));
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
  const Span<float> scores = scores_.Get(*allocator_, first_position + n);
  if (scores.empty()) return;
  const uint64_t d = uint64_t(shape.head_dim);
  const int64_t group = shape.heads / shape.kv_heads;
  for (int64_t r = 0; r < n; ++r) {
    const int64_t last = first_position + r;  // causal: positions 0..last
    for (int64_t h = 0; h < shape.heads; ++h) {
      const uint64_t kv = uint64_t(h / group) * d;
      const Span<const float> qh = Row(q, r).Sub(uint64_t(h) * d, d);
      float max_score = -__builtin_inff();
      for (int64_t t = 0; t <= last; ++t) {
        scores[uint64_t(t)] = Dot(qh, Row(keys, t).Sub(kv, d)) * shape.scale;
        if (scores[uint64_t(t)] > max_score) max_score = scores[uint64_t(t)];
      }
      float total = 0;
      for (int64_t t = 0; t <= last; ++t) {
        float& s = scores[uint64_t(t)];
        s = float(Exp(double(s - max_score)));
        total += s;
      }
      const Span<float> o = Row(out, r).Sub(uint64_t(h) * d, d);
      for (float& v : o) v = 0;
      for (int64_t t = 0; t <= last; ++t) {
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
    const Span<float> angles = Row(table, first_position + r);  // cos, sin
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
      const uint64_t kh = uint64_t(h % shape.k_heads) * k_dim;
      const float g = Softplus(Row(alpha, r)[uint64_t(h)] + bias[uint64_t(h)]) *
                      a[uint64_t(h)];
      DeltaRuleStep(Row(state, h), q.Sub(kh, k_dim), k.Sub(kh, k_dim),
                    v.Sub(uint64_t(h) * v_dim, v_dim), float(Exp(double(g))),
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
      for (int64_t t = 0; t < n; ++t) {
        const Span<float> vh =
            Row(v.tensor, t).Sub(uint64_t(v.offset + g * v.stride), d);
        const float p = scores[uint64_t(t)] / total;
        for (uint64_t i = 0; i < d; ++i) o[i] += p * vh[i];
      }
    }
  }
}

}  // namespace odana::backend
