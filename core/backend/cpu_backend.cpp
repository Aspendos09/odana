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
  const Span<float> values = AllocateSpan<float>(*allocator_, uint64_t(rows * cols));
  if (values.empty()) return {0, rows, cols};  // AllocateSpan zero-fills
  tensors_[count_] = values;
  return {count_++, rows, cols};
}

void CpuBackend::Upload(Tensor t, Span<const float> values) {
  const Span<float> data = tensors_[t.id];
  for (uint64_t i = 0; i < data.size; ++i) data[i] = values[i];
}

void CpuBackend::Read(Tensor t, int64_t row, Span<float> out) {
  const Span<float> data = Row(t, row);
  for (uint64_t i = 0; i < data.size; ++i) out[i] = data[i];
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
    quants::Dequantize(w.type, {bytes.data + r * row_bytes, uint64_t(row_bytes)},
                       row);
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

}  // namespace odana::backend
