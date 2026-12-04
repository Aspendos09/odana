// Qwen3 decoder (see qwen3.h).

#include "engine/qwen3.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <string_view>

#include "engine/quants.h"

namespace odana::engine {
namespace {

/// A numeric metadata value as double; NaN when missing.
double Number(const gguf::File& file, std::string_view key) {
  const gguf::Kv* kv = gguf::FindKey(file, {key.data(), key.size()});
  if (kv == nullptr) return NAN;
  uint64_t u = 0;
  int64_t i = 0;
  double f = 0;
  if (gguf::ReadUint(file.bytes, kv->type, kv->value_offset, &u))
    return double(u);
  if (gguf::ReadInt(file.bytes, kv->type, kv->value_offset, &i))
    return double(i);
  if (gguf::ReadFloat(file.bytes, kv->type, kv->value_offset, &f)) return f;
  return NAN;
}

/// The tensor called name, or an empty Matrix.
Matrix Find(const gguf::File& file, const std::string& name) {
  for (const gguf::TensorInfo& t : file.tensors) {
    if (std::string_view(
            reinterpret_cast<const char*>(file.bytes.data + t.name_offset),
            t.name_size) == name) {
      return {file.bytes.data + file.data_offset + t.offset, t.type, t.dims[0],
              t.dims[1] * t.dims[2] * t.dims[3]};
    }
  }
  return {};
}

/// y = x / rms(x) * weight, n values.
void RmsNorm(const float* x, const float* weight, int64_t n, float eps,
             float* y) {
  double sum = 0;
  for (int64_t i = 0; i < n; ++i) sum += double(x[i]) * x[i];
  const float scale = float(1.0 / std::sqrt(sum / double(n) + eps));
  for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * weight[i];
}

/// NEOX rotary embedding of one head in place.
void Rope(float* head, int64_t head_dim, int32_t position, float base) {
  const int64_t half = head_dim / 2;
  for (int64_t i = 0; i < half; ++i) {
    const double angle =
        position * std::pow(double(base), -2.0 * double(i) / double(head_dim));
    const float c = float(std::cos(angle)), s = float(std::sin(angle));
    const float a = head[i], b = head[i + half];
    head[i] = a * c - b * s;
    head[i + half] = a * s + b * c;
  }
}

const float* F32(const Matrix& m) {
  return reinterpret_cast<const float*>(m.data);
}

}  // namespace

std::string Qwen3::Load(const char* path) {
  const int fd = open(path, O_RDONLY);
  if (fd < 0) return "cannot open model file";
  struct stat st {};
  fstat(fd, &st);
  void* map = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (map == MAP_FAILED) return "mmap failed";
  const auto status =
      gguf::Parse({static_cast<const uint8_t*>(map), uint64_t(st.st_size)},
                  uint64_t(st.st_size), Heap(), &file_);
  if (status != gguf::Status::kOk)
    return std::string("GGUF: ") + gguf::StatusName(status);
  const std::string a = "qwen3.";
  dim_ = int64_t(Number(file_, a + "embedding_length"));
  ffn_ = int64_t(Number(file_, a + "feed_forward_length"));
  heads_ = int64_t(Number(file_, a + "attention.head_count"));
  kv_heads_ = int64_t(Number(file_, a + "attention.head_count_kv"));
  head_dim_ = int64_t(Number(file_, a + "attention.key_length"));
  eps_ = float(Number(file_, a + "attention.layer_norm_rms_epsilon"));
  rope_base_ = float(Number(file_, a + "rope.freq_base"));
  const int64_t n_layers = int64_t(Number(file_, a + "block_count"));
  if (n_layers <= 0 || dim_ <= 0 || heads_ <= 0 || head_dim_ <= 0)
    return "not a qwen3 model";
  embed_ = Find(file_, "token_embd.weight");
  output_norm_ = Find(file_, "output_norm.weight");
  output_ = Find(file_, "output.weight");
  if (output_.data == nullptr) output_ = embed_;  // tied embeddings
  for (int64_t i = 0; i < n_layers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    layers_.push_back(
        {Find(file_, p + "attn_norm.weight"), Find(file_, p + "attn_q.weight"),
         Find(file_, p + "attn_k.weight"), Find(file_, p + "attn_v.weight"),
         Find(file_, p + "attn_q_norm.weight"),
         Find(file_, p + "attn_k_norm.weight"),
         Find(file_, p + "attn_output.weight"),
         Find(file_, p + "ffn_norm.weight"), Find(file_, p + "ffn_gate.weight"),
         Find(file_, p + "ffn_up.weight"), Find(file_, p + "ffn_down.weight")});
    if (layers_.back().down.data == nullptr)
      return "missing tensors in layer " + std::to_string(i);
  }
  if (!tokenizer_.Load(file_)) return "missing tokenizer";
  const int64_t kv_dim = kv_heads_ * head_dim_;
  x_.resize(dim_);
  h_.resize(dim_);
  q_.resize(heads_ * head_dim_);
  k_.resize(kv_dim);
  v_.resize(kv_dim);
  att_.resize(heads_ * head_dim_);
  ffn_a_.resize(ffn_);
  ffn_b_.resize(ffn_);
  row_.resize(std::max(std::max(dim_, ffn_), heads_ * head_dim_));
  logits_.resize(output_.rows);
  key_cache_.resize(size_t(n_layers) * kMaxContext * kv_dim);
  value_cache_.resize(key_cache_.size());
  return "";
}

void Qwen3::Matvec(const Matrix& w, const float* x, float* y) {
  const int64_t row_bytes = RowBytes(w.type, w.cols);
  for (int64_t r = 0; r < w.rows; ++r) {
    Dequantize(w.type, w.data + r * row_bytes, w.cols, row_.data());
    float sum = 0;
    for (int64_t c = 0; c < w.cols; ++c) sum += row_[c] * x[c];
    y[r] = sum;
  }
}

void Qwen3::Attention(int layer, int32_t position) {
  const Layer& l = layers_[layer];
  RmsNorm(x_.data(), F32(l.attn_norm), dim_, eps_, h_.data());
  Matvec(l.q, h_.data(), q_.data());
  Matvec(l.k, h_.data(), k_.data());
  Matvec(l.v, h_.data(), v_.data());
  for (int64_t h = 0; h < heads_; ++h) {
    float* head = q_.data() + h * head_dim_;
    RmsNorm(head, F32(l.q_norm), head_dim_, eps_, head);
    Rope(head, head_dim_, position, rope_base_);
  }
  for (int64_t h = 0; h < kv_heads_; ++h) {
    float* head = k_.data() + h * head_dim_;
    RmsNorm(head, F32(l.k_norm), head_dim_, eps_, head);
    Rope(head, head_dim_, position, rope_base_);
  }
  const int64_t kv_dim = kv_heads_ * head_dim_;
  float* keys = key_cache_.data() + size_t(layer) * kMaxContext * kv_dim;
  float* values = value_cache_.data() + size_t(layer) * kMaxContext * kv_dim;
  std::copy(k_.begin(), k_.end(), keys + int64_t(position) * kv_dim);
  std::copy(v_.begin(), v_.end(), values + int64_t(position) * kv_dim);
  const float scale = 1.0f / std::sqrt(float(head_dim_));
  std::vector<float> scores(size_t(position) + 1);
  for (int64_t h = 0; h < heads_; ++h) {
    const int64_t kv = h / (heads_ / kv_heads_);
    const float* q = q_.data() + h * head_dim_;
    float max_score = -INFINITY;
    for (int32_t t = 0; t <= position; ++t) {
      const float* k = keys + int64_t(t) * kv_dim + kv * head_dim_;
      float dot = 0;
      for (int64_t i = 0; i < head_dim_; ++i) dot += q[i] * k[i];
      scores[t] = dot * scale;
      max_score = std::max(max_score, scores[t]);
    }
    float total = 0;
    for (float& s : scores) total += (s = std::exp(s - max_score));
    float* out = att_.data() + h * head_dim_;
    std::fill(out, out + head_dim_, 0.0f);
    for (int32_t t = 0; t <= position; ++t) {
      const float* v = values + int64_t(t) * kv_dim + kv * head_dim_;
      const float p = scores[t] / total;
      for (int64_t i = 0; i < head_dim_; ++i) out[i] += p * v[i];
    }
  }
  Matvec(l.out, att_.data(), h_.data());
  for (int64_t i = 0; i < dim_; ++i) x_[i] += h_[i];
}

void Qwen3::FeedForward(const Layer& l) {
  RmsNorm(x_.data(), F32(l.ffn_norm), dim_, eps_, h_.data());
  Matvec(l.gate, h_.data(), ffn_a_.data());
  Matvec(l.up, h_.data(), ffn_b_.data());
  for (int64_t i = 0; i < ffn_; ++i) {
    const float g = ffn_a_[i];
    ffn_a_[i] = g / (1.0f + std::exp(-g)) * ffn_b_[i];  // silu(gate) * up
  }
  Matvec(l.down, ffn_a_.data(), h_.data());
  for (int64_t i = 0; i < dim_; ++i) x_[i] += h_[i];
}

int32_t Qwen3::Step(int32_t token, int32_t position) {
  if (position < 0 || position >= kMaxContext) return -1;
  const int64_t row_bytes = RowBytes(embed_.type, embed_.cols);
  Dequantize(embed_.type, embed_.data + int64_t(token) * row_bytes, dim_,
             x_.data());
  for (size_t l = 0; l < layers_.size(); ++l) {
    Attention(int(l), position);
    FeedForward(layers_[l]);
  }
  RmsNorm(x_.data(), F32(output_norm_), dim_, eps_, h_.data());
  Matvec(output_, h_.data(), logits_.data());
  return int32_t(std::max_element(logits_.begin(), logits_.end()) -
                 logits_.begin());
}

}  // namespace odana::engine
