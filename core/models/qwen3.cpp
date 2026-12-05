// Qwen3 decoder graph (see qwen3.h).

#include "models/qwen3.h"

#include "base/math.h"

namespace odana::models {
namespace {

using backend::Weight;

constexpr uint64_t kNameCapacity = 64;  // GGUF tensor names are < 64 bytes

/// A tensor name built from parts ("blk." + layer + ".attn_q.weight").
struct Name {
  char text[kNameCapacity] = {};
  uint64_t size = 0;

  Name& Add(Str part) {
    for (uint64_t i = 0; i < part.size && size < kNameCapacity; ++i) {
      text[size++] = part.data[i];
    }
    return *this;
  }
  Name& Add(int64_t number) {
    char digits[20];
    int count = 0;
    do {
      digits[count++] = char('0' + number % 10);
      number /= 10;
    } while (number > 0);
    while (count > 0 && size < kNameCapacity) text[size++] = digits[--count];
    return *this;
  }
  Str view() const { return {text, size}; }
};

/// The tensor called name as a Weight; found is set false when absent.
Weight FindWeight(const gguf::File& file, Str name, bool* found) {
  for (uint64_t i = 0; i < file.tensors.size; ++i) {
    const gguf::TensorInfo& t = file.tensors[i];
    if (BytesEqual(file.bytes.data + t.name_offset, t.name_size, name)) {
      return {uint32_t(i), t.type, t.dims[0],
              t.dims[1] * t.dims[2] * t.dims[3]};
    }
  }
  *found = false;
  return {};
}

/// A numeric "qwen3.<key>" value as double; 0 when missing.
double Number(const gguf::File& file, Str key) {
  Name full;
  full.Add("qwen3."_str).Add(key);
  const gguf::Kv* kv = gguf::FindKey(file, full.view());
  if (kv == nullptr) return 0;
  uint64_t u = 0;
  int64_t i = 0;
  double f = 0;
  if (gguf::ReadUint(file.bytes, kv->type, kv->value_offset, &u))
    return double(u);
  if (gguf::ReadInt(file.bytes, kv->type, kv->value_offset, &i))
    return double(i);
  if (gguf::ReadFloat(file.bytes, kv->type, kv->value_offset, &f)) return f;
  return 0;
}

}  // namespace

InitStatus Qwen3::Init(const gguf::File& file, backend::Backend& backend,
                       Allocator& allocator, int32_t max_context) {
  backend_ = &backend;
  max_context_ = max_context;
  dim_ = int64_t(Number(file, "embedding_length"_str));
  ffn_ = int64_t(Number(file, "feed_forward_length"_str));
  heads_ = int64_t(Number(file, "attention.head_count"_str));
  kv_heads_ = int64_t(Number(file, "attention.head_count_kv"_str));
  head_dim_ = int64_t(Number(file, "attention.key_length"_str));
  n_layers_ = int64_t(Number(file, "block_count"_str));
  eps_ = float(Number(file, "attention.layer_norm_rms_epsilon"_str));
  const double rope_base = Number(file, "rope.freq_base"_str);
  if (dim_ <= 0 || ffn_ <= 0 || heads_ <= 0 || kv_heads_ <= 0 ||
      head_dim_ <= 0 || n_layers_ <= 0 || rope_base <= 0 ||
      heads_ % kv_heads_ != 0) {
    return InitStatus::kMissingKey;
  }

  bool found = true;
  embed_ = FindWeight(file, "token_embd.weight"_str, &found);
  output_norm_ = FindWeight(file, "output_norm.weight"_str, &found);
  bool has_output = true;
  output_ = FindWeight(file, "output.weight"_str, &has_output);
  if (!has_output) output_ = embed_;  // tied embeddings
  layers_ = AllocateArray<Layer>(allocator, uint64_t(n_layers_));
  if (layers_ == nullptr) return InitStatus::kOutOfMemory;
  for (int64_t i = 0; i < n_layers_; ++i) {
    const auto weight = [&](Str suffix) {
      Name name;
      name.Add("blk."_str).Add(i).Add("."_str).Add(suffix);
      return FindWeight(file, name.view(), &found);
    };
    layers_[i] = {
        weight("attn_norm.weight"_str),   weight("attn_q.weight"_str),
        weight("attn_k.weight"_str),      weight("attn_v.weight"_str),
        weight("attn_q_norm.weight"_str), weight("attn_k_norm.weight"_str),
        weight("attn_output.weight"_str), weight("ffn_norm.weight"_str),
        weight("ffn_gate.weight"_str),    weight("ffn_up.weight"_str),
        weight("ffn_down.weight"_str)};
  }
  if (!found) return InitStatus::kMissingTensor;

  const int64_t kv_dim = kv_heads_ * head_dim_;
  const auto floats = [&](int64_t n) {
    return AllocateArray<float>(allocator, uint64_t(n));
  };
  x_ = floats(dim_);
  h_ = floats(dim_ > heads_ * head_dim_ ? dim_ : heads_ * head_dim_);
  q_ = floats(heads_ * head_dim_);
  k_ = floats(kv_dim);
  v_ = floats(kv_dim);
  att_ = floats(heads_ * head_dim_);
  gate_ = floats(ffn_);
  up_ = floats(ffn_);
  scores_ = floats(max_context);
  logits_ = floats(output_.rows);
  key_cache_ = floats(n_layers_ * max_context * kv_dim);
  value_cache_ = floats(n_layers_ * max_context * kv_dim);
  inv_freq_ = AllocateArray<double>(allocator, uint64_t(head_dim_ / 2));
  if (x_ == nullptr || h_ == nullptr || q_ == nullptr || k_ == nullptr ||
      v_ == nullptr || att_ == nullptr || gate_ == nullptr || up_ == nullptr ||
      scores_ == nullptr || logits_ == nullptr || key_cache_ == nullptr ||
      value_cache_ == nullptr || inv_freq_ == nullptr) {
    return InitStatus::kOutOfMemory;
  }
  for (int64_t i = 0; i < head_dim_ / 2; ++i) {
    inv_freq_[i] = Pow(rope_base, -2.0 * double(i) / double(head_dim_));
  }
  return InitStatus::kOk;
}

void Qwen3::RmsNorm(const float* x, const Weight& w, int64_t n, float* y) {
  const float* weight = backend_->F32(w);
  double sum = 0;
  for (int64_t i = 0; i < n; ++i) sum += double(x[i]) * x[i];
  const float scale = float(1.0 / Sqrt(sum / double(n) + eps_));
  for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * weight[i];
}

void Qwen3::Rope(float* head, int32_t position) const {
  const int64_t half = head_dim_ / 2;
  for (int64_t i = 0; i < half; ++i) {
    const double angle = double(position) * inv_freq_[i];
    const float c = float(Cos(angle)), s = float(Sin(angle));
    const float a = head[i], b = head[i + half];
    head[i] = a * c - b * s;
    head[i + half] = a * s + b * c;
  }
}

void Qwen3::Attention(const Layer& l, int64_t layer, int32_t position) {
  RmsNorm(x_, l.attn_norm, dim_, h_);
  backend_->Matvec(l.q, h_, q_);
  backend_->Matvec(l.k, h_, k_);
  backend_->Matvec(l.v, h_, v_);
  for (int64_t h = 0; h < heads_; ++h) {
    RmsNorm(q_ + h * head_dim_, l.q_norm, head_dim_, q_ + h * head_dim_);
    Rope(q_ + h * head_dim_, position);
  }
  for (int64_t h = 0; h < kv_heads_; ++h) {
    RmsNorm(k_ + h * head_dim_, l.k_norm, head_dim_, k_ + h * head_dim_);
    Rope(k_ + h * head_dim_, position);
  }
  const int64_t kv_dim = kv_heads_ * head_dim_;
  float* keys = key_cache_ + layer * max_context_ * kv_dim;
  float* values = value_cache_ + layer * max_context_ * kv_dim;
  for (int64_t i = 0; i < kv_dim; ++i) {
    keys[position * kv_dim + i] = k_[i];
    values[position * kv_dim + i] = v_[i];
  }
  const float scale = float(1.0 / Sqrt(double(head_dim_)));
  for (int64_t h = 0; h < heads_; ++h) {
    const int64_t kv = h / (heads_ / kv_heads_);
    const float* q = q_ + h * head_dim_;
    float max_score = -__builtin_inff();
    for (int32_t t = 0; t <= position; ++t) {
      const float* key = keys + t * kv_dim + kv * head_dim_;
      float dot = 0;
      for (int64_t i = 0; i < head_dim_; ++i) dot += q[i] * key[i];
      scores_[t] = dot * scale;
      if (scores_[t] > max_score) max_score = scores_[t];
    }
    float total = 0;
    for (int32_t t = 0; t <= position; ++t) {
      scores_[t] = float(Exp(double(scores_[t] - max_score)));
      total += scores_[t];
    }
    float* out = att_ + h * head_dim_;
    for (int64_t i = 0; i < head_dim_; ++i) out[i] = 0;
    for (int32_t t = 0; t <= position; ++t) {
      const float* value = values + t * kv_dim + kv * head_dim_;
      const float p = scores_[t] / total;
      for (int64_t i = 0; i < head_dim_; ++i) out[i] += p * value[i];
    }
  }
  backend_->Matvec(l.out, att_, h_);
  for (int64_t i = 0; i < dim_; ++i) x_[i] += h_[i];
}

void Qwen3::FeedForward(const Layer& l) {
  RmsNorm(x_, l.ffn_norm, dim_, h_);
  backend_->Matvec(l.gate, h_, gate_);
  backend_->Matvec(l.up, h_, up_);
  for (int64_t i = 0; i < ffn_; ++i) {
    const float g = gate_[i];
    gate_[i] = g / (1.0f + float(Exp(-double(g)))) * up_[i];  // silu * up
  }
  backend_->Matvec(l.down, gate_, h_);
  for (int64_t i = 0; i < dim_; ++i) x_[i] += h_[i];
}

int32_t Qwen3::Step(int32_t token, int32_t position) {
  if (position < 0 || position >= max_context_ || token < 0 ||
      token >= embed_.rows) {
    return -1;
  }
  backend_->Row(embed_, token, x_);
  for (int64_t layer = 0; layer < n_layers_; ++layer) {
    Attention(layers_[layer], layer, position);
    FeedForward(layers_[layer]);
  }
  RmsNorm(x_, output_norm_, dim_, h_);
  backend_->Matvec(output_, h_, logits_);
  int32_t best = 0;
  for (int64_t i = 1; i < output_.rows; ++i) {
    if (logits_[i] > logits_[best]) best = int32_t(i);
  }
  return best;
}

}  // namespace odana::models
