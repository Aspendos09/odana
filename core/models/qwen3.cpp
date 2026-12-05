// Qwen3 decoder graph (see qwen3.h).

#include "models/qwen3.h"

#include "base/math.h"

namespace odana::models {
namespace {

using backend::Norm;
using backend::Output;
using backend::Rows;
using backend::Tensor;
using backend::Weight;

constexpr uint64_t kNameCapacity = 64;  // GGUF tensor names are < 64 bytes

/// A tensor name built from parts ("blk." + layer + ".attn_q.weight").
class Name {
 public:
  constexpr Name& Add(Str part) {
    for (uint64_t i = 0; i < part.size && size_ < kNameCapacity; ++i) {
      text_[size_++] = part.data[i];
    }
    return *this;
  }
  constexpr Name& Add(int64_t number) {
    char digits[20] = {};
    int count = 0;
    do {
      digits[count++] = char('0' + number % 10);
      number /= 10;
    } while (number > 0);
    while (count > 0 && size_ < kNameCapacity) text_[size_++] = digits[--count];
    return *this;
  }
  [[nodiscard]] constexpr Str view() const { return {text_, size_}; }

 private:
  char text_[kNameCapacity] = {};
  uint64_t size_ = 0;
};

/// Equal character slices (constexpr, unlike the byte comparison).
constexpr bool SameText(Str a, Str b) {
  if (a.size != b.size) return false;
  for (uint64_t i = 0; i < a.size; ++i) {
    if (a.data[i] != b.data[i]) return false;
  }
  return true;
}

static_assert([] {
  Name name;
  name.Add("blk."_str).Add(int64_t{27}).Add(".attn_q.weight"_str);
  return SameText(name.view(), "blk.27.attn_q.weight"_str);
}());

/// The tensor called name, or found = false when absent.
Weight FindWeight(const gguf::File& file, Str name, bool& found) {
  for (uint64_t i = 0; i < file.tensors.size; ++i) {
    const gguf::TensorInfo& t = file.tensors[i];
    if (BytesEqual(file.bytes.data + t.name_offset, t.name_size, name)) {
      return {uint32_t(i), t.type, t.dims[0],
              t.dims[1] * t.dims[2] * t.dims[3]};
    }
  }
  found = false;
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

/// RoPE angle table: row p = cos(p f_i) for i < half, then sin(p f_i), with
/// f_i = base^(-2i / head_dim). Computed in double with core math, rounded
/// to float: the same values the section 4.3 graph used per call.
void FillRopeTable(double base, int64_t head_dim, Span<float> table) {
  const int64_t half = head_dim / 2;
  const int64_t positions = int64_t(table.size) / head_dim;
  for (int64_t i = 0; i < half; ++i) {
    const double frequency = Pow(base, -2.0 * double(i) / double(head_dim));
    for (int64_t p = 0; p < positions; ++p) {
      const double angle = double(p) * frequency;
      table[uint64_t(p * head_dim + i)] = float(Cos(angle));
      table[uint64_t(p * head_dim + half + i)] = float(Sin(angle));
    }
  }
}

}  // namespace

InitStatus Qwen3::Init(const gguf::File& file, backend::Backend& backend,
                       Allocator& allocator, int32_t max_context,
                       int32_t max_batch) {
  backend_ = &backend;
  // The KV cache never needs more positions than the model was trained for.
  const int64_t trained_context = int64_t(Number(file, "context_length"_str));
  max_context_ = trained_context > 0 && trained_context < int64_t(max_context)
                     ? int32_t(trained_context)
                     : max_context;
  max_batch_ = max_batch;
  dim_ = int64_t(Number(file, "embedding_length"_str));
  ffn_ = int64_t(Number(file, "feed_forward_length"_str));
  heads_ = int64_t(Number(file, "attention.head_count"_str));
  kv_heads_ = int64_t(Number(file, "attention.head_count_kv"_str));
  head_dim_ = int64_t(Number(file, "attention.key_length"_str));
  eps_ = float(Number(file, "attention.layer_norm_rms_epsilon"_str));
  const int64_t layers = int64_t(Number(file, "block_count"_str));
  const double rope_base = Number(file, "rope.freq_base"_str);
  if (dim_ <= 0 || ffn_ <= 0 || heads_ <= 0 || kv_heads_ <= 0 ||
      head_dim_ <= 0 || layers <= 0 || rope_base <= 0 ||
      heads_ % kv_heads_ != 0 || max_context <= 0 || max_batch <= 0) {
    return InitStatus::kMissingKey;
  }
  layers_ = AllocateSpan<Layer>(allocator, uint64_t(layers));
  if (layers_.empty()) return InitStatus::kOutOfMemory;
  const InitStatus found = FindWeights(file);
  if (found != InitStatus::kOk) return found;
  return AllocateTensors(allocator, rope_base);
}

InitStatus Qwen3::FindWeights(const gguf::File& file) {
  bool found = true;
  embed_ = FindWeight(file, "token_embd.weight"_str, found);
  output_norm_ = FindWeight(file, "output_norm.weight"_str, found);
  bool has_output = true;
  output_ = FindWeight(file, "output.weight"_str, has_output);
  if (!has_output) output_ = embed_;  // tied embeddings
  for (uint64_t i = 0; i < layers_.size; ++i) {
    const auto weight = [&](Str suffix) {
      Name name;
      name.Add("blk."_str).Add(int64_t(i)).Add("."_str).Add(suffix);
      return FindWeight(file, name.view(), found);
    };
    layers_[i] = {weight("attn_norm.weight"_str),
                  weight("attn_q.weight"_str),
                  weight("attn_k.weight"_str),
                  weight("attn_v.weight"_str),
                  weight("attn_q_norm.weight"_str),
                  weight("attn_k_norm.weight"_str),
                  weight("attn_output.weight"_str),
                  weight("ffn_norm.weight"_str),
                  weight("ffn_gate.weight"_str),
                  weight("ffn_up.weight"_str),
                  weight("ffn_down.weight"_str),
                  {},
                  {}};
  }
  return found ? InitStatus::kOk : InitStatus::kMissingTensor;
}

InitStatus Qwen3::AllocateTensors(Allocator& allocator, double rope_base) {
  backend::Backend& b = *backend_;
  const int64_t kv_dim = kv_heads_ * head_dim_;
  bool ok = true;
  const auto tensor = [&](int64_t rows, int64_t cols) {
    const Tensor t = b.Allocate(rows, cols);
    ok = ok && t.valid();
    return t;
  };
  x_ = tensor(max_batch_, dim_);
  q_ = tensor(max_batch_, heads_ * head_dim_);
  k_ = tensor(max_batch_, kv_dim);
  attention_ = tensor(max_batch_, heads_ * head_dim_);
  ffn_hidden_ = tensor(max_batch_, ffn_);
  logits_ = tensor(1, output_.rows);
  rope_ = tensor(max_context_, head_dim_);
  for (Layer& l : layers_) {
    l.keys = tensor(max_context_, kv_dim);
    l.values = tensor(max_context_, kv_dim);
  }
  logits_host_ = AllocateSpan<float>(allocator, uint64_t(output_.rows));
  const Span<float> table =
      AllocateSpan<float>(allocator, uint64_t(max_context_ * head_dim_));
  if (!ok || logits_host_.empty() || table.empty()) {
    return InitStatus::kOutOfMemory;
  }
  FillRopeTable(rope_base, head_dim_, table);
  b.Upload(rope_, table);
  return InitStatus::kOk;
}

void Qwen3::Attention(const Layer& l, int64_t n, int32_t first_position) {
  backend::Backend& b = *backend_;
  b.QkvNormRope(l.q, l.k, l.v, x_, n, NormOf(l.attn_norm), NormOf(l.q_norm),
                NormOf(l.k_norm), head_dim_, rope_, first_position, q_, k_,
                l.keys, l.values);
  const backend::AttentionShape shape{heads_, kv_heads_, head_dim_,
                                      float(1.0 / Sqrt(double(head_dim_)))};
  b.Attention(q_, n, l.keys, l.values, shape, first_position, attention_);
  b.Linear(l.out, {attention_}, n, Norm::None(), Output::kAdd, {x_});
}

void Qwen3::FeedForward(const Layer& l, int64_t n) {
  backend::Backend& b = *backend_;
  b.GateUp(l.gate, l.up, x_, n, NormOf(l.ffn_norm), ffn_hidden_);
  b.Linear(l.down, {ffn_hidden_}, n, Norm::None(), Output::kAdd, {x_});
}

void Qwen3::Chunk(Span<const int32_t> tokens, int32_t first_position) {
  const int64_t n = int64_t(tokens.size);
  backend_->Embed(embed_, tokens, x_);
  for (const Layer& l : layers_) {
    Attention(l, n, first_position);
    FeedForward(l, n);
  }
  last_row_ = int32_t(n - 1);
}

int32_t Qwen3::Forward(Span<const int32_t> tokens, int32_t first_position) {
  if (tokens.empty() || first_position < 0 ||
      int64_t(first_position) + int64_t(tokens.size) > max_context_) {
    return kInvalidInput;
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= embed_.rows) return kInvalidInput;
  }
  for (uint64_t done = 0; done < tokens.size;) {
    const uint64_t left = tokens.size - done;
    const uint64_t count =
        left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    Chunk(tokens.Sub(done, count), first_position + int32_t(done));
    done += count;
  }
  backend_->Linear(output_, {x_, last_row_}, 1, NormOf(output_norm_),
                   Output::kOverwrite, {logits_});
  return backend_->Argmax(logits_, 0);
}

Span<const float> Qwen3::Logits() {
  backend_->Read(logits_, 0, logits_host_);
  return logits_host_;
}

}  // namespace odana::models
