// Qwen3 decoder graph (see qwen3.h).

#include "models/qwen3.h"

#include "base/math.h"
#include "models/gguf_lookup.h"
#include "models/rope_table.h"

namespace odana::models {
namespace {

using backend::Norm;
using backend::Output;
using backend::Rows;
using backend::Tensor;
using backend::Weight;

/// A numeric "qwen3.<key>" value as double; 0 when missing.
double Number(const gguf::File& file, Str key) {
  Name full;
  full.Add("qwen3."_str).Add(key);
  double value = 0;
  return models::Number(file, full.view(), &value) ? value : 0;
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
  const auto kv_cache = [&](int64_t rows, int64_t cols) {
    const Tensor t = b.AllocateKv(rows, cols);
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
    l.keys = kv_cache(max_context_, kv_dim);
    l.values = kv_cache(max_context_, kv_dim);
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

bool Qwen3::ForwardGreedyAll(Span<const int32_t> tokens, int32_t first_position,
                             Span<int32_t> out_tokens) {
  if (tokens.empty() || out_tokens.size != tokens.size ||
      tokens.size > uint64_t(max_batch_) || first_position < 0 ||
      int64_t(first_position) + int64_t(tokens.size) > max_context_) {
    return false;
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= embed_.rows) return false;
  }
  Chunk(tokens, first_position);
  for (uint64_t r = 0; r < tokens.size; ++r) {
    backend_->Linear(output_, {x_, int32_t(r)}, 1, NormOf(output_norm_),
                     Output::kOverwrite, {logits_});
    out_tokens[r] = backend_->Argmax(logits_, 0);
  }
  return true;
}

bool Qwen3::ForwardNoHead(Span<const int32_t> tokens, int32_t first_position) {
  if (tokens.empty() || first_position < 0 ||
      int64_t(first_position) + int64_t(tokens.size) > max_context_) {
    return false;
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= embed_.rows) return false;
  }
  for (uint64_t done = 0; done < tokens.size;) {
    const uint64_t left = tokens.size - done;
    const uint64_t count =
        left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    Chunk(tokens.Sub(done, count), first_position + int32_t(done));
    done += count;
  }
  return true;
}

Span<const float> Qwen3::Logits() {
  backend_->Read(logits_, 0, logits_host_);
  return logits_host_;
}

}  // namespace odana::models
