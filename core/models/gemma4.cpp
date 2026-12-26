// Gemma 4 hybrid decoder graph (see gemma4.h; ARCHITECTURE 2.3, 4.8).

#include "models/gemma4.h"

#include "base/math.h"
#include "models/gguf_lookup.h"

namespace odana::models {
namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;

backend::Weight LayerWeight(const gguf::File& file, int64_t layer, Str suffix,
                            bool& found) {
  Name name;
  name.Add("blk."_str).Add(layer).Add("."_str).Add(suffix);
  return FindWeight(file, name.view(), found);
}

backend::Weight OptionalLayerWeight(const gguf::File& file, int64_t layer,
                                    Str suffix) {
  bool found = true;
  const backend::Weight w = LayerWeight(file, layer, suffix, found);
  return found ? w : backend::Weight{};
}

float ReadScalarF32(const gguf::File& file, const backend::Weight& w,
                    float fallback) {
  if (w.rows <= 0 || w.cols <= 0 || w.type != 0u) return fallback;
  const uint64_t off = file.data_offset + file.tensors[w.index].offset;
  if (off + 4 > file.bytes.size) return fallback;
  uint32_t bits = LoadLe<uint32_t>(file.bytes.data + off);
  float val = 0.0f;
  __builtin_memcpy(&val, &bits, sizeof(val));
  return val;
}

bool LayerIsSwa(const gguf::File& file, int64_t layer, int64_t sliding_window) {
  if (sliding_window <= 0) return false;
  const gguf::Kv* kv =
      gguf::FindKey(file, "gemma4.attention.sliding_window_pattern"_str);
  if (kv == nullptr) return ((layer + 1) % 6) != 0;
  double val = 0.0;
  if (ArrayNumber(file, "gemma4.attention.sliding_window_pattern"_str,
                  uint64_t(layer), &val)) {
    // Scalar integer means full-attention interval P; array element is bool.
    if (kv->type == gguf::ValueType::kArray) return val != 0.0;
    const int64_t period = int64_t(val);
    return period > 0 ? ((layer + 1) % period) != 0 : false;
  }
  return ((layer + 1) % 6) != 0;
}

}  // namespace

InitStatus Gemma4::Init(const gguf::File& file, backend::Backend& backend,
                        Allocator& allocator, int32_t max_context,
                        int32_t max_batch) {
  backend_ = &backend;
  if (!backend_->Supports(backend::Feature::kRecurrent) ||
      !backend_->Supports(backend::Feature::kVision)) {
    return InitStatus::kUnsupportedBackend;
  }

  double block_count = 0, ctx = 0, embd = 0, ffn = 0, heads = 0;
  if (!Number(file, "gemma4.block_count"_str, &block_count) ||
      !Number(file, "gemma4.context_length"_str, &ctx) ||
      !Number(file, "gemma4.embedding_length"_str, &embd) ||
      !Number(file, "gemma4.feed_forward_length"_str, &ffn) ||
      !Number(file, "gemma4.attention.head_count"_str, &heads) ||
      !IsFiniteF64(block_count) || !IsFiniteF64(ctx) || !IsFiniteF64(embd) ||
      !IsFiniteF64(ffn) || !IsFiniteF64(heads) || !(block_count > 0) ||
      !(ctx > 0) || !(embd > 0) || !(ffn > 0) || !(heads > 0)) {
    return InitStatus::kMissingKey;
  }
  dim_ = int64_t(embd);
  ffn_ = int64_t(ffn);
  heads_ = int64_t(heads);

  double kv_heads = heads;
  (void)Number(file, "gemma4.attention.head_count_kv"_str, &kv_heads);
  kv_heads_ = kv_heads > 0 ? int64_t(kv_heads) : heads_;
  if (kv_heads_ <= 0 || heads_ % kv_heads_ != 0) {
    return InitStatus::kShapeMismatch;
  }

  double key_len = double(dim_ / heads_);
  (void)Number(file, "gemma4.attention.key_length"_str, &key_len);
  head_dim_global_ = int64_t(key_len);
  double key_len_swa = key_len;
  (void)Number(file, "gemma4.attention.key_length_swa"_str, &key_len_swa);
  head_dim_swa_ = int64_t(key_len_swa);
  if (head_dim_global_ <= 0 || head_dim_swa_ <= 0 ||
      head_dim_global_ > 512 || head_dim_swa_ > 512) {
    return InitStatus::kShapeMismatch;
  }

  double swa = 0, shared = 0, ple = 0;
  (void)Number(file, "gemma4.attention.sliding_window"_str, &swa);
  (void)Number(file, "gemma4.attention.shared_kv_layers"_str, &shared);
  (void)Number(file, "gemma4.embedding_length_per_layer_input"_str, &ple);
  sliding_window_ = int64_t(swa);
  shared_kv_layers_ = int64_t(shared);
  ple_dim_ = int64_t(ple);

  double eps = 1e-6, scale = 1.0, attn_sc = 0.0, final_sc = 0.0;
  (void)Number(file, "gemma4.attention.layer_norm_rms_epsilon"_str, &eps);
  (void)Number(file, "gemma4.attention.scale"_str, &scale);
  (void)Number(file, "gemma4.attn_logit_softcapping"_str, &attn_sc);
  (void)Number(file, "gemma4.final_logit_softcapping"_str, &final_sc);
  eps_ = float(eps);
  attn_scale_ = float(scale);
  attn_softcap_ = float(attn_sc);
  final_softcap_ = float(final_sc);
  embed_scale_ = float(Sqrt(double(dim_)));

  rope_base_global_ = 1000000.0;
  rope_base_swa_ = 10000.0;
  (void)Number(file, "gemma4.rope.freq_base"_str, &rope_base_global_);
  (void)Number(file, "gemma4.rope.freq_base_swa"_str, &rope_base_swa_);
  double rd_g = double(head_dim_global_), rd_s = double(head_dim_swa_);
  (void)Number(file, "gemma4.rope.dimension_count"_str, &rd_g);
  (void)Number(file, "gemma4.rope.dimension_count_swa"_str, &rd_s);
  rope_dims_global_ = int64_t(rd_g);
  rope_dims_swa_ = int64_t(rd_s);
  if (rope_dims_global_ <= 0 || rope_dims_global_ > head_dim_global_ ||
      (rope_dims_global_ & 1) != 0 || rope_dims_swa_ <= 0 ||
      rope_dims_swa_ > head_dim_swa_ || (rope_dims_swa_ & 1) != 0) {
    return InitStatus::kShapeMismatch;
  }

  const int64_t trained = int64_t(ctx);
  max_context_ = max_context < trained ? max_context : int32_t(trained);
  max_batch_ = max_batch < max_context_ ? max_batch : max_context_;
  if (max_context_ <= 0 || max_batch_ <= 0) return InitStatus::kMissingKey;

  layers_ = AllocateSpan<Layer>(allocator, uint64_t(block_count));
  if (layers_.empty()) return InitStatus::kOutOfMemory;

  InitStatus st = FindWeights(file, allocator);
  if (st != InitStatus::kOk) return st;
  return AllocateTensors(allocator);
}

InitStatus Gemma4::FindWeights(const gguf::File& file, Allocator& allocator) {
  (void)allocator;
  bool found = true;
  embed_ = FindWeight(file, "token_embd.weight"_str, found);
  output_norm_ = FindWeight(file, "output_norm.weight"_str, found);
  if (!found) return InitStatus::kMissingTensor;

  bool has_out = true;
  output_ = FindWeight(file, "output.weight"_str, has_out);
  if (!has_out) output_ = embed_;
  if (embed_.cols != dim_ || output_.cols != dim_) {
    return InitStatus::kShapeMismatch;
  }

  if (ple_dim_ > 0) {
    bool ple_found = true;
    ple_tok_embd_ = FindWeight(file, "per_layer_token_embd.weight"_str,
                               ple_found);
    ple_model_proj_ = FindWeight(file, "per_layer_model_proj.weight"_str,
                                 ple_found);
    ple_proj_norm_ = FindWeight(file, "per_layer_proj_norm.weight"_str,
                                ple_found);
    if (!ple_found) return InitStatus::kMissingTensor;
    const int64_t ple_total = int64_t(layers_.size) * ple_dim_;
    if (ple_tok_embd_.rows != embed_.rows ||
        ple_tok_embd_.cols != ple_total || ple_model_proj_.cols != dim_ ||
        ple_model_proj_.rows != ple_total || ple_proj_norm_.cols != ple_dim_) {
      return InitStatus::kShapeMismatch;
    }
  }

  const int64_t nlayers = int64_t(layers_.size);
  const int64_t first_shared =
      shared_kv_layers_ > 0 && shared_kv_layers_ < nlayers
          ? nlayers - shared_kv_layers_
          : nlayers;
  int32_t last_swa_kv = -1;
  int32_t last_global_kv = -1;

  for (int64_t i = 0; i < nlayers; ++i) {
    Layer& l = layers_[uint64_t(i)];
    l.is_swa = LayerIsSwa(file, i, sliding_window_);
    l.kv_shared = i >= first_shared;
    if (l.kv_shared) {
      l.kv_source = l.is_swa ? last_swa_kv : last_global_kv;
      if (l.kv_source < 0) l.kv_shared = false;
    }
    if (!l.kv_shared) {
      l.kv_source = int32_t(i);
      if (l.is_swa) {
        last_swa_kv = int32_t(i);
      } else {
        last_global_kv = int32_t(i);
      }
    }

    const int64_t d = l.is_swa ? head_dim_swa_ : head_dim_global_;
    l.attn_norm = LayerWeight(file, i, "attn_norm.weight"_str, found);
    l.q = LayerWeight(file, i, "attn_q.weight"_str, found);
    l.q_norm = LayerWeight(file, i, "attn_q_norm.weight"_str, found);
    l.out = LayerWeight(file, i, "attn_output.weight"_str, found);
    l.post_attn_norm =
        LayerWeight(file, i, "post_attention_norm.weight"_str, found);
    l.ffn_norm = LayerWeight(file, i, "ffn_norm.weight"_str, found);
    l.gate = LayerWeight(file, i, "ffn_gate.weight"_str, found);
    l.up = LayerWeight(file, i, "ffn_up.weight"_str, found);
    l.down = LayerWeight(file, i, "ffn_down.weight"_str, found);
    if (!found) return InitStatus::kMissingTensor;

    l.post_ffn_norm = OptionalLayerWeight(file, i, "post_ffw_norm.weight"_str);
    if (l.post_ffn_norm.rows == 0) {
      l.post_ffn_norm =
          LayerWeight(file, i, "post_ffn_norm.weight"_str, found);
      if (!found) return InitStatus::kMissingTensor;
    }

    if (!l.kv_shared) {
      l.k = LayerWeight(file, i, "attn_k.weight"_str, found);
      l.k_norm = LayerWeight(file, i, "attn_k_norm.weight"_str, found);
      if (!found) return InitStatus::kMissingTensor;
      l.v = OptionalLayerWeight(file, i, "attn_v.weight"_str);
      l.has_v = l.v.rows > 0;
      if (l.k.cols != dim_ || l.k.rows != kv_heads_ * d ||
          l.k_norm.cols != d ||
          (l.has_v && (l.v.cols != dim_ || l.v.rows != kv_heads_ * d))) {
        return InitStatus::kShapeMismatch;
      }
    }

    if (l.q.cols != dim_ || l.q.rows != heads_ * d || l.q_norm.cols != d ||
        l.out.cols != heads_ * d || l.out.rows != dim_ ||
        l.gate.cols != dim_ || l.gate.rows != ffn_ || l.up.cols != dim_ ||
        l.up.rows != ffn_ || l.down.cols != ffn_ || l.down.rows != dim_) {
      return InitStatus::kShapeMismatch;
    }

    if (ple_dim_ > 0) {
      bool pf = true;
      l.ple_inp_gate = LayerWeight(file, i, "inp_gate.weight"_str, pf);
      l.ple_proj = LayerWeight(file, i, "proj.weight"_str, pf);
      l.ple_post_norm = LayerWeight(file, i, "post_norm.weight"_str, pf);
      if (!pf) return InitStatus::kMissingTensor;
      l.has_ple = true;
    }

    const backend::Weight sc =
        OptionalLayerWeight(file, i, "layer_output_scale.weight"_str);
    l.output_scale =
        backend_->IsDryRun() ? 1.0f : ReadScalarF32(file, sc, 1.0f);
  }
  return InitStatus::kOk;
}

InitStatus Gemma4::ComputeRopeTable(backend::Tensor table, int64_t rope_dims,
                                    double freq_base, Allocator& allocator) {
  if (backend_->IsDryRun()) return InitStatus::kOk;
  if (!IsFiniteF64(freq_base) || !(freq_base > 0.0) || rope_dims <= 0) {
    return InitStatus::kShapeMismatch;
  }
  const int64_t half = rope_dims / 2;
  uint64_t count = 0;
  if (!CheckedMul(uint64_t(max_context_), uint64_t(rope_dims), &count)) {
    return InitStatus::kOutOfMemory;
  }
  const Span<float> host = AllocateSpan<float>(allocator, count);
  if (host.empty()) return InitStatus::kOutOfMemory;
  for (int64_t p = 0; p < max_context_; ++p) {
    for (int64_t i = 0; i < half; ++i) {
      const double freq =
          Pow(freq_base, -double(2 * i) / double(rope_dims));
      const double ang = double(p) * freq;
      host[uint64_t(p * rope_dims + i)] = float(Cos(ang));
      host[uint64_t(p * rope_dims + half + i)] = float(Sin(ang));
    }
  }
  backend_->Upload(table, host);
  return InitStatus::kOk;
}

InitStatus Gemma4::AllocateTensors(Allocator& allocator) {
  const int64_t max_d =
      head_dim_global_ > head_dim_swa_ ? head_dim_global_ : head_dim_swa_;
  x_ = backend_->Allocate(max_batch_, dim_);
  h_ = backend_->Allocate(max_batch_, dim_);
  q_ = backend_->Allocate(max_batch_, heads_ * max_d);
  k_raw_ = backend_->Allocate(max_batch_, kv_heads_ * max_d);
  v_raw_ = backend_->Allocate(max_batch_, kv_heads_ * max_d);
  attention_ = backend_->Allocate(max_batch_, heads_ * max_d);
  proj_ = backend_->Allocate(max_batch_, dim_);
  gate_ = backend_->Allocate(max_batch_, ffn_);
  up_ = backend_->Allocate(max_batch_, ffn_);
  ffn_out_ = backend_->Allocate(max_batch_, dim_);
  logits_ = backend_->Allocate(max_batch_, output_.rows);
  rope_global_ = backend_->Allocate(max_context_, rope_dims_global_);
  rope_swa_ = backend_->Allocate(max_context_, rope_dims_swa_);
  if (!x_.valid() || !h_.valid() || !q_.valid() || !k_raw_.valid() ||
      !v_raw_.valid() || !attention_.valid() || !proj_.valid() ||
      !gate_.valid() || !up_.valid() || !ffn_out_.valid() ||
      !logits_.valid() || !rope_global_.valid() || !rope_swa_.valid()) {
    return InitStatus::kOutOfMemory;
  }

  if (ple_dim_ > 0) {
    const int64_t ple_total = int64_t(layers_.size) * ple_dim_;
    ple_all_ = backend_->Allocate(max_batch_, ple_total);
    ple_proj_ = backend_->Allocate(max_batch_, ple_total);
    ple_g_ = backend_->Allocate(max_batch_, ple_dim_);
    ple_p_ = backend_->Allocate(max_batch_, dim_);
    if (!ple_all_.valid() || !ple_proj_.valid() || !ple_g_.valid() ||
        !ple_p_.valid()) {
      return InitStatus::kOutOfMemory;
    }
  }

  // Allocate FP32 KV caches on non-shared layers so attention.comp supports
  // head_dim <= 512, sliding window, softcapping, and bidirectional masks.
  for (uint64_t i = 0; i < layers_.size; ++i) {
    Layer& l = layers_[i];
    if (!l.kv_shared) {
      const int64_t d = l.is_swa ? head_dim_swa_ : head_dim_global_;
      l.keys = backend_->Allocate(max_context_, kv_heads_ * d);
      l.values = backend_->Allocate(max_context_, kv_heads_ * d);
      if (!l.keys.valid() || !l.values.valid()) {
        return InitStatus::kOutOfMemory;
      }
    }
  }
  for (uint64_t i = 0; i < layers_.size; ++i) {
    Layer& l = layers_[i];
    if (l.kv_shared) {
      l.keys = layers_[uint64_t(l.kv_source)].keys;
      l.values = layers_[uint64_t(l.kv_source)].values;
    }
  }

  if (InitStatus st = ComputeRopeTable(rope_global_, rope_dims_global_,
                                       rope_base_global_, allocator);
      st != InitStatus::kOk) {
    return st;
  }
  if (InitStatus st = ComputeRopeTable(rope_swa_, rope_dims_swa_, rope_base_swa_,
                                       allocator);
      st != InitStatus::kOk) {
    return st;
  }

  logits_host_ = AllocateSpan<float>(allocator, uint64_t(output_.rows));
  return logits_host_.empty() ? InitStatus::kOutOfMemory : InitStatus::kOk;
}

void Gemma4::ComputePle(Span<const int32_t> tokens, bool has_tokens,
                        int64_t n) {
  if (ple_dim_ <= 0) return;
  const int64_t nlayers = int64_t(layers_.size);
  const int64_t ple_total = nlayers * ple_dim_;
  // Project x_ via per_layer_model_proj scaled by 1/sqrt(hidden), then apply
  // per-layer RMSNorm (per_layer_proj_norm).
  backend_->Linear(ple_model_proj_, {x_}, n, backend::Norm::None(),
                   backend::Output::kOverwrite, {ple_proj_});
  backend_->Scale(ple_proj_, 0, n * ple_total, 1.0f / embed_scale_);
  const backend::Tensor proj_view =
      backend::Reshape(ple_proj_, n * nlayers, ple_dim_);
  backend_->RmsNormRows(proj_view, n * nlayers, NormOf(ple_proj_norm_),
                        {proj_view, 0});
  if (has_tokens) {
    backend_->Embed(ple_tok_embd_, tokens, ple_all_);
    const float tok_scale = float(Sqrt(double(ple_dim_)));
    backend_->Axpby(ple_all_, 0, ple_proj_, 0, n * ple_total,
                    tok_scale * kInvSqrt2, kInvSqrt2);
  } else {
    backend_->Axpby(ple_all_, 0, ple_proj_, 0, n * ple_total, 0.0f, kInvSqrt2);
  }
}

void Gemma4::RunLayers(int64_t n, int32_t first_position, bool has_ple_tok,
                       bool bidirectional) {
  (void)has_ple_tok;
  const int64_t nlayers = int64_t(layers_.size);
  for (int64_t i = 0; i < nlayers; ++i) {
    const Layer& l = layers_[uint64_t(i)];
    const int64_t d = l.is_swa ? head_dim_swa_ : head_dim_global_;
    const int64_t q_cols = heads_ * d;
    const int64_t kv_cols = kv_heads_ * d;
    const int64_t rope_dims = l.is_swa ? rope_dims_swa_ : rope_dims_global_;
    const backend::Tensor rope = l.is_swa ? rope_swa_ : rope_global_;

    const backend::Tensor q_raw = backend::Reshape(q_, max_batch_, q_cols);
    const backend::Tensor attn_view =
        backend::Reshape(attention_, max_batch_, q_cols);

    // Pre-attention norm + Q projection + Q norm + RoPE.
    backend_->RmsNormRows(x_, n, NormOf(l.attn_norm), {h_});
    backend_->Linear(l.q, {h_}, n, backend::Norm::None(),
                     backend::Output::kOverwrite, {q_raw});
    backend_->HeadNormRope({q_raw, 0, d}, n, NormOf(l.q_norm), d, rope_dims,
                           rope, first_position, {attn_view, 0});

    if (!l.kv_shared) {
      const backend::Tensor k_raw =
          backend::Reshape(k_raw_, max_batch_, kv_cols);
      const backend::Tensor v_raw =
          backend::Reshape(v_raw_, max_batch_, kv_cols);
      backend_->Linear(l.k, {h_}, n, backend::Norm::None(),
                       backend::Output::kOverwrite, {k_raw});
      if (l.has_v) {
        backend_->Linear(l.v, {h_}, n, backend::Norm::None(),
                         backend::Output::kOverwrite, {v_raw});
      }
      const backend::Tensor v_src = l.has_v ? v_raw : k_raw;
      backend_->HeadNormRope({k_raw, 0, d}, n, NormOf(l.k_norm), d, rope_dims,
                             rope, first_position, {l.keys, first_position});
      // Unweighted per-head RMSNorm on V (no RoPE).
      backend_->HeadNormRope({v_src, 0, d}, n,
                             backend::Norm::With(backend::Weight{}, eps_), d, 0,
                             backend::Tensor{}, first_position,
                             {l.values, first_position});
    }

    backend::AttentionShape shape{heads_, kv_heads_, d, attn_scale_};
    if (l.is_swa) shape.window = int32_t(sliding_window_);
    shape.logit_softcap = attn_softcap_;
    if (bidirectional) {
      shape.bidir_start = first_position;
      shape.bidir_end = first_position + int32_t(n);
    }
    backend_->Attention(attn_view, n, l.keys, l.values, shape, first_position,
                        q_raw);

    // Output projection + post_attention_norm + residual add.
    backend_->Linear(l.out, {q_raw}, n, backend::Norm::None(),
                     backend::Output::kOverwrite, {proj_});
    backend_->RmsNormRows(proj_, n, NormOf(l.post_attn_norm), {proj_});
    backend_->Axpby(x_, 0, proj_, 0, n * dim_, 1.0f, 1.0f);

    // GeGLU FFN: down(gelu_tanh(gate(h)) * up(h)) + post_ffn_norm + residual.
    backend_->RmsNormRows(x_, n, NormOf(l.ffn_norm), {h_});
    backend_->Linear(l.gate, {h_}, n, backend::Norm::None(),
                     backend::Output::kOverwrite, {gate_});
    backend_->Gelu(gate_, n, backend::GeluKind::kTanh);
    backend_->Linear(l.up, {h_}, n, backend::Norm::None(),
                     backend::Output::kOverwrite, {up_});
    backend_->Mul(gate_, up_, n * ffn_);
    backend_->Linear(l.down, {gate_}, n, backend::Norm::None(),
                     backend::Output::kOverwrite, {ffn_out_});
    backend_->RmsNormRows(ffn_out_, n, NormOf(l.post_ffn_norm), {ffn_out_});
    backend_->Axpby(x_, 0, ffn_out_, 0, n * dim_, 1.0f, 1.0f);

    // Optional per-layer embedding (PLE) residual.
    if (l.has_ple) {
      backend_->Linear(l.ple_inp_gate, {x_}, n, backend::Norm::None(),
                       backend::Output::kOverwrite, {ple_g_});
      backend_->Gelu(ple_g_, n, backend::GeluKind::kTanh);
      const int64_t ple_total = nlayers * ple_dim_;
      for (int64_t r = 0; r < n; ++r) {
        backend_->ElemBinary(ple_g_, r * ple_dim_, ple_all_,
                             r * ple_total + i * ple_dim_, ple_dim_, 0u, 1.0f,
                             1.0f);
      }
      backend_->Linear(l.ple_proj, {ple_g_}, n, backend::Norm::None(),
                       backend::Output::kOverwrite, {ple_p_});
      backend_->RmsNormRows(ple_p_, n, NormOf(l.ple_post_norm), {ple_p_});
      backend_->Axpby(x_, 0, ple_p_, 0, n * dim_, 1.0f, 1.0f);
    }

    if (l.output_scale != 1.0f) {
      backend_->Scale(x_, 0, n * dim_, l.output_scale);
    }
  }
}

void Gemma4::ChunkTokens(Span<const int32_t> tokens, int32_t first_position,
                         bool run_head, bool all_rows) {
  const int64_t n = int64_t(tokens.size);
  backend_->Embed(embed_, tokens, x_);
  backend_->Scale(x_, 0, n * dim_, embed_scale_);
  ComputePle(tokens, /*has_tokens=*/true, n);
  RunLayers(n, first_position, /*has_ple_tok=*/true, /*bidirectional=*/false);
  last_row_ = int32_t(n - 1);
  if (!run_head) return;
  if (all_rows) {
    backend_->Linear(output_, {x_, 0}, n, NormOf(output_norm_),
                     backend::Output::kOverwrite, {logits_, 0});
    logits_rows_ = n;
    if (final_softcap_ > 0.0f) {
      backend_->Softcap(logits_, n * output_.rows, final_softcap_);
    }
  } else {
    backend_->Linear(output_, {x_, last_row_}, 1, NormOf(output_norm_),
                     backend::Output::kOverwrite, {logits_, 0});
    logits_rows_ = 1;
    if (final_softcap_ > 0.0f) {
      backend_->Softcap(logits_, output_.rows, final_softcap_);
    }
  }
}

int32_t Gemma4::Forward(Span<const int32_t> tokens, int32_t first_position) {
  if (!ValidTokenBatch(tokens, first_position, embed_.rows, max_context_)) {
    return kInvalidInput;
  }
  uint64_t done = 0;
  while (done < tokens.size) {
    const uint64_t left = tokens.size - done;
    const uint64_t take = left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    const bool is_last = done + take == tokens.size;
    ChunkTokens(tokens.Sub(done, take), first_position + int32_t(done), is_last,
                /*all_rows=*/false);
    done += take;
  }
  return backend_->Argmax(logits_, 0);
}

bool Gemma4::ForwardGreedyAll(Span<const int32_t> tokens,
                              int32_t first_position,
                              Span<int32_t> out_tokens) {
  if (out_tokens.size != tokens.size ||
      !ValidTokenBatch(tokens, first_position, embed_.rows, max_context_)) {
    return false;
  }
  uint64_t done = 0;
  while (done < tokens.size) {
    const uint64_t left = tokens.size - done;
    const uint64_t take = left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    ChunkTokens(tokens.Sub(done, take), first_position + int32_t(done), true,
                /*all_rows=*/true);
    for (uint64_t r = 0; r < take; ++r) {
      out_tokens[done + r] = backend_->Argmax(logits_, int64_t(r));
    }
    done += take;
  }
  return true;
}

bool Gemma4::ForwardNoHead(Span<const int32_t> tokens, int32_t first_position) {
  if (!ValidTokenBatch(tokens, first_position, embed_.rows, max_context_)) {
    return false;
  }
  uint64_t done = 0;
  while (done < tokens.size) {
    const uint64_t left = tokens.size - done;
    const uint64_t take = left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    ChunkTokens(tokens.Sub(done, take), first_position + int32_t(done),
                /*run_head=*/false, /*all_rows=*/false);
    done += take;
  }
  return true;
}

int32_t Gemma4::ForwardEmbeddings(const EmbeddingInput& input,
                                  int32_t first_position) {
  uint64_t expected_rows = 0;
  if (input.n <= 0 || first_position < 0 ||
      int64_t(first_position) + input.n > max_context_ ||
      (input.bidirectional && input.n > max_batch_) ||
      !CheckedMul(uint64_t(input.n), uint64_t(dim_), &expected_rows) ||
      input.rows.size != expected_rows) {
    return kInvalidInput;
  }
  int64_t done = 0;
  while (done < input.n) {
    const int64_t left = input.n - done;
    const int64_t take = left < max_batch_ ? left : max_batch_;
    backend_->UploadRows(
        x_, 0, input.rows.Sub(uint64_t(done * dim_), uint64_t(take * dim_)));
    ComputePle({}, /*has_tokens=*/false, take);
    RunLayers(take, first_position + int32_t(done), /*has_ple_tok=*/false,
              input.bidirectional);
    done += take;
    last_row_ = int32_t(take - 1);
  }
  backend_->Linear(output_, {x_, last_row_}, 1, NormOf(output_norm_),
                   backend::Output::kOverwrite, {logits_, 0});
  logits_rows_ = 1;
  if (final_softcap_ > 0.0f) {
    backend_->Softcap(logits_, output_.rows, final_softcap_);
  }
  return backend_->Argmax(logits_, 0);
}

Span<const float> Gemma4::Logits() {
  backend_->Read(logits_, 0, logits_host_);
  return logits_host_;
}

int64_t Gemma4::KvRowBytes() const {
  int64_t total = 0;
  for (uint64_t i = 0; i < layers_.size; ++i) {
    const Layer& l = layers_[i];
    if (l.kv_shared) continue;
    total += backend_->TensorBytes(l.keys) / max_context_;
    total += backend_->TensorBytes(l.values) / max_context_;
  }
  return total;
}

bool Gemma4::SaveKvRows(int64_t first, int64_t count, Span<uint8_t> dst) {
  int64_t end = 0;
  uint64_t expected = 0;
  const int64_t rb_total = KvRowBytes();
  if (first < 0 || count < 0 || rb_total < 0 ||
      !CheckedAddI64(first, count, &end) || end > max_context_ ||
      !CheckedMul(uint64_t(count), uint64_t(rb_total), &expected) ||
      dst.size != expected) {
    return false;
  }
  uint64_t at = 0;
  for (uint64_t i = 0; i < layers_.size; ++i) {
    const Layer& l = layers_[i];
    if (l.kv_shared) continue;
    const uint64_t krb = uint64_t(backend_->TensorBytes(l.keys) / max_context_);
    const uint64_t vrb =
        uint64_t(backend_->TensorBytes(l.values) / max_context_);
    const uint64_t klen = uint64_t(count) * krb;
    const uint64_t vlen = uint64_t(count) * vrb;
    if (!backend_->ReadBytesAt(l.keys, uint64_t(first) * krb,
                               dst.Sub(at, klen))) {
      return false;
    }
    at += klen;
    if (!backend_->ReadBytesAt(l.values, uint64_t(first) * vrb,
                               dst.Sub(at, vlen))) {
      return false;
    }
    at += vlen;
  }
  return true;
}

bool Gemma4::SliceKvRows(Span<const uint8_t> src, int64_t src_count,
                         int64_t first, int64_t count,
                         Span<uint8_t> dst) const {
  int64_t end = 0;
  uint64_t src_expected = 0, dst_expected = 0;
  const int64_t rb_total = KvRowBytes();
  if (first < 0 || count < 0 || src_count < 0 || rb_total < 0 ||
      !CheckedAddI64(first, count, &end) || end > src_count ||
      !CheckedMul(uint64_t(src_count), uint64_t(rb_total), &src_expected) ||
      !CheckedMul(uint64_t(count), uint64_t(rb_total), &dst_expected) ||
      src.size != src_expected || dst.size != dst_expected) {
    return false;
  }
  uint64_t s_at = 0, d_at = 0;
  for (uint64_t i = 0; i < layers_.size; ++i) {
    const Layer& l = layers_[i];
    if (l.kv_shared) continue;
    const uint64_t krb = uint64_t(backend_->TensorBytes(l.keys) / max_context_);
    const uint64_t vrb =
        uint64_t(backend_->TensorBytes(l.values) / max_context_);
    for (uint64_t b = 0; b < uint64_t(count) * krb; ++b) {
      dst[d_at + b] = src[s_at + uint64_t(first) * krb + b];
    }
    s_at += uint64_t(src_count) * krb;
    d_at += uint64_t(count) * krb;
    for (uint64_t b = 0; b < uint64_t(count) * vrb; ++b) {
      dst[d_at + b] = src[s_at + uint64_t(first) * vrb + b];
    }
    s_at += uint64_t(src_count) * vrb;
    d_at += uint64_t(count) * vrb;
  }
  return true;
}

bool Gemma4::RestoreKvRows(int64_t first, int64_t count,
                           Span<const uint8_t> src) {
  int64_t end = 0;
  uint64_t expected = 0;
  const int64_t rb_total = KvRowBytes();
  if (first < 0 || count < 0 || rb_total < 0 ||
      !CheckedAddI64(first, count, &end) || end > max_context_ ||
      !CheckedMul(uint64_t(count), uint64_t(rb_total), &expected) ||
      src.size != expected) {
    return false;
  }
  uint64_t at = 0;
  for (uint64_t i = 0; i < layers_.size; ++i) {
    const Layer& l = layers_[i];
    if (l.kv_shared) continue;
    const uint64_t krb = uint64_t(backend_->TensorBytes(l.keys) / max_context_);
    const uint64_t vrb =
        uint64_t(backend_->TensorBytes(l.values) / max_context_);
    const uint64_t klen = uint64_t(count) * krb;
    const uint64_t vlen = uint64_t(count) * vrb;
    if (!backend_->UploadBytesAt(l.keys, uint64_t(first) * krb,
                                 src.Sub(at, klen))) {
      return false;
    }
    at += klen;
    if (!backend_->UploadBytesAt(l.values, uint64_t(first) * vrb,
                                 src.Sub(at, vlen))) {
      return false;
    }
    at += vlen;
  }
  return true;
}

}  // namespace odana::models
