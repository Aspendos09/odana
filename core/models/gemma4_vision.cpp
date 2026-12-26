// Gemma 4 vision encoder (see gemma4_vision.h; ARCHITECTURE 4.8).

#include "models/gemma4_vision.h"

#include "base/math.h"
#include "models/gguf_lookup.h"

namespace odana::models {
namespace {

backend::Weight BlkWeight(const gguf::File& file, int64_t idx, Str suffix,
                          bool& found) {
  Name name;
  name.Add("v.blk."_str).Add(idx).Add("."_str).Add(suffix);
  return FindWeight(file, name.view(), found);
}

backend::Weight OptBlkWeight(const gguf::File& file, int64_t idx, Str suffix) {
  bool found = true;
  const backend::Weight w = BlkWeight(file, idx, suffix, found);
  return found ? w : backend::Weight{};
}

bool ReadOptScalar(const gguf::File& file, Str name, float* out) {
  bool found = true;
  const backend::Weight w = FindWeight(file, name, found);
  if (!found || w.type != 0u || w.cols * w.rows < 1) return false;
  const uint64_t off = file.data_offset + file.tensors[w.index].offset;
  if (off + 4 > file.bytes.size) return false;
  uint32_t bits = LoadLe<uint32_t>(file.bytes.data + off);
  __builtin_memcpy(out, &bits, sizeof(float));
  return true;
}

void ReadClampBounds(const gguf::File& file, int64_t idx, Str op,
                     bool* has_in, float* in_lo, float* in_hi,
                     bool* has_out, float* out_lo, float* out_hi) {
  Name n_in_lo, n_in_hi, n_out_lo, n_out_hi;
  n_in_lo.Add("v.blk."_str).Add(idx).Add("."_str).Add(op).Add(".input_min"_str);
  n_in_hi.Add("v.blk."_str).Add(idx).Add("."_str).Add(op).Add(".input_max"_str);
  n_out_lo.Add("v.blk."_str).Add(idx).Add("."_str).Add(op).Add(".output_min"_str);
  n_out_hi.Add("v.blk."_str).Add(idx).Add("."_str).Add(op).Add(".output_max"_str);
  float a = 0, b = 0;
  if (ReadOptScalar(file, n_in_lo.view(), &a) &&
      ReadOptScalar(file, n_in_hi.view(), &b)) {
    *has_in = true;
    *in_lo = a;
    *in_hi = b;
  }
  if (ReadOptScalar(file, n_out_lo.view(), &a) &&
      ReadOptScalar(file, n_out_hi.view(), &b)) {
    *has_out = true;
    *out_lo = a;
    *out_hi = b;
  }
}

void ReadRgb3(const gguf::File& file, Str key, float out[3], float def_val) {
  for (int i = 0; i < 3; ++i) {
    double v = def_val;
    (void)ArrayNumber(file, key, uint64_t(i), &v);
    out[i] = float(v);
  }
}

}  // namespace

InitStatus Gemma4Vision::Init(const gguf::File& file, backend::Backend& backend,
                              Allocator& allocator, int64_t max_patches) {
  backend_ = &backend;
  if (!backend_->Supports(backend::Feature::kVision) ||
      !backend_->Supports(backend::Feature::kRecurrent)) {
    return InitStatus::kUnsupportedBackend;
  }
  double hidden = 0, ffn = 0, blocks = 0, heads = 0, patch = 0, proj = 0;
  if (!Number(file, "clip.vision.embedding_length"_str, &hidden) ||
      !Number(file, "clip.vision.feed_forward_length"_str, &ffn) ||
      !Number(file, "clip.vision.block_count"_str, &blocks) ||
      !Number(file, "clip.vision.attention.head_count"_str, &heads) ||
      !Number(file, "clip.vision.patch_size"_str, &patch) ||
      !Number(file, "clip.vision.projection_dim"_str, &proj) ||
      hidden <= 0 || ffn <= 0 || blocks <= 0 || heads <= 0 || patch <= 0 ||
      proj <= 0) {
    return InitStatus::kMissingKey;
  }
  config_.hidden = int64_t(hidden);
  config_.ffn = int64_t(ffn);
  config_.blocks = int64_t(blocks);
  config_.heads = int64_t(heads);
  config_.patch = int64_t(patch);
  config_.projection = int64_t(proj);

  double merge = 2.0;
  if (!Number(file, "clip.vision.spatial_merge_size"_str, &merge)) {
    (void)Number(file, "clip.vision.pooling_kernel_size"_str, &merge);
  }
  config_.merge = merge > 0 ? int64_t(merge) : 2;
  double eps = 1e-6;
  (void)Number(file, "clip.vision.attention.layer_norm_epsilon"_str, &eps);
  config_.eps = eps;
  rope_base_ = 100.0;
  (void)Number(file, "clip.vision.rope.freq_base"_str, &rope_base_);
  ReadRgb3(file, "clip.vision.image_mean"_str, config_.mean, 0.0f);
  ReadRgb3(file, "clip.vision.image_std"_str, config_.std, 1.0f);

  const int64_t head_dim = config_.head_dim();
  if (head_dim <= 0 || head_dim > 128 || config_.hidden % config_.heads != 0 ||
      (head_dim & 3) != 0) {
    return InitStatus::kShapeMismatch;
  }
  const int64_t m2 = config_.merge * config_.merge;
  if (max_patches <= 0 || max_patches % m2 != 0) return InitStatus::kMissingKey;
  max_patches_ = max_patches;

  blocks_ = AllocateSpan<Block>(allocator, uint64_t(config_.blocks));
  if (blocks_.empty()) return InitStatus::kOutOfMemory;

  InitStatus st = FindWeights(file, allocator);
  if (st != InitStatus::kOk) return st;

  const int64_t max_tokens = max_patches_ / m2;
  patches_ = backend_->Allocate(max_patches_, config_.patch_values());
  x_ = backend_->Allocate(max_patches_, config_.hidden);
  h_ = backend_->Allocate(max_patches_, config_.hidden);
  tmp_in_ = backend_->Allocate(max_patches_, config_.ffn > config_.hidden
                                                 ? config_.ffn
                                                 : config_.hidden);
  q_ = backend_->Allocate(max_patches_, config_.hidden);
  k_ = backend_->Allocate(max_patches_, config_.hidden);
  v_ = backend_->Allocate(max_patches_, config_.hidden);
  attn_ = backend_->Allocate(max_patches_, config_.hidden);
  proj_ = backend_->Allocate(max_patches_, config_.hidden);
  gate_ = backend_->Allocate(max_patches_, config_.ffn);
  up_ = backend_->Allocate(max_patches_, config_.ffn);
  ffn_out_ = backend_->Allocate(max_patches_, config_.hidden);
  rope_ = backend_->Allocate(max_patches_, head_dim);
  pooled_ = backend_->Allocate(max_tokens, config_.hidden);
  out_ = backend_->Allocate(max_tokens, config_.projection);
  if (!patches_.valid() || !x_.valid() || !h_.valid() || !tmp_in_.valid() ||
      !q_.valid() || !k_.valid() || !v_.valid() || !attn_.valid() ||
      !proj_.valid() || !gate_.valid() || !up_.valid() || !ffn_out_.valid() ||
      !rope_.valid() || !pooled_.valid() || !out_.valid()) {
    return InitStatus::kOutOfMemory;
  }

  rope_host_ = AllocateSpan<float>(allocator, uint64_t(max_patches_ * head_dim));
  rows_ = AllocateSpan<int32_t>(allocator, uint64_t(max_patches_));
  cols_ = AllocateSpan<int32_t>(allocator, uint64_t(max_patches_));
  tap_index_ = AllocateSpan<int32_t>(allocator, uint64_t(max_patches_));
  tap_weight_ = AllocateSpan<float>(allocator, uint64_t(max_patches_));
  if (rope_host_.empty() || rows_.empty() || cols_.empty() ||
      tap_index_.empty() || tap_weight_.empty()) {
    return InitStatus::kOutOfMemory;
  }
  return InitStatus::kOk;
}

InitStatus Gemma4Vision::FindWeights(const gguf::File& file,
                                     Allocator& allocator) {
  (void)allocator;
  bool found = true;
  patch_w_ = FindWeight(file, "v.patch_embd.weight"_str, found);
  pos_embd_ = FindWeight(file, "v.position_embd.weight"_str, found);
  proj_w_ = FindWeight(file, "mm.input_projection.weight"_str, found);
  if (!found) return InitStatus::kMissingTensor;

  bool has_pb = true;
  patch_b_ = FindWeight(file, "v.patch_embd.bias"_str, has_pb);
  has_patch_b_ = has_pb;
  bool has_sn = true;
  soft_emb_norm_ = FindWeight(file, "mm.soft_emb_norm.weight"_str, has_sn);
  has_soft_norm_ = has_sn;

  const int64_t side = int64_t(Sqrt(double(pos_embd_.rows)) + 0.5);
  if (side <= 0 || side * side != pos_embd_.rows ||
      pos_embd_.cols != config_.hidden ||
      patch_w_.cols != config_.patch_values() ||
      patch_w_.rows != config_.hidden || proj_w_.cols != config_.hidden ||
      proj_w_.rows != config_.projection) {
    return InitStatus::kShapeMismatch;
  }
  config_.side = side;

  for (int64_t i = 0; i < config_.blocks; ++i) {
    Block& b = blocks_[uint64_t(i)];
    b.attn_norm = BlkWeight(file, i, "attn_norm.weight"_str, found);
    b.q = BlkWeight(file, i, "attn_q.weight"_str, found);
    b.k = BlkWeight(file, i, "attn_k.weight"_str, found);
    b.v = BlkWeight(file, i, "attn_v.weight"_str, found);
    b.q_norm = BlkWeight(file, i, "attn_q_norm.weight"_str, found);
    b.k_norm = BlkWeight(file, i, "attn_k_norm.weight"_str, found);
    b.out = BlkWeight(file, i, "attn_out.weight"_str, found);
    b.post_attn_norm =
        BlkWeight(file, i, "post_attention_norm.weight"_str, found);
    b.ffn_norm = BlkWeight(file, i, "ffn_norm.weight"_str, found);
    b.gate = BlkWeight(file, i, "ffn_gate.weight"_str, found);
    b.up = BlkWeight(file, i, "ffn_up.weight"_str, found);
    b.down = BlkWeight(file, i, "ffn_down.weight"_str, found);
    if (!found) return InitStatus::kMissingTensor;
    b.post_ffn_norm = OptBlkWeight(file, i, "post_ffw_norm.weight"_str);
    if (b.post_ffn_norm.rows == 0) {
      b.post_ffn_norm = BlkWeight(file, i, "post_ffn_norm.weight"_str, found);
      if (!found) return InitStatus::kMissingTensor;
    }
    const int64_t h = config_.hidden;
    const int64_t f = config_.ffn;
    const int64_t max_in = f > h ? f : h;
    if (b.q.cols != h || b.q.rows != h || b.k.cols != h || b.k.rows != h ||
        b.v.cols != h || b.v.rows != h || b.out.cols != h || b.out.rows != h ||
        b.gate.cols != h || b.gate.rows != f || b.up.cols != h ||
        b.up.rows != f || b.down.cols != f || b.down.rows != h ||
        b.q.cols > max_in || b.gate.cols > max_in || b.down.cols > max_in) {
      return InitStatus::kShapeMismatch;
    }
    if (!backend_->IsDryRun()) {
      ReadClampBounds(file, i, "attn_q"_str, &b.q_clamp.has_in,
                      &b.q_clamp.in_lo, &b.q_clamp.in_hi, &b.q_clamp.has_out,
                      &b.q_clamp.out_lo, &b.q_clamp.out_hi);
      ReadClampBounds(file, i, "attn_k"_str, &b.k_clamp.has_in,
                      &b.k_clamp.in_lo, &b.k_clamp.in_hi, &b.k_clamp.has_out,
                      &b.k_clamp.out_lo, &b.k_clamp.out_hi);
      ReadClampBounds(file, i, "attn_v"_str, &b.v_clamp.has_in,
                      &b.v_clamp.in_lo, &b.v_clamp.in_hi, &b.v_clamp.has_out,
                      &b.v_clamp.out_lo, &b.v_clamp.out_hi);
      ReadClampBounds(file, i, "attn_out"_str, &b.out_clamp.has_in,
                      &b.out_clamp.in_lo, &b.out_clamp.in_hi,
                      &b.out_clamp.has_out, &b.out_clamp.out_lo,
                      &b.out_clamp.out_hi);
      ReadClampBounds(file, i, "ffn_gate"_str, &b.gate_clamp.has_in,
                      &b.gate_clamp.in_lo, &b.gate_clamp.in_hi,
                      &b.gate_clamp.has_out, &b.gate_clamp.out_lo,
                      &b.gate_clamp.out_hi);
      ReadClampBounds(file, i, "ffn_up"_str, &b.up_clamp.has_in,
                      &b.up_clamp.in_lo, &b.up_clamp.in_hi,
                      &b.up_clamp.has_out, &b.up_clamp.out_lo,
                      &b.up_clamp.out_hi);
      ReadClampBounds(file, i, "ffn_down"_str, &b.down_clamp.has_in,
                      &b.down_clamp.in_lo, &b.down_clamp.in_hi,
                      &b.down_clamp.has_out, &b.down_clamp.out_lo,
                      &b.down_clamp.out_hi);
    }
  }
  return InitStatus::kOk;
}

void Gemma4Vision::Embed(Span<const float> patches, int64_t n, int32_t grid_h,
                         int32_t grid_w) {
  const int32_t m = int32_t(config_.merge);
  const int64_t d = config_.head_dim();
  const int64_t half = d / 2;
  const int64_t qtr = d / 4;
  int64_t idx = 0;
  for (int32_t by = 0; by < grid_h / m; ++by) {
    for (int32_t bx = 0; bx < grid_w / m; ++bx) {
      for (int32_t dy = 0; dy < m; ++dy) {
        for (int32_t dx = 0; dx < m; ++dx) {
          const int32_t py = by * m + dy;
          const int32_t px = bx * m + dx;
          rows_[uint64_t(idx)] = py;
          cols_[uint64_t(idx)] = px;
          const int32_t sy =
              grid_h > 1 ? int32_t(py * (config_.side - 1) / (grid_h - 1)) : 0;
          const int32_t sx =
              grid_w > 1 ? int32_t(px * (config_.side - 1) / (grid_w - 1)) : 0;
          tap_index_[uint64_t(idx)] = int32_t(sy * config_.side + sx);
          tap_weight_[uint64_t(idx)] = 1.0f;
          ++idx;
        }
      }
    }
  }
  for (int64_t r = 0; r < n; ++r) {
    const double py = double(rows_[uint64_t(r)]);
    const double px = double(cols_[uint64_t(r)]);
    const uint64_t base = uint64_t(r * d);
    for (int64_t i = 0; i < qtr; ++i) {
      const double freq = Pow(rope_base_, -double(2 * i) / double(half));
      const double ay = py * freq;
      const double ax = px * freq;
      rope_host_[base + uint64_t(i)] = float(Cos(ay));
      rope_host_[base + uint64_t(half + i)] = float(Sin(ay));
      rope_host_[base + uint64_t(qtr + i)] = float(Cos(ax));
      rope_host_[base + uint64_t(half + qtr + i)] = float(Sin(ax));
    }
  }
  backend_->UploadRows(rope_, 0, rope_host_.Sub(0, uint64_t(n * d)));
  backend_->UploadRows(patches_, 0, patches);
  backend_->Linear(patch_w_, {patches_}, n, backend::Norm::None(),
                   backend::Output::kOverwrite, {h_});
  if (has_patch_b_) backend_->AddBias({h_, 0}, n, patch_b_);
  // Use EmbedBlend with 1 nearest-neighbor tap into x_, then add patch embd.
  backend_->EmbedBlend(pos_embd_, tap_index_.Sub(0, uint64_t(n)),
                       tap_weight_.Sub(0, uint64_t(n)), 1,
                       backend::Reshape(x_, n, config_.hidden));
  backend_->Axpby(x_, 0, h_, 0, n * config_.hidden, 1.0f, 1.0f);
}

void Gemma4Vision::ClampLinear(const backend::Weight& w, const ClampBounds& cb,
                               backend::Tensor x, int64_t n,
                               backend::Tensor out) {
  backend::Tensor src = x;
  if (cb.has_in) {
    const int64_t count = n * w.cols;
    const backend::Tensor in_view = backend::Reshape(tmp_in_, n, w.cols);
    backend_->Axpby(in_view, 0, x, 0, count, 0.0f, 1.0f);
    backend_->Clamp(in_view, count, cb.in_lo, cb.in_hi);
    src = in_view;
  }
  backend_->Linear(w, {src}, n, backend::Norm::None(),
                   backend::Output::kOverwrite, {out});
  if (cb.has_out) {
    backend_->Clamp(out, n * w.rows, cb.out_lo, cb.out_hi);
  }
}

void Gemma4Vision::RunBlock(const Block& b, int64_t n) {
  const int64_t d = config_.head_dim();
  const float eps = float(config_.eps);
  const backend::Norm norm1 = backend::Norm::With(b.attn_norm, eps);
  const backend::Norm qn = backend::Norm::With(b.q_norm, eps);
  const backend::Norm kn = backend::Norm::With(b.k_norm, eps);
  const backend::Norm vn = backend::Norm::With(backend::Weight{}, eps);

  backend_->RmsNormRows(x_, n, norm1, {h_});
  ClampLinear(b.q, b.q_clamp, h_, n, q_);
  ClampLinear(b.k, b.k_clamp, h_, n, k_);
  ClampLinear(b.v, b.v_clamp, h_, n, v_);
  // Q/K per-head RMSNorm + 2D NEOX RoPE, unweighted V per-head RMSNorm.
  // Use separate destination buffers (head_norm_rope requires X != Out).
  backend_->HeadNormRope({q_, 0, d}, n, qn, d, d, rope_, 0, {attn_, 0});
  backend_->HeadNormRope({k_, 0, d}, n, kn, d, d, rope_, 0, {proj_, 0});
  backend_->HeadNormRope({v_, 0, d}, n, vn, d, 0, backend::Tensor{}, 0,
                         {ffn_out_, 0});

  const backend::AttentionShape shape{config_.heads, config_.heads, d, 1.0f};
  backend_->FullAttention({attn_, 0, d}, {proj_, 0, d}, {ffn_out_, 0, d}, n,
                          shape, q_);
  ClampLinear(b.out, b.out_clamp, q_, n, proj_);
  backend_->RmsNormRows(proj_, n, backend::Norm::With(b.post_attn_norm, eps),
                        {proj_});
  backend_->Axpby(x_, 0, proj_, 0, n * config_.hidden, 1.0f, 1.0f);

  backend_->RmsNormRows(x_, n, backend::Norm::With(b.ffn_norm, eps), {h_});
  ClampLinear(b.gate, b.gate_clamp, h_, n, gate_);
  backend_->Gelu(gate_, n, backend::GeluKind::kTanh);
  ClampLinear(b.up, b.up_clamp, h_, n, up_);
  backend_->Mul(gate_, up_, n * config_.ffn);
  ClampLinear(b.down, b.down_clamp, gate_, n, ffn_out_);
  backend_->RmsNormRows(ffn_out_, n, backend::Norm::With(b.post_ffn_norm, eps),
                        {ffn_out_});
  backend_->Axpby(x_, 0, ffn_out_, 0, n * config_.hidden, 1.0f, 1.0f);
}

void Gemma4Vision::PoolAndProject(int64_t n) {
  const int64_t m2 = config_.merge * config_.merge;
  const int64_t tokens = n / m2;
  const int64_t dim = config_.hidden;
  const float inv_m2 = 1.0f / float(m2);
  // Spatial average pool over each merge x merge block (consecutive rows).
  for (int64_t t = 0; t < tokens; ++t) {
    backend_->Axpby(pooled_, t * dim, x_, (t * m2) * dim, dim, 0.0f, inv_m2);
    for (int64_t k = 1; k < m2; ++k) {
      backend_->Axpby(pooled_, t * dim, x_, (t * m2 + k) * dim, dim, 1.0f,
                      inv_m2);
    }
  }
  const backend::Norm norm =
      has_soft_norm_
          ? backend::Norm::With(soft_emb_norm_, float(config_.eps))
          : backend::Norm::None();
  backend_->Linear(proj_w_, {pooled_}, tokens, norm,
                   backend::Output::kOverwrite, {out_});
}

bool Gemma4Vision::Encode(Span<const float> patches, int32_t grid_h,
                          int32_t grid_w, Span<float> out) {
  const int32_t m = int32_t(config_.merge);
  if (grid_h <= 0 || grid_w <= 0 || grid_h % m != 0 || grid_w % m != 0) {
    return false;
  }
  const int64_t n = int64_t(grid_h) * int64_t(grid_w);
  const int64_t tokens = n / (config_.merge * config_.merge);
  if (n > max_patches_ ||
      patches.size != uint64_t(n * config_.patch_values()) ||
      out.size != uint64_t(tokens * config_.projection)) {
    return false;
  }
  Embed(patches, n, grid_h, grid_w);
  for (int64_t i = 0; i < config_.blocks; ++i) {
    RunBlock(blocks_[uint64_t(i)], n);
  }
  PoolAndProject(n);
  backend_->ReadRows(out_, 0, tokens, out);
  return true;
}

}  // namespace odana::models
