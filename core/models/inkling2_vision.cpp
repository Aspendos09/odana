// Inkling 2 vision encoder (see inkling2_vision.h; ARCHITECTURE 4.9 C).

#include "models/inkling2_vision.h"

#include "base/math.h"
#include "models/gguf_lookup.h"
#include "vision/image_prep.h"

namespace odana::models {
namespace {

using backend::GeluKind;
using backend::Norm;
using backend::Output;
using backend::Weight;

constexpr double kRopeTheta = 10000;  // clip.vision.rope_theta in llama.cpp
constexpr int64_t kChannels = 3;      // RGB

/// Reads a positive integer key into *out; false when absent or not positive.
bool PositiveKey(const gguf::File& file, Str key, int64_t* out) {
  double v = 0;
  if (!Number(file, key, &v) || v < 1) return false;
  *out = int64_t(v);
  return true;
}

/// Reads an F32 value from a little-endian GGUF tensor payload.
float ReadF32At(const gguf::File& file, const Weight& w, int64_t index) {
  const uint64_t off =
      file.data_offset + file.tensors[w.index].offset + uint64_t(index) * 4;
  uint32_t bits = 0;
  for (uint64_t b = 0; b < 4; ++b) {
    bits |= uint32_t(file.bytes.data[off + b]) << (8 * b);
  }
  return __builtin_bit_cast(float, bits);
}

/// 2D normal-pair rotary angle of pair i (i < head_dim / 2): first half turns
/// with column position `col`, second half with row position `row`,
/// frequencies theta^(-4k / head_dim).
double RopeAngle(int64_t i, int64_t head_dim, int32_t row, int32_t col) {
  const int64_t quarter = head_dim / 4;
  const int64_t k = i < quarter ? i : i - quarter;
  const double frequency =
      Pow(kRopeTheta, -4.0 * double(k) / double(head_dim));
  return double(i < quarter ? col : row) * frequency;
}

}  // namespace

InitStatus Inkling2Vision::Init(const gguf::File& file,
                                backend::Backend& backend, Allocator& allocator,
                                int64_t max_patches) {
  backend_ = &backend;
  if (!backend.Supports(backend::Feature::kVision)) {
    return InitStatus::kUnsupportedBackend;
  }
  Qwen35VisionConfig& c = config_;
  double eps = 0;
  const bool keys =
      PositiveKey(file, "clip.vision.embedding_length"_str, &c.hidden) &&
      PositiveKey(file, "clip.vision.attention.head_count"_str, &c.heads) &&
      PositiveKey(file, "clip.vision.feed_forward_length"_str, &c.ffn) &&
      PositiveKey(file, "clip.vision.block_count"_str, &c.blocks) &&
      PositiveKey(file, "clip.vision.patch_size"_str, &c.patch) &&
      PositiveKey(file, "clip.vision.spatial_merge_size"_str, &c.merge) &&
      PositiveKey(file, "clip.vision.projection_dim"_str, &c.projection) &&
      Number(file, "clip.vision.attention.layer_norm_epsilon"_str, &eps) &&
      eps > 0 && c.hidden % c.heads == 0 && c.head_dim() % 4 == 0;
  if (!keys) return InitStatus::kMissingKey;
  c.eps = eps;
  for (uint64_t ch = 0; ch < uint64_t(kChannels); ++ch) {
    double m = 0, s = 0;
    if (!ArrayNumber(file, "clip.vision.image_mean"_str, ch, &m) ||
        !ArrayNumber(file, "clip.vision.image_std"_str, ch, &s) || s <= 0) {
      return InitStatus::kMissingKey;
    }
    c.mean[ch] = float(m);
    c.std[ch] = float(s);
  }
  if (const InitStatus s = FindWeights(file, allocator); s != InitStatus::kOk) {
    return s;
  }
  const int64_t group = c.merge * c.merge;
  max_patches_ = max_patches - max_patches % group;
  if (max_patches_ <= 0) return InitStatus::kShapeMismatch;
  if (const InitStatus s = CheckShapes(); s != InitStatus::kOk) return s;

  bool ok = true;
  const auto tensor = [&](int64_t rows, int64_t cols) {
    const backend::Tensor t = backend.Allocate(rows, cols);
    ok = ok && t.valid();
    return t;
  };
  const int64_t m = max_patches_, mp = m + 1, d = c.head_dim();
  patches_ = tensor(m, c.patch_values());
  x_ = tensor(mp, c.hidden);
  h_ = tensor(mp, c.hidden);
  q_in_ = tensor(mp, c.hidden);
  k_in_ = tensor(mp, c.hidden);
  q_ = tensor(mp, c.hidden);
  k_ = tensor(mp, c.hidden);
  v_ = tensor(mp, c.hidden);
  attention_ = tensor(mp, c.hidden);
  ffn_ = tensor(mp, c.ffn);
  rope_ = tensor(mp, d);
  merged_ = tensor(m / group, group * c.hidden);
  out_ = tensor(m / group, c.projection);
  if (!ok) return InitStatus::kOutOfMemory;

  cls_host_ = AllocateSpan<float>(allocator, uint64_t(c.hidden));
  rope_host_ = AllocateSpan<float>(allocator, uint64_t(mp * d));
  rows_ = AllocateSpan<int32_t>(allocator, uint64_t(m));
  cols_ = AllocateSpan<int32_t>(allocator, uint64_t(m));
  tap_index_ =
      AllocateSpan<int32_t>(allocator, uint64_t(m * vision::kPositionTaps));
  tap_weight_ =
      AllocateSpan<float>(allocator, uint64_t(m * vision::kPositionTaps));
  if (cls_host_.empty() || rope_host_.empty() || rows_.empty() ||
      cols_.empty() || tap_index_.empty() || tap_weight_.empty()) {
    return InitStatus::kOutOfMemory;
  }
  for (int64_t i = 0; i < c.hidden; ++i) {
    cls_host_[uint64_t(i)] =
        ReadF32At(file, class_embd_, i) + ReadF32At(file, class_pos_, i);
  }
  return InitStatus::kOk;
}

InitStatus Inkling2Vision::FindWeights(const gguf::File& file,
                                       Allocator& allocator) {
  bool found = true;
  const auto weight = [&](Str name) { return FindWeight(file, name, found); };
  patch_ = weight("v.patch_embd.weight"_str);
  class_embd_ = weight("v.class_embd"_str);
  class_pos_ = weight("v.class_position_embd.weight"_str);
  position_ = weight("v.position_embd.weight"_str);
  pre_w_ = weight("v.pre_ln.weight"_str);
  pre_b_ = weight("v.pre_ln.bias"_str);
  mm1_ = weight("mm.1.weight"_str);
  mm2_ = weight("mm.2.weight"_str);
  if (!found) return InitStatus::kMissingTensor;
  patch_.cols = config_.patch_values();
  patch_.rows = config_.hidden;

  blocks_ = AllocateSpan<Block>(allocator, uint64_t(config_.blocks));
  if (blocks_.empty()) return InitStatus::kOutOfMemory;
  for (int64_t i = 0; i < config_.blocks; ++i) {
    const auto block = [&](Str part) {
      Name name;
      name.Add("v.blk."_str).Add(i).Add("."_str).Add(part);
      return FindWeight(file, name.view(), found);
    };
    Block& b = blocks_[uint64_t(i)];
    b.ln1_w = block("ln1.weight"_str);
    b.ln1_b = block("ln1.bias"_str);
    b.q = block("attn_q.weight"_str);
    b.q_b = block("attn_q.bias"_str);
    b.k = block("attn_k.weight"_str);
    b.k_b = block("attn_k.bias"_str);
    b.v = block("attn_v.weight"_str);
    b.v_b = block("attn_v.bias"_str);
    b.out = block("attn_out.weight"_str);
    b.out_b = block("attn_out.bias"_str);
    b.ls1 = block("ls1.weight"_str);
    b.ln2_w = block("ln2.weight"_str);
    b.ln2_b = block("ln2.bias"_str);
    b.up = block("ffn_up.weight"_str);
    b.up_b = block("ffn_up.bias"_str);
    b.down = block("ffn_down.weight"_str);
    b.down_b = block("ffn_down.bias"_str);
    b.ls2 = block("ls2.weight"_str);
  }
  if (!found) return InitStatus::kMissingTensor;
  const int64_t entries = position_.rows;
  int64_t side = 1;
  while (side * side < entries) ++side;
  if (side * side != entries) return InitStatus::kShapeMismatch;
  config_.side = side;
  return InitStatus::kOk;
}

InitStatus Inkling2Vision::CheckShapes() const {
  const Qwen35VisionConfig& c = config_;
  const int64_t merged = c.merge * c.merge * c.hidden;
  const auto is = [](const Weight& w, int64_t cols, int64_t rows) {
    return w.cols == cols && w.rows == rows;
  };
  const auto f32 = [](const Weight& w, int64_t n) {
    return w.type == uint32_t(gguf::GgmlType::kF32) && w.cols * w.rows == n;
  };
  bool ok = f32(patch_, c.patch_values() * c.hidden) &&
            f32(class_embd_, c.hidden) && f32(class_pos_, c.hidden) &&
            f32(position_, c.side * c.side * c.hidden) &&
            position_.cols == c.hidden && f32(pre_w_, c.hidden) &&
            f32(pre_b_, c.hidden) && is(mm1_, merged, merged) &&
            is(mm2_, merged, c.projection);
  for (const Block& b : blocks_) {
    ok = ok && f32(b.ln1_w, c.hidden) && f32(b.ln1_b, c.hidden) &&
         is(b.q, c.hidden, c.hidden) && f32(b.q_b, c.hidden) &&
         is(b.k, c.hidden, c.hidden) && f32(b.k_b, c.hidden) &&
         is(b.v, c.hidden, c.hidden) && f32(b.v_b, c.hidden) &&
         is(b.out, c.hidden, c.hidden) && f32(b.out_b, c.hidden) &&
         f32(b.ls1, c.hidden) && f32(b.ln2_w, c.hidden) &&
         f32(b.ln2_b, c.hidden) && is(b.up, c.hidden, c.ffn) &&
         f32(b.up_b, c.ffn) && is(b.down, c.ffn, c.hidden) &&
         f32(b.down_b, c.hidden) && f32(b.ls2, c.hidden);
  }
  return ok ? InitStatus::kOk : InitStatus::kShapeMismatch;
}

bool Inkling2Vision::Encode(Span<const float> patches, int32_t grid_h,
                            int32_t grid_w, Span<float> out) {
  const Qwen35VisionConfig& c = config_;
  const int64_t n = int64_t(grid_h) * grid_w;
  const int64_t tokens = n / (c.merge * c.merge);
  if (grid_h <= 0 || grid_w <= 0 || grid_h % c.merge != 0 ||
      grid_w % c.merge != 0 || n > max_patches_ ||
      patches.size != uint64_t(n * c.patch_values()) ||
      out.size != uint64_t(tokens * c.projection)) {
    return false;
  }
  Embed(patches, n, grid_h, grid_w);
  for (const Block& b : blocks_) RunBlock(b, n + 1);
  Merge(n);
  backend_->ReadRows(out_, 0, tokens, out);
  return true;
}

void Inkling2Vision::Embed(Span<const float> patches, int64_t n, int32_t grid_h,
                           int32_t grid_w) {
  backend::Backend& b = *backend_;
  const Qwen35VisionConfig& c = config_;
  const uint64_t taps = uint64_t(n) * vision::kPositionTaps;
  vision::PatchPositions(grid_h, grid_w, int32_t(c.side), int32_t(c.merge),
                         rows_.Sub(0, uint64_t(n)), cols_.Sub(0, uint64_t(n)),
                         tap_index_.Sub(0, taps), tap_weight_.Sub(0, taps),
                         /*align_corners=*/false);
  const int64_t m = n + 1, d = c.head_dim(), half = d / 2;
  for (int64_t p = 0; p < m; ++p) {
    const int32_t row = p < n ? rows_[uint64_t(p)] + 1 : 0;
    const int32_t col = p < n ? cols_[uint64_t(p)] + 1 : 0;
    for (int64_t i = 0; i < half; ++i) {
      const double a = RopeAngle(i, d, row, col);
      rope_host_[uint64_t(p * d + i)] = float(Cos(a));
      rope_host_[uint64_t(p * d + half + i)] = float(Sin(a));
    }
  }
  b.UploadRows(rope_, 0, rope_host_.Sub(0, uint64_t(m * d)));
  b.UploadRows(patches_, 0, patches);
  b.EmbedBlend(position_, tap_index_.Sub(0, taps), tap_weight_.Sub(0, taps),
               vision::kPositionTaps, backend::Reshape(x_, n, c.hidden));
  b.Linear(patch_, {patches_}, n, Norm::None(), Output::kAdd, {x_});
  b.UploadRows(x_, n, cls_host_);
  b.LayerNorm(x_, m, pre_w_, pre_b_, float(c.eps), {x_});
}

void Inkling2Vision::RunBlock(const Block& l, int64_t m) {
  backend::Backend& b = *backend_;
  const Qwen35VisionConfig& c = config_;
  const int64_t d = c.head_dim();
  const float eps = float(c.eps);
  b.LayerNorm(x_, m, l.ln1_w, l.ln1_b, eps, {h_});
  b.Linear(l.q, {h_}, m, Norm::None(), Output::kOverwrite, {q_in_});
  b.AddBias({q_in_}, m, l.q_b);
  b.Rope({q_in_, 0, d}, m, d, d, rope_, 0, {q_}, /*normal_pairs=*/true);
  b.Linear(l.k, {h_}, m, Norm::None(), Output::kOverwrite, {k_in_});
  b.AddBias({k_in_}, m, l.k_b);
  b.Rope({k_in_, 0, d}, m, d, d, rope_, 0, {k_}, /*normal_pairs=*/true);
  b.Linear(l.v, {h_}, m, Norm::None(), Output::kOverwrite, {v_});
  b.AddBias({v_}, m, l.v_b);
  const backend::AttentionShape shape{c.heads, c.heads, d,
                                      float(1.0 / Sqrt(double(d)))};
  b.FullAttention({q_, 0, d}, {k_, 0, d}, {v_, 0, d}, m, shape, attention_);
  b.Linear(l.out, {attention_}, m, Norm::None(), Output::kOverwrite, {h_});
  b.AddBias({h_}, m, l.out_b);
  b.AddScaled(h_, m, l.ls1, {x_});
  b.LayerNorm(x_, m, l.ln2_w, l.ln2_b, eps, {h_});
  b.Linear(l.up, {h_}, m, Norm::None(), Output::kOverwrite, {ffn_});
  b.AddBias({ffn_}, m, l.up_b);
  b.Gelu(ffn_, m, GeluKind::kErf);
  b.Linear(l.down, {ffn_}, m, Norm::None(), Output::kOverwrite, {h_});
  b.AddBias({h_}, m, l.down_b);
  b.AddScaled(h_, m, l.ls2, {x_});
}

void Inkling2Vision::Merge(int64_t n) {
  backend::Backend& b = *backend_;
  const Qwen35VisionConfig& c = config_;
  const int64_t group = c.merge * c.merge, tokens = n / group;
  // The first n rows of x_ are the merge-ordered patches (CLS sits at row n).
  const backend::Tensor grouped =
      backend::Reshape(x_, tokens, group * c.hidden);
  b.Linear(mm1_, {grouped}, tokens, Norm::None(), Output::kOverwrite,
           {merged_});
  b.Gelu(merged_, tokens, GeluKind::kErf);
  b.Linear(mm2_, {merged_}, tokens, Norm::None(), Output::kOverwrite, {out_});
}

}  // namespace odana::models
