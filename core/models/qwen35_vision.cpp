// Qwen3.5 vision encoder (see qwen35_vision.h; ARCHITECTURE 4.8).

#include "models/qwen35_vision.h"

#include "base/math.h"
#include "models/gguf_lookup.h"
#include "vision/image_prep.h"

namespace odana::models {
namespace {

using backend::GeluKind;
using backend::Norm;
using backend::Output;
using backend::Weight;

constexpr double kRopeTheta = 10000;  // Qwen3-VL VisionRotaryEmbedding base
constexpr int64_t kChannels = 3;      // RGB
constexpr int64_t kQkv = 3;           // q | k | v in attn_qkv rows

/// Reads a positive integer key into *out; false when absent or not positive.
bool PositiveKey(const gguf::File& file, Str key, int64_t* out) {
  double v = 0;
  if (!Number(file, key, &v) || v < 1) return false;
  *out = int64_t(v);
  return true;
}

/// The vision rotary angle of pair i (i < head_dim / 2) for a patch at grid
/// (row, col): the first half of the pairs turn with the row, the second
/// with the column, frequencies theta^(-4k / head_dim) (Qwen3-VL rot_pos_emb).
double RopeAngle(int64_t i, int64_t head_dim, int32_t row, int32_t col) {
  const int64_t quarter = head_dim / 4;
  const int64_t k = i < quarter ? i : i - quarter;
  const double frequency =
      Pow(kRopeTheta, -4.0 * double(k) / double(head_dim));
  return double(i < quarter ? row : col) * frequency;
}

}  // namespace

InitStatus Qwen35Vision::Init(const gguf::File& file,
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
  if (const InitStatus s = FindWeights(file, allocator); s != InitStatus::kOk) return s;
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
  const int64_t m = max_patches_, d = c.head_dim();
  patches_ = tensor(m, c.patch_values());
  x_ = tensor(m, c.hidden);
  h_ = tensor(m, c.hidden);
  qkv_ = tensor(m, kQkv * c.hidden);
  q_ = tensor(m, c.hidden);
  k_ = tensor(m, c.hidden);
  attention_ = tensor(m, c.hidden);
  ffn_ = tensor(m, c.ffn);
  rope_ = tensor(m, d);
  merged_ = tensor(m / group, group * c.hidden);
  out_ = tensor(m / group, c.projection);
  if (!ok) return InitStatus::kOutOfMemory;
  patch_host_ = AllocateSpan<float>(allocator, uint64_t(m * c.patch_values()));
  rope_host_ = AllocateSpan<float>(allocator, uint64_t(m * d));
  rows_ = AllocateSpan<int32_t>(allocator, uint64_t(m));
  cols_ = AllocateSpan<int32_t>(allocator, uint64_t(m));
  tap_index_ =
      AllocateSpan<int32_t>(allocator, uint64_t(m * vision::kPositionTaps));
  tap_weight_ =
      AllocateSpan<float>(allocator, uint64_t(m * vision::kPositionTaps));
  if (patch_host_.empty() || rope_host_.empty() || rows_.empty() ||
      cols_.empty() || tap_index_.empty() || tap_weight_.empty()) {
    return InitStatus::kOutOfMemory;
  }
  return InitStatus::kOk;
}

InitStatus Qwen35Vision::FindWeights(const gguf::File& file,
                                     Allocator& allocator) {
  bool found = true;
  const auto weight = [&](Str name) { return FindWeight(file, name, found); };
  patch0_ = weight("v.patch_embd.weight"_str);
  patch1_ = weight("v.patch_embd.weight.1"_str);
  patch_b_ = weight("v.patch_embd.bias"_str);
  position_ = weight("v.position_embd.weight"_str);
  post_w_ = weight("v.post_ln.weight"_str);
  post_b_ = weight("v.post_ln.bias"_str);
  fc1_ = weight("mm.0.weight"_str);
  fc1_b_ = weight("mm.0.bias"_str);
  fc2_ = weight("mm.2.weight"_str);
  fc2_b_ = weight("mm.2.bias"_str);
  if (!found) return InitStatus::kMissingTensor;
  // The Conv3d slices are [patch, patch, 3, hidden] in ggml: one row of
  // 3 * patch * patch values per output channel.
  patch0_.cols = patch1_.cols = config_.patch_values();
  patch0_.rows = patch1_.rows = config_.hidden;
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
    b.qkv = block("attn_qkv.weight"_str);
    b.qkv_b = block("attn_qkv.bias"_str);
    b.out = block("attn_out.weight"_str);
    b.out_b = block("attn_out.bias"_str);
    b.ln2_w = block("ln2.weight"_str);
    b.ln2_b = block("ln2.bias"_str);
    b.up = block("ffn_up.weight"_str);
    b.up_b = block("ffn_up.bias"_str);
    b.down = block("ffn_down.weight"_str);
    b.down_b = block("ffn_down.bias"_str);
  }
  if (!found) return InitStatus::kMissingTensor;
  const int64_t entries = position_.rows;
  int64_t side = 1;
  while (side * side < entries) ++side;
  if (side * side != entries) return InitStatus::kShapeMismatch;
  config_.side = side;
  return InitStatus::kOk;
}

InitStatus Qwen35Vision::CheckShapes() const {
  const Qwen35VisionConfig& c = config_;
  const int64_t merged = c.merge * c.merge * c.hidden;
  const auto is = [](const Weight& w, int64_t cols, int64_t rows) {
    return w.cols == cols && w.rows == rows;
  };
  const auto f32 = [](const Weight& w, int64_t n) {
    return w.type == uint32_t(gguf::GgmlType::kF32) && w.cols * w.rows == n;
  };
  bool ok = f32(patch0_, c.patch_values() * c.hidden) &&
            f32(patch1_, c.patch_values() * c.hidden) &&
            f32(patch_b_, c.hidden) && f32(position_, c.side * c.side *
                                                          c.hidden) &&
            position_.cols == c.hidden && f32(post_w_, c.hidden) &&
            f32(post_b_, c.hidden) && is(fc1_, merged, merged) &&
            f32(fc1_b_, merged) && is(fc2_, merged, c.projection) &&
            f32(fc2_b_, c.projection);
  for (const Block& b : blocks_) {
    ok = ok && f32(b.ln1_w, c.hidden) && f32(b.ln1_b, c.hidden) &&
         is(b.qkv, c.hidden, kQkv * c.hidden) &&
         f32(b.qkv_b, kQkv * c.hidden) && is(b.out, c.hidden, c.hidden) &&
         f32(b.out_b, c.hidden) && f32(b.ln2_w, c.hidden) &&
         f32(b.ln2_b, c.hidden) && is(b.up, c.hidden, c.ffn) &&
         f32(b.up_b, c.ffn) && is(b.down, c.ffn, c.hidden) &&
         f32(b.down_b, c.hidden);
  }
  return ok ? InitStatus::kOk : InitStatus::kShapeMismatch;
}

bool Qwen35Vision::Encode(Span<const float> patches, int32_t grid_h,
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
  for (uint64_t i = 0; i < patches.size; ++i) patch_host_[i] = patches[i];
  Embed(n, grid_h, grid_w);
  for (const Block& b : blocks_) RunBlock(b, n);
  Merge(n);
  for (int64_t t = 0; t < tokens; ++t) {
    backend_->Read(out_, t, out.Sub(uint64_t(t * c.projection),
                                    uint64_t(c.projection)));
  }
  return true;
}

void Qwen35Vision::Embed(int64_t n, int32_t grid_h, int32_t grid_w) {
  backend::Backend& b = *backend_;
  const Qwen35VisionConfig& c = config_;
  const uint64_t taps = uint64_t(n) * vision::kPositionTaps;
  vision::PatchPositions(grid_h, grid_w, int32_t(c.side), int32_t(c.merge),
                         rows_.Sub(0, uint64_t(n)), cols_.Sub(0, uint64_t(n)),
                         tap_index_.Sub(0, taps), tap_weight_.Sub(0, taps));
  // Rope table rows: cos of the head_dim / 2 pair angles, then their sines.
  const int64_t d = c.head_dim(), half = d / 2;
  for (int64_t p = 0; p < n; ++p) {
    for (int64_t i = 0; i < half; ++i) {
      const double a = RopeAngle(i, d, rows_[uint64_t(p)], cols_[uint64_t(p)]);
      rope_host_[uint64_t(p * d + i)] = float(Cos(a));
      rope_host_[uint64_t(p * d + half + i)] = float(Sin(a));
    }
  }
  b.Upload(rope_, rope_host_);
  b.Upload(patches_, patch_host_);
  // x = position table taps, then += (W0 + W1) p + bias (Conv3d over two
  // equal frames).
  b.EmbedBlend(position_, tap_index_.Sub(0, taps), tap_weight_.Sub(0, taps),
               vision::kPositionTaps, backend::Reshape(x_, n, c.hidden));
  b.Linear(patch0_, {patches_}, n, Norm::None(), Output::kAdd, {x_});
  b.Linear(patch1_, {patches_}, n, Norm::None(), Output::kAdd, {x_});
  b.AddBias({x_}, n, patch_b_);
}

void Qwen35Vision::RunBlock(const Block& l, int64_t n) {
  backend::Backend& b = *backend_;
  const Qwen35VisionConfig& c = config_;
  const int64_t d = c.head_dim();
  const float eps = float(c.eps);
  b.LayerNorm(x_, n, l.ln1_w, l.ln1_b, eps, {h_});
  b.Linear(l.qkv, {h_}, n, Norm::None(), Output::kOverwrite, {qkv_});
  b.AddBias({qkv_}, n, l.qkv_b);
  b.Rope({qkv_, 0, d}, n, d, d, rope_, 0, {q_});
  b.Rope({qkv_, c.hidden, d}, n, d, d, rope_, 0, {k_});
  const backend::AttentionShape shape{c.heads, c.heads, d,
                                      float(1.0 / Sqrt(double(d)))};
  b.FullAttention({q_, 0, d}, {k_, 0, d}, {qkv_, 2 * c.hidden, d}, n, shape,
                  attention_);
  b.Linear(l.out, {attention_}, n, Norm::None(), Output::kAdd, {x_});
  b.AddBias({x_}, n, l.out_b);
  b.LayerNorm(x_, n, l.ln2_w, l.ln2_b, eps, {h_});
  b.Linear(l.up, {h_}, n, Norm::None(), Output::kOverwrite, {ffn_});
  b.AddBias({ffn_}, n, l.up_b);
  b.Gelu(ffn_, n, GeluKind::kTanh);
  b.Linear(l.down, {ffn_}, n, Norm::None(), Output::kAdd, {x_});
  b.AddBias({x_}, n, l.down_b);
}

void Qwen35Vision::Merge(int64_t n) {
  backend::Backend& b = *backend_;
  const Qwen35VisionConfig& c = config_;
  const int64_t group = c.merge * c.merge, tokens = n / group;
  b.LayerNorm(x_, n, post_w_, post_b_, float(c.eps), {h_});
  // merge^2 consecutive (merge-ordered) rows of h are one merged row.
  const backend::Tensor grouped =
      backend::Reshape(h_, h_.rows / group, group * c.hidden);
  b.Linear(fc1_, {grouped}, tokens, Norm::None(), Output::kOverwrite,
           {merged_});
  b.AddBias({merged_}, tokens, fc1_b_);
  b.Gelu(merged_, tokens, GeluKind::kErf);
  b.Linear(fc2_, {merged_}, tokens, Norm::None(), Output::kOverwrite, {out_});
  b.AddBias({out_}, tokens, fc2_b_);
}

}  // namespace odana::models
