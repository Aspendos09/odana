// Gemma 4 audio Conformer encoder (see gemma4_audio.h; ARCHITECTURE 4.8).

#include "models/gemma4_audio.h"

#include "base/math.h"
#include "models/gguf_lookup.h"

namespace odana::models {
namespace {

constexpr double kSqrtTwoOverPi = 0.79788456080286535588;
constexpr double kCubic = 0.044715;

inline float GeluTanh(float v) {
  const double d = double(v);
  return float(0.5 * d * (1.0 + Tanh(kSqrtTwoOverPi * (d + kCubic * d * d * d))));
}

/// Bounds-checked read-only view of an F32 GGUF tensor without raw casts.
struct F32WeightView {
  Bytes bytes{};
  int64_t count = 0;

  [[nodiscard]] bool valid() const { return bytes.data != nullptr && count > 0; }
  [[nodiscard]] float operator[](int64_t i) const {
    return BitCast<float>(LoadLe<uint32_t>(bytes.data + uint64_t(i) * 4u));
  }
};

inline F32WeightView WeightF32(const gguf::File& file,
                               const backend::Weight& w) {
  if (w.rows <= 0 || w.cols <= 0 || w.type != 0u ||
      w.index >= file.tensors.size) {
    return {};
  }
  uint64_t count = 0, byte_count = 0;
  if (!CheckedMul(uint64_t(w.rows), uint64_t(w.cols), &count) ||
      !CheckedMul(count, 4u, &byte_count) || count > uint64_t(INT64_MAX)) {
    return {};
  }
  const uint64_t t_off = file.tensors[w.index].offset;
  if (file.data_offset > file.bytes.size ||
      t_off > file.bytes.size - file.data_offset) {
    return {};
  }
  const uint64_t off = file.data_offset + t_off;
  if (byte_count > file.bytes.size - off) return {};
  return {{file.bytes.data + off, byte_count}, int64_t(count)};
}

inline bool ValidF32Weight(const gguf::File& file, const backend::Weight& w,
                           int64_t expected_elems) {
  const F32WeightView v = WeightF32(file, w);
  return v.valid() && v.count == expected_elems;
}

backend::Weight ABlkWeight(const gguf::File& file, int64_t idx, Str suffix,
                           bool& found) {
  Name name;
  name.Add("a.blk."_str).Add(idx).Add("."_str).Add(suffix);
  return FindWeight(file, name.view(), found);
}

void Conv2d3x3Stride2Pad1(Span<const float> in, int64_t h_in, int64_t w_in,
                          int64_t c_in, F32WeightView weight,
                          F32WeightView bias, F32WeightView norm_w, float eps,
                          int64_t c_out, Span<float> out) {
  const int64_t h_out = (h_in + 1) / 2;
  const int64_t w_out = (w_in + 1) / 2;
  for (int64_t oy = 0; oy < h_out; ++oy) {
    for (int64_t ox = 0; ox < w_out; ++ox) {
      const int64_t out_base = (oy * w_out + ox) * c_out;
      for (int64_t oc = 0; oc < c_out; ++oc) {
        double sum = bias.valid() ? double(bias[oc]) : 0.0;
        const int64_t w_oc = oc * (c_in * 9);
        for (int64_t ic = 0; ic < c_in; ++ic) {
          const int64_t w_ic = w_oc + ic * 9;
          for (int64_t ky = 0; ky < 3; ++ky) {
            const int64_t iy = oy * 2 + ky - 1;
            if (iy < 0 || iy >= h_in) continue;
            for (int64_t kx = 0; kx < 3; ++kx) {
              const int64_t ix = ox * 2 + kx - 1;
              if (ix < 0 || ix >= w_in) continue;
              sum += double(in[uint64_t((iy * w_in + ix) * c_in + ic)]) *
                     double(weight[w_ic + ky * 3 + kx]);
            }
          }
        }
        out[uint64_t(out_base + oc)] = float(sum);
      }
      if (norm_w.valid()) {
        double ss = 0.0;
        for (int64_t oc = 0; oc < c_out; ++oc) {
          const double v = double(out[uint64_t(out_base + oc)]);
          ss += v * v;
        }
        const float inv = float(1.0 / Sqrt(ss / double(c_out) + double(eps)));
        for (int64_t oc = 0; oc < c_out; ++oc) {
          out[uint64_t(out_base + oc)] *= inv * norm_w[oc];
        }
      }
      for (int64_t oc = 0; oc < c_out; ++oc) {
        out[uint64_t(out_base + oc)] = GeluTanh(out[uint64_t(out_base + oc)]);
      }
    }
  }
}

}  // namespace

InitStatus Gemma4Audio::Init(const gguf::File& file, backend::Backend& backend,
                             Allocator& allocator, int64_t max_frames) {
  file_ = &file;
  backend_ = &backend;
  if (!backend_->Supports(backend::Feature::kVision) ||
      !backend_->Supports(backend::Feature::kRecurrent)) {
    return InitStatus::kUnsupportedBackend;
  }
  double hidden = 0, ffn = 0, heads = 0, blocks = 0, proj = 0;
  if (!Number(file, "clip.audio.embedding_length"_str, &hidden) ||
      !Number(file, "clip.audio.feed_forward_length"_str, &ffn) ||
      !Number(file, "clip.audio.attention.head_count"_str, &heads) ||
      !Number(file, "clip.audio.block_count"_str, &blocks) ||
      !Number(file, "clip.audio.projection_dim"_str, &proj) ||
      hidden <= 0 || ffn <= 0 || heads <= 0 || blocks <= 0 || proj <= 0) {
    return InitStatus::kMissingKey;
  }
  config_.hidden = int64_t(hidden);
  config_.ffn = int64_t(ffn);
  config_.heads = int64_t(heads);
  config_.blocks = int64_t(blocks);
  config_.projection = int64_t(proj);

  double mel = 128, conv_k = 5, sub_c = 128, eps = 1e-6, rope_base = 10000.0;
  (void)Number(file, "clip.audio.num_mel_bins"_str, &mel);
  (void)Number(file, "clip.audio.conv_kernel_size"_str, &conv_k);
  (void)Number(file, "clip.audio.subsampling_conv_channels"_str, &sub_c);
  (void)Number(file, "clip.audio.attention.layer_norm_epsilon"_str, &eps);
  (void)Number(file, "clip.audio.rope.freq_base"_str, &rope_base);
  config_.mel_bins = int64_t(mel);
  config_.conv_kernel = int64_t(conv_k);
  config_.sub_channels = int64_t(sub_c);
  config_.eps = eps;
  config_.rope_base = rope_base;

  const int64_t d = config_.head_dim();
  if (d <= 0 || d > 128 || config_.hidden % config_.heads != 0 ||
      (d & 1) != 0 || config_.mel_bins <= 0 || config_.conv_kernel <= 0 ||
      config_.sub_channels <= 0) {
    return InitStatus::kShapeMismatch;
  }
  if (max_frames <= 0) return InitStatus::kMissingKey;
  max_frames_ = max_frames;
  max_t_sub_ = Gemma4AudioConfig::SubsampledFrames(max_frames_);
  if (max_t_sub_ <= 0) return InitStatus::kMissingKey;
  sub_flat_dim_ = config_.SubsampledBins() * config_.sub_channels;

  blocks_ = AllocateSpan<Block>(allocator, uint64_t(config_.blocks));
  if (blocks_.empty()) return InitStatus::kOutOfMemory;

  InitStatus st = FindWeights(file);
  if (st != InitStatus::kOk) return st;

  sub_flat_ = backend_->Allocate(max_t_sub_, sub_flat_dim_);
  x_ = backend_->Allocate(max_t_sub_, config_.hidden);
  h_ = backend_->Allocate(max_t_sub_, config_.hidden);
  q_ = backend_->Allocate(max_t_sub_, config_.hidden);
  k_ = backend_->Allocate(max_t_sub_, config_.hidden);
  v_ = backend_->Allocate(max_t_sub_, config_.hidden);
  attn_ = backend_->Allocate(max_t_sub_, config_.hidden);
  proj_t_ = backend_->Allocate(max_t_sub_, config_.hidden);
  gate_ = backend_->Allocate(max_t_sub_, config_.ffn);
  up_ = backend_->Allocate(max_t_sub_, config_.ffn);
  ffn_out_ = backend_->Allocate(max_t_sub_, config_.hidden);
  pw1_ = backend_->Allocate(max_t_sub_, config_.hidden * 2);
  conv_act_ = backend_->Allocate(max_t_sub_, config_.hidden);
  conv_out_ = backend_->Allocate(max_t_sub_, config_.hidden);
  rope_ = backend_->Allocate(max_t_sub_, d);
  out_ = backend_->Allocate(max_t_sub_, config_.projection);
  if (!sub_flat_.valid() || !x_.valid() || !h_.valid() || !q_.valid() ||
      !k_.valid() || !v_.valid() || !attn_.valid() || !proj_t_.valid() ||
      !gate_.valid() || !up_.valid() || !ffn_out_.valid() || !pw1_.valid() ||
      !conv_act_.valid() || !conv_out_.valid() || !rope_.valid() ||
      !out_.valid()) {
    return InitStatus::kOutOfMemory;
  }

  const int64_t t1 = (max_frames_ + 1) / 2;
  const int64_t f1 = (config_.mel_bins + 1) / 2;
  conv_buf0_ = AllocateSpan<float>(allocator,
                                   uint64_t(t1 * f1 * config_.sub_channels));
  conv_buf1_ = AllocateSpan<float>(allocator,
                                   uint64_t(max_t_sub_ * sub_flat_dim_));
  dw_host_in_ =
      AllocateSpan<float>(allocator, uint64_t(max_t_sub_ * config_.hidden));
  dw_host_out_ =
      AllocateSpan<float>(allocator, uint64_t(max_t_sub_ * config_.hidden));
  rope_host_ = AllocateSpan<float>(allocator, uint64_t(max_t_sub_ * d));
  if (conv_buf0_.empty() || conv_buf1_.empty() || dw_host_in_.empty() ||
      dw_host_out_.empty() || rope_host_.empty()) {
    return InitStatus::kOutOfMemory;
  }

  if (!backend_->IsDryRun()) {
    const int64_t half = d / 2;
    for (int64_t p = 0; p < max_t_sub_; ++p) {
      for (int64_t i = 0; i < half; ++i) {
        const double freq =
            Pow(config_.rope_base, -double(2 * i) / double(d));
        const double ang = double(p) * freq;
        rope_host_[uint64_t(p * d + i)] = float(Cos(ang));
        rope_host_[uint64_t(p * d + half + i)] = float(Sin(ang));
      }
    }
    backend_->Upload(rope_, rope_host_);
  }
  return InitStatus::kOk;
}

InitStatus Gemma4Audio::FindWeights(const gguf::File& file) {
  bool found = true;
  sub_c0_ = FindWeight(file, "a.sub.conv0.weight"_str, found);
  sub_c1_ = FindWeight(file, "a.sub.conv1.weight"_str, found);
  sub_out_ = FindWeight(file, "a.sub.out.weight"_str, found);
  proj_ = FindWeight(file, "mm.a.proj.weight"_str, found);
  if (!found) return InitStatus::kMissingTensor;

  bool opt = true;
  sub_b0_ = FindWeight(file, "a.sub.conv0.bias"_str, opt);
  has_sub_b0_ = opt;
  opt = true;
  sub_n0_ = FindWeight(file, "a.sub.norm0.weight"_str, opt);
  has_sub_n0_ = opt;
  opt = true;
  sub_b1_ = FindWeight(file, "a.sub.conv1.bias"_str, opt);
  has_sub_b1_ = opt;
  opt = true;
  sub_n1_ = FindWeight(file, "a.sub.norm1.weight"_str, opt);
  has_sub_n1_ = opt;
  opt = true;
  sub_out_b_ = FindWeight(file, "a.sub.out.bias"_str, opt);
  has_sub_out_b_ = opt;
  opt = true;
  sub_norm_ = FindWeight(file, "a.sub.norm.weight"_str, opt);
  has_sub_norm_ = opt;
  opt = true;
  post_norm_ = FindWeight(file, "a.post_norm.weight"_str, opt);
  has_post_norm_ = opt;
  opt = true;
  proj_b_ = FindWeight(file, "mm.a.proj.bias"_str, opt);
  has_proj_b_ = opt;

  if (sub_out_.cols != sub_flat_dim_ || sub_out_.rows != config_.hidden ||
      proj_.cols != config_.hidden || proj_.rows != config_.projection) {
    return InitStatus::kShapeMismatch;
  }
  const int64_t c = config_.sub_channels;
  if (!backend_->IsDryRun() &&
      (!ValidF32Weight(file, sub_c0_, c * 9) ||
       !ValidF32Weight(file, sub_c1_, c * c * 9) ||
       (has_sub_b0_ && !ValidF32Weight(file, sub_b0_, c)) ||
       (has_sub_n0_ && !ValidF32Weight(file, sub_n0_, c)) ||
       (has_sub_b1_ && !ValidF32Weight(file, sub_b1_, c)) ||
       (has_sub_n1_ && !ValidF32Weight(file, sub_n1_, c)))) {
    return InitStatus::kShapeMismatch;
  }

  for (int64_t i = 0; i < config_.blocks; ++i) {
    Block& b = blocks_[uint64_t(i)];
    b.ffn1_norm = ABlkWeight(file, i, "ffn1_norm.weight"_str, found);
    b.ffn1_gate = ABlkWeight(file, i, "ffn1_gate.weight"_str, found);
    b.ffn1_up = ABlkWeight(file, i, "ffn1_up.weight"_str, found);
    b.ffn1_down = ABlkWeight(file, i, "ffn1_down.weight"_str, found);
    b.ffn1_post_norm = ABlkWeight(file, i, "ffn1_post_norm.weight"_str, found);
    b.attn_norm = ABlkWeight(file, i, "attn_norm.weight"_str, found);
    b.q = ABlkWeight(file, i, "attn_q.weight"_str, found);
    b.k = ABlkWeight(file, i, "attn_k.weight"_str, found);
    b.v = ABlkWeight(file, i, "attn_v.weight"_str, found);
    b.q_norm = ABlkWeight(file, i, "attn_q_norm.weight"_str, found);
    b.k_norm = ABlkWeight(file, i, "attn_k_norm.weight"_str, found);
    b.attn_out = ABlkWeight(file, i, "attn_out.weight"_str, found);
    b.attn_post_norm = ABlkWeight(file, i, "attn_post_norm.weight"_str, found);
    b.conv_norm = ABlkWeight(file, i, "conv_norm.weight"_str, found);
    b.conv_pw1 = ABlkWeight(file, i, "conv_pw1.weight"_str, found);
    b.conv_dw = ABlkWeight(file, i, "conv_dw.weight"_str, found);
    b.conv_dw_norm = ABlkWeight(file, i, "conv_dw_norm.weight"_str, found);
    b.conv_pw2 = ABlkWeight(file, i, "conv_pw2.weight"_str, found);
    b.conv_post_norm = ABlkWeight(file, i, "conv_post_norm.weight"_str, found);
    b.ffn2_norm = ABlkWeight(file, i, "ffn2_norm.weight"_str, found);
    b.ffn2_gate = ABlkWeight(file, i, "ffn2_gate.weight"_str, found);
    b.ffn2_up = ABlkWeight(file, i, "ffn2_up.weight"_str, found);
    b.ffn2_down = ABlkWeight(file, i, "ffn2_down.weight"_str, found);
    b.ffn2_post_norm = ABlkWeight(file, i, "ffn2_post_norm.weight"_str, found);
    b.norm = ABlkWeight(file, i, "norm.weight"_str, found);
    if (!found) return InitStatus::kMissingTensor;
    if (b.conv_dw.cols != config_.conv_kernel ||
        b.conv_dw.rows != config_.hidden ||
        b.conv_pw1.rows != config_.hidden * 2 ||
        (!backend_->IsDryRun() &&
         !ValidF32Weight(file, b.conv_dw,
                         config_.hidden * config_.conv_kernel))) {
      return InitStatus::kShapeMismatch;
    }
  }
  return InitStatus::kOk;
}

void Gemma4Audio::RunSubsampling(Span<const float> mel, int64_t frames,
                                 int64_t t_sub) {
  const int64_t f_in = config_.mel_bins;
  const int64_t c = config_.sub_channels;
  const float eps = float(config_.eps);
  Conv2d3x3Stride2Pad1(
      mel, frames, f_in, 1, WeightF32(*file_, sub_c0_),
      has_sub_b0_ ? WeightF32(*file_, sub_b0_) : F32WeightView{},
      has_sub_n0_ ? WeightF32(*file_, sub_n0_) : F32WeightView{}, eps, c,
      conv_buf0_);
  const int64_t t1 = (frames + 1) / 2;
  const int64_t f1 = (f_in + 1) / 2;
  Conv2d3x3Stride2Pad1(
      conv_buf0_, t1, f1, c, WeightF32(*file_, sub_c1_),
      has_sub_b1_ ? WeightF32(*file_, sub_b1_) : F32WeightView{},
      has_sub_n1_ ? WeightF32(*file_, sub_n1_) : F32WeightView{}, eps, c,
      conv_buf1_);
  backend_->UploadRows(
      sub_flat_, 0, conv_buf1_.Sub(0, uint64_t(t_sub * sub_flat_dim_)));
  backend_->Linear(sub_out_, {sub_flat_}, t_sub, backend::Norm::None(),
                   backend::Output::kOverwrite, {x_});
  if (has_sub_out_b_) backend_->AddBias({x_, 0}, t_sub, sub_out_b_);
  if (has_sub_norm_) {
    backend_->RmsNormRows(x_, t_sub, backend::Norm::With(sub_norm_, eps), {x_});
  }
}

void Gemma4Audio::RunGeGluFfn(const backend::Weight& norm,
                              const backend::Weight& gate,
                              const backend::Weight& up,
                              const backend::Weight& down,
                              const backend::Weight& post_norm, int64_t t_sub,
                              float scale) {
  const float eps = float(config_.eps);
  backend_->RmsNormRows(x_, t_sub, backend::Norm::With(norm, eps), {h_});
  backend_->Linear(gate, {h_}, t_sub, backend::Norm::None(),
                   backend::Output::kOverwrite, {gate_});
  backend_->Gelu(gate_, t_sub, backend::GeluKind::kTanh);
  backend_->Linear(up, {h_}, t_sub, backend::Norm::None(),
                   backend::Output::kOverwrite, {up_});
  backend_->Mul(gate_, up_, t_sub * config_.ffn);
  backend_->Linear(down, {gate_}, t_sub, backend::Norm::None(),
                   backend::Output::kOverwrite, {ffn_out_});
  backend_->RmsNormRows(ffn_out_, t_sub, backend::Norm::With(post_norm, eps),
                        {ffn_out_});
  backend_->Axpby(x_, 0, ffn_out_, 0, t_sub * config_.hidden, 1.0f, scale);
}

void Gemma4Audio::RunCausalDepthwiseConv(const backend::Weight& dw,
                                         int64_t t_sub) {
  const int64_t dim = config_.hidden;
  const int64_t k = config_.conv_kernel;
  const F32WeightView w = WeightF32(*file_, dw);
  backend_->ReadRows(conv_act_, 0, t_sub,
                     dw_host_in_.Sub(0, uint64_t(t_sub * dim)));
  for (int64_t t = 0; t < t_sub; ++t) {
    for (int64_t c = 0; c < dim; ++c) {
      double sum = 0.0;
      const int64_t wc = c * k;
      for (int64_t j = 0; j < k; ++j) {
        const int64_t src_t = t - (k - 1 - j);
        if (src_t < 0) continue;
        sum += double(dw_host_in_[uint64_t(src_t * dim + c)]) *
               double(w[wc + j]);
      }
      dw_host_out_[uint64_t(t * dim + c)] = float(sum);
    }
  }
  backend_->UploadRows(conv_act_, 0,
                       dw_host_out_.Sub(0, uint64_t(t_sub * dim)));
}

void Gemma4Audio::RunBlock(const Block& b, int64_t t_sub) {
  const int64_t dim = config_.hidden;
  const int64_t d = config_.head_dim();
  const float eps = float(config_.eps);

  // 1. 0.5x GeGLU FFN1.
  RunGeGluFfn(b.ffn1_norm, b.ffn1_gate, b.ffn1_up, b.ffn1_down,
              b.ffn1_post_norm, t_sub, 0.5f);

  // 2. MHSA with Q/K RMSNorm + unweighted V RMSNorm + 1D RoPE.
  backend_->RmsNormRows(x_, t_sub, backend::Norm::With(b.attn_norm, eps), {h_});
  backend_->Linear(b.q, {h_}, t_sub, backend::Norm::None(),
                   backend::Output::kOverwrite, {q_});
  backend_->Linear(b.k, {h_}, t_sub, backend::Norm::None(),
                   backend::Output::kOverwrite, {k_});
  backend_->Linear(b.v, {h_}, t_sub, backend::Norm::None(),
                   backend::Output::kOverwrite, {v_});
  backend_->HeadNormRope({q_, 0, d}, t_sub, backend::Norm::With(b.q_norm, eps),
                         d, d, rope_, 0, {attn_, 0});
  backend_->HeadNormRope({k_, 0, d}, t_sub, backend::Norm::With(b.k_norm, eps),
                         d, d, rope_, 0, {proj_t_, 0});
  backend_->HeadNormRope({v_, 0, d}, t_sub,
                         backend::Norm::With(backend::Weight{}, eps), d, 0,
                         backend::Tensor{}, 0, {ffn_out_, 0});
  const backend::AttentionShape shape{config_.heads, config_.heads, d, 1.0f};
  backend_->FullAttention({attn_, 0, d}, {proj_t_, 0, d}, {ffn_out_, 0, d},
                          t_sub, shape, q_);
  backend_->Linear(b.attn_out, {q_}, t_sub, backend::Norm::None(),
                   backend::Output::kOverwrite, {proj_t_});
  backend_->RmsNormRows(proj_t_, t_sub,
                        backend::Norm::With(b.attn_post_norm, eps), {proj_t_});
  backend_->Axpby(x_, 0, proj_t_, 0, t_sub * dim, 1.0f, 1.0f);

  // 3. Causal Conv1D module: pw1 GLU -> causal dw conv -> RMSNorm -> SiLU -> pw2.
  backend_->RmsNormRows(x_, t_sub, backend::Norm::With(b.conv_norm, eps), {h_});
  backend_->Linear(b.conv_pw1, {h_}, t_sub, backend::Norm::None(),
                   backend::Output::kOverwrite, {pw1_});
  for (int64_t t = 0; t < t_sub; ++t) {
    backend_->Axpby(conv_act_, t * dim, pw1_, t * dim * 2, dim, 0.0f, 1.0f);
    backend_->GluSigmoid(conv_act_, t * dim, pw1_, t * dim * 2 + dim, dim);
  }
  RunCausalDepthwiseConv(b.conv_dw, t_sub);
  backend_->RmsNormRows(conv_act_, t_sub,
                        backend::Norm::With(b.conv_dw_norm, eps), {conv_act_});
  backend_->SiluInPlace(conv_act_, 0, t_sub * dim);
  backend_->Linear(b.conv_pw2, {conv_act_}, t_sub, backend::Norm::None(),
                   backend::Output::kOverwrite, {conv_out_});
  backend_->RmsNormRows(conv_out_, t_sub,
                        backend::Norm::With(b.conv_post_norm, eps),
                        {conv_out_});
  backend_->Axpby(x_, 0, conv_out_, 0, t_sub * dim, 1.0f, 1.0f);

  // 4. 0.5x GeGLU FFN2.
  RunGeGluFfn(b.ffn2_norm, b.ffn2_gate, b.ffn2_up, b.ffn2_down,
              b.ffn2_post_norm, t_sub, 0.5f);

  // 5. Block RMSNorm.
  backend_->RmsNormRows(x_, t_sub, backend::Norm::With(b.norm, eps), {x_});
}

bool Gemma4Audio::Encode(Span<const float> mel, int64_t frames,
                         Span<float> out) {
  if (frames <= 0 || frames > max_frames_ ||
      mel.size != uint64_t(frames * config_.mel_bins)) {
    return false;
  }
  const int64_t t_sub = Gemma4AudioConfig::SubsampledFrames(frames);
  if (t_sub <= 0 || out.size != uint64_t(t_sub * config_.projection)) {
    return false;
  }
  RunSubsampling(mel, frames, t_sub);
  for (int64_t i = 0; i < config_.blocks; ++i) {
    RunBlock(blocks_[uint64_t(i)], t_sub);
  }
  const backend::Norm norm =
      has_post_norm_
          ? backend::Norm::With(post_norm_, float(config_.eps))
          : backend::Norm::None();
  backend_->Linear(proj_, {x_}, t_sub, norm, backend::Output::kOverwrite,
                   {out_});
  if (has_proj_b_) backend_->AddBias({out_, 0}, t_sub, proj_b_);
  backend_->ReadRows(out_, 0, t_sub, out);
  return true;
}

}  // namespace odana::models
