// Inkling 2 Mini graph (see inkling2.h; math: RESEARCH 13.1).

#include "models/inkling2.h"

#include "base/math.h"
#include "models/blocks/rel_attn.h"
#include "models/kv_rows.h"

namespace odana::models {
namespace {

// RMSNorm epsilon of the depth mix and the loop controllers: a constant in
// llama.cpp inkling2.cpp (mix_stack, control), not a hyperparameter.
constexpr float kMixEps = 1e-6f;
// Attention head size the Inkling kernels support (rel_attention.comp).
constexpr int64_t kHeadDim = 128;
// Sums of the host softmax (LoopCD's gate) run at once: 200 000 logits one by
// one, with the double Exp, took 3 ms of a 15 ms token.
constexpr uint64_t kSumLanes = 8;
// Short convolution taps the kernels support (short_conv.comp).
constexpr int64_t kConvTaps = 4;
// Q, K, V depth-mix queries of a full-attention layer.
constexpr int64_t kInputs = 3;

/// "<arch>.<suffix>" with arch "inkling2_loop".
Name Key(Str suffix) {
  Name name;
  name.Add("inkling2_loop."_str).Add(suffix);
  return name;
}

bool ReadInt(const gguf::File& file, Str suffix, int64_t* out) {
  double value = 0;
  if (!Number(file, Key(suffix).view(), &value)) return false;
  *out = int64_t(value);
  return true;
}

bool ReadReal(const gguf::File& file, Str suffix, double* out) {
  return Number(file, Key(suffix).view(), out);
}

/// "blk.<layer>.<suffix>".
Name LayerName(int64_t layer, Str suffix) {
  Name name;
  name.Add("blk."_str).Add(layer).Add("."_str).Add(suffix);
  return name;
}

}  // namespace

InitStatus ReadInkling2Config(const gguf::File& file, Inkling2Config* config) {
  Inkling2Config c;
  bool ok =
      ReadInt(file, "block_count"_str, &c.layers) &&
      ReadInt(file, "embedding_length"_str, &c.dim) &&
      ReadInt(file, "attention.key_length"_str, &c.head_dim) &&
      ReadInt(file, "expert_count"_str, &c.experts) &&
      ReadInt(file, "expert_used_count"_str, &c.used) &&
      ReadInt(file, "expert_feed_forward_length"_str, &c.ff) &&
      ReadInt(file, "vocab_size"_str, &c.vocab) &&
      ReadInt(file, "vocab_size_unpadded"_str, &c.vocab_unpadded) &&
      ReadInt(file, "context_length"_str, &c.context) &&
      ReadInt(file, "loop.start"_str, &c.loop_start) &&
      ReadInt(file, "loop.end"_str, &c.loop_end) &&
      ReadInt(file, "loop.count"_str, &c.loop_count) &&
      ReadInt(file, "loop.gate_rank"_str, &c.gate_rank) &&
      ReadInt(file, "attention.sliding_window"_str, &c.window) &&
      ReadInt(file, "shortconv.l_cache"_str, &c.conv) &&
      ReadInt(file, "attn_res.block_size"_str, &c.block_size) &&
      ReadInt(file, "attention.relative_length"_str, &c.n_rel) &&
      ReadInt(file, "attention.relative_extent"_str, &c.extent) &&
      ReadInt(file, "attention.log_scale_floor"_str, &c.log_floor) &&
      ReadReal(file, "attention.layer_norm_rms_epsilon"_str, &c.eps) &&
      ReadReal(file, "attention.qk_clip"_str, &c.qk_clip) &&
      ReadReal(file, "attention.relative_clip"_str, &c.rel_clip) &&
      ReadReal(file, "attention.log_scale_alpha"_str, &c.log_alpha) &&
      ReadReal(file, "activation.situ_beta"_str, &c.situ_beta) &&
      ReadReal(file, "activation.situ_linear_beta"_str, &c.situ_linear_beta);
  if (!ok) return InitStatus::kMissingKey;
  if (!ReadReal(file, "final_logit_softcapping"_str, &c.softcap)) c.softcap = 0;
  if (!ReadReal(file, "expert_weights_scale"_str, &c.weights_scale)) {
    c.weights_scale = 1;
  }
  double heads = 0, kv_heads = 0;
  if (!ArrayNumber(file, Key("attention.head_count"_str).view(), 0, &heads) ||
      !ArrayNumber(file, Key("attention.head_count_kv"_str).view(), 0,
                   &kv_heads)) {
    return InitStatus::kMissingKey;
  }
  c.heads = int64_t(heads);
  c.kv_heads = int64_t(kv_heads);
  if (c.layers <= 0 || c.layers > Inkling2Config::kMaxLayers) {
    return InitStatus::kMissingKey;
  }
  for (int64_t i = 0; i < c.layers; ++i) {
    double sliding = 0;
    if (!ArrayNumber(file, Key("attention.sliding_window_pattern"_str).view(),
                     uint64_t(i), &sliding)) {
      return InitStatus::kMissingKey;
    }
    c.sliding[i] = sliding != 0;
  }
  int64_t prelude_blocks = 0, core_blocks = 0, epilogue_blocks = 0;
  for (int64_t i = 0; i < c.layers; ++i) {
    if (i % c.block_size != 0) continue;
    if (i < c.loop_start) {
      ++prelude_blocks;
    } else if (i < c.loop_end) {
      ++core_blocks;
    } else {
      ++epilogue_blocks;
    }
  }
  const int64_t total_blocks = prelude_blocks + core_blocks + epilogue_blocks;
  const bool loop_ok =
      c.loop_count == 1 || c.loop_end == c.loop_start || core_blocks >= 1;
  const bool consistent =
      c.dim > 0 && c.heads > 0 && c.kv_heads > 0 && c.heads % c.kv_heads == 0 &&
      c.head_dim == kHeadDim && c.conv == kConvTaps && c.block_size > 0 &&
      c.context > 0 && c.experts > 0 && c.ff > 0 && c.loop_count >= 1 &&
      c.loop_start >= 0 && c.loop_start <= c.loop_end &&
      c.loop_end <= c.layers && total_blocks <= 8 && loop_ok && c.used > 0 &&
      c.used <= c.experts && c.vocab_unpadded > 0 &&
      c.vocab_unpadded <= c.vocab && c.window > 0 && c.extent > 0 &&
      c.log_floor > 0;
  if (!consistent) return InitStatus::kMissingKey;
  *config = c;
  return InitStatus::kOk;
}

InitStatus Inkling2::Init(const gguf::File& file, backend::Backend& backend,
                          Allocator& allocator, int32_t max_context,
                          int32_t max_batch) {
  if (!backend.Supports(backend::Feature::kInkling)) {
    return InitStatus::kUnsupportedBackend;
  }
  if (max_context <= 0 || max_batch <= 0) return InitStatus::kMissingKey;
  backend_ = &backend;
  if (InitStatus s = ReadInkling2Config(file, &config_); s != InitStatus::kOk) {
    return s;
  }
  max_context_ =
      int32_t(config_.context < int64_t(max_context) ? config_.context
                                                     : int64_t(max_context));
  max_batch_ = max_batch;
  layers_ = AllocateSpan<Layer>(allocator, uint64_t(config_.layers));
  slots_ = AllocateSpan<Slot>(allocator, uint64_t(config_.applications()));
  if (layers_.empty() || slots_.empty()) return InitStatus::kOutOfMemory;
  if (InitStatus s = FindWeights(file); s != InitStatus::kOk) return s;
  return AllocateTensors(allocator);
}

InitStatus Inkling2::FindWeights(const gguf::File& file) {
  const Inkling2Config& c = config_;
  bool found = true;
  const auto weight = [&](Str name) { return FindWeight(file, name, found); };
  const auto optional = [&](Str name) {
    bool here = true;
    const backend::Weight w = FindWeight(file, name, here);
    return here ? w : backend::Weight{};
  };
  embed_ = weight("token_embd.weight"_str);
  embed_norm_ = weight("token_embd_norm.weight"_str);
  output_ = weight("output.weight"_str);
  output_norm_ = weight("output_norm.weight"_str);
  output_res_query_ = weight("output_res_query.weight"_str);
  static constexpr Str kCtrl[kControllers] = {"q"_str, "k"_str, "v"_str,
                                              "ffn"_str};
  for (int64_t i = 0; i < c.layers; ++i) {
    Layer& l = layers_[uint64_t(i)];
    l = Layer{};
    l.sliding = c.sliding[i];
    const auto w = [&](Str suffix) {
      return weight(LayerName(i, suffix).view());
    };
    const auto opt = [&](Str suffix) {
      return optional(LayerName(i, suffix).view());
    };
    l.q = w("attn_q.weight"_str);
    l.k = w("attn_k.weight"_str);
    l.v = w("attn_v.weight"_str);
    l.out = w("attn_output.weight"_str);
    l.gate = w("attn_gate.weight"_str);
    l.q_clip = w("attn_q_clip.weight"_str);
    l.sink = w("attn_sink_proj.weight"_str);
    l.rel = w("attn_rel.weight"_str);
    l.rel_bias = w("attn_rel_bias.weight"_str);
    l.rel_clip = w("attn_rel_clip.weight"_str);
    l.k_conv = w("attn_k_conv.weight"_str);
    l.v_conv = w("attn_v_conv.weight"_str);
    l.attn_post_conv = w("attn_post_conv.weight"_str);
    l.ffn_post_conv = w("ffn_post_conv.weight"_str);
    if (l.sliding) {
      l.attn_norm = w("attn_norm.weight"_str);
    } else {
      l.q_norm = w("attn_q_inp_norm.weight"_str);
      l.k_norm = w("attn_k_inp_norm.weight"_str);
      l.v_norm = w("attn_v_inp_norm.weight"_str);
      l.k_conv_proj = w("attn_k_conv_proj.weight"_str);
      l.v_conv_proj = w("attn_v_conv_proj.weight"_str);
    }
    if (i > 0) l.attn_res_query = w("attn_res_query.weight"_str);
    l.ffn_res_query = w("ffn_res_query.weight"_str);
    l.ffn_norm = w("ffn_norm.weight"_str);
    l.router = w("ffn_gate_inp.weight"_str);
    l.probs_bias = opt("exp_probs_b.bias"_str);
    l.gate_up = w("ffn_gate_up_exps.weight"_str);
    l.gate_up_scale = opt("ffn_gate_up_exps.scale"_str);
    l.down = w("ffn_down_exps.weight"_str);
    l.down_scale = opt("ffn_down_exps.scale"_str);
    if (i >= c.loop_start && i < c.loop_end && c.loop_count > 1) {
      l.msg_query = w("loop_msg_query.weight"_str);
      for (int j = 0; j < kControllers; ++j) {
        Name down, gain, forget;
        down.Add("loop_"_str).Add(kCtrl[j]).Add("_ctrl_down.weight"_str);
        gain.Add("loop_"_str).Add(kCtrl[j]).Add("_ctrl_gain.weight"_str);
        forget.Add("loop_"_str).Add(kCtrl[j]).Add("_ctrl_forget.weight"_str);
        l.ctrl_down[j] = w(down.view());
        l.ctrl_gain[j] = w(gain.view());
        l.ctrl_forget[j] = w(forget.view());
      }
    }
  }
  if (!found) return InitStatus::kMissingTensor;
  // Shapes the kernels rely on (checked for every physical layer).
  bool shapes = embed_.cols == c.dim && embed_.rows >= c.vocab_unpadded &&
                output_.cols == c.dim && output_.rows == c.vocab;
  for (int64_t i = 0; i < c.layers && shapes; ++i) {
    const Layer& l = layers_[uint64_t(i)];
    shapes = l.q.rows == c.heads * c.head_dim &&
             l.k.rows == c.kv_heads * c.head_dim &&
             l.rel.rows == c.heads * c.n_rel && l.sink.rows == c.heads &&
             l.router.rows == c.experts &&
             l.gate_up.rows == c.experts * 2 * c.ff && l.down.cols == c.ff;
  }
  return shapes ? InitStatus::kOk : InitStatus::kShapeMismatch;
}

InitStatus Inkling2::AllocateTensors(Allocator& allocator) {
  backend::Backend& b = *backend_;
  const Inkling2Config& c = config_;
  const int64_t batch = max_batch_;
  const int64_t q_cols = c.heads * c.head_dim;
  const int64_t kv_cols = c.kv_heads * c.head_dim;
  bool ok = true;
  const auto tensor = [&](int64_t rows, int64_t cols) {
    const backend::Tensor t = b.Allocate(rows, cols);
    ok = ok && t.valid();
    return t;
  };
  const auto cache = [&](int64_t rows, int64_t cols, backend::KvSlotSpec spec) {
    const backend::Tensor t = b.AllocateKv(rows, cols, spec);
    ok = ok && t.valid();
    return t;
  };
  x_ = tensor(batch, c.dim);
  embed_rows_ = tensor(batch, c.dim);
  stack_ = tensor(kMaxBlocks * batch, c.dim);
  mixed_ = tensor(kInputs * batch, c.dim);
  ctl_ = tensor(kInputs * batch, c.dim);
  messages_ = tensor(kControllers * batch, c.dim);
  bank_ = tensor(kMaxBlocks * batch, c.dim);
  bank_out_ = tensor(batch, c.dim);
  prelude_x_ = tensor(batch, c.dim);
  q_ = tensor(batch, q_cols);
  k_raw_ = tensor(batch, kv_cols);
  v_raw_ = tensor(batch, kv_cols);
  k_ = tensor(batch, kv_cols);
  v_ = tensor(batch, kv_cols);
  k_dyn_ = tensor(batch, c.kv_heads * c.conv);
  v_dyn_ = tensor(batch, c.kv_heads * c.conv);
  r_ = tensor(batch, c.heads * c.n_rel);
  sinks_ = tensor(batch, c.heads);
  gate_ = tensor(batch, q_cols);
  attention_ = tensor(batch, q_cols);
  proj_ = tensor(batch, c.dim);
  ffn_in_ = tensor(batch, c.dim);
  moe_out_ = tensor(batch, c.dim);
  logits_ = tensor(1, c.vocab);
  // Slot s applies physical layer s (s < layers) or a loop core layer.
  const int64_t core = c.loop_end - c.loop_start;
  const auto layer_of = [&](int64_t s) {
    return s < c.layers ? s : c.loop_start + (s - c.layers) % core;
  };
  uint64_t full_slots = 0;
  for (int64_t s = 0; s < c.applications(); ++s) {
    full_slots += c.sliding[layer_of(s)] ? 0 : 1;
  }
  kv_caches_ = AllocateSpan<backend::Tensor>(allocator, 2 * full_slots);
  if (full_slots > 0 && kv_caches_.empty()) return InitStatus::kOutOfMemory;
  uint64_t next_cache = 0;
  for (int64_t s = 0; s < c.applications(); ++s) {
    const int64_t layer =
        s < c.layers ? s : c.loop_start + (s - c.layers) % core;
    const bool sliding = c.sliding[layer];
    // A sliding layer keeps the window plus one chunk (ring); a full one
    // every position.
    const int64_t rows = sliding ? blocks::SlidingRingRows(c.window, batch)
                                 : int64_t(max_context_);
    Slot& slot = slots_[uint64_t(s)];
    slot.sliding = sliding;
    const backend::KvKind kv_kind =
        sliding ? backend::KvKind::kSliding : backend::KvKind::kFull;
    slot.keys = cache(rows, kv_cols, {int32_t(s), kv_kind, backend::KvRole::kKey});
    slot.values =
        cache(rows, kv_cols, {int32_t(s), kv_kind, backend::KvRole::kValue});
    if (!sliding) {
      kv_caches_[next_cache++] = slot.keys;
      kv_caches_[next_cache++] = slot.values;
    }
    slot.k_state = tensor(c.conv - 1, kv_cols);
    slot.v_state = tensor(c.conv - 1, kv_cols);
    slot.attn_state = tensor(c.conv - 1, c.dim);
    slot.ffn_state = tensor(c.conv - 1, c.dim);
  }
  const int64_t mark_rows = kMarks * c.applications() * 2 * (c.conv - 1);
  mark_kv_ = tensor(mark_rows, kv_cols);
  mark_dim_ = tensor(mark_rows, c.dim);
  exit_x_ = tensor(1, c.dim);
  exit_blocks_ = tensor(kMaxBlocks, c.dim);
  mid_x_ = tensor(1, c.dim);
  mid_blocks_ = tensor(kMaxBlocks, c.dim);
  const uint64_t epilogue = uint64_t(c.layers - c.loop_end);
  exit_states_ =
      AllocateSpan<backend::Tensor>(allocator, 2 * epilogue * kStates);
  exit_kv_ = AllocateSpan<backend::Tensor>(allocator, 2 * epilogue);
  exit_logits_host_ =
      AllocateSpan<float>(allocator, uint64_t(c.vocab_unpadded));
  mid_logits_host_ =
      AllocateSpan<float>(allocator, uint64_t(c.vocab_unpadded));
  if ((epilogue > 0 && (exit_states_.empty() || exit_kv_.empty())) ||
      exit_logits_host_.empty() || mid_logits_host_.empty()) {
    return InitStatus::kOutOfMemory;
  }
  for (uint64_t i = 0; i < exit_states_.size; ++i) {
    exit_states_[i] = tensor(c.conv - 1, i % kStates < 2 ? kv_cols : c.dim);
  }
  for (uint64_t i = 0; i < exit_kv_.size; ++i) exit_kv_[i] = tensor(1, kv_cols);
  if (!ok) return InitStatus::kOutOfMemory;
  logits_host_ = AllocateSpan<float>(allocator, uint64_t(c.vocab_unpadded));
  zeros_ = AllocateSpan<float>(allocator, uint64_t((c.conv - 1) * c.dim));
  if (logits_host_.empty() || zeros_.empty()) return InitStatus::kOutOfMemory;
  return InitStatus::kOk;
}

void Inkling2::ResetStates() {
  // KV rows need no clearing: attention reads only positions already written.
  for (int i = 0; i < kMarks; ++i) mark_pos_[i] = -1;
  for (const Slot& s : slots_) {
    const backend::Tensor states[] = {s.k_state, s.v_state, s.attn_state,
                                      s.ffn_state};
    for (const backend::Tensor& t : states) {
      backend_->Upload(t, zeros_.Sub(0, uint64_t(t.size())));
    }
  }
}

template <class Fn>
bool Inkling2::VisitStateTensors(Fn&& fn) const {
  for (const Slot& s : slots_) {
    if (!fn(s.k_state) || !fn(s.v_state) || !fn(s.attn_state) ||
        !fn(s.ffn_state)) {
      return false;
    }
    if (s.sliding && (!fn(s.keys) || !fn(s.values))) return false;
  }
  return true;
}

int64_t Inkling2::StateBytes() const {
  int64_t total = 0;
  VisitStateTensors([&](backend::Tensor t) {
    total += backend_->TensorBytes(t);
    return true;
  });
  return total;
}

bool Inkling2::SaveState(Span<uint8_t> dst) {
  uint64_t off = 0;
  const bool ok = VisitStateTensors([&](backend::Tensor t) {
    const uint64_t bytes = uint64_t(backend_->TensorBytes(t));
    if (off + bytes > dst.size ||
        !backend_->ReadBytes(t, dst.Sub(off, bytes))) {
      return false;
    }
    off += bytes;
    return true;
  });
  return ok && off == dst.size;
}

void Inkling2::CopyMark(int index, bool keep) {
  const int64_t rows = config_.conv - 1;
  int64_t at = index * config_.applications() * 2 * rows;
  const auto copy = [&](backend::Tensor own, backend::Tensor marks) {
    if (keep) {
      backend_->CopyRows(own, rows, {marks, at});
    } else {
      backend_->CopyRowRange({marks, at}, rows, {own, 0});
    }
  };
  for (const Slot& s : slots_) {
    copy(s.k_state, mark_kv_);
    copy(s.attn_state, mark_dim_);
    at += rows;
    copy(s.v_state, mark_kv_);
    copy(s.ffn_state, mark_dim_);
    at += rows;
  }
}

bool Inkling2::Mark(int index) {
  if (index < 0 || index >= kMarks) return false;
  CopyMark(index, true);
  mark_pos_[index] = next_position_;
  return true;
}

bool Inkling2::Rewind(int index, int32_t position) {
  if (index < 0 || index >= kMarks || position < 0 ||
      position > next_position_ || mark_pos_[index] != position) {
    return false;
  }
  CopyMark(index, false);
  next_position_ = position;
  chain_head_ = chain_count_ = 0;
  early_valid_ = mid_valid_ = false;
  return true;
}

int64_t Inkling2::KvRowBytes() const {
  return KvRowBytesOf(*backend_, kv_caches_);
}

bool Inkling2::SaveKvRows(int64_t first, int64_t count, Span<uint8_t> dst) {
  return SaveKvRowsOf(*backend_, kv_caches_, first, count, dst);
}

bool Inkling2::SliceKvRows(Span<const uint8_t> src, int64_t src_count,
                           int64_t first, int64_t count,
                           Span<uint8_t> dst) const {
  return SliceKvRowsOf(*backend_, kv_caches_, src, src_count, first, count,
                       dst);
}

bool Inkling2::RestoreKvRows(int64_t first, int64_t count,
                             Span<const uint8_t> src) {
  return RestoreKvRowsOf(*backend_, kv_caches_, first, count, src);
}

bool Inkling2::RestoreState(Span<const uint8_t> src, int32_t position) {
  if (position < 0 || position > max_context_) return false;
  uint64_t off = 0;
  const bool ok = VisitStateTensors([&](backend::Tensor t) {
    const uint64_t bytes = uint64_t(backend_->TensorBytes(t));
    if (off + bytes > src.size ||
        !backend_->UploadBytes(t, src.Sub(off, bytes))) {
      return false;
    }
    off += bytes;
    return true;
  });
  if (!ok || off != src.size) return false;
  next_position_ = position;
  for (int i = 0; i < kMarks; ++i) mark_pos_[i] = -1;
  early_valid_ = mid_valid_ = false;
  return true;
}

template <class Fn>
bool Inkling2::VisitRings(uint64_t state_bytes, Fn&& fn) const {
  if (state_bytes != uint64_t(StateBytes())) return false;
  uint64_t off = 0;
  // VisitStateTensors' order; only sliding caches have more than conv - 1 rows
  // (window + batch), convolution states exactly conv - 1.
  return VisitStateTensors([&](backend::Tensor t) {
    if (t.rows != config_.conv - 1) {
      fn(off, uint64_t(t.rows), uint64_t(KvTensorRowBytes(*backend_, t)));
    }
    off += uint64_t(backend_->TensorBytes(t));
    return true;
  });
}

bool Inkling2::ShiftState(Span<uint8_t> state, int64_t count) const {
  // Position p sits in ring row p % rows, so p - count is `count` rows back.
  // Convolution states hold the last tokens' rows, whatever their position.
  return count >= 0 &&
         VisitRings(state.size, [&](uint64_t off, uint64_t rows, uint64_t row) {
           RotateLeft(state.Sub(off, rows * row), uint64_t(count) % rows * row);
         });
}

bool Inkling2::SpliceState(Span<uint8_t> state, Span<const uint8_t> earlier,
                           int64_t first, int64_t end) const {
  if (first < 0 || end < first || earlier.size != state.size) return false;
  return VisitRings(
      state.size, [&](uint64_t off, uint64_t rows, uint64_t row) {
        const uint64_t oldest = uint64_t(end) > rows ? uint64_t(end) - rows : 0;
        for (uint64_t p = oldest; p < uint64_t(first); ++p) {
          const uint64_t at = off + p % rows * row;
          for (uint64_t i = 0; i < row; ++i) state[at + i] = earlier[at + i];
        }
      });
}

bool Inkling2::SetLoopContrast(LoopContrast mode, float omega, float sure) {
  const bool loops =
      config_.loop_count > 1 && config_.loop_end > config_.loop_start;
  const bool valid = loops && IsFiniteF32(omega) && IsFiniteF32(sure) &&
                     omega >= 0 && sure >= 0;
  if (mode != LoopContrast::kOff && !valid) return false;
  contrast_ = mode;
  contrast_omega_ = omega;
  contrast_sure_ = sure;
  return true;
}

void Inkling2::Epilogue(int64_t n, int32_t first_position, bool keep) {
  const int64_t first = config_.loop_end;
  if (keep) CopyExitStates(true, false);
  for (int64_t i = first; i < config_.layers; ++i) {
    ApplyLayer({i, i, 0}, n, first_position, false);
    if (keep) {
      // k_ and v_ still hold what ClipQKV read (it writes only the caches).
      backend_->CopyRows(k_, 1, {exit_kv_[uint64_t(2 * (i - first))]});
      backend_->CopyRows(v_, 1, {exit_kv_[uint64_t(2 * (i - first) + 1)]});
    }
  }
}

void Inkling2::CopyExitStates(bool keep, bool after) {
  const int64_t epilogue = config_.layers - config_.loop_end;
  for (int64_t i = 0; i < epilogue; ++i) {
    const Slot& s = slots_[uint64_t(config_.loop_end + i)];
    const backend::Tensor own[kStates] = {s.k_state, s.v_state, s.attn_state,
                                          s.ffn_state};
    for (int j = 0; j < kStates; ++j) {
      const backend::Tensor kept =
          exit_states_[uint64_t(((after ? epilogue : 0) + i) * kStates + j)];
      backend_->CopyRows(keep ? own[j] : kept, kept.rows,
                         {keep ? kept : own[j]});
    }
  }
}

void Inkling2::KeepPassTo(backend::Tensor x_dst, backend::Tensor blocks_dst,
                          int64_t first_block) {
  exit_first_block_ = first_block;
  backend_->CopyRows(x_, 1, {x_dst});
  for (int64_t j = first_block; j < blocks_; ++j) {
    backend_->CopyRowRange({stack_, j * max_batch_}, 1, {blocks_dst, j});
  }
}

void Inkling2::RunEarlyExit(backend::Tensor x_src, backend::Tensor blocks_src,
                            Span<float> dst, int32_t position) {
  backend::Backend& b = *backend_;
  const Inkling2Config& c = config_;
  CopyExitStates(false, false);
  // Every pass pushes the same blocks, and the epilogue only appends to them.
  blocks_ = exit_first_block_;
  for (int64_t i = c.loop_start; i < c.loop_end; ++i) {
    blocks_ += i % c.block_size == 0;
  }
  for (int64_t j = exit_first_block_; j < blocks_; ++j) {
    b.CopyRowRange({blocks_src, j}, 1, {stack_, j * max_batch_});
  }
  b.CopyRows(x_src, 1, {x_});
  Epilogue(1, position, false);
  Head();
  b.Read({logits_.id, 1, c.vocab_unpadded}, 0, dst);
}

void Inkling2::RestoreAfterEarlyExit(int32_t position) {
  CopyExitStates(false, true);
  // The caches' format is the backend's: writing the real rows again works for
  // all of them, and gives the same bytes (same op, same input).
  for (int64_t i = config_.loop_end; i < config_.layers; ++i) {
    const uint64_t kv = uint64_t(2 * (i - config_.loop_end));
    WriteKv(layers_[uint64_t(i)], slots_[uint64_t(i)], exit_kv_[kv],
            exit_kv_[kv + 1], 1, position);
  }
}

void Inkling2::EarlyExit(int32_t position) {
  CopyExitStates(true, true);
  RunEarlyExit(exit_x_, exit_blocks_, exit_logits_host_, position);
  early_valid_ = true;
  RestoreAfterEarlyExit(position);
}

void Inkling2::ContrastHidden(int64_t first_block) {
  backend::Backend& b = *backend_;
  const int64_t dim = config_.dim;
  const float omega = contrast_omega_;
  b.Axpby(x_, 0, exit_x_, 0, dim, 1 + omega, -omega);
  for (int64_t j = first_block; j < blocks_; ++j) {
    b.Axpby(stack_, j * max_batch_ * dim, exit_blocks_, j * dim, dim, 1 + omega,
            -omega);
  }
}

bool Inkling2::Top2Lead(int32_t* top_out, double* lead_out) const {
  if (logits_host_.empty()) {
    *top_out = 0;
    *lead_out = 1.0;
    return false;
  }
  float best = logits_host_[0], second = -__builtin_inff();
  int32_t top = 0;
  for (uint64_t i = 1; i < logits_host_.size; ++i) {
    const float z = logits_host_[i];
    if (z > best) {
      second = best;
      best = z;
      top = int32_t(i);
    } else if (z > second) {
      second = z;
    }
  }
  *top_out = top;
  if (!IsFiniteF32(best)) {
    *lead_out = 1.0;
    return false;
  }
  double sums[kSumLanes] = {};
  uint64_t at = 0;
  for (; at + kSumLanes <= logits_host_.size; at += kSumLanes) {
    for (uint64_t j = 0; j < kSumLanes; ++j) {
      sums[j] += double(ExpNonPositive(logits_host_[at + j] - best));
    }
  }
  double total = 0;
  for (; at < logits_host_.size; ++at) {
    total += double(ExpNonPositive(logits_host_[at] - best));
  }
  for (const double sum : sums) total += sum;
  if (!IsFiniteF64(total) || !(total > 0.0)) {
    *lead_out = 1.0;
    return false;
  }
  *lead_out = (1.0 - Exp(double(second - best))) / total;
  return true;
}

int32_t Inkling2::ContrastLogits(int32_t position) {
  backend_->Read({logits_.id, 1, config_.vocab_unpadded}, 0, logits_host_);
  contrasted_ = true;
  int32_t top = 0;
  double lead = 1.0;
  if (!Top2Lead(&top, &lead) || lead > double(contrast_sure_)) return top;
  EarlyExit(position);
  const float omega = float(double(contrast_omega_) * (1 - lead));
  top = 0;
  for (uint64_t i = 0; i < logits_host_.size; ++i) {
    logits_host_[i] += omega * (logits_host_[i] - exit_logits_host_[i]);
    if (logits_host_[i] > logits_host_[uint64_t(top)]) top = int32_t(i);
  }
  return top;
}

int32_t Inkling2::ContrastAitken(int32_t position) {
  backend_->Read({logits_.id, 1, config_.vocab_unpadded}, 0, logits_host_);
  contrasted_ = true;
  int32_t top = 0;
  double lead = 1.0;
  if (!Top2Lead(&top, &lead) ||
      (contrast_sure_ < 1.0f && lead > double(contrast_sure_))) {
    return top;
  }

  CopyExitStates(true, true);
  RunEarlyExit(exit_x_, exit_blocks_, exit_logits_host_, position);
  early_valid_ = true;
  if (config_.loop_count >= 3) {
    RunEarlyExit(mid_x_, mid_blocks_, mid_logits_host_, position);
    mid_valid_ = true;
  } else {
    for (uint64_t i = 0; i < exit_logits_host_.size; ++i) {
      mid_logits_host_[i] = exit_logits_host_[i];
    }
    mid_valid_ = true;
  }
  RestoreAfterEarlyExit(position);

  if (contrast_omega_ == 0.0f) return top;
  const double w_eff = double(contrast_omega_) * (1.0 - lead);
  const double damp = (contrast_omega_ < 1.0f ? double(contrast_omega_) : 1.0) *
                      (1.0 - lead);
  top = 0;
  for (uint64_t i = 0; i < logits_host_.size; ++i) {
    const double z1 = double(exit_logits_host_[i]);
    const double z2 = double(mid_logits_host_[i]);
    const double z3 = double(logits_host_[i]);
    const double d1 = z2 - z1;
    const double d2 = z3 - z2;
    double out = z3;
    if (d1 * d2 > 0.0) {
      // Monotone direction across passes: extrapolate forward.
      out = z3 + w_eff * d2;
    } else if (d1 * d2 < 0.0) {
      // Fixed-point oscillation: clamped Aitken delta-squared damping.
      const double denom = d2 - d1;
      double z_star = z3 - (d2 * d2) / denom;
      const double lo = z2 < z3 ? z2 : z3;
      const double hi = z2 > z3 ? z2 : z3;
      if (z_star < lo) z_star = lo;
      if (z_star > hi) z_star = hi;
      out = z3 + damp * (z_star - z3);
    }
    logits_host_[i] = float(out);
    if (logits_host_[i] > logits_host_[uint64_t(top)]) top = int32_t(i);
  }
  return top;
}

void Inkling2::PushBlock(int64_t n) {
  backend_->CopyRows(x_, n, {stack_, blocks_ * max_batch_});
  ++blocks_;
}

void Inkling2::WriteKv(const Layer& l, const Slot& s, backend::Tensor k,
                       backend::Tensor v, int64_t n, int32_t first_position) {
  const Inkling2Config& c = config_;
  const backend::ClipShape clip{
      c.heads,          c.kv_heads,         c.n_rel,
      float(c.qk_clip), float(c.rel_clip),  float(c.eps),
      !l.sliding,       float(c.log_alpha), float(c.log_floor)};
  backend_->ClipQKV(q_, r_, k, v, n, l.q_clip, l.rel_clip, clip,
                    first_position, s.keys, s.values);
}

DebugTopology Inkling2::DescribeTopology() const {
  const Inkling2Config& c = config_;
  DebugTopology topo{};
  topo.SetArch("inkling2"_str);
  topo.dim = int32_t(c.dim);
  topo.n_loops = int32_t(c.loop_count);
  topo.experts = int32_t(c.experts);
  topo.used = int32_t(c.used);
  const int32_t count = int32_t(c.layers) < kMaxDebugLayers
                            ? int32_t(c.layers)
                            : kMaxDebugLayers;
  topo.layer_count = count;
  for (int32_t i = 0; i < count; ++i) {
    DebugLayerInfo info{};
    info.layer = i;
    if (i < c.loop_start) {
      info.region = DebugRegion::kPrologue;
    } else if (i < c.loop_end) {
      info.region = DebugRegion::kLoop;
      info.AddSub(DebugSubOp::kLoopCtrl);
    } else {
      info.region = DebugRegion::kEpilogue;
    }
    info.AddSub(DebugSubOp::kAttn);
    info.AddSub(DebugSubOp::kFfn);
    info.moe = (c.experts > 0);
    topo.layers[i] = info;
  }
  return topo;
}

void Inkling2::ApplyLayer(const Visit& visit, int64_t n, int32_t first_position,
                          bool messages) {
  backend::Backend& b = *backend_;
  const Inkling2Config& c = config_;
  const Layer& l = layers_[uint64_t(visit.layer)];
  const Slot& s = slots_[uint64_t(visit.slot)];
  const int64_t batch = max_batch_;
  const int32_t pass = int32_t(visit.pass);
  const int32_t layer = int32_t(visit.layer);
  const int32_t row = int32_t(n - 1);
  using backend::Output;
  using backend::Rows;
  using backend::Tensor;

  if (probe_ != nullptr && probe_last_chunk_) {
    probe_->CaptureBefore(b, x_, row, pass, layer);
  }

  const float ctrl_alpha =
      (probe_ != nullptr && messages)
          ? probe_->ScaleOf(pass, layer, DebugSubOp::kLoopCtrl)
          : 1.0f;
  const bool run_ctrl = messages && ctrl_alpha != 0.0f;

  // Cross-pass messages for the Q, K, V and FFN controllers.
  if (run_ctrl) {
    b.DepthMix(bank_, bank_blocks_, batch, bank_out_, n, l.msg_query, kMixEps,
               messages_, batch);
  }
  // Attention inputs: the depth mix (one query, or Q/K/V on full layers).
  Rows in[kInputs] = {{x_, 0}, {x_, 0}, {x_, 0}};
  if (l.attn_res_query.rows != 0) {
    b.DepthMix(stack_, blocks_, batch, x_, n, l.attn_res_query, kMixEps, mixed_,
               batch);
    for (int64_t j = 0; j < kInputs; ++j) {
      in[j] = {mixed_, (l.sliding ? 0 : j) * batch};
    }
  }
  if (run_ctrl) {
    // The Q, K and V controllers are independent: one call, so a backend
    // can run them together (ARCHITECTURE 5.3.8, LoopControlMany).
    backend::Backend::ControlJob jobs[kInputs];
    for (int j = 0; j < kInputs; ++j) {
      jobs[j] = {in[j],           {messages_, j * batch}, &l.ctrl_down[j],
                 &l.ctrl_gain[j], &l.ctrl_forget[j],      {ctl_, j * batch}};
    }
    b.LoopControlMany({jobs, uint64_t(kInputs)}, n, kMixEps);
    if (ctrl_alpha != 1.0f) {
      for (int j = 0; j < kInputs; ++j) {
        b.Axpby(ctl_, j * batch * c.dim, in[j].tensor, in[j].first * c.dim,
                n * c.dim, ctrl_alpha, 1.0f - ctrl_alpha);
      }
    }
    for (int j = 0; j < kInputs; ++j) in[j] = jobs[j].out;
  }

  const float attn_alpha =
      probe_ != nullptr ? probe_->ScaleOf(pass, layer, DebugSubOp::kAttn)
                        : 1.0f;
  if (attn_alpha == 0.0f) {
    // Keep DepthMix stack aligned on block boundaries even when bypassing attn.
    b.Scale(proj_, 0, n * c.dim, 0.0f);
  } else {
    const backend::Norm nq = NormOf(l.sliding ? l.attn_norm : l.q_norm);
    const backend::Norm nk = NormOf(l.sliding ? l.attn_norm : l.k_norm);
    const backend::Norm nv = NormOf(l.sliding ? l.attn_norm : l.v_norm);

    // Projections: one LinearMany per input row and norm, so a backend
    // prepares each input once and runs the products back to back
    // (ARCHITECTURE 5.3.8, "Dikkat izdüşümleri").
    using backend::Weight;
    Tensor k_dyn{}, v_dyn{};
    const auto same = [](Rows a, Rows b2) {
      return a.tensor.id == b2.tensor.id && a.first == b2.first;
    };
    if (l.sliding && same(in[0], in[1]) && same(in[0], in[2])) {
      // Sliding layers norm all three with attn_norm: one shared input.
      const Weight weights[] = {l.q, l.rel, l.sink, l.gate, l.k, l.v};
      const Rows outputs[] = {{q_},    {r_},     {sinks_},
                              {gate_}, {k_raw_}, {v_raw_}};
      b.LinearMany({weights, 6}, in[0], n, nq, {outputs, 6});
    } else {
      const Weight wq[] = {l.q, l.rel, l.sink, l.gate};
      const Rows oq[] = {{q_}, {r_}, {sinks_}, {gate_}};
      b.LinearMany({wq, 4}, in[0], n, nq, {oq, 4});
      const uint64_t kv = l.sliding ? 1 : 2;  // full layers add conv_proj
      const Weight wk[] = {l.k, l.k_conv_proj};
      const Rows ok[] = {{k_raw_}, {k_dyn_}};
      b.LinearMany({wk, kv}, in[1], n, nk, {ok, kv});
      const Weight wv[] = {l.v, l.v_conv_proj};
      const Rows ov[] = {{v_raw_}, {v_dyn_}};
      b.LinearMany({wv, kv}, in[2], n, nv, {ov, kv});
    }
    if (!l.sliding) {
      k_dyn = k_dyn_;
      v_dyn = v_dyn_;
    }
    b.ShortConv(k_raw_, n, l.k_conv, k_dyn, c.head_dim, s.k_state, Tensor{},
                {k_});
    b.ShortConv(v_raw_, n, l.v_conv, v_dyn, c.head_dim, s.v_state, Tensor{},
                {v_});

    // Clipping, the KV cache, attention, gate, output projection.
    WriteKv(l, s, k_, v_, n, first_position);
    const backend::RelAttentionShape attention{
        c.heads,
        c.kv_heads,
        c.n_rel,
        l.sliding ? c.window : c.extent,
        l.sliding ? c.window : 0,
        float(1.0 / Sqrt(double(c.head_dim)))};
    b.RelAttention(q_, r_, sinks_, n, s.keys, s.values, l.rel_bias, attention,
                   first_position, attention_);
    b.SigmoidGate(attention_, n, {gate_, 0, c.head_dim}, c.head_dim);
    b.Linear(l.out, {attention_}, n, backend::Norm::None(), Output::kOverwrite,
             {proj_});
    if (attn_alpha != 1.0f) {
      b.Scale(proj_, 0, n * c.dim, attn_alpha);
    }
  }

  // Residual, or a new block: its input joins the stack, the stream restarts.
  if (visit.layer % c.block_size == 0) {
    PushBlock(n);
    b.ShortConv(proj_, n, l.attn_post_conv, Tensor{}, c.dim, s.attn_state,
                Tensor{}, {x_});
  } else {
    b.ShortConv(proj_, n, l.attn_post_conv, Tensor{}, c.dim, s.attn_state, x_,
                {x_});
  }

  const float ffn_alpha =
      probe_ != nullptr ? probe_->ScaleOf(pass, layer, DebugSubOp::kFfn)
                        : 1.0f;
  int32_t expert_ids[kMaxTopExperts] = {};
  float expert_weights[kMaxTopExperts] = {};
  int32_t expert_count = 0;

  if (ffn_alpha == 0.0f) {
    b.Scale(moe_out_, 0, n * c.dim, 0.0f);
  } else {
    // MoE FFN on the depth mix.
    b.DepthMix(stack_, blocks_, batch, x_, n, l.ffn_res_query, kMixEps, ffn_in_,
               batch);
    if (run_ctrl) {
      b.LoopControl({ffn_in_}, {messages_, kInputs * batch}, n,
                    l.ctrl_down[kInputs], l.ctrl_gain[kInputs],
                    l.ctrl_forget[kInputs], kMixEps, {ffn_in_});
    }
    const backend::MoeShape moe{c.experts,
                                c.used,
                                c.ff,
                                float(c.weights_scale),
                                float(c.situ_beta),
                                float(c.situ_linear_beta)};
    if (probe_ != nullptr) {
      const bool capture = probe_->NeedsExperts(pass, layer);
      const Span<const uint32_t> mask = probe_->ExpertMaskWords(layer);
      backend::MoeDebugHook hook{};
      hook.mask = mask;
      if (capture) {
        hook.out_ids = {expert_ids, uint64_t(kMaxTopExperts)};
        hook.out_weights = {expert_weights, uint64_t(kMaxTopExperts)};
        hook.out_count = &expert_count;
      }
      b.SetMoeDebugHook((!mask.empty() || capture) ? &hook : nullptr);
      b.MoeFfn(ffn_in_, n, NormOf(l.ffn_norm), l.router, l.probs_bias,
               l.gate_up, l.gate_up_scale, l.down, l.down_scale, moe,
               Output::kOverwrite, {moe_out_});
      b.SetMoeDebugHook(nullptr);
      if (expert_count > 0) {
        probe_->AccumulateSaliency(
            layer, {expert_ids, uint64_t(expert_count)},
            {expert_weights, uint64_t(expert_count)});
      }
    } else {
      b.MoeFfn(ffn_in_, n, NormOf(l.ffn_norm), l.router, l.probs_bias,
               l.gate_up, l.gate_up_scale, l.down, l.down_scale, moe,
               Output::kOverwrite, {moe_out_});
    }
    if (ffn_alpha != 1.0f) {
      b.Scale(moe_out_, 0, n * c.dim, ffn_alpha);
    }
  }
  b.ShortConv(moe_out_, n, l.ffn_post_conv, Tensor{}, c.dim, s.ffn_state, x_,
              {x_});

  if (probe_ != nullptr && probe_last_chunk_) {
    probe_->MaybeDump(b, x_, row, pass, layer, DebugSubOp::kAll);
    probe_->ApplyPatch(b, x_, row, pass, layer, DebugSubOp::kAll);
    if (probe_->HasActiveWatch(pass, layer, DebugSubOp::kAll)) {
      bool has_lens = false;
      if (probe_->NeedsLens(pass, layer, DebugSubOp::kAll) &&
          probe_->lens_logits.size >= uint64_t(c.vocab_unpadded)) {
        b.DepthMix(stack_, blocks_, max_batch_, x_, n, output_res_query_,
                   kMixEps, mixed_, max_batch_);
        b.Linear(output_, {mixed_, row}, 1, NormOf(output_norm_),
                 Output::kOverwrite, {logits_});
        if (c.softcap > 0) {
          b.Softcap(logits_, c.vocab_unpadded, float(c.softcap));
        }
        b.Read({logits_.id, 1, c.vocab_unpadded}, 0,
               probe_->lens_logits.Sub(0, uint64_t(c.vocab_unpadded)));
        has_lens = true;
      }
      probe_->RecordAfter(
          b, x_, row, pass, layer, DebugSubOp::kAll,
          {expert_ids, uint64_t(expert_count)},
          {expert_weights, uint64_t(expert_count)}, has_lens,
          has_lens ? probe_->lens_logits.Sub(0, uint64_t(c.vocab_unpadded))
                   : Span<const float>{});
    }
  }
}

void Inkling2::Chunk(Span<const int32_t> tokens, int64_t n,
                     int32_t first_position) {
  backend::Backend& b = *backend_;
  if (tokens.empty()) {
    b.EmbedFromDevice(embed_, embed_rows_);
  } else {
    b.Embed(embed_, tokens, embed_rows_);
  }
  b.RmsNormRows(embed_rows_, n, NormOf(embed_norm_), {x_});
  Layers(n, first_position);
}

void Inkling2::Layers(int64_t n, int32_t first_position) {
  backend::Backend& b = *backend_;
  const Inkling2Config& c = config_;
  contrasted_ = false;
  blocks_ = 0;
  for (int64_t i = 0; i < c.loop_start; ++i) {
    ApplyLayer({i, i, 0}, n, first_position, false);
  }
  const int64_t core = c.loop_end - c.loop_start;
  const int64_t prelude_blocks = blocks_;
  if (core > 0) b.CopyRows(x_, n, {prelude_x_});
  for (int64_t pass = 0; pass < c.loop_count && core > 0; ++pass) {
    if (pass > 0) {
      // The bank: the previous pass's blocks after its first, and its output.
      bank_blocks_ = blocks_ - (prelude_blocks + 1);
      for (int64_t j = 0; j < bank_blocks_; ++j) {
        b.CopyRowRange({stack_, (prelude_blocks + 1 + j) * max_batch_}, n,
                       {bank_, j * max_batch_});
      }
      b.CopyRows(x_, n, {bank_out_});
      b.CopyRows(prelude_x_, n, {x_});
      blocks_ = prelude_blocks;
    }
    for (int64_t i = c.loop_start; i < c.loop_end; ++i) {
      const int64_t slot =
          pass == 0 ? i : c.layers + (pass - 1) * core + (i - c.loop_start);
      ApplyLayer({i, slot, pass}, n, first_position, pass > 0);
    }
    if (contrasting_ && pass == 0) {
      KeepPassTo(exit_x_, exit_blocks_, prelude_blocks);
    }
    if (contrasting_ && contrast_ == LoopContrast::kAitken && pass == 1) {
      KeepPassTo(mid_x_, mid_blocks_, prelude_blocks);
    }
  }
  if (contrasting_ && contrast_ == LoopContrast::kHidden) {
    ContrastHidden(prelude_blocks);
  }
  Epilogue(n, first_position,
           contrasting_ && (contrast_ == LoopContrast::kLogits ||
                            contrast_ == LoopContrast::kAitken));
  last_row_ = int32_t(n - 1);
}

int32_t Inkling2::Forward(Span<const int32_t> tokens, int32_t first_position) {
  if (tokens.empty() || first_position < 0 ||
      (first_position != 0 && first_position != next_position_) ||
      int64_t(first_position) + int64_t(tokens.size) > max_context_) {
    return kInvalidInput;
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= config_.vocab_unpadded) return kInvalidInput;
  }
  if (first_position == 0) ResetStates();
  early_valid_ = mid_valid_ = false;
  contrasting_ = contrast_ != LoopContrast::kOff && tokens.size == 1;
  if (probe_ != nullptr) probe_->BeginStep();
  for (uint64_t done = 0; done < tokens.size;) {
    const uint64_t left = tokens.size - done;
    const uint64_t count =
        left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    probe_last_chunk_ = (done + count == tokens.size);
    Chunk(tokens.Sub(done, count), int64_t(count),
          first_position + int32_t(done));
    done += count;
  }
  probe_last_chunk_ = false;
  next_position_ = first_position + int32_t(tokens.size);
  chain_head_ = chain_count_ = 0;  // a Forward ends any chain
  Head();
  const bool logits = contrasting_ && contrast_ == LoopContrast::kLogits;
  const bool aitken = contrasting_ && contrast_ == LoopContrast::kAitken;
  contrasting_ = false;
  if (logits) return ContrastLogits(first_position);
  if (aitken) return ContrastAitken(first_position);
  backend::Backend& b = *backend_;
  const backend::Tensor row{logits_.id, 1, config_.vocab_unpadded};
  if (b.Supports(backend::Feature::kDeviceTokens)) {
    // The token also stays on the device for a following ChainStep.
    b.ArgmaxToDevice(row, 0);
    return b.WaitToken(b.SubmitStep());
  }
  return b.Argmax(row, 0);
}

int32_t Inkling2::ForwardEmbeddings(const EmbeddingInput& input,
                                    int32_t first_position) {
  const int64_t n = input.n, dim = config_.dim;
  if (n <= 0 || first_position < 0 ||
      (first_position != 0 && first_position != next_position_) ||
      int64_t(first_position) + n > max_context_ ||
      input.rows.size != uint64_t(n * dim)) {
    return kInvalidInput;
  }
  if (first_position == 0) ResetStates();
  early_valid_ = mid_valid_ = false;
  for (int64_t done = 0; done < n;) {
    const int64_t count = n - done < max_batch_ ? n - done : max_batch_;
    backend_->UploadRows(
        x_, 0, input.rows.Sub(uint64_t(done * dim), uint64_t(count * dim)));
    Layers(count, first_position + int32_t(done));
    done += count;
  }
  next_position_ = first_position + int32_t(n);
  chain_head_ = chain_count_ = 0;
  Head();
  backend::Backend& b = *backend_;
  const backend::Tensor row{logits_.id, 1, config_.vocab_unpadded};
  if (b.Supports(backend::Feature::kDeviceTokens)) {
    b.ArgmaxToDevice(row, 0);
    return b.WaitToken(b.SubmitStep());
  }
  return b.Argmax(row, 0);
}

void Inkling2::Head() {
  backend::Backend& b = *backend_;
  // The output depth mix of the last token only, then lm_head and softcap.
  b.DepthMix(stack_, blocks_, max_batch_, x_, last_row_ + 1, output_res_query_,
             kMixEps, mixed_, max_batch_);
  b.Linear(output_, {mixed_, last_row_}, 1, NormOf(output_norm_),
           backend::Output::kOverwrite, {logits_});
  if (config_.softcap > 0) {
    b.Softcap(logits_, config_.vocab_unpadded, float(config_.softcap));
  }
  // Only the unpadded vocabulary (argmax): padded rows are zero and could win.
}

bool Inkling2::ForwardGreedyAll(Span<const int32_t> tokens,
                                int32_t first_position,
                                Span<int32_t> out_tokens) {
  if (tokens.empty() || out_tokens.size != tokens.size ||
      tokens.size > uint64_t(max_batch_) || first_position < 0 ||
      (first_position != 0 && first_position != next_position_) ||
      int64_t(first_position) + int64_t(tokens.size) > max_context_) {
    return false;
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= config_.vocab_unpadded) return false;
  }
  if (first_position == 0) ResetStates();
  early_valid_ = mid_valid_ = false;
  Chunk(tokens, int64_t(tokens.size), first_position);
  next_position_ = first_position + int32_t(tokens.size);
  chain_head_ = chain_count_ = 0;
  backend::Backend& b = *backend_;
  b.DepthMix(stack_, blocks_, max_batch_, x_, int64_t(tokens.size),
             output_res_query_, kMixEps, mixed_, max_batch_);
  const backend::Tensor row{logits_.id, 1, config_.vocab_unpadded};
  for (uint64_t r = 0; r < tokens.size; ++r) {
    b.Linear(output_, {mixed_, int32_t(r)}, 1, NormOf(output_norm_),
             backend::Output::kOverwrite, {logits_});
    if (config_.softcap > 0) {
      b.Softcap(logits_, config_.vocab_unpadded, float(config_.softcap));
    }
    out_tokens[r] = b.Argmax(row, 0);
  }
  return true;
}

bool Inkling2::ForwardNoHead(Span<const int32_t> tokens,
                             int32_t first_position) {
  if (tokens.empty() || first_position < 0 ||
      (first_position != 0 && first_position != next_position_) ||
      int64_t(first_position) + int64_t(tokens.size) > max_context_) {
    return false;
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= config_.vocab_unpadded) return false;
  }
  if (first_position == 0) ResetStates();
  early_valid_ = mid_valid_ = false;
  if (probe_ != nullptr) probe_->BeginStep();
  for (uint64_t done = 0; done < tokens.size;) {
    const uint64_t left = tokens.size - done;
    const uint64_t count =
        left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    probe_last_chunk_ = (done + count == tokens.size);
    Chunk(tokens.Sub(done, count), int64_t(count),
          first_position + int32_t(done));
    done += count;
  }
  probe_last_chunk_ = false;
  next_position_ = first_position + int32_t(tokens.size);
  chain_head_ = chain_count_ = 0;
  return true;
}

bool Inkling2::CanChain() const {
  return contrast_ == LoopContrast::kOff &&
         backend_->Supports(backend::Feature::kDeviceTokens) &&
         backend_->CanEmbedFromDevice(embed_.type);
}

bool Inkling2::ChainStep(int32_t position) {
  if (!CanChain() || chain_count_ == kMaxChain || position <= 0 ||
      position != next_position_ || position >= max_context_) {
    return false;
  }
  Chunk({}, 1, position);
  next_position_ = position + 1;
  Head();
  backend::Backend& b = *backend_;
  b.ArgmaxToDevice({logits_.id, 1, config_.vocab_unpadded}, 0);
  chain_[(chain_head_ + chain_count_) % kMaxChain] = b.SubmitStep();
  ++chain_count_;
  return true;
}

int32_t Inkling2::ChainWait() {
  if (chain_count_ == 0) return kInvalidInput;
  const backend::StepTicket ticket = chain_[chain_head_];
  chain_head_ = (chain_head_ + 1) % kMaxChain;
  --chain_count_;
  return backend_->WaitToken(ticket);
}

Span<const float> Inkling2::Logits() {
  if (contrasted_) return logits_host_;
  backend_->Read({logits_.id, 1, config_.vocab_unpadded}, 0, logits_host_);
  return logits_host_;
}

Span<const float> Inkling2::EarlyLogits() const {
  if (!early_valid_) return {};
  return {exit_logits_host_.data, exit_logits_host_.size};
}

Span<const float> Inkling2::MidLogits() const {
  if (!mid_valid_) return {};
  return {mid_logits_host_.data, mid_logits_host_.size};
}

}  // namespace odana::models
