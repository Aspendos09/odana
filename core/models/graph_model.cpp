// Generic declarative decoder graph driven by ModelRecipe (see graph_model.h).
// Zero libc/STL headers (wasm32-freestanding safe; zero raw owning pointers).

#include "models/graph_model.h"

#include "models/kv_rows.h"
#include "models/rope_table.h"

namespace odana::models {
namespace {

using backend::AttentionShape;
using backend::GeluKind;
using backend::KvKind;
using backend::KvRole;
using backend::KvSlotSpec;
using backend::Norm;
using backend::Output;
using backend::Tensor;

// Snapshots of recurrent models end with the text RoPE offset (ARCHITECTURE 4.8).
constexpr uint64_t kStateOffsetBytes = sizeof(int64_t);

}  // namespace

InitStatus GraphModel::Init(const gguf::File& file, backend::Backend& backend,
                            Allocator& allocator, int32_t max_context,
                            int32_t max_batch, Span<const KvOverride> overrides,
                            RecipeDiagnostic* diag_out, bool enable_mtp) {
  backend_ = &backend;
  rope_count_ = 0;
  for (RopeTable& rt : rope_tables_) rt = {};
  next_position_ = 0;
  rope_offset_ = 0;
  mtp_pos_ = 0;
  kv_caches_ = {};
  states_ = {};

  if (max_context <= 0 || max_batch <= 0) {
    if (diag_out != nullptr) diag_out->status = InitStatus::kMissingKey;
    return InitStatus::kMissingKey;
  }

  const InitStatus st = DeriveRecipeFromGguf(
      file, allocator, &recipe_, diag_out, overrides, backend.IsDryRun(),
      enable_mtp);
  if (st != InitStatus::kOk) return st;

  max_context_ = recipe_.trained_context > 0 &&
                         recipe_.trained_context < int64_t(max_context)
                     ? int32_t(recipe_.trained_context)
                     : max_context;
  max_batch_ = max_batch;

  // Require feature groups ONLY when the recipe actually uses them, keeping
  // minimal backends (e.g. WebGL2 JsBackend for standard attention) working.
  bool needs_recurrent = recipe_.has_recurrent;
  bool needs_vision = (recipe_.ple.ple_dim > 0);
  for (const LayerRecipe& l : recipe_.layers) {
    if (l.mixer == MixerKind::kGatedAttention || l.unweighted_v_norm) {
      needs_recurrent = true;
    }
    if (l.ffn == FfnKind::kGeGlu || l.has_qkv_bias) {
      needs_vision = true;
    }
  }
  if ((needs_recurrent && !backend.Supports(backend::Feature::kRecurrent)) ||
      (needs_vision && !backend.Supports(backend::Feature::kVision))) {
    if (diag_out != nullptr) diag_out->status = InitStatus::kUnsupportedBackend;
    return InitStatus::kUnsupportedBackend;
  }

  const InitStatus alloc = AllocateTensors(allocator);
  if (alloc != InitStatus::kOk && diag_out != nullptr) {
    diag_out->status = alloc;
  }
  return alloc;
}

int32_t GraphModel::FindOrCreateRopeTable(int64_t dims, double base,
                                          Allocator& allocator) {
  for (uint32_t i = 0; i < rope_count_; ++i) {
    if (rope_tables_[i].dims == dims && rope_tables_[i].base == base) {
      return int32_t(i);
    }
  }
  if (rope_count_ >= kMaxRopeTables || dims <= 0 || (dims & 1) != 0) return -1;
  const Tensor t = backend_->Allocate(max_context_, dims);
  if (!t.valid()) return -1;
  if (!backend_->IsDryRun()) {
    const Span<float> host =
        AllocateSpan<float>(allocator, uint64_t(max_context_ * dims));
    if (host.empty()) return -1;
    FillRopeTable(base, dims, host);
    backend_->Upload(t, host);
  }
  const int32_t idx = int32_t(rope_count_++);
  rope_tables_[idx] = {dims, base, t};
  return idx;
}

InitStatus GraphModel::AllocateTensors(Allocator& allocator) {
  backend::Backend& b = *backend_;
  int64_t max_q_dim = 0, max_kv_dim = 0, max_ffn = 0, max_rope_dims = 0;
  bool any_post_norm = false, any_general_attn = false, any_kv_unshared = false;
  bool any_gated_attn = false, any_unweighted_v = false, any_geglu = false;
  bool any_pre_h = false;
  uint64_t kv_tensor_count = 0;

  for (const LayerRecipe& l : recipe_.layers) {
    if (l.uses_attention()) {
      const int64_t qd = l.heads * l.head_dim;
      const int64_t kvd = l.kv_heads * l.head_dim;
      if (qd > max_q_dim) max_q_dim = qd;
      if (kvd > max_kv_dim) max_kv_dim = kvd;
      if (l.rope_dims > max_rope_dims) max_rope_dims = l.rope_dims;
      if (l.mixer == MixerKind::kGatedAttention) any_gated_attn = true;
      if (l.unweighted_v_norm) {
        any_unweighted_v = true;
        any_pre_h = true;
      }
      if (!l.uses_fused_qkv_norm_rope(recipe_.rope_normal_pairs) &&
          l.mixer == MixerKind::kAttention) {
        any_general_attn = true;
      }
      if (l.has_v && !l.kv_shared) any_kv_unshared = true;
      if (l.has_post_attn_norm) any_post_norm = true;
      if (l.owns_kv()) kv_tensor_count += 2;
    }
    if (l.ffn != FfnKind::kNone) {
      if (l.ffn_dim > max_ffn) max_ffn = l.ffn_dim;
      if (l.ffn == FfnKind::kGeGlu) any_geglu = true;
      if (l.has_post_ffn_norm) any_post_norm = true;
    }
  }

  states_ = AllocateSpan<LayerState>(allocator, recipe_.layers.size);
  if (states_.empty()) return InitStatus::kOutOfMemory;
  if (kv_tensor_count > 0) {
    kv_caches_ = AllocateSpan<Tensor>(allocator, kv_tensor_count);
    if (kv_caches_.empty()) return InitStatus::kOutOfMemory;
  }

  bool ok = true;
  const auto tensor = [&](int64_t rows, int64_t cols) {
    const Tensor t = b.Allocate(rows, cols);
    ok = ok && t.valid();
    return t;
  };
  const auto kv_cache = [&](int64_t rows, int64_t cols, bool fp32_only,
                            KvSlotSpec spec) {
    const Tensor t =
        fp32_only ? b.Allocate(rows, cols) : b.AllocateKv(rows, cols, spec);
    ok = ok && t.valid();
    return t;
  };
  const auto state_buf = [&](int64_t rows, int64_t cols) {
    const Tensor t = b.AllocateState(rows, cols);
    ok = ok && t.valid();
    return t;
  };

  x_ = tensor(max_batch_, recipe_.dim);
  h_ = tensor(max_batch_, recipe_.dim);
  proj_ = tensor(max_batch_, recipe_.dim);
  ffn_out_ = tensor(max_batch_, recipe_.dim);
  (void)any_post_norm;
  (void)any_pre_h;
  (void)any_unweighted_v;
  if (max_q_dim > 0) {
    q_ = tensor(max_batch_, max_q_dim);
    k_raw_ = tensor(max_batch_, max_kv_dim);
    attention_ = tensor(max_batch_, max_q_dim);
    if (any_gated_attn || recipe_.has_mtp) {
      q_gate_ = tensor(max_batch_, 2 * max_q_dim);
      v_raw_ = tensor(max_batch_, max_kv_dim);
    }
    if (any_general_attn) {
      q_raw_ = tensor(max_batch_, max_q_dim);
      k_rot_ = tensor(max_batch_, max_kv_dim);
      if (any_kv_unshared && !v_raw_.valid()) {
        v_raw_ = tensor(max_batch_, max_kv_dim);
      }
    }
  }
  if (max_ffn > 0) {
    ffn_hidden_ = tensor(max_batch_, max_ffn);
    if (any_geglu) ffn_up_ = tensor(max_batch_, max_ffn);
  }
  if (recipe_.has_recurrent) {
    const blocks::DeltaNetParams& p = recipe_.deltanet;
    dn_scratch_.qkv = tensor(max_batch_, p.conv_channels());
    dn_scratch_.mixed = tensor(max_batch_, p.conv_channels());
    dn_scratch_.z = tensor(max_batch_, p.inner);
    dn_scratch_.alpha = tensor(max_batch_, p.v_heads);
    dn_scratch_.beta = tensor(max_batch_, p.v_heads);
    dn_scratch_.delta_out = tensor(max_batch_, p.inner);
    const int64_t conv_sz = (p.conv_kernel - 1) * p.conv_channels();
    const int64_t st_sz = p.v_heads * p.state * p.state;
    zeros_ = AllocateSpan<float>(allocator,
                                 uint64_t(conv_sz > st_sz ? conv_sz : st_sz));
    ok = ok && !zeros_.empty();
  }
  if (recipe_.has_mrope && max_rope_dims > 0) {
    mrope_ = tensor(max_batch_, max_rope_dims);
    mrope_host_ =
        AllocateSpan<float>(allocator, uint64_t(max_batch_ * max_rope_dims));
    embed_host_ =
        AllocateSpan<float>(allocator, uint64_t(max_batch_ * recipe_.dim));
    ok = ok && !mrope_host_.empty() && !embed_host_.empty();
  }
  if (recipe_.ple.ple_dim > 0) {
    const int64_t ple_total = recipe_.layers_count * recipe_.ple.ple_dim;
    ple_scratch_.all = tensor(max_batch_, ple_total);
    ple_scratch_.proj = tensor(max_batch_, ple_total);
    ple_scratch_.g = tensor(max_batch_, recipe_.ple.ple_dim);
    ple_scratch_.p = tensor(max_batch_, recipe_.dim);
  }
  logits_ = tensor(1, recipe_.vocab);
  logits_host_ = AllocateSpan<float>(allocator, uint64_t(recipe_.vocab));
  ok = ok && !logits_host_.empty();

  // Pass 1: allocate owned KV caches, recurrent states, and RoPE tables.
  uint64_t kv_cursor = 0;
  for (uint64_t i = 0; i < recipe_.layers.size; ++i) {
    const LayerRecipe& l = recipe_.layers[i];
    LayerState s{};
    s.rope_table_idx = -1;
    if (l.mixer == MixerKind::kDeltaNet) {
      const blocks::DeltaNetParams& p = recipe_.deltanet;
      s.conv_state = tensor(p.conv_kernel - 1, p.conv_channels());
      s.state = state_buf(p.v_heads, p.state * p.state);
    } else if (l.uses_attention()) {
      if (l.owns_kv()) {
        const int64_t kvd = l.kv_heads * l.head_dim;
        const bool allow_turbo =
            l.mixer == MixerKind::kGatedAttention ||
            l.uses_fused_qkv_norm_rope(recipe_.rope_normal_pairs);
        const KvKind kind =
            l.sliding_window > 0 ? KvKind::kSliding : KvKind::kFull;
        s.keys = kv_cache(
            max_context_, kvd, l.kv_fp32_only,
            KvSlotSpec{int32_t(i), kind, KvRole::kKey, allow_turbo});
        s.values = kv_cache(
            max_context_, kvd, l.kv_fp32_only,
            KvSlotSpec{int32_t(i), kind, KvRole::kValue, allow_turbo});
        kv_caches_[kv_cursor++] = s.keys;
        kv_caches_[kv_cursor++] = s.values;
      }
      if (l.use_rope) {
        s.rope_table_idx =
            FindOrCreateRopeTable(l.rope_dims, l.rope_base, allocator);
        if (s.rope_table_idx < 0) return InitStatus::kOutOfMemory;
      }
    }
    states_[i] = s;
  }

  // Pass 2: link shared KV layers to their owning layer's cache tensors.
  for (uint64_t i = 0; i < recipe_.layers.size; ++i) {
    const LayerRecipe& l = recipe_.layers[i];
    if (l.mixer == MixerKind::kAttention && l.kv_shared) {
      states_[i].keys = states_[uint64_t(l.kv_source)].keys;
      states_[i].values = states_[uint64_t(l.kv_source)].values;
    }
  }

  if (recipe_.has_mtp) {
    const LayerRecipe& m = recipe_.mtp_block;
    const int64_t kvd = m.kv_heads * m.head_dim;
    mtp_state_.keys =
        kv_cache(max_context_, kvd, false,
                 KvSlotSpec{int32_t(recipe_.layers_count), KvKind::kFull,
                            KvRole::kKey, true});
    mtp_state_.values =
        kv_cache(max_context_, kvd, false,
                 KvSlotSpec{int32_t(recipe_.layers_count), KvKind::kFull,
                            KvRole::kValue, true});
    if (m.use_rope) {
      mtp_state_.rope_table_idx =
          FindOrCreateRopeTable(m.rope_dims, m.rope_base, allocator);
      if (mtp_state_.rope_table_idx < 0) return InitStatus::kOutOfMemory;
    }
    mtp_scratch_.e = tensor(1, recipe_.dim);
    mtp_scratch_.h = tensor(1, recipe_.dim);
    mtp_scratch_.normed = tensor(1, recipe_.dim);
    mtp_scratch_.eh = tensor(1, 2 * recipe_.dim);
    mtp_scratch_.host =
        AllocateSpan<float>(allocator, uint64_t(2 * recipe_.dim));
    ok = ok && !mtp_scratch_.host.empty();
  }

  return ok ? InitStatus::kOk : InitStatus::kOutOfMemory;
}

void GraphModel::ResetStates() {
  mtp_pos_ = 0;
  if (!recipe_.has_recurrent) return;
  for (uint64_t i = 0; i < recipe_.layers.size; ++i) {
    if (recipe_.layers[i].mixer != MixerKind::kDeltaNet) continue;
    const LayerState& s = states_[i];
    backend_->Upload(s.conv_state, zeros_.Sub(0, uint64_t(s.conv_state.size())));
    backend_->Upload(s.state, zeros_.Sub(0, uint64_t(s.state.size())));
  }
}

bool GraphModel::ValidStart(int64_t n, int32_t first_position) const {
  if (n <= 0 || first_position < 0 ||
      int64_t(first_position) + n > max_context_) {
    return false;
  }
  if (!recipe_.has_recurrent) return true;
  return first_position == 0 || first_position == next_position_;
}

DebugTopology GraphModel::DescribeTopology() const {
  DebugTopology topo{};
  const Str a = recipe_.arch.view();
  topo.SetArch(a.size > 0 ? a : "graph"_str);
  topo.dim = int32_t(recipe_.dim);
  topo.n_loops = 1;
  topo.experts = 0;
  topo.used = 0;
  const int32_t count = int32_t(recipe_.layers.size) < kMaxDebugLayers
                            ? int32_t(recipe_.layers.size)
                            : kMaxDebugLayers;
  topo.layer_count = count;
  for (int32_t i = 0; i < count; ++i) {
    const LayerRecipe& l = recipe_.layers[uint64_t(i)];
    DebugLayerInfo info{};
    info.layer = i;
    info.region = DebugRegion::kPrologue;
    if (l.mixer == MixerKind::kDeltaNet) {
      info.AddSub(DebugSubOp::kGdp);
    } else if (l.uses_attention()) {
      info.AddSub(DebugSubOp::kAttn);
    }
    if (l.ffn != FfnKind::kNone) info.AddSub(DebugSubOp::kFfn);
    topo.layers[i] = info;
  }
  return topo;
}

void GraphModel::RunAttention(const LayerRecipe& l, const LayerState& s,
                              int32_t layer, int64_t n, int32_t first_position,
                              Tensor rope_table, int32_t table_first,
                              bool bidirectional) {
  backend::Backend& b = *backend_;
  const float alpha =
      probe_ != nullptr ? probe_->ScaleOf(0, layer, DebugSubOp::kAttn) : 1.0f;
  const Norm attn_norm = l.has_attn_norm ? NormOf(l.attn_norm) : Norm::None();
  if (l.mixer == MixerKind::kGatedAttention) {
    const int64_t qd = l.heads * l.head_dim;
    const int64_t kvd = l.kv_heads * l.head_dim;
    if (alpha != 1.0f) b.CopyRows(x_, n, {proj_, 0});
    blocks::RunGatedAttention(
        b, l.heads, l.kv_heads, l.head_dim, l.rope_dims,
        recipe_.hadamard_block_size, recipe_.eps, attn_norm, l.q, l.k, l.v,
        l.q_norm, l.k_norm, l.out, {q_gate_.id, max_batch_, 2 * qd},
        {q_.id, max_batch_, qd}, {k_raw_.id, max_batch_, kvd},
        {v_raw_.id, max_batch_, kvd}, s.keys, s.values,
        {attention_.id, max_batch_, qd}, x_, n, first_position, rope_table,
        table_first);
    if (alpha != 1.0f) {
      b.Axpby(x_, 0, proj_, 0, n * recipe_.dim, alpha, 1.0f - alpha);
    }
    return;
  }

  AttentionShape shape{
      l.heads, l.kv_heads, l.head_dim, l.attn_scale, l.sliding_window,
      l.attn_softcap,
      bidirectional ? first_position : -1,
      bidirectional ? (first_position + int32_t(n)) : -1,
  };

  if (!bidirectional &&
      l.uses_fused_qkv_norm_rope(recipe_.rope_normal_pairs)) {
    b.QkvNormRope(l.q, l.k, l.v, x_, n, attn_norm, NormOf(l.q_norm),
                  NormOf(l.k_norm), l.head_dim, rope_table, table_first, q_,
                  k_raw_, s.keys, s.values);
    b.Attention(q_, n, s.keys, s.values, shape, first_position, attention_);
    if (alpha == 1.0f) {
      b.Linear(l.out, {attention_}, n, Norm::None(), Output::kAdd, {x_});
    } else if (alpha != 0.0f) {
      b.Linear(l.out, {attention_}, n, Norm::None(), Output::kOverwrite,
               {proj_});
      b.Axpby(x_, 0, proj_, 0, n * recipe_.dim, 1.0f, alpha);
    }
    return;
  }

  const int64_t q_dim = l.heads * l.head_dim;
  const int64_t kv_dim = l.kv_heads * l.head_dim;
  const Tensor q_raw = backend::Reshape(q_raw_, max_batch_, q_dim);
  const Tensor q_out = backend::Reshape(q_, max_batch_, q_dim);
  const Tensor k_raw = backend::Reshape(k_raw_, max_batch_, kv_dim);
  const Tensor k_rot = backend::Reshape(k_rot_, max_batch_, kv_dim);
  const Tensor attn_out = backend::Reshape(attention_, max_batch_, q_dim);

  Tensor in_src = x_;
  Norm proj_norm = attn_norm;
  if (l.unweighted_v_norm && l.has_attn_norm) {
    b.RmsNormRows(x_, n, attn_norm, {h_});
    in_src = h_;
    proj_norm = Norm::None();
  }

  b.Linear(l.q, {in_src}, n, proj_norm, Output::kOverwrite, {q_raw});
  if (l.q_bias.rows > 0) b.AddBias({q_raw}, n, l.q_bias);

  Tensor q_use = q_raw;
  if (l.has_qk_norm) {
    const int64_t rd = l.use_rope ? l.rope_dims : 0;
    b.HeadNormRope({q_raw, 0, l.head_dim}, n, NormOf(l.q_norm), l.head_dim, rd,
                   rope_table, table_first, {q_out});
    q_use = q_out;
  } else if (l.use_rope) {
    b.Rope({q_raw, 0, l.head_dim}, n, l.head_dim, l.rope_dims, rope_table,
           table_first, {q_out}, recipe_.rope_normal_pairs);
    q_use = q_out;
  }

  if (!l.kv_shared) {
    b.Linear(l.k, {in_src}, n, proj_norm, Output::kOverwrite, {k_raw});
    if (l.k_bias.rows > 0) b.AddBias({k_raw}, n, l.k_bias);
    Tensor v_src = k_raw;
    if (l.has_v) {
      v_src = backend::Reshape(v_raw_, max_batch_, kv_dim);
      b.Linear(l.v, {in_src}, n, proj_norm, Output::kOverwrite, {v_src});
      if (l.v_bias.rows > 0) b.AddBias({v_src}, n, l.v_bias);
    }

    if (l.unweighted_v_norm) {
      const int64_t rd = l.use_rope ? l.rope_dims : 0;
      b.HeadNormRope({k_raw, 0, l.head_dim}, n, NormOf(l.k_norm), l.head_dim,
                     rd, rope_table, table_first, {s.keys, first_position});
      b.HeadNormRope({v_src, 0, l.head_dim}, n,
                     Norm::With(backend::Weight{}, recipe_.eps), l.head_dim, 0,
                     Tensor{}, first_position, {s.values, first_position});
    } else {
      Tensor k_use = k_raw;
      if (l.has_qk_norm) {
        const int64_t rd = l.use_rope ? l.rope_dims : 0;
        b.HeadNormRope({k_raw, 0, l.head_dim}, n, NormOf(l.k_norm), l.head_dim,
                       rd, rope_table, table_first, {k_rot});
        k_use = k_rot;
      } else if (l.use_rope) {
        b.Rope({k_raw, 0, l.head_dim}, n, l.head_dim, l.rope_dims, rope_table,
               table_first, {k_rot}, recipe_.rope_normal_pairs);
        k_use = k_rot;
      }
      b.WriteKv(k_use, v_src, n, l.head_dim, first_position, s.keys, s.values);
    }
  }

  b.Attention(q_use, n, s.keys, s.values, shape, first_position, attn_out);

  if (alpha == 0.0f) return;
  if (l.has_post_attn_norm) {
    b.Linear(l.out, {attn_out}, n, Norm::None(), Output::kOverwrite, {proj_});
    b.RmsNormRows(proj_, n, NormOf(l.post_attn_norm), {proj_});
    b.Axpby(x_, 0, proj_, 0, n * recipe_.dim, 1.0f, alpha);
  } else if (alpha == 1.0f) {
    b.Linear(l.out, {attn_out}, n, Norm::None(), Output::kAdd, {x_});
  } else {
    b.Linear(l.out, {attn_out}, n, Norm::None(), Output::kOverwrite, {proj_});
    b.Axpby(x_, 0, proj_, 0, n * recipe_.dim, 1.0f, alpha);
  }
}

void GraphModel::RunFfn(const LayerRecipe& l, int32_t layer, int64_t n) {
  if (l.ffn == FfnKind::kNone) return;
  const float alpha =
      probe_ != nullptr ? probe_->ScaleOf(0, layer, DebugSubOp::kFfn) : 1.0f;
  if (alpha == 0.0f) return;
  backend::Backend& b = *backend_;
  const Norm ffn_norm = l.has_ffn_norm ? NormOf(l.ffn_norm) : Norm::None();
  const Tensor hid = backend::Reshape(ffn_hidden_, max_batch_, l.ffn_dim);

  if (l.ffn == FfnKind::kSwiGlu) {
    b.GateUp(l.gate, l.up, x_, n, ffn_norm, hid);
  } else if (l.ffn == FfnKind::kGeGlu) {
    const Tensor up = backend::Reshape(ffn_up_, max_batch_, l.ffn_dim);
    b.Linear(l.gate, {x_}, n, ffn_norm, Output::kOverwrite, {hid});
    b.Linear(l.up, {x_}, n, ffn_norm, Output::kOverwrite, {up});
    b.Gelu(hid, n, GeluKind::kTanh);
    b.Mul(hid, up, n * l.ffn_dim);
  } else if (l.ffn == FfnKind::kRelu2) {
    b.Linear(l.up, {x_}, n, ffn_norm, Output::kOverwrite, {hid});
    b.Relu2InPlace(hid, 0, n * l.ffn_dim);
  }

  if (recipe_.hadamard_block_size > 0 &&
      l.ffn_dim % recipe_.hadamard_block_size == 0) {
    b.HadamardTransform(hid, n, recipe_.hadamard_block_size, nullptr, hid);
  }

  if (l.has_post_ffn_norm) {
    b.Linear(l.down, {hid}, n, Norm::None(), Output::kOverwrite, {ffn_out_});
    b.RmsNormRows(ffn_out_, n, NormOf(l.post_ffn_norm), {ffn_out_});
    b.Axpby(x_, 0, ffn_out_, 0, n * recipe_.dim, 1.0f, alpha);
  } else if (alpha == 1.0f) {
    b.Linear(l.down, {hid}, n, Norm::None(), Output::kAdd, {x_});
  } else {
    b.Linear(l.down, {hid}, n, Norm::None(), Output::kOverwrite, {ffn_out_});
    b.Axpby(x_, 0, ffn_out_, 0, n * recipe_.dim, 1.0f, alpha);
  }
}

void GraphModel::RunLayers(int64_t n, int32_t first_position,
                           Tensor rope_override, int32_t table_first,
                           bool bidirectional) {
  backend::Backend& b = *backend_;
  const int32_t row = int32_t(n - 1);
  for (uint64_t i = 0; i < recipe_.layers.size; ++i) {
    const int32_t layer = int32_t(i);
    const LayerRecipe& l = recipe_.layers[i];
    const LayerState& s = states_[i];
    if (probe_ != nullptr && probe_last_chunk_) {
      probe_->CaptureBefore(b, x_, row, 0, layer);
    }
    if (l.mixer == MixerKind::kDeltaNet) {
      const float gdp_alpha =
          probe_ != nullptr ? probe_->ScaleOf(0, layer, DebugSubOp::kGdp)
                            : 1.0f;
      if (gdp_alpha != 0.0f) {
        if (gdp_alpha != 1.0f) b.CopyRows(x_, n, {proj_, 0});
        const Norm attn_norm =
            l.has_attn_norm ? NormOf(l.attn_norm) : Norm::None();
        blocks::RunGatedDeltaNet(b, recipe_.deltanet, recipe_.eps, l.deltanet,
                                 dn_scratch_, attn_norm, s.conv_state, s.state,
                                 x_, n);
        if (gdp_alpha != 1.0f) {
          b.Axpby(x_, 0, proj_, 0, n * recipe_.dim, gdp_alpha,
                  1.0f - gdp_alpha);
        }
      }
    } else if (l.uses_attention()) {
      const Tensor rope =
          rope_override.valid()
              ? rope_override
              : (s.rope_table_idx >= 0 ? rope_tables_[s.rope_table_idx].tensor
                                       : Tensor{});
      const int32_t tf = rope_override.valid()
                             ? table_first
                             : (first_position + rope_offset_);
      RunAttention(l, s, layer, n, first_position, rope, tf, bidirectional);
    }
    RunFfn(l, layer, n);
    if (l.has_ple) {
      blocks::ApplyDensePle(b, recipe_.ple.ple_dim, l.ple, ple_scratch_,
                            int64_t(i), recipe_.layers_count, recipe_.dim,
                            recipe_.eps, x_, n);
    }
    if (l.output_scale != 1.0f) {
      b.Scale(x_, 0, n * recipe_.dim, l.output_scale);
    }
    if (probe_ != nullptr && probe_last_chunk_) {
      probe_->MaybeDump(b, x_, row, 0, layer, DebugSubOp::kAll);
      probe_->ApplyPatch(b, x_, row, 0, layer, DebugSubOp::kAll);
      if (probe_->HasActiveWatch(0, layer, DebugSubOp::kAll)) {
        bool has_lens = false;
        if (probe_->NeedsLens(0, layer, DebugSubOp::kAll) &&
            probe_->lens_logits.size >= uint64_t(recipe_.vocab)) {
          b.Linear(recipe_.output, {x_, row}, 1, NormOf(recipe_.output_norm),
                   Output::kOverwrite, {logits_});
          if (recipe_.final_softcap > 0.0f) {
            b.Softcap(logits_, recipe_.vocab, recipe_.final_softcap);
          }
          b.Read(logits_, 0, probe_->lens_logits.Sub(0, uint64_t(recipe_.vocab)));
          has_lens = true;
        }
        probe_->RecordAfter(
            b, x_, row, 0, layer, DebugSubOp::kAll, {}, {}, has_lens,
            has_lens ? probe_->lens_logits.Sub(0, uint64_t(recipe_.vocab))
                     : Span<const float>{});
      }
    }
  }
  last_row_ = row;
  if (recipe_.has_mtp) {
    b.CopyRowRange({x_, last_row_}, 1, {mtp_scratch_.h, 0});
  }
}

void GraphModel::Chunk(Span<const int32_t> tokens, int32_t first_position) {
  const int64_t n = int64_t(tokens.size);
  backend_->Embed(recipe_.embed, tokens, x_);
  if (recipe_.embed_scale != 1.0f) {
    backend_->Scale(x_, 0, n * recipe_.dim, recipe_.embed_scale);
  }
  if (recipe_.ple.ple_dim > 0) {
    blocks::ComputeDensePle(*backend_, recipe_.ple, ple_scratch_,
                            recipe_.layers_count, recipe_.embed_scale,
                            recipe_.eps, tokens, /*has_tokens=*/true, x_, n);
  }
  RunLayers(n, first_position, Tensor{}, 0, /*bidirectional=*/false);
}

int32_t GraphModel::HeadRow(int32_t row) {
  backend_->Linear(recipe_.output, {x_, row}, 1, NormOf(recipe_.output_norm),
                   Output::kOverwrite, {logits_});
  if (recipe_.final_softcap > 0.0f) {
    backend_->Softcap(logits_, recipe_.vocab, recipe_.final_softcap);
  }
  return backend_->Argmax(logits_, 0);
}

int32_t GraphModel::Forward(Span<const int32_t> tokens,
                            int32_t first_position) {
  if (!ValidStart(int64_t(tokens.size), first_position)) return kInvalidInput;
  for (const int32_t token : tokens) {
    if (token < 0 || token >= recipe_.embed.rows) return kInvalidInput;
  }
  if (first_position == 0) {
    ResetStates();
    rope_offset_ = 0;
  }
  if (probe_ != nullptr) probe_->BeginStep();
  for (uint64_t done = 0; done < tokens.size;) {
    const uint64_t left = tokens.size - done;
    const uint64_t count =
        left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    probe_last_chunk_ = (done + count == tokens.size);
    Chunk(tokens.Sub(done, count), first_position + int32_t(done));
    done += count;
  }
  probe_last_chunk_ = false;
  next_position_ = first_position + int32_t(tokens.size);
  return HeadRow(last_row_);
}

bool GraphModel::ForwardGreedyAll(Span<const int32_t> tokens,
                                  int32_t first_position,
                                  Span<int32_t> out_tokens) {
  if (out_tokens.size != tokens.size ||
      !ValidStart(int64_t(tokens.size), first_position)) {
    return false;
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= recipe_.embed.rows) return false;
  }
  if (first_position == 0) {
    ResetStates();
    rope_offset_ = 0;
  }
  for (uint64_t done = 0; done < tokens.size;) {
    const uint64_t left = tokens.size - done;
    const uint64_t count =
        left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    Chunk(tokens.Sub(done, count), first_position + int32_t(done));
    for (uint64_t r = 0; r < count; ++r) {
      out_tokens[done + r] = HeadRow(int32_t(r));
    }
    done += count;
  }
  next_position_ = first_position + int32_t(tokens.size);
  return true;
}

bool GraphModel::ForwardNoHead(Span<const int32_t> tokens,
                               int32_t first_position) {
  if (!ValidStart(int64_t(tokens.size), first_position)) return false;
  for (const int32_t token : tokens) {
    if (token < 0 || token >= recipe_.embed.rows) return false;
  }
  if (first_position == 0) {
    ResetStates();
    rope_offset_ = 0;
  }
  for (uint64_t done = 0; done < tokens.size;) {
    const uint64_t left = tokens.size - done;
    const uint64_t count =
        left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    Chunk(tokens.Sub(done, count), first_position + int32_t(done));
    done += count;
  }
  next_position_ = first_position + int32_t(tokens.size);
  return true;
}

int32_t GraphModel::ForwardEmbeddings(const EmbeddingInput& input,
                                      int32_t first_position) {
  const int64_t n = input.n, dim = recipe_.dim;
  uint64_t expected_rows = 0;
  if (!ValidStart(n, first_position) ||
      !CheckedMul(uint64_t(n), uint64_t(dim), &expected_rows) ||
      input.rows.size != expected_rows) {
    return kInvalidInput;
  }

  // M-RoPE embedding input (e.g. Qwen3.5 vision tokens).
  if (recipe_.has_mrope && input.positions.size == uint64_t(3 * n)) {
    if (input.advance < 1 || input.advance > n) return kInvalidInput;
    for (const int32_t p : input.positions) {
      if (p < 0 || p >= max_context_) return kInvalidInput;
    }
    if (first_position == 0) {
      ResetStates();
      rope_offset_ = 0;
    }
    const int64_t start = int64_t(first_position) + rope_offset_;
    for (int64_t done = 0; done < n;) {
      const int64_t count = n - done < max_batch_ ? n - done : max_batch_;
      for (int64_t i = 0; i < count * dim; ++i) {
        embed_host_[uint64_t(i)] = input.rows[uint64_t(done * dim + i)];
      }
      blocks::FillInterleavedMRope(
          rope_tables_[0].base, mrope_.cols, recipe_.mrope_sections,
          input.positions.Sub(uint64_t(3 * done), uint64_t(3 * count)), count,
          start, mrope_host_);
      backend_->Upload(x_, embed_host_);
      backend_->Upload(mrope_, mrope_host_);
      RunLayers(count, first_position + int32_t(done), mrope_, 0, false);
      done += count;
    }
    next_position_ = first_position + int32_t(n);
    rope_offset_ += input.advance - int32_t(n);
    return HeadRow(last_row_);
  }

  // 1D / bidirectional embedding input (e.g. Gemma 4 vision/audio).
  if (input.bidirectional && n > max_batch_) return kInvalidInput;
  if (first_position == 0) {
    ResetStates();
    rope_offset_ = 0;
  }
  for (int64_t done = 0; done < n;) {
    const int64_t take = n - done < max_batch_ ? n - done : max_batch_;
    backend_->UploadRows(
        x_, 0, input.rows.Sub(uint64_t(done * dim), uint64_t(take * dim)));
    if (recipe_.ple.ple_dim > 0) {
      blocks::ComputeDensePle(*backend_, recipe_.ple, ple_scratch_,
                              recipe_.layers_count, recipe_.embed_scale,
                              recipe_.eps, {}, /*has_tokens=*/false, x_, take);
    }
    RunLayers(take, first_position + int32_t(done), Tensor{}, 0,
              input.bidirectional);
    done += take;
  }
  next_position_ = first_position + int32_t(n);
  return HeadRow(last_row_);
}

int32_t GraphModel::MtpDraft(int32_t next_token, int32_t position) {
  if (!recipe_.has_mtp || next_token < 0 || next_token >= recipe_.embed.rows ||
      position < 0 || position >= max_context_ || mtp_pos_ >= max_context_ ||
      position + rope_offset_ < 0 || position + rope_offset_ >= max_context_) {
    return kInvalidInput;
  }
  backend::Backend& b = *backend_;
  const uint64_t dim = uint64_t(recipe_.dim);
  b.Embed(recipe_.embed, {&next_token, 1}, mtp_scratch_.e);
  b.RmsNormRows(mtp_scratch_.e, 1, NormOf(recipe_.mtp.enorm),
                {mtp_scratch_.normed, 0});
  b.Read(mtp_scratch_.normed, 0, mtp_scratch_.host.Sub(0, dim));
  b.RmsNormRows(mtp_scratch_.h, 1, NormOf(recipe_.mtp.hnorm),
                {mtp_scratch_.normed, 0});
  b.Read(mtp_scratch_.normed, 0, mtp_scratch_.host.Sub(dim, dim));
  b.Upload(mtp_scratch_.eh, mtp_scratch_.host);
  b.Linear(recipe_.mtp.eh_proj, {mtp_scratch_.eh}, 1, Norm::None(),
           Output::kOverwrite, {x_, 0});
  const int32_t kv_pos = mtp_pos_;
  const Tensor rope =
      mtp_state_.rope_table_idx >= 0
          ? rope_tables_[mtp_state_.rope_table_idx].tensor
          : Tensor{};
  RunAttention(recipe_.mtp_block, mtp_state_, -1, 1, kv_pos, rope,
               position + rope_offset_, false);
  RunFfn(recipe_.mtp_block, -1, 1);
  mtp_pos_ = kv_pos + 1;
  b.CopyRowRange({x_, 0}, 1, {mtp_scratch_.h, 0});
  b.Linear(recipe_.output, {mtp_scratch_.h}, 1,
           NormOf(recipe_.mtp.shared_head_norm), Output::kOverwrite, {logits_});
  return b.Argmax(logits_, 0);
}

Span<const float> GraphModel::Logits() {
  backend_->Read(logits_, 0, logits_host_);
  return logits_host_;
}

int64_t GraphModel::StateBytes() const {
  if (!recipe_.has_recurrent || backend_ == nullptr) return 0;
  int64_t total = int64_t(kStateOffsetBytes);
  for (uint64_t i = 0; i < recipe_.layers.size; ++i) {
    if (recipe_.layers[i].mixer != MixerKind::kDeltaNet) continue;
    total += backend_->TensorBytes(states_[i].conv_state);
    total += backend_->TensorBytes(states_[i].state);
  }
  return total;
}

bool GraphModel::SaveState(Span<uint8_t> dst) {
  if (!recipe_.has_recurrent) return dst.empty();
  uint64_t off = 0;
  for (uint64_t i = 0; i < recipe_.layers.size; ++i) {
    if (recipe_.layers[i].mixer != MixerKind::kDeltaNet) continue;
    const LayerState& s = states_[i];
    const uint64_t cb = uint64_t(backend_->TensorBytes(s.conv_state));
    const uint64_t sb = uint64_t(backend_->TensorBytes(s.state));
    if (off + cb > dst.size || !backend_->ReadBytes(s.conv_state, dst.Sub(off, cb))) {
      return false;
    }
    off += cb;
    if (off + sb > dst.size || !backend_->ReadBytes(s.state, dst.Sub(off, sb))) {
      return false;
    }
    off += sb;
  }
  if (off + kStateOffsetBytes != dst.size) return false;
  StoreLe<uint64_t>(dst.data + off, uint64_t(rope_offset_));
  return true;
}

bool GraphModel::RestoreState(Span<const uint8_t> src, int32_t position) {
  if (!recipe_.has_recurrent) return src.empty();
  if (position < 0 || position > max_context_) return false;
  uint64_t off = 0;
  for (uint64_t i = 0; i < recipe_.layers.size; ++i) {
    if (recipe_.layers[i].mixer != MixerKind::kDeltaNet) continue;
    const LayerState& s = states_[i];
    const uint64_t cb = uint64_t(backend_->TensorBytes(s.conv_state));
    const uint64_t sb = uint64_t(backend_->TensorBytes(s.state));
    if (off + cb > src.size ||
        !backend_->UploadBytes(s.conv_state, src.Sub(off, cb))) {
      return false;
    }
    off += cb;
    if (off + sb > src.size ||
        !backend_->UploadBytes(s.state, src.Sub(off, sb))) {
      return false;
    }
    off += sb;
  }
  if (off + kStateOffsetBytes != src.size) return false;
  const int64_t offset = int64_t(LoadLe<uint64_t>(src.data + off));
  if (offset > 0 || offset < -int64_t(position)) return false;
  rope_offset_ = int32_t(offset);
  next_position_ = position;
  return true;
}

int64_t GraphModel::KvRowBytes() const {
  return backend_ != nullptr ? KvRowBytesOf(*backend_, kv_caches_) : 0;
}

bool GraphModel::SaveKvRows(int64_t first, int64_t count, Span<uint8_t> dst) {
  return backend_ != nullptr &&
         SaveKvRowsOf(*backend_, kv_caches_, first, count, dst);
}

bool GraphModel::SliceKvRows(Span<const uint8_t> src, int64_t src_count,
                             int64_t first, int64_t count,
                             Span<uint8_t> dst) const {
  return backend_ != nullptr &&
         SliceKvRowsOf(*backend_, kv_caches_, src, src_count, first, count, dst);
}

bool GraphModel::RestoreKvRows(int64_t first, int64_t count,
                               Span<const uint8_t> src) {
  return backend_ != nullptr &&
         RestoreKvRowsOf(*backend_, kv_caches_, first, count, src);
}

}  // namespace odana::models
