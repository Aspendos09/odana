// Qwen4 decoder graph (see qwen4exp.h).

#include "models/qwen4exp.h"

#include "base/math.h"
#include "models/blocks/ple.h"
#include "models/blocks/sparse_attn.h"
#include "models/gguf_lookup.h"
#include "models/kv_rows.h"
#include "models/rope_table.h"
#include "quants/dequant.h"

namespace odana::models {
namespace {

using backend::Heads;
using backend::Norm;
using backend::Output;
using backend::Tensor;
using backend::Weight;

template <typename T, uint64_t N>
constexpr Span<const T> SpanOf(const T (&values)[N]) {
  return {values, N};
}

constexpr int64_t Max(int64_t a, int64_t b) { return a > b ? a : b; }
constexpr int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }

/// "qwen4exp.<suffix>".
struct Key {
  Name name;
  explicit Key(Str suffix) { name.Add("qwen4exp."_str).Add(suffix); }
  [[nodiscard]] Str view() const { return name.view(); }
};

/// Integer key as int64; false when missing.
bool Int(const gguf::File& file, Str suffix, int64_t* out) {
  double value = 0;
  if (!Number(file, Key(suffix).view(), &value)) return false;
  *out = int64_t(value);
  return true;
}

/// One integer config field: key suffix, field, required.
struct IntKey {
  Str suffix;
  int64_t Qwen4Config::*field;
  bool required;
};

// Sources: llama.cpp src/models/qwen4exp.cpp load_arch_hparams and the real
// UD file headers (ARCHITECTURE 4.10.1).
constexpr IntKey kIntKeys[] = {
    {"embedding_length"_str, &Qwen4Config::dim, true},
    {"context_length"_str, &Qwen4Config::context, false},
    {"attention.head_count"_str, &Qwen4Config::heads, true},
    {"attention.head_count_kv"_str, &Qwen4Config::kv_heads, true},
    {"attention.key_length"_str, &Qwen4Config::head_dim, true},
    {"rope.dimension_count"_str, &Qwen4Config::rope_dims, true},
    {"expert_count"_str, &Qwen4Config::experts, true},
    {"expert_used_count"_str, &Qwen4Config::used, true},
    {"ssm.conv_kernel"_str, &Qwen4Config::conv_kernel, true},
    {"ssm.state_size"_str, &Qwen4Config::state, true},
    {"ssm.group_count"_str, &Qwen4Config::k_heads, true},
    {"ssm.time_step_rank"_str, &Qwen4Config::v_heads, true},
    {"ssm.inner_size"_str, &Qwen4Config::inner, true},
    {"hyper_connection.count"_str, &Qwen4Config::hc, true},
    {"hyper_connection.low_rank"_str, &Qwen4Config::low_rank, true},
    {"attention.indexer.head_count"_str, &Qwen4Config::index_heads, true},
    {"attention.indexer.key_length"_str, &Qwen4Config::index_dim, true},
    {"attention.indexer.top_k"_str, &Qwen4Config::index_top_k, true},
};

/// Sizes that must be positive and agree with each other.
constexpr bool Consistent(const Qwen4Config& c) {
  return c.layers > 0 && c.dim > 0 && c.heads > 0 && c.kv_heads > 0 &&
         c.heads % c.kv_heads == 0 && c.head_dim > 0 && c.rope_dims > 0 &&
         c.rope_dims % 2 == 0 && c.rope_dims <= c.head_dim &&
         c.rope_dims <= c.index_dim && c.experts > 0 && c.used > 0 &&
         c.used <= c.experts && c.conv_kernel > 1 && c.state > 0 &&
         c.k_heads > 0 && c.v_heads > 0 && c.v_heads % c.k_heads == 0 &&
         c.inner == c.v_heads * c.state && c.hc > 1 && c.low_rank > 0 &&
         c.index_heads > 0 && c.index_dim > 0 && c.index_top_k > 0 &&
         c.rope_base > 0 && c.eps > 0;
}

/// Reads the PLE keys when the file has a PLE layer; false when they are
/// present but unusable.
bool ReadPle(const gguf::File& file, Qwen4Config* c) {
  const uint64_t layers = ArrayLength(file, Key("ple.layers"_str).view());
  if (layers == 0) return true;
  double layer = 0;
  if (layers != 1 ||
      !ArrayNumber(file, Key("ple.layers"_str).view(), 0, &layer) ||
      !Int(file, "ple.ngram_size"_str, &c->ngram) ||
      !Int(file, "ple.heads_per_ngram"_str, &c->heads_per_ngram) ||
      !Int(file, "ple.conv_kernel"_str, &c->ple_conv) ||
      !Int(file, "ple.eos_token_id"_str, &c->eos) ||
      !Int(file, "embedding_length_per_layer_input"_str, &c->ple_dim)) {
    return false;
  }
  c->ple_layer = int64_t(layer);
  const int64_t heads = c->ple_heads();
  if (c->ngram < 2 || c->ngram > kMaxPleNgram || heads < 1 ||
      heads > kMaxPleHeads || c->ple_conv < 1 || c->ple_dim < 1 ||
      c->ple_layer < 0 || c->ple_layer >= c->layers) {
    return false;
  }
  for (int64_t j = 0; j < c->ngram; ++j) {
    if (!ArrayUint(file, Key("ple.layer_multipliers"_str).view(), uint64_t(j),
                   &c->multipliers[j]))
      return false;
  }
  for (int64_t h = 0; h < heads; ++h) {
    if (!ArrayUint(file, Key("ple.head_offsets"_str).view(), uint64_t(h),
                   &c->offsets[h]) ||
        !ArrayUint(file, Key("ple.head_vocab_sizes"_str).view(), uint64_t(h),
                   &c->vocab_sizes[h]) ||
        c->vocab_sizes[h] == 0)
      return false;
  }
  return true;
}

/// Weight lookup for one layer: "blk.<i>.<suffix>".
struct LayerWeights {
  const gguf::File& file;
  int64_t layer;
  bool& found;

  Weight operator()(Str suffix) const {
    Name name;
    name.Add("blk."_str).Add(layer).Add("."_str).Add(suffix);
    return FindWeight(file, name.view(), found);
  }
};

/// w holds `rows` rows of `cols` values.
constexpr bool Is(const Weight& w, int64_t rows, int64_t cols) {
  return w.rows == rows && w.cols == cols;
}

}  // namespace

InitStatus ReadQwen4Config(const gguf::File& file, Qwen4Config* config) {
  *config = {};
  Qwen4Config& c = *config;
  for (const IntKey& key : kIntKeys) {
    if (!Int(file, key.suffix, &(c.*key.field)) && key.required)
      return InitStatus::kMissingKey;
  }
  int64_t blocks = 0, nextn = 0;
  if (!Int(file, "block_count"_str, &blocks)) return InitStatus::kMissingKey;
  (void)Int(file, "nextn_predict_layers"_str, &nextn);  // optional
  c.layers = blocks - nextn;
  if (!Number(file, Key("rope.freq_base"_str).view(), &c.rope_base) ||
      !Number(file, Key("attention.layer_norm_rms_epsilon"_str).view(),
              &c.eps) ||
      !ReadPle(file, &c)) {
    return InitStatus::kMissingKey;
  }
  return Consistent(c) ? InitStatus::kOk : InitStatus::kMissingKey;
}

int64_t Qwen4ContextBytes(const gguf::File& file, int64_t context,
                          double kv_value_bytes) {
  Qwen4Config c;
  if (ReadQwen4Config(file, &c) != InitStatus::kOk) return 0;
  int64_t total = 0;
  for (int64_t i = 0; i < c.layers; ++i) {
    double recurrent = 1, ratio = 0;
    if (!ArrayNumber(file, Key("attention.recurrent_layers"_str).view(),
                     uint64_t(i), &recurrent) ||
        recurrent != 0)
      continue;
    (void)ArrayNumber(file, Key("attention.compress_ratios"_str).view(),
                      uint64_t(i), &ratio);
    total += blocks::EstimateSparseLayerContextBytes(
        {c.kv_heads, c.head_dim, c.index_dim, ratio}, context, kv_value_bytes);
  }
  return total;
}

void PleRows(const Qwen4Config& c, Span<const int32_t> history,
             Span<int64_t> rows) {
  blocks::NgramPleConfig cfg{};
  cfg.ngram = c.ngram;
  cfg.heads_per_ngram = c.heads_per_ngram;
  cfg.eos = c.eos;
  for (int64_t i = 0; i < kMaxPleNgram; ++i) {
    cfg.multipliers[i] = c.multipliers[i];
  }
  for (int64_t i = 0; i < kMaxPleHeads; ++i) {
    cfg.offsets[i] = c.offsets[i];
    cfg.vocab_sizes[i] = c.vocab_sizes[i];
  }
  blocks::ComputeNgramPleRows(cfg, history, rows);
}

InitStatus Qwen4::Init(const gguf::File& file, backend::Backend& backend,
                       Allocator& allocator, int32_t max_context,
                       int32_t max_batch, HostTable ple_table) {
  backend_ = &backend;
  if (!backend.Supports(backend::Feature::kRecurrent) ||
      !backend.Supports(backend::Feature::kQwen4))
    return InitStatus::kUnsupportedBackend;
  const InitStatus read = ReadQwen4Config(file, &config_);
  if (read != InitStatus::kOk) return read;
  if (max_context <= 0 || max_batch <= 0) return InitStatus::kMissingKey;
  max_context_ = config_.context > 0 && config_.context < int64_t(max_context)
                     ? int32_t(config_.context)
                     : max_context;
  max_batch_ = max_batch;
  ple_table_ = ple_table;
  layers_ = AllocateSpan<Layer>(allocator, uint64_t(config_.layers));
  if (layers_.empty()) return InitStatus::kOutOfMemory;
  for (int64_t i = 0; i < config_.layers; ++i) {
    Layer& l = layers_[uint64_t(i)];
    double recurrent = 0, ratio = 0;
    if (!ArrayNumber(file, Key("attention.recurrent_layers"_str).view(),
                     uint64_t(i), &recurrent) ||
        !ArrayNumber(file, Key("attention.compress_ratios"_str).view(),
                     uint64_t(i), &ratio))
      return InitStatus::kMissingKey;
    l.recurrent = recurrent != 0;
    if (!l.recurrent && ratio < 0) return InitStatus::kMissingKey;
    l.ratio = l.recurrent ? 0 : int64_t(ratio);
    l.ple = i == config_.ple_layer;
    if (l.ple && !l.recurrent) return InitStatus::kMissingKey;
  }
  InitStatus status = FindWeights(file);
  if (status == InitStatus::kOk) status = CheckShapes();
  if (status == InitStatus::kOk) status = AllocateTensors(allocator);
  return status;
}

InitStatus Qwen4::FindWeights(const gguf::File& file) {
  bool found = true;
  embed_ = FindWeight(file, "token_embd.weight"_str, found);
  output_ = FindWeight(file, "output.weight"_str, found);
  head_mix_ = {FindWeight(file, "output_hc_norm.weight"_str, found),
               FindWeight(file, "output_hc_down.weight"_str, found),
               FindWeight(file, "output_hc_up.weight"_str, found), false};
  for (int64_t i = 0; i < int64_t(layers_.size); ++i) {
    const LayerWeights w{file, i, found};
    Layer& l = layers_[uint64_t(i)];
    l.attn_mix = {w("hc_attn_norm.weight"_str),
                  w("hc_attn_down_inject.weight"_str),
                  w("hc_attn_up.weight"_str), true};
    l.ffn_mix = {w("hc_ffn_norm.weight"_str), w("hc_ffn_down_inject.weight"_str),
                 w("hc_ffn_up.weight"_str), true};
    if (l.recurrent) {
      l.qkv_gate = w("attn_qkv_gate.weight"_str);
      l.beta_alpha = w("ssm_beta_alpha.weight"_str);
      l.conv = w("ssm_conv1d.weight"_str);
      l.decay = w("ssm_a"_str);
      l.dt_bias = w("ssm_dt.bias"_str);
      l.ssm_norm = w("ssm_norm.weight"_str);
      l.ssm_out = w("ssm_out.weight"_str);
    } else {
      l.q = w("attn_q.weight"_str);
      l.k = w("attn_k.weight"_str);
      l.v = w("attn_v.weight"_str);
      l.q_norm = w("attn_q_norm.weight"_str);
      l.k_norm = w("attn_k_norm.weight"_str);
      l.out = w("attn_output.weight"_str);
      if (l.ratio > 0) {
        l.index_q = w("indexer.q_proj.weight"_str);
        l.index_k = w("indexer.k_proj.weight"_str);
        l.index_q_norm = w("indexer.q_norm.weight"_str);
        l.index_k_norm = w("indexer.k_norm.weight"_str);
      }
    }
    if (l.ple) {
      l.ple_key = w("ple_key.weight"_str);
      l.ple_value = w("ple_value.weight"_str);
      l.ple_norm_key = w("ple_norm_key.weight"_str);
      l.ple_norm_query = w("ple_norm_query.weight"_str);
      l.ple_norm_conv = w("ple_norm_conv.weight"_str);
      l.ple_conv = w("ple_conv1d.weight"_str);
    }
    l.router = w("ffn_gate_inp.weight"_str);
    l.gate_exps = w("ffn_gate_exps.weight"_str);
    l.up_exps = w("ffn_up_exps.weight"_str);
    l.down_exps = w("ffn_down_exps.weight"_str);
    l.shexp_gate = w("ffn_gate_inp_shexp.weight"_str);
    l.gate_shexp = w("ffn_gate_shexp.weight"_str);
    l.up_shexp = w("ffn_up_shexp.weight"_str);
    l.down_shexp = w("ffn_down_shexp.weight"_str);
  }
  return found ? InitStatus::kOk : InitStatus::kMissingTensor;
}

InitStatus Qwen4::CheckShapes() const {
  const Qwen4Config& c = config_;
  const int64_t wide = c.hc * c.dim, q_width = c.heads * c.head_dim;
  const int64_t kv = c.kv_heads * c.head_dim;
  const auto mixer_ok = [&](const Mixer& m) {
    return m.norm.cols * m.norm.rows == wide &&
           Is(m.down, c.low_rank + (m.inject ? c.hc : 0), wide) &&
           Is(m.up, wide, c.low_rank);
  };
  if (!mixer_ok(head_mix_) || embed_.cols != c.dim || output_.cols != c.dim)
    return InitStatus::kShapeMismatch;
  for (const Layer& l : layers_) {
    const int64_t ff = l.gate_exps.rows / c.experts;
    bool ok = mixer_ok(l.attn_mix) && mixer_ok(l.ffn_mix) &&
              Is(l.router, c.experts, c.dim) && ff > 0 &&
              Is(l.gate_exps, c.experts * ff, c.dim) &&
              Is(l.up_exps, c.experts * ff, c.dim) &&
              Is(l.down_exps, c.experts * c.dim, ff) &&
              l.shexp_gate.cols == c.dim && l.shexp_gate.rows == 1 &&
              Is(l.down_shexp, c.dim, l.gate_shexp.rows) &&
              Is(l.up_shexp, l.gate_shexp.rows, c.dim);
    if (l.recurrent) {
      ok = ok && Is(l.qkv_gate, c.conv_channels() + c.inner, c.dim) &&
           Is(l.beta_alpha, 2 * c.v_heads, c.dim) &&
           Is(l.conv, c.conv_channels(), c.conv_kernel) &&
           l.decay.cols == c.v_heads && l.dt_bias.cols == c.v_heads &&
           l.ssm_norm.cols == c.state && Is(l.ssm_out, c.dim, c.inner);
    } else {
      ok = ok && Is(l.q, 2 * q_width, c.dim) && Is(l.k, kv, c.dim) &&
           Is(l.v, kv, c.dim) && Is(l.out, c.dim, q_width) &&
           l.q_norm.cols == c.head_dim && l.k_norm.cols == c.head_dim;
      if (l.ratio > 0) {
        ok = ok && Is(l.index_q, c.index_heads * c.index_dim, c.dim) &&
             Is(l.index_k, c.index_dim, c.dim) &&
             l.index_q_norm.cols == c.index_dim &&
             l.index_k_norm.cols == c.index_dim &&
             c.index_top_k % l.ratio == 0;
      }
    }
    if (l.ple) {
      const int64_t in = c.ple_heads() * c.ple_dim;
      ok = ok && Is(l.ple_key, wide, in) && Is(l.ple_value, c.dim, in) &&
           Is(l.ple_conv, wide, c.ple_conv) &&
           l.ple_norm_key.cols * l.ple_norm_key.rows == wide &&
           l.ple_norm_query.cols * l.ple_norm_query.rows == wide &&
           (backend_->IsDryRun() ||
            (ple_table_.cols == c.ple_dim && !ple_table_.bytes.empty()));
      for (int64_t h = 0; !backend_->IsDryRun() && h < c.ple_heads(); ++h) {
        int64_t end_row = 0;
        ok = ok && c.offsets[h] <= uint64_t(INT64_MAX) &&
             c.vocab_sizes[h] <= uint64_t(INT64_MAX) &&
             CheckedAddI64(int64_t(c.offsets[h]), int64_t(c.vocab_sizes[h]),
                           &end_row) &&
             end_row <= ple_table_.rows;
      }
    }
    if (!ok) return InitStatus::kShapeMismatch;
  }
  return InitStatus::kOk;
}

InitStatus Qwen4::AllocateTensors(Allocator& allocator) {
  backend::Backend& b = *backend_;
  const Qwen4Config& c = config_;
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
  const int64_t batch = max_batch_, wide = c.hc * c.dim;
  const int64_t q_width = c.heads * c.head_dim, kv = c.kv_heads * c.head_dim;
  const int64_t shexp_ff = layers_[0].gate_shexp.rows;
  res_ = tensor(batch, wide);
  xn_ = tensor(batch, wide);
  v_ = tensor(batch, c.low_rank + c.hc);
  lo_ = tensor(batch, c.low_rank);
  cw_ = tensor(batch, c.hc);
  gate_ = tensor(batch, wide);
  mixed_ = tensor(batch, c.dim);
  block_ = tensor(batch, c.dim);
  qkvz_ = tensor(batch, c.conv_channels() + c.inner);
  qkv_ = tensor(batch, c.conv_channels());
  conv_out_ = tensor(batch, c.conv_channels());
  z_ = tensor(batch, c.inner);
  ba_ = tensor(batch, 2 * c.v_heads);
  alpha_ = tensor(batch, c.v_heads);
  beta_ = tensor(batch, c.v_heads);
  delta_out_ = tensor(batch, c.inner);
  q_gate_ = tensor(batch, 2 * q_width);
  q_ = tensor(batch, q_width);
  k_ = tensor(batch, kv);
  vv_ = tensor(batch, kv);
  attention_ = tensor(batch, q_width);
  index_q_raw_ = tensor(batch, c.index_heads * c.index_dim);
  index_q_ = tensor(batch, c.index_heads * c.index_dim);
  shexp_hidden_ = tensor(batch, shexp_ff);
  shexp_gate_ = tensor(batch, 1);
  if (c.ple_layer >= 0) {
    ple_emb_ = tensor(batch, c.ple_heads() * c.ple_dim);
    ple_key_ = tensor(batch, wide);
    ple_value_ = tensor(batch, c.dim);
    ple_gated_ = tensor(batch, wide);
  }
  head_res_ = tensor(1, wide);
  head_v_ = tensor(1, c.low_rank);
  logits_ = tensor(1, output_.rows);
  rope_ = tensor(max_context_, c.rope_dims);
  uint64_t attention_layers = 0;
  for (const Layer& l : layers_) attention_layers += l.recurrent ? 0 : 1;
  kv_caches_ = AllocateSpan<Tensor>(allocator, 3 * attention_layers);
  if (attention_layers > 0 && kv_caches_.empty())
    return InitStatus::kOutOfMemory;
  uint64_t next_cache = 0;
  int64_t largest_state = 0;
  for (Layer& l : layers_) {
    if (l.recurrent) {
      l.conv_state = tensor(c.conv_kernel - 1, c.conv_channels());
      l.state = b.AllocateState(c.v_heads, c.state * c.state);
      ok = ok && l.state.valid();
      largest_state = Max(largest_state, Max(l.conv_state.size(), l.state.size()));
    } else {
      l.keys = kv_cache(max_context_, kv);
      l.values = kv_cache(max_context_, kv);
      kv_caches_[next_cache++] = l.keys;
      kv_caches_[next_cache++] = l.values;
      if (l.ratio > 0) {
        l.index_raw = tensor(max_context_, c.index_dim);
        l.pooled = tensor(max_context_ / l.ratio + 1, c.index_dim);
        kv_caches_[next_cache++] = l.index_raw;
      }
    }
    if (l.ple) {
      l.ple_state = tensor((c.ple_conv - 1) * c.ngram, wide);
      largest_state = Max(largest_state, l.ple_state.size());
    }
  }
  kv_caches_ = kv_caches_.Sub(0, next_cache);
  logits_host_ = AllocateSpan<float>(allocator, uint64_t(output_.rows));
  zeros_ = AllocateSpan<float>(allocator, uint64_t(largest_state));
  embed_tokens_ = AllocateSpan<int32_t>(allocator, uint64_t(batch * c.hc));
  const Span<float> table =
      AllocateSpan<float>(allocator, uint64_t(max_context_ * c.rope_dims));
  if (c.ple_layer >= 0) {
    ple_host_ = AllocateSpan<float>(
        allocator, uint64_t(batch * c.ple_heads() * c.ple_dim));
    ple_rows_ = AllocateSpan<int64_t>(allocator, uint64_t(c.ple_heads()));
    ple_window_ =
        AllocateSpan<int32_t>(allocator, uint64_t(batch + kMaxPleNgram));
  }
  if (!ok || logits_host_.empty() || zeros_.empty() || embed_tokens_.empty() ||
      table.empty() ||
      (c.ple_layer >= 0 &&
       (ple_host_.empty() || ple_rows_.empty() || ple_window_.empty())))
    return InitStatus::kOutOfMemory;
  FillRopeTable(c.rope_base, c.rope_dims, table);
  b.Upload(rope_, table);
  return InitStatus::kOk;
}

template <class Fn>
bool Qwen4::VisitStateTensors(Fn&& fn) const {
  for (const Layer& l : layers_) {
    if (l.recurrent && (!fn(l.conv_state) || !fn(l.state))) return false;
    if (l.ple && !fn(l.ple_state)) return false;
  }
  return true;
}

void Qwen4::ResetStates() {
  VisitStateTensors([&](Tensor t) {
    backend_->Upload(t, zeros_.Sub(0, uint64_t(t.size())));
    return true;
  });
  ple_history_size_ = 0;
}

// Snapshots end with the PLE token history: kMaxPleNgram int32 slots and its
// size (int32), so a restored prefix hashes its next tokens as before.
constexpr uint64_t kHistoryBytes = (kMaxPleNgram + 1) * sizeof(int32_t);

int64_t Qwen4::StateBytes() const {
  int64_t total = int64_t(kHistoryBytes);
  VisitStateTensors([&](Tensor t) {
    total += backend_->TensorBytes(t);
    return true;
  });
  return total;
}

bool Qwen4::SaveState(Span<uint8_t> dst) {
  uint64_t off = 0;
  const bool ok = VisitStateTensors([&](Tensor t) {
    const uint64_t bytes = uint64_t(backend_->TensorBytes(t));
    if (off + bytes > dst.size || !backend_->ReadBytes(t, dst.Sub(off, bytes)))
      return false;
    off += bytes;
    return true;
  });
  if (!ok || off + kHistoryBytes != dst.size) return false;
  for (int64_t i = 0; i < kMaxPleNgram; ++i) {
    StoreLe<uint32_t>(dst.data + off + uint64_t(i) * 4u,
                      uint32_t(ple_history_[i]));
  }
  StoreLe<uint32_t>(dst.data + off + uint64_t(kMaxPleNgram) * 4u,
                    uint32_t(ple_history_size_));
  return true;
}

bool Qwen4::RestoreState(Span<const uint8_t> src, int32_t position) {
  if (position < 0 || position > max_context_) return false;
  uint64_t off = 0;
  const bool ok = VisitStateTensors([&](Tensor t) {
    const uint64_t bytes = uint64_t(backend_->TensorBytes(t));
    if (off + bytes > src.size ||
        !backend_->UploadBytes(t, src.Sub(off, bytes)))
      return false;
    off += bytes;
    return true;
  });
  if (!ok || off + kHistoryBytes != src.size) return false;
  for (int64_t i = 0; i < kMaxPleNgram; ++i) {
    ple_history_[i] =
        int32_t(LoadLe<uint32_t>(src.data + off + uint64_t(i) * 4u));
  }
  ple_history_size_ = int32_t(
      LoadLe<uint32_t>(src.data + off + uint64_t(kMaxPleNgram) * 4u));
  if (ple_history_size_ < 0 || ple_history_size_ > kMaxPleNgram) return false;
  next_position_ = position;
  return true;
}

int64_t Qwen4::KvRowBytes() const { return KvRowBytesOf(*backend_, kv_caches_); }

bool Qwen4::SaveKvRows(int64_t first, int64_t count, Span<uint8_t> dst) {
  return SaveKvRowsOf(*backend_, kv_caches_, first, count, dst);
}

bool Qwen4::SliceKvRows(Span<const uint8_t> src, int64_t src_count,
                        int64_t first, int64_t count, Span<uint8_t> dst) const {
  return SliceKvRowsOf(*backend_, kv_caches_, src, src_count, first, count,
                       dst);
}

bool Qwen4::RestoreKvRows(int64_t first, int64_t count,
                          Span<const uint8_t> src) {
  if (!RestoreKvRowsOf(*backend_, kv_caches_, first, count, src)) return false;
  // Block keys are not saved: they are a function of the raw indexer keys,
  // so the blocks the restored rows complete are pooled again.
  for (const Layer& l : layers_) {
    if (l.recurrent || l.ratio == 0) continue;
    const int64_t first_block = first / l.ratio;
    const int64_t blocks = (first + count) / l.ratio - first_block;
    if (blocks > 0) {
      backend_->IndexerPool(l.index_raw, first_block, blocks, l.ratio,
                            NormOf(l.index_k_norm), config_.rope_dims, rope_,
                            l.pooled);
    }
  }
  return true;
}

void Qwen4::Mix(const Mixer& m, Tensor source, int64_t n) {
  backend::Backend& b = *backend_;
  const int64_t hc = config_.hc;
  b.HcNorm(source, n, hc, NormOf(m.norm), xn_);
  const Tensor v = m.inject ? v_ : head_v_;
  b.Linear(m.down, {xn_}, n, Norm::None(), Output::kOverwrite, {v});
  b.HcLowRank(v, n, hc, lo_, m.inject ? cw_ : Tensor{});
  b.Linear(m.up, {lo_}, n, Norm::None(), Output::kOverwrite, {gate_});
  b.HcMixMean(xn_, gate_, n, hc, mixed_);
}

void Qwen4::Ple(const Layer& l, Span<const int32_t> tokens, int64_t n) {
  backend::Backend& b = *backend_;
  const Qwen4Config& c = config_;
  const int64_t heads = c.ple_heads(), width = heads * c.ple_dim;
  // The hash window: the saved history, then this chunk's tokens.
  int64_t size = 0;
  for (int32_t i = 0; i < ple_history_size_; ++i)
    ple_window_[uint64_t(size++)] = ple_history_[i];
  for (int64_t r = 0; r < n; ++r) ple_window_[uint64_t(size++)] = tokens[uint64_t(r)];
  const int64_t base = ple_history_size_;
  if (!backend_->IsDryRun()) {
    const int64_t row_bytes = quants::RowBytes(ple_table_.type, ple_table_.cols);
    for (int64_t r = 0; r < n; ++r) {
      PleRows(c, ple_window_.Sub(0, uint64_t(base + r + 1)), ple_rows_);
      for (int64_t h = 0; h < heads; ++h) {
        const int64_t row = ple_rows_[uint64_t(h)];
        quants::Dequantize(
            ple_table_.type,
            ple_table_.bytes.Sub(uint64_t(row * row_bytes),
                                 uint64_t(row_bytes)),
            ple_host_.Sub(uint64_t(r * width + h * c.ple_dim),
                          uint64_t(c.ple_dim)));
      }
    }
  }
  // Keep the last ngram - 1 tokens for the next chunk.
  const int64_t keep = Min(size, c.ngram - 1);
  for (int64_t i = 0; i < keep; ++i)
    ple_history_[i] = ple_window_[uint64_t(size - keep + i)];
  ple_history_size_ = int32_t(keep);
  b.UploadRows(ple_emb_, 0, ple_host_.Sub(0, uint64_t(n * width)));
  const Weight weights[] = {l.ple_key, l.ple_value};
  const backend::Rows outputs[] = {{ple_key_}, {ple_value_}};
  b.LinearMany(SpanOf(weights), {ple_emb_}, n, Norm::None(), SpanOf(outputs));
  b.HcNorm(ple_key_, n, c.hc, NormOf(l.ple_norm_key), xn_);
  b.HcNorm(res_, n, c.hc, NormOf(l.ple_norm_query), gate_);
  b.PleGate(xn_, gate_, ple_value_, n, c.hc, ple_gated_);
  b.HcNorm(ple_gated_, n, c.hc, NormOf(l.ple_norm_conv), xn_);
  b.DilatedConvSiluAdd(xn_, n, l.ple_conv, c.ngram, l.ple_state, ple_gated_,
                       res_);
}

void Qwen4::DeltaNet(const Layer& l, int64_t n) {
  backend::Backend& b = *backend_;
  const Qwen4Config& c = config_;
  const Weight weights[] = {l.qkv_gate, l.beta_alpha};
  const backend::Rows outputs[] = {{qkvz_}, {ba_}};
  b.LinearMany(SpanOf(weights), {mixed_}, n, Norm::None(), SpanOf(outputs));
  // attn_qkv_gate rows: q | k | v, then z; ssm_beta_alpha: beta, then alpha.
  b.CopyColumns(qkvz_, n, 0, qkv_);
  b.CopyColumns(qkvz_, n, c.conv_channels(), z_);
  b.CopyColumns(ba_, n, 0, beta_);
  b.CopyColumns(ba_, n, c.v_heads, alpha_);
  b.CausalConvSilu(qkv_, n, l.conv, l.conv_state, conv_out_);
  const backend::DeltaNetShape shape{c.k_heads, c.v_heads, c.state, c.state,
                                     float(c.eps)};
  b.GatedDeltaNet(conv_out_, alpha_, beta_, n, l.dt_bias, l.decay, shape,
                  l.state, delta_out_);
  b.SigmoidGatedRmsNorm(delta_out_, n, NormOf(l.ssm_norm), c.state, z_);
  b.Linear(l.ssm_out, {delta_out_}, n, Norm::None(), Output::kOverwrite,
           {block_});
}

void Qwen4::Qsa(const Layer& l, int64_t n, int32_t first_position) {
  backend::Backend& b = *backend_;
  const Qwen4Config& c = config_;
  const int64_t d = c.head_dim;
  if (l.ratio > 0) {
    const Weight weights[] = {l.q, l.k, l.v, l.index_k, l.index_q};
    const backend::Rows outputs[] = {
        {q_gate_}, {k_}, {vv_}, {l.index_raw, first_position}, {index_q_raw_}};
    b.LinearMany(SpanOf(weights), {mixed_}, n, Norm::None(), SpanOf(outputs));
    const int64_t first_block = first_position / l.ratio;
    const int64_t blocks = (first_position + n) / l.ratio - first_block;
    if (blocks > 0) {
      b.IndexerPool(l.index_raw, first_block, blocks, l.ratio,
                    NormOf(l.index_k_norm), c.rope_dims, rope_, l.pooled);
    }
    b.HeadNormRope({index_q_raw_, 0, c.index_dim}, n, NormOf(l.index_q_norm),
                   c.index_dim, c.rope_dims, rope_, first_position, {index_q_});
  } else {
    const Weight weights[] = {l.q, l.k, l.v};
    const backend::Rows outputs[] = {{q_gate_}, {k_}, {vv_}};
    b.LinearMany(SpanOf(weights), {mixed_}, n, Norm::None(), SpanOf(outputs));
  }
  // attn_q rows hold [q | gate] per head (ARCHITECTURE 2.1).
  b.HeadNormRopeQKV({q_gate_, 0, 2 * d}, NormOf(l.q_norm), {q_}, {k_, 0, d},
                    NormOf(l.k_norm), {l.keys, first_position}, vv_,
                    {l.values, first_position}, n, d, c.rope_dims, rope_,
                    first_position);
  const backend::AttentionShape shape{c.heads, c.kv_heads, d,
                                      float(1.0 / Sqrt(double(d)))};
  if (l.ratio > 0) {
    const backend::QsaShape qsa{c.index_heads, c.index_dim, l.ratio,
                                c.index_top_k / l.ratio};
    b.QsaAttention(q_, n, l.keys, l.values, shape, first_position, index_q_,
                   l.pooled, qsa, attention_);
  } else {
    b.Attention(q_, n, l.keys, l.values, shape, first_position, attention_);
  }
  b.SigmoidGate(attention_, n, {q_gate_, d, 2 * d}, d);
  b.Linear(l.out, {attention_}, n, Norm::None(), Output::kOverwrite, {block_});
}

DebugTopology Qwen4::DescribeTopology() const {
  const Qwen4Config& c = config_;
  DebugTopology topo{};
  topo.SetArch("qwen4exp"_str);
  topo.dim = int32_t(c.dim);
  topo.n_loops = 1;
  topo.experts = int32_t(c.experts);
  topo.used = int32_t(c.used);
  const int32_t count = int32_t(layers_.size) < kMaxDebugLayers
                            ? int32_t(layers_.size)
                            : kMaxDebugLayers;
  topo.layer_count = count;
  for (int32_t i = 0; i < count; ++i) {
    DebugLayerInfo info{};
    info.layer = i;
    info.region = DebugRegion::kPrologue;
    info.AddSub(layers_[uint64_t(i)].recurrent ? DebugSubOp::kGdp
                                               : DebugSubOp::kAttn);
    info.AddSub(DebugSubOp::kFfn);
    info.moe = (c.experts > 0);
    topo.layers[i] = info;
  }
  return topo;
}

void Qwen4::Moe(const Layer& l, int32_t layer, int64_t n,
                backend::MoeDebugHook* hook) {
  backend::Backend& b = *backend_;
  if (hook != nullptr) {
    b.SetMoeDebugHook(hook);
    b.MoeSoftmaxFfn(mixed_, n, l.router, l.gate_exps, l.up_exps, l.down_exps,
                    config_.used, Output::kOverwrite, {block_});
    b.SetMoeDebugHook(nullptr);
    if (probe_ != nullptr && hook->out_count != nullptr &&
        *hook->out_count > 0) {
      probe_->AccumulateSaliency(
          layer, hook->out_ids.Sub(0, uint64_t(*hook->out_count)),
          hook->out_weights.Sub(0, uint64_t(*hook->out_count)));
    }
  } else {
    b.MoeSoftmaxFfn(mixed_, n, l.router, l.gate_exps, l.up_exps, l.down_exps,
                    config_.used, Output::kOverwrite, {block_});
  }
  // Shared expert: sigmoid(gate . h) scales its hidden values, so the down
  // projection adds the gated result (the gate is one scalar per token).
  b.GateUp(l.gate_shexp, l.up_shexp, mixed_, n, Norm::None(), shexp_hidden_);
  b.Linear(l.shexp_gate, {mixed_}, n, Norm::None(), Output::kOverwrite,
           {shexp_gate_});
  b.ScaleRowsBySigmoid(shexp_hidden_, n, shexp_gate_);
  b.Linear(l.down_shexp, {shexp_hidden_}, n, Norm::None(), Output::kAdd,
           {block_});
}

void Qwen4::Chunk(Span<const int32_t> tokens, int32_t first_position) {
  backend::Backend& b = *backend_;
  const Qwen4Config& c = config_;
  const int64_t n = int64_t(tokens.size);
  const int32_t row = int32_t(n - 1);
  // The residual starts as hc copies of the embedding: embed each token hc
  // times into res_ seen as n * hc rows of dim.
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t s = 0; s < c.hc; ++s)
      embed_tokens_[uint64_t(r * c.hc + s)] = tokens[uint64_t(r)];
  }
  b.Embed(embed_, embed_tokens_.Sub(0, uint64_t(n * c.hc)),
          backend::Reshape(res_, max_batch_ * c.hc, c.dim));
  for (uint64_t li = 0; li < layers_.size; ++li) {
    const Layer& l = layers_[li];
    const int32_t layer = int32_t(li);
    if (probe_ != nullptr && probe_last_chunk_ &&
        probe_->HasActiveWatch(0, layer, DebugSubOp::kAll)) {
      b.CopyRowRange({res_, row}, 1, {head_res_, 0});
      Mix(head_mix_, head_res_, 1);
      probe_->CaptureBefore(b, mixed_, 0, 0, layer);
    }
    if (l.ple) Ple(l, tokens, n);
    Mix(l.attn_mix, res_, n);
    const DebugSubOp main_sub =
        l.recurrent ? DebugSubOp::kGdp : DebugSubOp::kAttn;
    const float sub_alpha =
        probe_ != nullptr ? probe_->ScaleOf(0, layer, main_sub) : 1.0f;
    if (sub_alpha != 0.0f) {
      if (l.recurrent) {
        DeltaNet(l, n);
      } else {
        Qsa(l, n, first_position);
      }
      if (sub_alpha != 1.0f) b.Scale(block_, 0, n * c.dim, sub_alpha);
      b.HcCombine(res_, block_, cw_, n, c.hc);
    }

    int32_t expert_ids[kMaxTopExperts] = {};
    float expert_weights[kMaxTopExperts] = {};
    int32_t expert_count = 0;
    const float ffn_alpha =
        probe_ != nullptr ? probe_->ScaleOf(0, layer, DebugSubOp::kFfn) : 1.0f;
    if (ffn_alpha != 0.0f) {
      Mix(l.ffn_mix, res_, n);
      if (probe_ != nullptr) {
        const bool capture = probe_->NeedsExperts(0, layer);
        const Span<const uint32_t> mask = probe_->ExpertMaskWords(layer);
        backend::MoeDebugHook hook{};
        hook.mask = mask;
        if (capture) {
          hook.out_ids = {expert_ids, uint64_t(kMaxTopExperts)};
          hook.out_weights = {expert_weights, uint64_t(kMaxTopExperts)};
          hook.out_count = &expert_count;
        }
        Moe(l, layer, n, (!mask.empty() || capture) ? &hook : nullptr);
      } else {
        Moe(l, layer, n, nullptr);
      }
      if (ffn_alpha != 1.0f) b.Scale(block_, 0, n * c.dim, ffn_alpha);
      b.HcCombine(res_, block_, cw_, n, c.hc);
    }

    if (probe_ != nullptr && probe_last_chunk_ &&
        probe_->HasActiveWatch(0, layer, DebugSubOp::kAll)) {
      b.CopyRowRange({res_, row}, 1, {head_res_, 0});
      Mix(head_mix_, head_res_, 1);
      bool has_lens = false;
      if (probe_->NeedsLens(0, layer, DebugSubOp::kAll) &&
          probe_->lens_logits.size >= uint64_t(output_.rows)) {
        b.Linear(output_, {mixed_}, 1, Norm::None(), Output::kOverwrite,
                 {logits_});
        b.Read(logits_, 0, probe_->lens_logits.Sub(0, uint64_t(output_.rows)));
        has_lens = true;
      }
      probe_->RecordAfter(
          b, mixed_, 0, 0, layer, DebugSubOp::kAll,
          {expert_ids, uint64_t(expert_count)},
          {expert_weights, uint64_t(expert_count)}, has_lens,
          has_lens ? probe_->lens_logits.Sub(0, uint64_t(output_.rows))
                   : Span<const float>{});
    }
  }
  last_row_ = row;
}

bool Qwen4::ValidStart(int64_t n, int32_t first_position) const {
  return n > 0 && first_position >= 0 &&
         (first_position == 0 || first_position == next_position_) &&
         int64_t(first_position) + n <= max_context_;
}

int32_t Qwen4::HeadRow(int32_t row) {
  backend::Backend& b = *backend_;
  b.CopyRowRange({res_, row}, 1, {head_res_, 0});
  Mix(head_mix_, head_res_, 1);
  b.Linear(output_, {mixed_}, 1, Norm::None(), Output::kOverwrite, {logits_});
  return b.Argmax(logits_, 0);
}

int32_t Qwen4::Head() { return HeadRow(last_row_); }

bool Qwen4::ForwardGreedyAll(Span<const int32_t> tokens, int32_t first_position,
                             Span<int32_t> out_tokens) {
  if (tokens.empty() || out_tokens.size != tokens.size ||
      tokens.size > uint64_t(max_batch_) ||
      !ValidStart(int64_t(tokens.size), first_position)) {
    return false;
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= embed_.rows) return false;
  }
  if (first_position == 0) ResetStates();
  Chunk(tokens, first_position);
  next_position_ = first_position + int32_t(tokens.size);
  for (uint64_t r = 0; r < tokens.size; ++r) {
    out_tokens[r] = HeadRow(int32_t(r));
  }
  return true;
}

bool Qwen4::ForwardNoHead(Span<const int32_t> tokens, int32_t first_position) {
  if (!ValidStart(int64_t(tokens.size), first_position)) return false;
  for (const int32_t token : tokens) {
    if (token < 0 || token >= embed_.rows) return false;
  }
  if (first_position == 0) ResetStates();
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

int32_t Qwen4::Forward(Span<const int32_t> tokens, int32_t first_position) {
  if (!ValidStart(int64_t(tokens.size), first_position)) return kInvalidInput;
  for (const int32_t token : tokens) {
    if (token < 0 || token >= embed_.rows) return kInvalidInput;
  }
  if (first_position == 0) ResetStates();
  if (probe_ != nullptr) probe_->BeginStep();
  for (uint64_t done = 0; done < tokens.size;) {
    const uint64_t left = tokens.size - done;
    const uint64_t count = left < uint64_t(max_batch_) ? left : uint64_t(max_batch_);
    probe_last_chunk_ = (done + count == tokens.size);
    Chunk(tokens.Sub(done, count), first_position + int32_t(done));
    done += count;
  }
  probe_last_chunk_ = false;
  next_position_ = first_position + int32_t(tokens.size);
  return Head();
}

Span<const float> Qwen4::Logits() {
  backend_->Read(logits_, 0, logits_host_);
  return logits_host_;
}

}  // namespace odana::models
