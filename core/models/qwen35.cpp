// Qwen3.5 hybrid decoder graph (see qwen35.h).

#include "models/qwen35.h"

#include "base/math.h"
#include "models/gguf_lookup.h"
#include "models/kv_rows.h"
#include "models/rope_table.h"

namespace odana::models {
namespace {

using backend::Heads;
using backend::Norm;
using backend::Output;
using backend::Tensor;
using backend::Weight;

/// llama.cpp's default when qwen35.full_attention_interval is absent.
constexpr int64_t kDefaultFullAttentionInterval = 4;

/// A span over a whole array (no standard library in WASM builds).
template <typename T, uint64_t N>
constexpr Span<const T> SpanOf(const T (&values)[N]) {
  return {values, N};
}

/// One row of the declarative key table (ARCHITECTURE 4.1): GGUF key, the
/// field it fills, and whether a file without it is rejected.
template <typename T>
struct KeySpec {
  Str key;
  T Qwen35Config::*field;
  bool required;
};

// Sources: llama.cpp src/models/qwen35.cpp load_arch_hparams and the real
// Qwen3.5-4B header (ARCHITECTURE 2.1).
constexpr KeySpec<int64_t> kIntKeys[] = {
    {"qwen35.block_count"_str, &Qwen35Config::layers, true},
    {"qwen35.nextn_predict_layers"_str, &Qwen35Config::nextn_layers, false},
    {"qwen35.embedding_length"_str, &Qwen35Config::dim, true},
    {"qwen35.feed_forward_length"_str, &Qwen35Config::ffn, true},
    {"qwen35.context_length"_str, &Qwen35Config::context, false},
    {"qwen35.attention.head_count"_str, &Qwen35Config::heads, true},
    {"qwen35.attention.head_count_kv"_str, &Qwen35Config::kv_heads, true},
    {"qwen35.attention.key_length"_str, &Qwen35Config::head_dim, true},
    {"qwen35.rope.dimension_count"_str, &Qwen35Config::rope_dims, false},
    {"qwen35.ssm.conv_kernel"_str, &Qwen35Config::conv_kernel, true},
    {"qwen35.ssm.state_size"_str, &Qwen35Config::state, true},
    {"qwen35.ssm.group_count"_str, &Qwen35Config::k_heads, true},
    {"qwen35.ssm.time_step_rank"_str, &Qwen35Config::v_heads, true},
    {"qwen35.ssm.inner_size"_str, &Qwen35Config::inner, true},
    {"qwen35.full_attention_interval"_str,
     &Qwen35Config::full_attention_interval, false},
    {"qwen35.hadamard_block_size"_str, &Qwen35Config::hadamard_block_size,
     false},
};
constexpr KeySpec<double> kFloatKeys[] = {
    {"qwen35.rope.freq_base"_str, &Qwen35Config::rope_base, true},
    {"qwen35.attention.layer_norm_rms_epsilon"_str, &Qwen35Config::eps, true},
};

/// The override type a field of type T accepts (llama.cpp checks types too).
template <typename T>
constexpr OverrideType kOverrideTypeOf =
    __is_same(T, double) ? OverrideType::kFloat : OverrideType::kInt;

/// The override value as T; the caller checked the type.
template <typename T>
constexpr T OverrideValue(const KvOverride& o) {
  if constexpr (__is_same(T, double)) {
    return o.float_value;
  } else {
    return T(o.int_value);
  }
}

/// Whether table has a row for o's key with a matching type.
template <typename T, uint64_t N>
constexpr bool Accepts(const KeySpec<T> (&table)[N], const KvOverride& o) {
  for (const KeySpec<T>& spec : table) {
    if (SameText(spec.key, o.key)) return o.type == kOverrideTypeOf<T>;
  }
  return false;
}

static_assert([] {
  const auto make = [](Str key, OverrideType type) {
    KvOverride o;
    o.key = key;
    o.type = type;
    return o;
  };
  return Accepts(kIntKeys,
                 make("qwen35.block_count"_str, OverrideType::kInt)) &&
         !Accepts(kIntKeys,
                  make("qwen35.block_count"_str, OverrideType::kFloat)) &&
         Accepts(kFloatKeys,
                 make("qwen35.rope.freq_base"_str, OverrideType::kFloat)) &&
         !Accepts(kIntKeys, make("qwen35.no_such_key"_str, OverrideType::kInt));
}());

/// Fills each field of table from its override, else from file; false when
/// a required key is missing from both.
template <typename T, uint64_t N>
bool ReadKeys(const gguf::File& file, Span<const KvOverride> overrides,
              const KeySpec<T> (&table)[N], Qwen35Config* config) {
  for (const KeySpec<T>& spec : table) {
    double value = 0;
    if (const KvOverride* o = FindOverride(overrides, spec.key)) {
      config->*spec.field = OverrideValue<T>(*o);
    } else if (Number(file, spec.key, &value)) {
      config->*spec.field = T(value);
    } else if (spec.required) {
      return false;
    }
  }
  return true;
}

/// Sizes that must be positive and agree with each other.
constexpr bool Consistent(const Qwen35Config& c) {
  return c.layers > 0 && c.dim > 0 && c.ffn > 0 && c.heads > 0 &&
         c.kv_heads > 0 && c.heads % c.kv_heads == 0 && c.head_dim > 0 &&
         c.rope_dims > 0 && c.rope_dims % 2 == 0 && c.rope_dims <= c.head_dim &&
         c.conv_kernel > 1 && c.state > 0 && c.k_heads > 0 && c.v_heads > 0 &&
         c.v_heads % c.k_heads == 0 && c.inner == c.v_heads * c.state &&
         c.full_attention_interval > 0 && c.hadamard_block_size >= 0 &&
         c.rope_base > 0 && c.eps > 0;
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

const KvOverride* UnusableQwen35Override(Span<const KvOverride> overrides) {
  for (const KvOverride& o : overrides) {
    if (!Accepts(kIntKeys, o) && !Accepts(kFloatKeys, o)) return &o;
  }
  return nullptr;
}

InitStatus ReadQwen35Config(const gguf::File& file, Qwen35Config* config,
                            Span<const KvOverride> overrides) {
  *config = {};
  if (UnusableQwen35Override(overrides) != nullptr)
    return InitStatus::kMissingKey;
  if (!ReadKeys(file, overrides, kIntKeys, config) ||
      !ReadKeys(file, overrides, kFloatKeys, config))
    return InitStatus::kMissingKey;
  // MTP (NextN) blocks sit at the end of block_count; the trunk excludes them.
  if (config->nextn_layers < 0 || config->nextn_layers >= config->layers) {
    return InitStatus::kMissingKey;
  }
  config->layers -= config->nextn_layers;
  // Derived defaults, as in llama.cpp: full RoPE when no dimension count.
  if (config->rope_dims == 0) config->rope_dims = config->head_dim;
  if (config->full_attention_interval == 0)
    config->full_attention_interval = kDefaultFullAttentionInterval;
  for (uint64_t i = 0; i < 3; ++i) {  // optional: text-only files lack it
    double v = 0;
    if (ArrayNumber(file, "qwen35.rope.dimension_sections"_str, i, &v)) {
      config->sections[i] = int64_t(v);
    }
  }
  return Consistent(*config) ? InitStatus::kOk : InitStatus::kMissingKey;
}

InitStatus Qwen35::Init(const gguf::File& file, backend::Backend& backend,
                        Allocator& allocator, int32_t max_context,
                        int32_t max_batch, Span<const KvOverride> overrides,
                        bool enable_mtp) {
  backend_ = &backend;
  enable_mtp_ = enable_mtp;
  has_mtp_ = false;
  if (!backend.Supports(backend::Feature::kRecurrent))
    return InitStatus::kUnsupportedBackend;
  const InitStatus read = ReadQwen35Config(file, &config_, overrides);
  if (read != InitStatus::kOk) return read;
  if (max_context <= 0 || max_batch <= 0) return InitStatus::kMissingKey;
  // The KV cache never needs more positions than the model was trained for.
  max_context_ = config_.context > 0 && config_.context < int64_t(max_context)
                     ? int32_t(config_.context)
                     : max_context;
  max_batch_ = max_batch;
  layers_ = AllocateSpan<Layer>(allocator, uint64_t(config_.layers));
  if (layers_.empty()) return InitStatus::kOutOfMemory;
  InitStatus status = FindWeights(file);
  if (status == InitStatus::kOk) status = CheckShapes();
  if (status == InitStatus::kOk && enable_mtp_ && config_.nextn_layers >= 1) {
    has_mtp_ = FindMtpWeights(file);
  }
  if (status == InitStatus::kOk) status = AllocateTensors(allocator);
  return status;
}

bool Qwen35::FindMtpWeights(const gguf::File& file) {
  bool found = true;
  const LayerWeights weight{file, config_.layers, found};
  Layer& l = mtp_.block;
  l = {};
  l.full_attention = true;
  l.attn_norm = weight("attn_norm.weight"_str);
  l.q = weight("attn_q.weight"_str);
  l.k = weight("attn_k.weight"_str);
  l.v = weight("attn_v.weight"_str);
  l.q_norm = weight("attn_q_norm.weight"_str);
  l.k_norm = weight("attn_k_norm.weight"_str);
  l.out = weight("attn_output.weight"_str);
  l.ffn_norm = weight("post_attention_norm.weight"_str);
  l.gate = weight("ffn_gate.weight"_str);
  l.up = weight("ffn_up.weight"_str);
  l.down = weight("ffn_down.weight"_str);
  mtp_.eh_proj = weight("nextn.eh_proj.weight"_str);
  mtp_.enorm = weight("nextn.enorm.weight"_str);
  mtp_.hnorm = weight("nextn.hnorm.weight"_str);
  mtp_.shared_head_norm = weight("nextn.shared_head_norm.weight"_str);
  if (!found) return false;
  const Qwen35Config& c = config_;
  const int64_t q_width = c.heads * c.head_dim, kv = c.kv_heads * c.head_dim;
  return Is(l.q, 2 * q_width, c.dim) && Is(l.k, kv, c.dim) &&
         Is(l.v, kv, c.dim) && Is(l.out, c.dim, q_width) &&
         l.q_norm.cols == c.head_dim && l.k_norm.cols == c.head_dim &&
         Is(l.gate, c.ffn, c.dim) && Is(l.up, c.ffn, c.dim) &&
         Is(l.down, c.dim, c.ffn) && Is(mtp_.eh_proj, c.dim, 2 * c.dim) &&
         mtp_.enorm.cols == c.dim && mtp_.hnorm.cols == c.dim &&
         mtp_.shared_head_norm.cols == c.dim;
}

InitStatus Qwen35::FindWeights(const gguf::File& file) {
  bool found = true;
  embed_ = FindWeight(file, "token_embd.weight"_str, found);
  output_norm_ = FindWeight(file, "output_norm.weight"_str, found);
  output_ = HasWeight(file, "output.weight"_str)
                ? FindWeight(file, "output.weight"_str, found)
                : embed_;  // tied embeddings
  for (int64_t i = 0; i < int64_t(layers_.size); ++i) {
    const LayerWeights weight{file, i, found};
    Layer& l = layers_[uint64_t(i)];
    l.full_attention = config_.full_attention(i);
    l.attn_norm = weight("attn_norm.weight"_str);
    l.ffn_norm = weight("post_attention_norm.weight"_str);
    l.gate = weight("ffn_gate.weight"_str);
    l.up = weight("ffn_up.weight"_str);
    l.down = weight("ffn_down.weight"_str);
    if (l.full_attention) {
      l.q = weight("attn_q.weight"_str);
      l.k = weight("attn_k.weight"_str);
      l.v = weight("attn_v.weight"_str);
      l.q_norm = weight("attn_q_norm.weight"_str);
      l.k_norm = weight("attn_k_norm.weight"_str);
      l.out = weight("attn_output.weight"_str);
    } else {
      l.qkv = weight("attn_qkv.weight"_str);
      l.z = weight("attn_gate.weight"_str);
      l.alpha = weight("ssm_alpha.weight"_str);
      l.beta = weight("ssm_beta.weight"_str);
      l.conv = weight("ssm_conv1d.weight"_str);
      l.decay = weight("ssm_a"_str);
      l.dt_bias = weight("ssm_dt.bias"_str);
      l.ssm_norm = weight("ssm_norm.weight"_str);
      l.ssm_out = weight("ssm_out.weight"_str);
    }
  }
  return found ? InitStatus::kOk : InitStatus::kMissingTensor;
}

InitStatus Qwen35::CheckShapes() const {
  const Qwen35Config& c = config_;
  const int64_t q_width = c.heads * c.head_dim, kv = c.kv_heads * c.head_dim;
  for (const Layer& l : layers_) {
    const bool ok =
        l.full_attention
            ? Is(l.q, 2 * q_width, c.dim) && Is(l.k, kv, c.dim) &&
                  Is(l.v, kv, c.dim) && Is(l.out, c.dim, q_width) &&
                  l.q_norm.cols == c.head_dim && l.k_norm.cols == c.head_dim
            : Is(l.qkv, c.conv_channels(), c.dim) && Is(l.z, c.inner, c.dim) &&
                  Is(l.alpha, c.v_heads, c.dim) &&
                  Is(l.beta, c.v_heads, c.dim) &&
                  Is(l.conv, c.conv_channels(), c.conv_kernel) &&
                  l.decay.cols == c.v_heads && l.dt_bias.cols == c.v_heads &&
                  l.ssm_norm.cols == c.state && Is(l.ssm_out, c.dim, c.inner);
    if (!ok || !Is(l.gate, c.ffn, c.dim) || !Is(l.down, c.dim, c.ffn))
      return InitStatus::kShapeMismatch;
  }
  return embed_.cols == c.dim ? InitStatus::kOk : InitStatus::kShapeMismatch;
}

InitStatus Qwen35::AllocateTensors(Allocator& allocator) {
  backend::Backend& b = *backend_;
  const Qwen35Config& c = config_;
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
  const auto state_buf = [&](int64_t rows, int64_t cols) {
    const Tensor t = b.AllocateState(rows, cols);
    ok = ok && t.valid();
    return t;
  };
  const int64_t batch = max_batch_, q_width = c.heads * c.head_dim;
  x_ = tensor(batch, c.dim);
  ffn_hidden_ = tensor(batch, c.ffn);
  q_gate_ = tensor(batch, 2 * q_width);
  q_ = tensor(batch, q_width);
  k_ = tensor(batch, c.kv_heads * c.head_dim);
  v_ = tensor(batch, c.kv_heads * c.head_dim);
  attention_ = tensor(batch, q_width);
  qkv_ = tensor(batch, c.conv_channels());
  mixed_ = tensor(batch, c.conv_channels());
  z_ = tensor(batch, c.inner);
  alpha_ = tensor(batch, c.v_heads);
  beta_ = tensor(batch, c.v_heads);
  delta_out_ = tensor(batch, c.inner);
  logits_ = tensor(1, output_.rows);
  rope_ = tensor(max_context_, c.rope_dims);
  mrope_ = tensor(batch, c.rope_dims);
  uint64_t full_layers = 0;
  for (const Layer& l : layers_) full_layers += l.full_attention ? 1 : 0;
  kv_caches_ = AllocateSpan<Tensor>(allocator, 2 * full_layers);
  if (full_layers > 0 && kv_caches_.empty()) return InitStatus::kOutOfMemory;
  uint64_t next_cache = 0;
  for (Layer& l : layers_) {
    if (l.full_attention) {
      l.keys = kv_cache(max_context_, c.kv_heads * c.head_dim);
      l.values = kv_cache(max_context_, c.kv_heads * c.head_dim);
      kv_caches_[next_cache++] = l.keys;
      kv_caches_[next_cache++] = l.values;
    } else {
      l.conv_state = tensor(c.conv_kernel - 1, c.conv_channels());
      l.state = state_buf(c.v_heads, c.state * c.state);
    }
  }
  const int64_t conv_size = (c.conv_kernel - 1) * c.conv_channels();
  const int64_t state_size = c.v_heads * c.state * c.state;
  logits_host_ = AllocateSpan<float>(allocator, uint64_t(output_.rows));
  zeros_ = AllocateSpan<float>(
      allocator, uint64_t(conv_size > state_size ? conv_size : state_size));
  const Span<float> table =
      AllocateSpan<float>(allocator, uint64_t(max_context_ * c.rope_dims));
  mrope_host_ = AllocateSpan<float>(allocator, uint64_t(batch * c.rope_dims));
  embed_host_ = AllocateSpan<float>(allocator, uint64_t(batch * c.dim));
  if (has_mtp_) {
    mtp_.block.keys = kv_cache(max_context_, c.kv_heads * c.head_dim);
    mtp_.block.values = kv_cache(max_context_, c.kv_heads * c.head_dim);
    mtp_e_ = tensor(1, c.dim);
    mtp_h_ = tensor(1, c.dim);
    mtp_normed_ = tensor(1, c.dim);
    mtp_eh_ = tensor(1, 2 * c.dim);
    mtp_host_ = AllocateSpan<float>(allocator, uint64_t(2 * c.dim));
    if (mtp_host_.empty()) return InitStatus::kOutOfMemory;
  }
  if (!ok || logits_host_.empty() || zeros_.empty() || table.empty() ||
      mrope_host_.empty() || embed_host_.empty())
    return InitStatus::kOutOfMemory;
  FillRopeTable(c.rope_base, c.rope_dims, table);
  b.Upload(rope_, table);
  return InitStatus::kOk;
}

void Qwen35::ResetStates() {
  mtp_pos_ = 0;
  for (const Layer& l : layers_) {
    if (l.full_attention) continue;  // KV rows are overwritten by position
    backend_->Upload(l.conv_state,
                     zeros_.Sub(0, uint64_t(l.conv_state.size())));
    backend_->Upload(l.state, zeros_.Sub(0, uint64_t(l.state.size())));
  }
}

template <class Fn>
bool Qwen35::VisitStateTensors(Fn&& fn) const {
  for (const Layer& l : layers_) {
    if (l.full_attention) continue;
    if (!fn(l.conv_state) || !fn(l.state)) return false;
  }
  return true;
}

// Snapshots end with the text RoPE offset (ARCHITECTURE 4.8), so a prefix
// restored after an image resumes text at the right position.
constexpr uint64_t kOffsetBytes = sizeof(int64_t);

int64_t Qwen35::StateBytes() const {
  int64_t total = int64_t(kOffsetBytes);
  VisitStateTensors([&](backend::Tensor t) {
    total += backend_->TensorBytes(t);
    return true;
  });
  return total;
}

bool Qwen35::SaveState(Span<uint8_t> dst) {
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
  if (!ok || off + kOffsetBytes != dst.size) return false;
  const int64_t offset = rope_offset_;
  const auto* from = reinterpret_cast<const uint8_t*>(&offset);
  for (uint64_t i = 0; i < kOffsetBytes; ++i) dst[off + i] = from[i];
  return true;
}

int64_t Qwen35::KvRowBytes() const {
  return KvRowBytesOf(*backend_, kv_caches_);
}

bool Qwen35::SaveKvRows(int64_t first, int64_t count, Span<uint8_t> dst) {
  return SaveKvRowsOf(*backend_, kv_caches_, first, count, dst);
}

bool Qwen35::SliceKvRows(Span<const uint8_t> src, int64_t src_count,
                         int64_t first, int64_t count,
                         Span<uint8_t> dst) const {
  return SliceKvRowsOf(*backend_, kv_caches_, src, src_count, first, count,
                       dst);
}

bool Qwen35::RestoreKvRows(int64_t first, int64_t count,
                           Span<const uint8_t> src) {
  return RestoreKvRowsOf(*backend_, kv_caches_, first, count, src);
}

bool Qwen35::RestoreState(Span<const uint8_t> src, int32_t position) {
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
  if (!ok || off + kOffsetBytes != src.size) return false;
  int64_t offset = 0;
  auto* to = reinterpret_cast<uint8_t*>(&offset);
  for (uint64_t i = 0; i < kOffsetBytes; ++i) to[i] = src[off + i];
  if (offset > 0 || -offset > position) return false;
  rope_offset_ = int32_t(offset);
  next_position_ = position;
  return true;
}

void Qwen35::GatedAttention(const Layer& l, int64_t n, int32_t first_position,
                            backend::Tensor table, int32_t table_first) {
  backend::Backend& b = *backend_;
  const int64_t d = config_.head_dim;
  const Norm in = NormOf(l.attn_norm);
  const Weight weights[] = {l.q, l.k, l.v};
  const backend::Rows outputs[] = {{q_gate_}, {k_}, {v_}};
  b.LinearMany(SpanOf(weights), {x_}, n, in, SpanOf(outputs));
  // attn_q rows hold [q | gate] per head (ARCHITECTURE 2.1).
  // K and V enter the cache here, in the backend's cache format.
  b.HeadNormRopeQKV({q_gate_, 0, 2 * d}, NormOf(l.q_norm), {q_}, {k_, 0, d},
                    NormOf(l.k_norm), {l.keys, first_position}, v_,
                    {l.values, first_position}, n, d, config_.rope_dims, table,
                    table_first);
  const backend::AttentionShape shape{config_.heads, config_.kv_heads, d,
                                      float(1.0 / Sqrt(double(d)))};
  b.Attention(q_, n, l.keys, l.values, shape, first_position, attention_);
  b.SigmoidGate(attention_, n, {q_gate_, d, 2 * d}, d);
  if (config_.hadamard_block_size > 0 &&
      attention_.cols % config_.hadamard_block_size == 0) {
    b.HadamardTransform(attention_, n, config_.hadamard_block_size, nullptr,
                        attention_);
  }
  b.Linear(l.out, {attention_}, n, Norm::None(), Output::kAdd, {x_});
}

void Qwen35::DeltaNet(const Layer& l, int64_t n) {
  backend::Backend& b = *backend_;
  const Norm in = NormOf(l.attn_norm);
  const Weight weights[] = {l.qkv, l.z, l.alpha, l.beta};
  const backend::Rows outputs[] = {{qkv_}, {z_}, {alpha_}, {beta_}};
  b.LinearMany(SpanOf(weights), {x_}, n, in, SpanOf(outputs));
  b.CausalConvSilu(qkv_, n, l.conv, l.conv_state, mixed_);
  const backend::DeltaNetShape shape{config_.k_heads, config_.v_heads,
                                     config_.state, config_.state,
                                     float(config_.eps)};
  b.GatedDeltaNet(mixed_, alpha_, beta_, n, l.dt_bias, l.decay, shape, l.state,
                  delta_out_);
  b.GatedRmsNorm(delta_out_, n, NormOf(l.ssm_norm), config_.state, z_);
  if (config_.hadamard_block_size > 0 &&
      delta_out_.cols % config_.hadamard_block_size == 0) {
    b.HadamardTransform(delta_out_, n, config_.hadamard_block_size, nullptr,
                        delta_out_);
  }
  b.Linear(l.ssm_out, {delta_out_}, n, Norm::None(), Output::kAdd, {x_});
}

void Qwen35::FeedForward(const Layer& l, int64_t n) {
  backend::Backend& b = *backend_;
  b.GateUp(l.gate, l.up, x_, n, NormOf(l.ffn_norm), ffn_hidden_);
  if (config_.hadamard_block_size > 0 &&
      config_.ffn % config_.hadamard_block_size == 0) {
    b.HadamardTransform(ffn_hidden_, n, config_.hadamard_block_size, nullptr,
                        ffn_hidden_);
  }
  b.Linear(l.down, {ffn_hidden_}, n, Norm::None(), Output::kAdd, {x_});
}

void Qwen35::Chunk(Span<const int32_t> tokens, int32_t first_position) {
  backend_->Embed(embed_, tokens, x_);
  Layers(int64_t(tokens.size), first_position, rope_,
         first_position + rope_offset_);
}

void Qwen35::Layers(int64_t n, int32_t first_position, backend::Tensor table,
                    int32_t table_first) {
  for (const Layer& l : layers_) {
    if (l.full_attention) {
      GatedAttention(l, n, first_position, table, table_first);
    } else {
      DeltaNet(l, n);
    }
    FeedForward(l, n);
  }
  last_row_ = int32_t(n - 1);
  if (has_mtp_) {
    backend_->CopyRowRange({x_, last_row_}, 1, {mtp_h_, 0});
  }
}

bool Qwen35::ValidStart(int64_t n, int32_t first_position) const {
  return n > 0 && first_position >= 0 &&
         (first_position == 0 || first_position == next_position_) &&
         int64_t(first_position) + n <= max_context_;
}

int32_t Qwen35::HeadRow(int32_t row) {
  backend_->Linear(output_, {x_, row}, 1, NormOf(output_norm_),
                   Output::kOverwrite, {logits_});
  return backend_->Argmax(logits_, 0);
}

int32_t Qwen35::Head() { return HeadRow(last_row_); }

bool Qwen35::ForwardGreedyAll(Span<const int32_t> tokens,
                              int32_t first_position,
                              Span<int32_t> out_tokens) {
  if (tokens.empty() || out_tokens.size != tokens.size ||
      tokens.size > uint64_t(max_batch_) ||
      !ValidStart(int64_t(tokens.size), first_position)) {
    return false;
  }
  for (const int32_t token : tokens) {
    if (token < 0 || token >= embed_.rows) return false;
  }
  if (first_position == 0) {
    ResetStates();
    rope_offset_ = 0;
  }
  Chunk(tokens, first_position);
  next_position_ = first_position + int32_t(tokens.size);
  for (uint64_t r = 0; r < tokens.size; ++r) {
    out_tokens[r] = HeadRow(int32_t(r));
  }
  return true;
}

bool Qwen35::ForwardNoHead(Span<const int32_t> tokens, int32_t first_position) {
  if (!ValidStart(int64_t(tokens.size), first_position)) return false;
  for (const int32_t token : tokens) {
    if (token < 0 || token >= embed_.rows) return false;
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

int32_t Qwen35::MtpDraft(int32_t next_token, int32_t position) {
  if (!has_mtp_ || next_token < 0 || next_token >= embed_.rows ||
      position < 0 || position >= max_context_) {
    return kInvalidInput;
  }
  backend::Backend& b = *backend_;
  const uint64_t dim = uint64_t(config_.dim);
  // 1. Embed t_next -> mtp_e_, RMSNorm both: [enorm(e) | hnorm(h)] (enorm FIRST).
  b.Embed(embed_, {&next_token, 1}, mtp_e_);
  b.RmsNormRows(mtp_e_, 1, NormOf(mtp_.enorm), {mtp_normed_, 0});
  b.Read(mtp_normed_, 0, mtp_host_.Sub(0, dim));
  b.RmsNormRows(mtp_h_, 1, NormOf(mtp_.hnorm), {mtp_normed_, 0});
  b.Read(mtp_normed_, 0, mtp_host_.Sub(dim, dim));
  b.Upload(mtp_eh_, mtp_host_);
  // 2. eh_proj([enorm(e) | hnorm(h)]) -> x_[0].
  b.Linear(mtp_.eh_proj, {mtp_eh_}, 1, Norm::None(), Output::kOverwrite,
           {x_, 0});
  // 3. Full-attention + FFN MTP block: contiguous KV slot mtp_pos_ (avoids
  //    attending over zero-filled earlier rows), RoPE at real `position`.
  const int32_t kv_pos = mtp_pos_ < max_context_ ? mtp_pos_ : max_context_ - 1;
  GatedAttention(mtp_.block, 1, kv_pos, rope_, position + rope_offset_);
  FeedForward(mtp_.block, 1);
  mtp_pos_ = kv_pos + 1;
  // 4. Save updated hidden state for chained MTP drafts.
  b.CopyRowRange({x_, 0}, 1, {mtp_h_, 0});
  // 5. shared_head_norm -> shared output head -> argmax.
  b.Linear(output_, {mtp_h_}, 1, NormOf(mtp_.shared_head_norm),
           Output::kOverwrite, {logits_});
  return b.Argmax(logits_, 0);
}

void Qwen35::FillImageRope(Span<const int32_t> positions, int64_t n,
                           int64_t start) {
  // Interleaved M-RoPE (Qwen3-VL apply_interleaved_mrope): pair i uses h when
  // i % 3 == 1 and i < 3 sections[1], w when i % 3 == 2 and i < 3
  // sections[2], else t. Frequencies as FillRopeTable, so (p, p, p) gives
  // the text table's row p exactly.
  const Qwen35Config& c = config_;
  const int64_t dims = c.rope_dims, half = dims / 2;
  for (int64_t r = 0; r < n; ++r) {
    const int32_t* p = positions.data + 3 * r;
    for (int64_t i = 0; i < half; ++i) {
      int64_t axis = 0;
      if (i % 3 == 1 && i < 3 * c.sections[1]) axis = 1;
      if (i % 3 == 2 && i < 3 * c.sections[2]) axis = 2;
      const double frequency =
          Pow(c.rope_base, -2.0 * double(i) / double(dims));
      const double angle = double(start + p[axis]) * frequency;
      mrope_host_[uint64_t(r * dims + i)] = float(Cos(angle));
      mrope_host_[uint64_t(r * dims + half + i)] = float(Sin(angle));
    }
  }
}

int32_t Qwen35::Forward(Span<const int32_t> tokens, int32_t first_position) {
  if (!ValidStart(int64_t(tokens.size), first_position)) return kInvalidInput;
  for (const int32_t token : tokens) {
    if (token < 0 || token >= embed_.rows) return kInvalidInput;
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
  return Head();
}

int32_t Qwen35::ForwardEmbeddings(const EmbeddingInput& input,
                                  int32_t first_position) {
  const int64_t n = input.n, dim = config_.dim;
  if (!ValidStart(n, first_position) || input.rows.size != uint64_t(n * dim) ||
      input.positions.size != uint64_t(3 * n) || input.advance < 1 ||
      input.advance > n) {
    return kInvalidInput;
  }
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
    FillImageRope(input.positions.Sub(uint64_t(3 * done), uint64_t(3 * count)),
                  count, start);
    backend_->Upload(x_, embed_host_);
    backend_->Upload(mrope_, mrope_host_);
    Layers(count, first_position + int32_t(done), mrope_, 0);
    done += count;
  }
  next_position_ = first_position + int32_t(n);
  rope_offset_ += input.advance - int32_t(n);
  return Head();
}

Span<const float> Qwen35::Logits() {
  backend_->Read(logits_, 0, logits_host_);
  return logits_host_;
}

}  // namespace odana::models
