// NVIDIA Nemotron Labs Dory 2.0 looped hybrid decoder (see dory2.h).

#include "models/dory2.h"

#include "base/math.h"
#include "models/blocks/loop_control.h"
#include "models/kv_rows.h"

namespace odana::models {
namespace {

using backend::Norm;
using backend::Output;
using backend::Tensor;
using backend::Weight;

template <typename T, uint64_t N>
constexpr Span<const T> SpanOf(const T (&values)[N]) {
  return {values, N};
}

template <typename T>
struct KeySpec {
  Str key;
  T Dory2Config::*field;
  bool required;
};

constexpr KeySpec<int64_t> kIntKeys[] = {
    {"dory2.block_count"_str, &Dory2Config::block_count, true},
    {"dory2.context_length"_str, &Dory2Config::context, false},
    {"dory2.embedding_length"_str, &Dory2Config::dim, true},
    {"dory2.feed_forward_length"_str, &Dory2Config::ffn, true},
    {"dory2.attention.head_count"_str, &Dory2Config::heads, true},
    {"dory2.attention.head_count_kv"_str, &Dory2Config::kv_heads, true},
    {"dory2.attention.key_length"_str, &Dory2Config::head_dim, true},
    {"dory2.input_layer_count"_str, &Dory2Config::n_input, true},
    {"dory2.recurrent_layer_count"_str, &Dory2Config::n_recurrent, true},
    {"dory2.output_layer_count"_str, &Dory2Config::n_output, true},
    {"dory2.num_loops"_str, &Dory2Config::n_loops, true},
    {"dory2.loop_conditioning.max_loops"_str, &Dory2Config::max_loops, true},
    {"dory2.loop_conditioning.hidden_size"_str, &Dory2Config::n_cond, true},
    {"dory2.loop_adapter_rank"_str, &Dory2Config::adapter_rank, true},
    {"dory2.ssm.conv_kernel"_str, &Dory2Config::conv_kernel, true},
    {"dory2.ssm.inner_size"_str, &Dory2Config::inner, true},
    {"dory2.ssm.state_size"_str, &Dory2Config::state_size, true},
    {"dory2.ssm.time_step_rank"_str, &Dory2Config::v_heads, true},
    {"dory2.ssm.group_count"_str, &Dory2Config::k_heads, true},
    {"dory2.ssm.householder_count"_str, &Dory2Config::m, true},
};

constexpr KeySpec<double> kFloatKeys[] = {
    {"dory2.attention.layer_norm_rms_epsilon"_str, &Dory2Config::eps, true},
};

template <typename T>
constexpr OverrideType kOverrideTypeOf =
    __is_same(T, double) ? OverrideType::kFloat : OverrideType::kInt;

template <typename T>
constexpr T OverrideValue(const KvOverride& o) {
  if constexpr (__is_same(T, double)) {
    return o.float_value;
  } else {
    return T(o.int_value);
  }
}

template <typename T, uint64_t N>
constexpr bool Accepts(const KeySpec<T> (&table)[N], const KvOverride& o) {
  for (const KeySpec<T>& spec : table) {
    if (SameText(spec.key, o.key)) return o.type == kOverrideTypeOf<T>;
  }
  return false;
}

template <typename T, uint64_t N>
bool ReadKeys(const gguf::File& file, Span<const KvOverride> overrides,
              const KeySpec<T> (&table)[N], Dory2Config* config) {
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

bool BoolKv(const gguf::File& file, Str key, bool* out) {
  const gguf::Kv* kv = gguf::FindKey(file, key);
  if (kv == nullptr || kv->type != gguf::ValueType::kBool) return false;
  *out = file.bytes.data[kv->value_offset] != 0;
  return true;
}

bool StringKv(const gguf::File& file, Str key, Str* out) {
  const gguf::Kv* kv = gguf::FindKey(file, key);
  if (kv == nullptr || kv->type != gguf::ValueType::kString) return false;
  const uint64_t size = LoadLe<uint64_t>(file.bytes.data + kv->value_offset);
  *out = {reinterpret_cast<const char*>(file.bytes.data + kv->value_offset + 8),
          size};
  return true;
}

constexpr bool Is(const Weight& w, int64_t rows, int64_t cols) {
  return w.rows == rows && w.cols == cols;
}

struct LayerLookup {
  const gguf::File& file;
  int64_t layer;
  bool& found;

  Weight operator()(Str suffix) const {
    Name name;
    name.Add("blk."_str).Add(layer).Add("."_str).Add(suffix);
    return FindWeight(file, name.view(), found);
  }
};

constexpr bool ValidPattern(Str p) {
  for (uint64_t i = 0; i < p.size; ++i) {
    const char c = p.data[i];
    if (c != 'M' && c != '*' && c != '-') return false;
  }
  return true;
}

constexpr bool Consistent(const Dory2Config& c) {
  const int64_t n_phys = c.n_input + c.n_recurrent + c.n_output;
  return c.block_count > 0 && n_phys == c.block_count && c.n_recurrent > 0 &&
         c.n_output >= 0 && c.n_input >= 0 && c.n_loops > 0 &&
         c.max_loops > 0 && c.dim > 0 && c.ffn > 0 && c.heads > 0 &&
         c.kv_heads > 0 && c.heads % c.kv_heads == 0 && c.head_dim > 0 &&
         c.eps > 0 && c.n_cond > 0 && (c.n_cond % 2) == 0 &&
         c.n_cond <= c.dim && c.adapter_rank >= 0 && c.adapter_rank <= c.dim &&
         c.conv_kernel >= 2 && c.v_heads > 0 && c.k_heads > 0 &&
         c.v_heads % c.k_heads == 0 && c.inner > 0 &&
         c.inner % c.v_heads == 0 && c.state_size > 0 && c.m >= 1 &&
         c.m <= 16 && int64_t(c.pattern.size) == n_phys &&
         ValidPattern(c.pattern);
}

constexpr float kGdpL2Eps = 1e-6f;  // llama_model_dory2::graph::build_gdp

}  // namespace

const KvOverride* UnusableDory2Override(Span<const KvOverride> overrides) {
  for (const KvOverride& o : overrides) {
    if (!Accepts(kIntKeys, o) && !Accepts(kFloatKeys, o)) return &o;
  }
  return nullptr;
}

InitStatus ReadDory2Config(const gguf::File& file, Dory2Config* config,
                           Span<const KvOverride> overrides) {
  if (config == nullptr) return InitStatus::kMissingKey;
  if (UnusableDory2Override(overrides) != nullptr) {
    return InitStatus::kMissingKey;
  }
  Dory2Config c{};
  if (!ReadKeys(file, overrides, kIntKeys, &c) ||
      !ReadKeys(file, overrides, kFloatKeys, &c)) {
    return InitStatus::kMissingKey;
  }
  double val_len = 0;
  if (Number(file, "dory2.attention.value_length"_str, &val_len) &&
      int64_t(val_len) != c.head_dim) {
    return InitStatus::kShapeMismatch;
  }
  if (!BoolKv(file, "dory2.loop_input_mixing"_str, &c.input_mixing)) {
    return InitStatus::kMissingKey;
  }
  Str cache_mode{};
  if (!StringKv(file, "dory2.recurrent_kv_cache_mode"_str, &cache_mode)) {
    return InitStatus::kMissingKey;
  }
  if (SameText(cache_mode, "per_loop"_str)) {
    c.share_recurrent_kv = false;
  } else if (SameText(cache_mode, "last_loop"_str)) {
    c.share_recurrent_kv = true;
  } else {
    return InitStatus::kShapeMismatch;
  }
  if (!StringKv(file, "dory2.layer_pattern"_str, &c.pattern)) {
    return InitStatus::kMissingKey;
  }
  if (!Consistent(c)) return InitStatus::kShapeMismatch;
  *config = c;
  return InitStatus::kOk;
}

InitStatus Dory2::Init(const gguf::File& file, backend::Backend& backend,
                       Allocator& allocator, int32_t max_context,
                       int32_t max_batch, Span<const KvOverride> overrides) {
  if (max_context <= 0 || max_batch <= 0 || max_batch > max_context) {
    return InitStatus::kMissingKey;
  }
  if (!backend.Supports(backend::Feature::kRecurrent) ||
      !backend.Supports(backend::Feature::kVision) ||
      !backend.Supports(backend::Feature::kQwen4)) {
    return InitStatus::kUnsupportedBackend;
  }
  backend_ = &backend;
  max_context_ = max_context;
  max_batch_ = max_batch;
  next_position_ = 0;
  last_row_ = 0;

  if (const InitStatus s = ReadDory2Config(file, &config_, overrides);
      s != InitStatus::kOk) {
    return s;
  }
  if (const InitStatus s = FindWeights(file, allocator); s != InitStatus::kOk) {
    return s;
  }
  if (const InitStatus s = CheckShapes(); s != InitStatus::kOk) return s;
  if (const InitStatus s = AllocateTensors(allocator); s != InitStatus::kOk) {
    return s;
  }
  PrecomputeConditions(allocator);
  return InitStatus::kOk;
}

InitStatus Dory2::FindWeights(const gguf::File& file, Allocator& allocator) {
  const int64_t n_phys = config_.block_count;
  const int64_t n_virt = config_.n_virtual();
  pattern_buf_ = AllocateSpan<uint8_t>(allocator, uint64_t(n_phys));
  phys_ = AllocateSpan<PhysLayer>(allocator, uint64_t(n_phys));
  virt_ = AllocateSpan<VirtState>(allocator, uint64_t(n_virt));
  if (pattern_buf_.empty() || phys_.empty() || virt_.empty()) {
    return InitStatus::kOutOfMemory;
  }
  for (int64_t i = 0; i < n_phys; ++i) {
    pattern_buf_[uint64_t(i)] = uint8_t(config_.pattern.data[uint64_t(i)]);
  }

  bool ok = true;
  embed_ = FindWeight(file, "token_embd.weight"_str, ok);
  output_norm_ = FindWeight(file, "output_norm.weight"_str, ok);
  bool has_out = true;
  output_ = FindWeight(file, "output.weight"_str, has_out);
  if (!has_out) output_ = embed_;

  const auto load_lb = [&](Str prefix, int64_t p) -> LinearBias {
    LinearBias lb{};
    Name nw, nb;
    if (p >= 0) {
      nw.Add("blk."_str).Add(p).Add("."_str).Add(prefix).Add(".weight"_str);
      nb.Add("blk."_str).Add(p).Add("."_str).Add(prefix).Add(".bias"_str);
    } else {
      nw.Add(prefix).Add(".weight"_str);
      nb.Add(prefix).Add(".bias"_str);
    }
    lb.w = FindWeight(file, nw.view(), ok);
    lb.b = FindWeight(file, nb.view(), ok);
    return lb;
  };
  cond_up_ = load_lb("loop_cond_up"_str, -1);
  cond_down_ = load_lb("loop_cond_down"_str, -1);
  entry_gamma_ = load_lb("loop_entry_gamma"_str, -1);
  entry_beta_ = load_lb("loop_entry_beta"_str, -1);
  exit_gate_ = load_lb("loop_exit_gate"_str, -1);
  if (config_.input_mixing) input_mix_ = load_lb("loop_input_mix"_str, -1);
  state_update_ = load_lb("state_update"_str, -1);
  entry_norm_ = FindWeight(file, "loop_entry_norm.weight"_str, ok);
  state_alpha_ = FindWeight(file, "state_alpha.weight"_str, ok);

  for (int64_t p = 0; p < n_phys; ++p) {
    PhysLayer& l = phys_[uint64_t(p)];
    l = {};
    l.kind = char(pattern_buf_[uint64_t(p)]);
    LayerLookup find{file, p, ok};
    l.attn_norm = find("attn_norm.weight"_str);
    if (p >= config_.n_input) {
      l.has_cond = true;
      l.loop_gamma = load_lb("loop_gamma"_str, p);
      l.loop_beta = load_lb("loop_beta"_str, p);
      l.loop_gate = load_lb("loop_gate"_str, p);
      if (config_.adapter_rank > 0) {
        l.adapter_gate = load_lb("loop_adapter_gate"_str, p);
        l.adapter_up = find("loop_adapter_up.weight"_str);
        l.adapter_down = find("loop_adapter_down.weight"_str);
      }
    }
    if (l.kind == '-') {
      l.ffn_up = find("ffn_up.weight"_str);
      l.ffn_down = find("ffn_down.weight"_str);
    } else if (l.kind == '*') {
      l.wq = find("attn_q.weight"_str);
      l.wk = find("attn_k.weight"_str);
      l.wv = find("attn_v.weight"_str);
      l.wo = find("attn_output.weight"_str);
    } else {
      l.gdp_q = find("attn_q.weight"_str);
      l.gdp_k = find("attn_k.weight"_str);
      l.gdp_v = find("attn_v.weight"_str);
      l.gdp_z = find("attn_gate.weight"_str);
      l.ssm_alpha = find("ssm_alpha.weight"_str);
      l.ssm_beta = find("ssm_beta.weight"_str);
      l.ssm_a = find("ssm_a"_str);
      l.ssm_dt = find("ssm_dt.bias"_str);
      l.ssm_conv = find("ssm_conv1d.weight"_str);
      l.ssm_norm = find("ssm_norm.weight"_str);
      l.ssm_out = find("ssm_out.weight"_str);
    }
  }
  if (!ok) return InitStatus::kMissingTensor;

  // Build virtual layer map and conditioning slot indices.
  int32_t il = 0;
  int32_t slot = 0;
  for (int64_t i = 0; i < config_.n_input; ++i) {
    const int32_t owner = il;
    virt_[uint64_t(il)] = {int32_t(i), -1, owner, {}, {}, {}, {}};
    ++il;
  }
  for (int64_t k = 0; k < config_.n_loops; ++k) {
    for (int64_t i = 0; i < config_.n_recurrent; ++i) {
      const int32_t p = int32_t(config_.n_input + i);
      const bool rec_attn = pattern_buf_[uint64_t(p)] == '*';
      const int32_t owner =
          (rec_attn && config_.share_recurrent_kv)
              ? int32_t(config_.n_input + i)
              : il;
      virt_[uint64_t(il)] = {p, slot++, owner, {}, {}, {}, {}};
      ++il;
    }
  }
  for (int64_t i = 0; i < config_.n_output; ++i) {
    const int32_t p = int32_t(config_.n_input + config_.n_recurrent + i);
    const int32_t owner = il;
    virt_[uint64_t(il)] = {p, slot++, owner, {}, {}, {}, {}};
    ++il;
  }
  n_cond_slots_ = slot;
  return InitStatus::kOk;
}

InitStatus Dory2::CheckShapes() const {
  const int64_t d = config_.dim;
  const int64_t nc = config_.n_cond;
  const int64_t ar = config_.adapter_rank;
  const int64_t qd = config_.heads * config_.head_dim;
  const int64_t kvd = config_.kv_heads * config_.head_dim;
  const int64_t kd = config_.k_dim();
  const int64_t vd = config_.v_dim();
  const int64_t cd = config_.conv_channels();
  const int64_t m = config_.m;
  const int64_t hv = config_.v_heads;

  const auto lb_ok = [](const LinearBias& lb, int64_t rows, int64_t cols) {
    return Is(lb.w, rows, cols) && Is(lb.b, 1, rows);
  };
  if (embed_.rows <= 0 || embed_.cols != d || !Is(output_norm_, 1, d) ||
      output_.cols != d || output_.rows <= 0 ||
      !lb_ok(cond_up_, nc, 2 * nc) || !lb_ok(cond_down_, nc, nc) ||
      !lb_ok(entry_gamma_, d, nc) || !lb_ok(entry_beta_, d, nc) ||
      !lb_ok(exit_gate_, d, nc) ||
      (config_.input_mixing && !lb_ok(input_mix_, d, nc)) ||
      !lb_ok(state_update_, d, d) || !Is(entry_norm_, 1, d) ||
      !Is(state_alpha_, 1, d)) {
    return InitStatus::kShapeMismatch;
  }
  for (const PhysLayer& l : phys_) {
    if (!Is(l.attn_norm, 1, d)) return InitStatus::kShapeMismatch;
    if (l.has_cond) {
      if (!lb_ok(l.loop_gamma, d, nc) || !lb_ok(l.loop_beta, d, nc) ||
          !lb_ok(l.loop_gate, d, nc)) {
        return InitStatus::kShapeMismatch;
      }
      if (ar > 0 && (!lb_ok(l.adapter_gate, ar, nc) ||
                     !Is(l.adapter_down, ar, d) || !Is(l.adapter_up, d, ar))) {
        return InitStatus::kShapeMismatch;
      }
    }
    if (l.kind == '-') {
      if (!Is(l.ffn_up, config_.ffn, d) || !Is(l.ffn_down, d, config_.ffn)) {
        return InitStatus::kShapeMismatch;
      }
    } else if (l.kind == '*') {
      if (!Is(l.wq, qd, d) || !Is(l.wk, kvd, d) || !Is(l.wv, kvd, d) ||
          !Is(l.wo, d, qd)) {
        return InitStatus::kShapeMismatch;
      }
    } else {
      if (!Is(l.gdp_q, kd, d) || !Is(l.gdp_k, m * kd, d) ||
          !Is(l.gdp_v, m * vd, d) || !Is(l.gdp_z, vd, d) ||
          !Is(l.ssm_alpha, hv, d) || !Is(l.ssm_beta, m * hv, d) ||
          !Is(l.ssm_a, 1, hv) || !Is(l.ssm_dt, 1, hv) ||
          !Is(l.ssm_conv, cd, config_.conv_kernel) ||
          !Is(l.ssm_norm, 1, vd) || !Is(l.ssm_out, d, vd)) {
        return InitStatus::kShapeMismatch;
      }
    }
  }
  return InitStatus::kOk;
}

InitStatus Dory2::AllocateTensors(Allocator& allocator) {
  backend::Backend& b = *backend_;
  const int64_t mb = max_batch_;
  const int64_t d = config_.dim;
  const int64_t qd = config_.heads * config_.head_dim;
  const int64_t kvd = config_.kv_heads * config_.head_dim;
  const int64_t kd = config_.k_dim();
  const int64_t vd = config_.v_dim();
  const int64_t cd = config_.conv_channels();
  const int64_t m = config_.m;
  const int64_t hv = config_.v_heads;
  const int64_t nl = config_.n_loops;

  bool ok = true;
  const auto alloc = [&](int64_t rows, int64_t cols) {
    const Tensor t = b.Allocate(rows, cols);
    if (!t.valid()) ok = false;
    return t;
  };
  const auto alloc_kv = [&](int32_t layer, backend::KvRole role) {
    const backend::KvSlotSpec spec{layer, backend::KvKind::kFull, role, false};
    const Tensor t = b.AllocateKv(max_context_, kvd, spec);
    if (!t.valid()) ok = false;
    return t;
  };
  const auto alloc_state = [&](int64_t rows, int64_t cols) {
    const Tensor t = b.AllocateState(rows, cols);
    if (!t.valid()) ok = false;
    return t;
  };

  alpha_ = alloc(1, d);
  entry_gamma_tbl_ = alloc(nl, d);
  entry_beta_tbl_ = alloc(nl, d);
  if (config_.input_mixing) input_mix_tbl_ = alloc(nl, d);
  exit_gate_tbl_ = alloc(nl, d);
  layer_gamma_tbl_ = alloc(n_cond_slots_, d);
  layer_beta_tbl_ = alloc(n_cond_slots_, d);
  layer_gate_tbl_ = alloc(n_cond_slots_, d);
  if (config_.adapter_rank > 0) {
    adapter_gate_tbl_ = alloc(n_cond_slots_, config_.adapter_rank);
  }

  x_ = alloc(mb, d);
  residual_ = alloc(mb, d);
  input_h_ = alloc(mb, d);
  state_ = alloc(mb, d);
  loop_input_ = alloc(mb, d);
  tmp_ = alloc(mb, d);
  if (config_.adapter_rank > 0) adapter_h_ = alloc(mb, config_.adapter_rank);
  ffn_h_ = alloc(mb, config_.ffn);
  q_ = alloc(mb, qd);
  k_ = alloc(mb, kvd);
  v_ = alloc(mb, kvd);
  attn_out_ = alloc(mb, qd);
  gdp_q_ = alloc(mb, kd);
  gdp_k_ = alloc(mb, m * kd);
  gdp_v_ = alloc(mb, m * vd);
  gdp_z_ = alloc(mb, vd);
  gdp_alpha_ = alloc(mb, hv);
  gdp_beta_ = alloc(mb, m * hv);
  gdp_mixed_ = alloc(mb, cd);
  gdp_conv_ = alloc(mb, cd);
  gdn_qkv_ = alloc(m * mb, 2 * kd + vd);
  gdn_alpha_ = alloc(m * mb, hv);
  gdn_out_ = alloc(m * mb, vd);
  gdp_out_ = alloc(mb, vd);
  cond_in_ = alloc(1, 2 * config_.n_cond);
  cond_mid_ = alloc(1, config_.n_cond);
  cond_cur_ = alloc(nl, config_.n_cond);
  logits_ = alloc(1, output_.rows);
  logits_host_ = AllocateSpan<float>(allocator, uint64_t(output_.rows));
  if (logits_host_.empty()) ok = false;

  int32_t kv_slot = 0;
  for (int64_t il = 0; il < config_.n_virtual(); ++il) {
    VirtState& vs = virt_[uint64_t(il)];
    const char kind = phys_[uint64_t(vs.phys)].kind;
    if (kind == '*') {
      if (vs.cache_owner == il) {
        vs.keys = alloc_kv(kv_slot, backend::KvRole::kKey);
        vs.values = alloc_kv(kv_slot, backend::KvRole::kValue);
        ++kv_slot;
      } else {
        vs.keys = virt_[uint64_t(vs.cache_owner)].keys;
        vs.values = virt_[uint64_t(vs.cache_owner)].values;
      }
    } else if (kind == 'M') {
      vs.conv_state = alloc(config_.conv_kernel - 1, cd);
      vs.state = alloc_state(hv, config_.state_size * config_.sv());
    }
  }
  return ok ? InitStatus::kOk : InitStatus::kOutOfMemory;
}

void Dory2::LinearWithBias(const LinearBias& lb, Tensor x, int64_t n,
                           backend::Rows out) {
  backend_->Linear(lb.w, {x}, n, Norm::None(), Output::kOverwrite, out);
  backend_->AddBias(out, n, lb.b);
}

void Dory2::PrecomputeConditions(Allocator& allocator) {
  if (backend_->IsDryRun()) return;
  backend::Backend& b = *backend_;
  const int64_t d = config_.dim;
  const int64_t nc = config_.n_cond;
  const int64_t half = nc / 2;
  const int64_t nl = config_.n_loops;
  const int64_t ar = config_.adapter_rank;

  // alpha_ = softplus(state_alpha).
  const int32_t zero_tok[1] = {0};
  b.Embed(state_alpha_, SpanOf(zero_tok), alpha_);
  b.SoftplusInPlace(alpha_, 0, d);

  // Sinusoidal loop condition embeddings (llama_model_dory2::build_condition).
  const Span<float> in_buf = AllocateSpan<float>(allocator, uint64_t(2 * nc));
  if (in_buf.empty()) return;
  const float budget =
      float(nl < config_.max_loops ? nl : config_.max_loops) /
      float(config_.max_loops);
  for (int64_t k = 0; k < nl; ++k) {
    const float progress = float(k + 1) / float(nl);
    blocks::FillSinusoidalProgressBudget(double(progress), double(budget), half,
                                         in_buf);
    b.Upload(cond_in_, in_buf);
    LinearWithBias(cond_up_, cond_in_, 1, {cond_mid_, 0});
    b.SiluInPlace(cond_mid_, 0, nc);
    LinearWithBias(cond_down_, cond_mid_, 1, {cond_cur_, int32_t(k)});

    // Use CopyRowRange to slice single condition row k into cond_mid_.
    b.CopyRowRange({cond_cur_, int32_t(k)}, 1, {cond_mid_, 0});
    LinearWithBias(entry_gamma_, cond_mid_, 1, {entry_gamma_tbl_, int32_t(k)});
    b.AddScalar(entry_gamma_tbl_, k * d, d, 1.0f);
    LinearWithBias(entry_beta_, cond_mid_, 1, {entry_beta_tbl_, int32_t(k)});
    if (config_.input_mixing) {
      LinearWithBias(input_mix_, cond_mid_, 1, {input_mix_tbl_, int32_t(k)});
    }
    LinearWithBias(exit_gate_, cond_mid_, 1, {exit_gate_tbl_, int32_t(k)});
    if (k == 0) b.AddScalar(exit_gate_tbl_, k * d, d, 1.0f);
  }

  for (int64_t il = 0; il < config_.n_virtual(); ++il) {
    const VirtState& vs = virt_[uint64_t(il)];
    if (vs.cond_slot < 0) continue;
    const PhysLayer& p = phys_[uint64_t(vs.phys)];
    int64_t k = 0;
    if (il < config_.n_input + nl * config_.n_recurrent) {
      k = (il - config_.n_input) / config_.n_recurrent;
    } else {
      k = nl - 1;
    }
    b.CopyRowRange({cond_cur_, int32_t(k)}, 1, {cond_mid_, 0});
    const int32_t s = vs.cond_slot;
    LinearWithBias(p.loop_gamma, cond_mid_, 1, {layer_gamma_tbl_, s});
    b.AddScalar(layer_gamma_tbl_, int64_t(s) * d, d, 1.0f);
    LinearWithBias(p.loop_beta, cond_mid_, 1, {layer_beta_tbl_, s});
    LinearWithBias(p.loop_gate, cond_mid_, 1, {layer_gate_tbl_, s});
    b.AddScalar(layer_gate_tbl_, int64_t(s) * d, d, 1.0f);
    if (ar > 0) {
      LinearWithBias(p.adapter_gate, cond_mid_, 1, {adapter_gate_tbl_, s});
    }
  }
}

template <class Fn>
bool Dory2::VisitStateTensors(Fn&& fn) const {
  for (const VirtState& vs : virt_) {
    const char kind = phys_[uint64_t(vs.phys)].kind;
    if (kind == 'M') {
      if (!fn(vs.conv_state) || !fn(vs.state)) return false;
    }
  }
  return true;
}

void Dory2::ResetStates() {
  Span<uint8_t> dummy{};
  (void)dummy;
  // Zero conv_state and state tensors for every 'M' virtual layer.
  for (const VirtState& vs : virt_) {
    const char kind = phys_[uint64_t(vs.phys)].kind;
    if (kind == 'M') {
      backend_->Scale(vs.conv_state, 0, vs.conv_state.size(), 0.0f);
      backend_->Scale(vs.state, 0, vs.state.size(), 0.0f);
    }
  }
}

void Dory2::RunFfn(const PhysLayer& p, int64_t n) {
  backend::Backend& b = *backend_;
  b.Linear(p.ffn_up, {tmp_}, n, Norm::None(), Output::kOverwrite, {ffn_h_});
  b.Relu2InPlace(ffn_h_, 0, n * config_.ffn);
  b.Linear(p.ffn_down, {ffn_h_}, n, Norm::None(), Output::kOverwrite, {tmp_});
}

void Dory2::RunAttention(const PhysLayer& p, const VirtState& vs, int64_t n,
                         int32_t first_position) {
  backend::Backend& b = *backend_;
  const Weight ws[] = {p.wq, p.wk, p.wv};
  const backend::Rows outs[] = {{q_}, {k_}, {v_}};
  b.LinearMany(SpanOf(ws), {tmp_}, n, Norm::None(), SpanOf(outs));
  b.WriteKv(k_, v_, n, config_.head_dim, first_position, vs.keys, vs.values);
  const backend::AttentionShape shape{config_.heads, config_.kv_heads,
                                      config_.head_dim,
                                      float(1.0 / Sqrt(double(config_.head_dim)))};
  b.Attention(q_, n, vs.keys, vs.values, shape, first_position, attn_out_);
  b.Linear(p.wo, {attn_out_}, n, Norm::None(), Output::kOverwrite, {tmp_});
}

void Dory2::RunGdp(const PhysLayer& p, const VirtState& vs, int64_t n) {
  backend::Backend& b = *backend_;
  const int64_t m = config_.m;
  const int64_t sk = config_.state_size;
  const int64_t sv = config_.sv();
  const int64_t hk = config_.k_heads;
  const int64_t hv = config_.v_heads;
  const int64_t kd = config_.k_dim();
  const int64_t vd = config_.v_dim();
  const int64_t cd = config_.conv_channels();
  const int64_t gdn_cols = 2 * kd + vd;

  const Weight ws[] = {p.gdp_v, p.gdp_k, p.gdp_q,
                       p.gdp_z, p.ssm_alpha, p.ssm_beta};
  const backend::Rows outs[] = {{gdp_v_}, {gdp_k_}, {gdp_q_},
                                {gdp_z_}, {gdp_alpha_}, {gdp_beta_}};
  b.LinearMany(SpanOf(ws), {tmp_}, n, Norm::None(), SpanOf(outs));

  // Pack mixed = [v (m*vd), k (m*kd), q (kd)] per token row.
  b.Copy2D(gdp_v_, m * vd, 0, gdp_mixed_, cd, 0, n, m * vd);
  b.Copy2D(gdp_k_, m * kd, 0, gdp_mixed_, cd, m * vd, n, m * kd);
  b.Copy2D(gdp_q_, kd, 0, gdp_mixed_, cd, m * (vd + kd), n, kd);

  b.CausalConvSilu(gdp_mixed_, n, p.ssm_conv, vs.conv_state, gdp_conv_);

  // Expand conv output into [m * n, 2*kd + vd] for GatedDeltaNet.
  for (int64_t s = 0; s < m; ++s) {
    b.Copy2D(gdp_conv_, cd, m * (vd + kd), gdn_qkv_, m * gdn_cols,
             s * gdn_cols, n, kd);
    b.Copy2D(gdp_conv_, cd, m * vd + s * kd, gdn_qkv_, m * gdn_cols,
             s * gdn_cols + kd, n, kd);
    b.Copy2D(gdp_conv_, cd, s * vd, gdn_qkv_, m * gdn_cols,
             s * gdn_cols + 2 * kd, n, vd);
  }
  b.Copy2D(gdp_alpha_, hv, 0, gdn_alpha_, m * hv, 0, n, hv);

  const backend::DeltaNetShape shape{hk,          hv,    sk,
                                     sv,          kGdpL2Eps,
                                     true,        int32_t(m)};
  const Tensor beta_flat = backend::Reshape(gdp_beta_, m * n, hv);
  b.GatedDeltaNet(gdn_qkv_, gdn_alpha_, beta_flat, m * n, p.ssm_dt, p.ssm_a,
                  shape, vs.state, gdn_out_);

  // Extract last Householder substep (m - 1).
  b.Copy2D(gdn_out_, m * vd, (m - 1) * vd, gdp_out_, vd, 0, n, vd);
  b.SiluInPlace(gdp_z_, 0, n * vd);
  b.Mul(gdp_out_, gdp_z_, n * vd);
  b.HcNorm(gdp_out_, n, hk, NormOf(p.ssm_norm), gdp_out_);
  b.Linear(p.ssm_out, {gdp_out_}, n, Norm::None(), Output::kOverwrite, {tmp_});
}

DebugTopology Dory2::DescribeTopology() const {
  DebugTopology topo{};
  topo.SetArch("dory2"_str);
  topo.dim = int32_t(config_.dim);
  topo.n_loops = int32_t(config_.n_loops);
  topo.experts = 0;
  topo.used = 0;
  const int32_t count = int32_t(config_.block_count) < kMaxDebugLayers
                            ? int32_t(config_.block_count)
                            : kMaxDebugLayers;
  topo.layer_count = count;
  for (int32_t i = 0; i < count; ++i) {
    DebugLayerInfo info{};
    info.layer = i;
    if (i < config_.n_input) {
      info.region = DebugRegion::kPrologue;
    } else if (i < config_.n_input + config_.n_recurrent) {
      info.region = DebugRegion::kLoop;
    } else {
      info.region = DebugRegion::kEpilogue;
    }
    const char kind = phys_[uint64_t(i)].kind;
    if (kind == '-') {
      info.AddSub(DebugSubOp::kFfn);
    } else if (kind == '*') {
      info.AddSub(DebugSubOp::kAttn);
    } else {
      info.AddSub(DebugSubOp::kGdp);
    }
    if (config_.adapter_rank > 0 && i >= config_.n_input) {
      info.AddSub(DebugSubOp::kAdapter);
    }
    topo.layers[i] = info;
  }
  return topo;
}

void Dory2::RunLayer(const VirtState& vs, int32_t pass, int64_t n,
                     int32_t first_position) {
  backend::Backend& b = *backend_;
  const PhysLayer& p = phys_[uint64_t(vs.phys)];
  const int64_t d = config_.dim;
  const int64_t count = n * d;
  const int32_t layer = vs.phys;
  const int32_t row = int32_t(n - 1);

  if (probe_ != nullptr && probe_last_chunk_) {
    probe_->CaptureBefore(b, x_, row, pass, layer);
  }

  b.CopyRows(x_, n, {residual_, 0});
  b.RmsNormRows(x_, n, NormOf(p.attn_norm), {tmp_, 0});
  if (vs.cond_slot >= 0) {
    const int64_t off = int64_t(vs.cond_slot) * d;
    b.MulBroadcast(tmp_, 0, layer_gamma_tbl_, off, count, d);
    b.AxpbyBroadcast(tmp_, 0, layer_beta_tbl_, off, count, 1.0f, 1.0f, d);
    if (config_.adapter_rank > 0) {
      const float adapter_alpha =
          probe_ != nullptr
              ? probe_->ScaleOf(pass, layer, DebugSubOp::kAdapter)
              : 1.0f;
      if (adapter_alpha != 0.0f) {
        const int64_t ar = config_.adapter_rank;
        b.Linear(p.adapter_down, {tmp_}, n, Norm::None(), Output::kOverwrite,
                 {adapter_h_});
        b.MulBroadcast(adapter_h_, 0, adapter_gate_tbl_,
                       int64_t(vs.cond_slot) * ar, n * ar, ar);
        if (adapter_alpha != 1.0f) {
          b.Scale(adapter_h_, 0, n * ar, adapter_alpha);
        }
        b.Linear(p.adapter_up, {adapter_h_}, n, Norm::None(), Output::kAdd,
                 {tmp_});
      }
    }
  }
  const DebugSubOp main_sub =
      p.kind == '-' ? DebugSubOp::kFfn
                    : (p.kind == '*' ? DebugSubOp::kAttn : DebugSubOp::kGdp);
  const float sub_alpha =
      probe_ != nullptr ? probe_->ScaleOf(pass, layer, main_sub) : 1.0f;
  if (sub_alpha == 0.0f) {
    b.Scale(tmp_, 0, count, 0.0f);
  } else {
    if (p.kind == '-') {
      RunFfn(p, n);
    } else if (p.kind == '*') {
      RunAttention(p, vs, n, first_position);
    } else {
      RunGdp(p, vs, n);
    }
    if (sub_alpha != 1.0f) b.Scale(tmp_, 0, count, sub_alpha);
  }
  if (vs.cond_slot >= 0) {
    b.MulBroadcast(tmp_, 0, layer_gate_tbl_, int64_t(vs.cond_slot) * d, count,
                   d);
  }
  b.CopyRows(residual_, n, {x_, 0});
  b.Axpby(x_, 0, tmp_, 0, count, 1.0f, 1.0f);

  if (probe_ != nullptr && probe_last_chunk_) {
    probe_->MaybeDump(b, x_, row, pass, layer, DebugSubOp::kAll);
    probe_->ApplyPatch(b, x_, row, pass, layer, DebugSubOp::kAll);
    if (probe_->HasActiveWatch(pass, layer, DebugSubOp::kAll)) {
      bool has_lens = false;
      if (probe_->NeedsLens(pass, layer, DebugSubOp::kAll) &&
          probe_->lens_logits.size >= uint64_t(output_.rows)) {
        b.Linear(output_, {x_, row}, 1, NormOf(output_norm_),
                 Output::kOverwrite, {logits_});
        b.Read(logits_, 0, probe_->lens_logits.Sub(0, uint64_t(output_.rows)));
        has_lens = true;
      }
      probe_->RecordAfter(
          b, x_, row, pass, layer, DebugSubOp::kAll, {}, {}, has_lens,
          has_lens ? probe_->lens_logits.Sub(0, uint64_t(output_.rows))
                   : Span<const float>{});
    }
  }
}

void Dory2::Chunk(Span<const int32_t> tokens, int32_t first_position) {
  backend::Backend& b = *backend_;
  const int64_t n = int64_t(tokens.size);
  const int64_t d = config_.dim;
  const int64_t count = n * d;

  b.Embed(embed_, tokens, x_);
  int64_t il = 0;
  for (int64_t i = 0; i < config_.n_input; ++i) {
    RunLayer(virt_[uint64_t(il++)], 0, n, first_position);
  }
  b.CopyRows(x_, n, {input_h_, 0});
  b.CopyRows(x_, n, {state_, 0});

  for (int64_t k = 0; k < config_.n_loops; ++k) {
    b.CopyRows(state_, n, {loop_input_, 0});
    b.Axpby(loop_input_, 0, input_h_, 0, count, 1.0f, 1.0f);
    b.CopyRows(loop_input_, n, {x_, 0});
    if (k > 0) {
      b.RmsNormRows(x_, n, NormOf(entry_norm_), {x_, 0});
      b.MulBroadcast(x_, 0, entry_gamma_tbl_, k * d, count, d);
      b.AxpbyBroadcast(x_, 0, entry_beta_tbl_, k * d, count, 1.0f, 1.0f, d);
      if (config_.input_mixing) {
        b.CopyRows(input_h_, n, {tmp_, 0});
        b.MulBroadcast(tmp_, 0, input_mix_tbl_, k * d, count, d);
        b.Axpby(x_, 0, tmp_, 0, count, 1.0f, 1.0f);
      }
    }
    for (int64_t i = 0; i < config_.n_recurrent; ++i) {
      RunLayer(virt_[uint64_t(il++)], int32_t(k), n, first_position);
    }
    // state += (cur - state) * sigmoid(state_update(loop_input)) * alpha * exit_gate[k]
    LinearWithBias(state_update_, loop_input_, n, {tmp_, 0});
    b.SigmoidInPlace(tmp_, 0, count);
    b.MulBroadcast(tmp_, 0, alpha_, 0, count, d);
    b.Axpby(x_, 0, state_, 0, count, 1.0f, -1.0f);
    b.Mul(x_, tmp_, count);
    b.MulBroadcast(x_, 0, exit_gate_tbl_, k * d, count, d);
    b.Axpby(state_, 0, x_, 0, count, 1.0f, 1.0f);
  }

  b.CopyRows(state_, n, {x_, 0});
  for (int64_t i = 0; i < config_.n_output; ++i) {
    RunLayer(virt_[uint64_t(il++)], 0, n, first_position);
  }
  last_row_ = int32_t(n - 1);
}

bool Dory2::ValidStart(int64_t n, int32_t first_position) const {
  return n > 0 && first_position >= 0 &&
         (first_position == 0 || first_position == next_position_) &&
         int64_t(first_position) + n <= max_context_;
}

int32_t Dory2::HeadRow(int32_t row) {
  backend_->Linear(output_, {x_, row}, 1, NormOf(output_norm_),
                   Output::kOverwrite, {logits_});
  return backend_->Argmax(logits_, 0);
}

int32_t Dory2::Forward(Span<const int32_t> tokens, int32_t first_position) {
  if (!ForwardNoHead(tokens, first_position)) return kInvalidInput;
  return HeadRow(last_row_);
}

bool Dory2::ForwardGreedyAll(Span<const int32_t> tokens, int32_t first_position,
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

bool Dory2::ForwardNoHead(Span<const int32_t> tokens, int32_t first_position) {
  if (!ValidStart(int64_t(tokens.size), first_position)) return false;
  for (const int32_t token : tokens) {
    if (token < 0 || token >= embed_.rows) return false;
  }
  if (first_position == 0) ResetStates();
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
  return true;
}

Span<const float> Dory2::Logits() {
  backend_->Read(logits_, 0, logits_host_);
  return logits_host_;
}

int64_t Dory2::StateBytes() const {
  int64_t total = 0;
  VisitStateTensors([&](Tensor t) {
    total += backend_->TensorBytes(t);
    return true;
  });
  return total;
}

bool Dory2::SaveState(Span<uint8_t> dst) {
  if (int64_t(dst.size) != StateBytes()) return false;
  uint64_t at = 0;
  return VisitStateTensors([&](Tensor t) {
    const uint64_t bytes = uint64_t(backend_->TensorBytes(t));
    const bool ok = backend_->ReadBytes(t, dst.Sub(at, bytes));
    at += bytes;
    return ok;
  });
}

bool Dory2::RestoreState(Span<const uint8_t> src, int32_t position) {
  if (position < 0 || position > max_context_ ||
      int64_t(src.size) != StateBytes()) {
    return false;
  }
  uint64_t at = 0;
  if (!VisitStateTensors([&](Tensor t) {
        const uint64_t bytes = uint64_t(backend_->TensorBytes(t));
        const bool ok = backend_->UploadBytes(t, src.Sub(at, bytes));
        at += bytes;
        return ok;
      })) {
    return false;
  }
  next_position_ = position;
  return true;
}

int64_t Dory2::KvRowBytes() const {
  int64_t total = 0;
  for (int64_t il = 0; il < config_.n_virtual(); ++il) {
    const VirtState& vs = virt_[uint64_t(il)];
    if (phys_[uint64_t(vs.phys)].kind == '*' && vs.cache_owner == il) {
      total += KvTensorRowBytes(*backend_, vs.keys) + KvTensorRowBytes(*backend_, vs.values);
    }
  }
  return total;
}

bool Dory2::SaveKvRows(int64_t first, int64_t count, Span<uint8_t> dst) {
  if (first < 0 || count < 0 || first + count > max_context_ ||
      int64_t(dst.size) != count * KvRowBytes()) {
    return false;
  }
  uint64_t at = 0;
  for (int64_t il = 0; il < config_.n_virtual(); ++il) {
    const VirtState& vs = virt_[uint64_t(il)];
    if (phys_[uint64_t(vs.phys)].kind != '*' || vs.cache_owner != il) continue;
    const Tensor pair[2] = {vs.keys, vs.values};
    for (const Tensor t : pair) {
      const uint64_t row = uint64_t(KvTensorRowBytes(*backend_, t));
      const uint64_t bytes = uint64_t(count) * row;
      if (!backend_->ReadBytesAt(t, uint64_t(first) * row, dst.Sub(at, bytes))) {
        return false;
      }
      at += bytes;
    }
  }
  return true;
}

bool Dory2::SliceKvRows(Span<const uint8_t> src, int64_t src_count,
                        int64_t first, int64_t count,
                        Span<uint8_t> dst) const {
  const int64_t row_total = KvRowBytes();
  if (src_count < 0 || first < 0 || count < 0 || first + count > src_count ||
      int64_t(src.size) != src_count * row_total ||
      int64_t(dst.size) != count * row_total) {
    return false;
  }
  uint64_t src_at = 0, dst_at = 0;
  for (int64_t il = 0; il < config_.n_virtual(); ++il) {
    const VirtState& vs = virt_[uint64_t(il)];
    if (phys_[uint64_t(vs.phys)].kind != '*' || vs.cache_owner != il) continue;
    const Tensor pair[2] = {vs.keys, vs.values};
    for (const Tensor t : pair) {
      const uint64_t row = uint64_t(KvTensorRowBytes(*backend_, t));
      const uint64_t span = uint64_t(count) * row;
      const Span<const uint8_t> from =
          src.Sub(src_at + uint64_t(first) * row, span);
      const Span<uint8_t> to = dst.Sub(dst_at, span);
      for (uint64_t i = 0; i < span; ++i) to[i] = from[i];
      src_at += uint64_t(src_count) * row;
      dst_at += span;
    }
  }
  return true;
}

bool Dory2::RestoreKvRows(int64_t first, int64_t count,
                          Span<const uint8_t> src) {
  if (first < 0 || count < 0 || first + count > max_context_ ||
      int64_t(src.size) != count * KvRowBytes()) {
    return false;
  }
  uint64_t at = 0;
  for (int64_t il = 0; il < config_.n_virtual(); ++il) {
    const VirtState& vs = virt_[uint64_t(il)];
    if (phys_[uint64_t(vs.phys)].kind != '*' || vs.cache_owner != il) continue;
    const Tensor pair[2] = {vs.keys, vs.values};
    for (const Tensor t : pair) {
      const uint64_t row = uint64_t(KvTensorRowBytes(*backend_, t));
      const uint64_t bytes = uint64_t(count) * row;
      if (!backend_->UploadBytesAt(t, uint64_t(first) * row,
                                   src.Sub(at, bytes))) {
        return false;
      }
      at += bytes;
    }
  }
  return true;
}

}  // namespace odana::models
