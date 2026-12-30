// Declarative header-only model recipe derivation (see recipe.h).
// Zero libc/STL headers (wasm32-freestanding safe; zero raw owning pointers).

#include "models/recipe.h"

#include "base/math.h"

namespace odana::models {
namespace {

struct OverrideSpec {
  Str suffix;
  OverrideType type;
};

constexpr OverrideSpec kOverrideSpecs[] = {
    {"block_count"_str, OverrideType::kInt},
    {"nextn_predict_layers"_str, OverrideType::kInt},
    {"embedding_length"_str, OverrideType::kInt},
    {"feed_forward_length"_str, OverrideType::kInt},
    {"context_length"_str, OverrideType::kInt},
    {"attention.head_count"_str, OverrideType::kInt},
    {"attention.head_count_kv"_str, OverrideType::kInt},
    {"attention.key_length"_str, OverrideType::kInt},
    {"attention.key_length_swa"_str, OverrideType::kInt},
    {"attention.sliding_window"_str, OverrideType::kInt},
    {"attention.sliding_window_pattern"_str, OverrideType::kInt},
    {"attention.shared_kv_layers"_str, OverrideType::kInt},
    {"embedding_length_per_layer_input"_str, OverrideType::kInt},
    {"rope.dimension_count"_str, OverrideType::kInt},
    {"rope.dimension_count_swa"_str, OverrideType::kInt},
    {"ssm.conv_kernel"_str, OverrideType::kInt},
    {"ssm.state_size"_str, OverrideType::kInt},
    {"ssm.group_count"_str, OverrideType::kInt},
    {"ssm.time_step_rank"_str, OverrideType::kInt},
    {"ssm.inner_size"_str, OverrideType::kInt},
    {"full_attention_interval"_str, OverrideType::kInt},
    {"hadamard_block_size"_str, OverrideType::kInt},
    {"rope.freq_base"_str, OverrideType::kFloat},
    {"rope.freq_base_swa"_str, OverrideType::kFloat},
    {"attention.layer_norm_rms_epsilon"_str, OverrideType::kFloat},
    {"attention.scale"_str, OverrideType::kFloat},
    {"attn_logit_softcapping"_str, OverrideType::kFloat},
    {"final_logit_softcapping"_str, OverrideType::kFloat},
    {"embedding_scale"_str, OverrideType::kFloat},
    {"rope.normal_pairs"_str, OverrideType::kBool},
    {"attention.v_norm_unweighted"_str, OverrideType::kBool},
    {"ffn.activation"_str, OverrideType::kStr},
};

Name ArchKey(Str arch, Str suffix) {
  Name full;
  full.Add(arch).Add("."_str).Add(suffix);
  return full;
}

bool ReadStringAsName(const gguf::File& file, Str key, Name* out) {
  const gguf::Kv* kv = gguf::FindKey(file, key);
  if (kv == nullptr || kv->type != gguf::ValueType::kString) return false;
  uint64_t text_off = 0;
  uint64_t text_size = 0;
  if (!gguf::ReadString(file.bytes, kv->type, kv->value_offset, &text_off,
                        &text_size)) {
    return false;
  }
  if (text_off > file.bytes.size || text_size > file.bytes.size - text_off) {
    return false;
  }
  Name n;
  for (uint64_t i = 0; i < text_size && i < kNameCapacity; ++i) {
    const char ch = static_cast<char>(file.bytes.data[text_off + i]);
    n.Add({&ch, 1});
  }
  *out = n;
  return true;
}

Name TensorNameOf(const gguf::File& file, const gguf::TensorInfo& t) {
  const uint8_t* p =
      t.alias != nullptr ? t.alias : file.bytes.data + t.name_offset;
  Name n;
  for (uint64_t i = 0; i < t.name_size && i < kNameCapacity; ++i) {
    const char ch = static_cast<char>(p[i]);
    n.Add({&ch, 1});
  }
  return n;
}

float ReadScalarF32(const gguf::File& file, const backend::Weight& w,
                    float fallback) {
  if (w.rows <= 0 || w.cols <= 0 || w.type != 0u) return fallback;
  const uint64_t off = file.data_offset + file.tensors[w.index].offset;
  if (off + 4 > file.bytes.size) return fallback;
  return BitCast<float>(LoadLe<uint32_t>(file.bytes.data + off));
}

constexpr int64_t ParseBlockTensor(Str name, Str* suffix_out) {
  if (name.size < 6) return -1;
  if (name.data[0] != 'b' || name.data[1] != 'l' || name.data[2] != 'k' ||
      name.data[3] != '.') {
    return -1;
  }
  uint64_t i = 4;
  if (i >= name.size || name.data[i] < '0' || name.data[i] > '9') return -1;
  int64_t idx = 0;
  while (i < name.size && name.data[i] >= '0' && name.data[i] <= '9') {
    const int64_t digit = int64_t(name.data[i] - '0');
    if (idx > (INT64_MAX - digit) / 10) return -1;
    idx = idx * 10 + digit;
    ++i;
  }
  if (i >= name.size || name.data[i] != '.' || i + 1 >= name.size) return -1;
  if (suffix_out != nullptr) {
    *suffix_out = {name.data + i + 1, name.size - (i + 1)};
  }
  return idx;
}

constexpr bool IsKnownTopLevel(Str name) {
  return SameText(name, "token_embd.weight"_str) ||
         SameText(name, "output_norm.weight"_str) ||
         SameText(name, "output.weight"_str) ||
         SameText(name, "rope_freqs.weight"_str) ||
         SameText(name, "per_layer_token_embd.weight"_str) ||
         SameText(name, "per_layer_model_proj.weight"_str) ||
         SameText(name, "per_layer_proj_norm.weight"_str);
}

constexpr bool IsKnownBlockSuffix(Str suffix) {
  return SameText(suffix, "attn_norm.weight"_str) ||
         SameText(suffix, "post_attention_norm.weight"_str) ||
         SameText(suffix, "post_attn_norm.weight"_str) ||
         SameText(suffix, "attn_q.weight"_str) ||
         SameText(suffix, "attn_k.weight"_str) ||
         SameText(suffix, "attn_v.weight"_str) ||
         SameText(suffix, "attn_q.bias"_str) ||
         SameText(suffix, "attn_k.bias"_str) ||
         SameText(suffix, "attn_v.bias"_str) ||
         SameText(suffix, "attn_q_norm.weight"_str) ||
         SameText(suffix, "attn_k_norm.weight"_str) ||
         SameText(suffix, "attn_output.weight"_str) ||
         SameText(suffix, "attn_qkv.weight"_str) ||
         SameText(suffix, "attn_gate.weight"_str) ||
         SameText(suffix, "ssm_alpha.weight"_str) ||
         SameText(suffix, "ssm_beta.weight"_str) ||
         SameText(suffix, "ssm_conv1d.weight"_str) ||
         SameText(suffix, "ssm_a"_str) ||
         SameText(suffix, "ssm_dt.bias"_str) ||
         SameText(suffix, "ssm_norm.weight"_str) ||
         SameText(suffix, "ssm_out.weight"_str) ||
         SameText(suffix, "ffn_norm.weight"_str) ||
         SameText(suffix, "post_ffw_norm.weight"_str) ||
         SameText(suffix, "post_ffn_norm.weight"_str) ||
         SameText(suffix, "ffn_gate.weight"_str) ||
         SameText(suffix, "ffn_up.weight"_str) ||
         SameText(suffix, "ffn_down.weight"_str) ||
         SameText(suffix, "inp_gate.weight"_str) ||
         SameText(suffix, "proj.weight"_str) ||
         SameText(suffix, "post_norm.weight"_str) ||
         SameText(suffix, "layer_output_scale.weight"_str) ||
         SameText(suffix, "nextn.eh_proj.weight"_str) ||
         SameText(suffix, "nextn.enorm.weight"_str) ||
         SameText(suffix, "nextn.hnorm.weight"_str) ||
         SameText(suffix, "nextn.shared_head_norm.weight"_str);
}

static_assert([] {
  Str suffix{};
  return ParseBlockTensor("blk.12.attn_q.weight"_str, &suffix) == 12 &&
         SameText(suffix, "attn_q.weight"_str) && IsKnownBlockSuffix(suffix);
}());
static_assert([] {
  Str suffix{};
  return ParseBlockTensor("blk.0.hyper_warp.weight"_str, &suffix) == 0 &&
         !IsKnownBlockSuffix(suffix);
}());
static_assert(ParseBlockTensor("token_embd.weight"_str, nullptr) == -1);
static_assert(ParseBlockTensor("blk.x.attn_q.weight"_str, nullptr) == -1);
static_assert(IsKnownTopLevel("token_embd.weight"_str));
static_assert(IsKnownTopLevel("per_layer_token_embd.weight"_str));
static_assert(!IsKnownTopLevel("mystery.weight"_str));

bool ReadNumberWithOverride(const gguf::File& file,
                            Span<const KvOverride> overrides, Str arch,
                            Str suffix, double* out) {
  const Name full = ArchKey(arch, suffix);
  if (const KvOverride* ov = FindOverride(overrides, full.view())) {
    if (ov->type == OverrideType::kInt) {
      *out = double(ov->int_value);
      return true;
    }
    if (ov->type == OverrideType::kFloat) {
      *out = ov->float_value;
      return true;
    }
    return false;
  }
  return models::Number(file, full.view(), out);
}

bool ReadBoolWithOverride(const gguf::File& file,
                          Span<const KvOverride> overrides, Str arch,
                          Str suffix, bool* out) {
  const Name full = ArchKey(arch, suffix);
  if (const KvOverride* ov = FindOverride(overrides, full.view())) {
    if (ov->type != OverrideType::kBool) return false;
    *out = ov->bool_value;
    return true;
  }
  const gguf::Kv* kv = gguf::FindKey(file, full.view());
  if (kv == nullptr) return false;
  return gguf::ReadBool(file.bytes, kv->type, kv->value_offset, out);
}

bool ReadStringWithOverride(const gguf::File& file,
                            Span<const KvOverride> overrides, Str arch,
                            Str suffix, Name* out) {
  const Name full = ArchKey(arch, suffix);
  if (const KvOverride* ov = FindOverride(overrides, full.view())) {
    if (ov->type != OverrideType::kStr) return false;
    Name n;
    n.Add(ov->str_value);
    *out = n;
    return true;
  }
  return ReadStringAsName(file, full.view(), out);
}

bool IsGeluActivation(Str s) {
  return SameText(s, "gelu"_str) || SameText(s, "geglu"_str) ||
         SameText(s, "gelu_pytorch_tanh"_str);
}

backend::Weight WeightOrEmpty(const gguf::File& file, Str name, bool* present) {
  bool found = true;
  const backend::Weight w = FindWeight(file, name, found);
  if (present != nullptr) *present = found;
  return found ? w : backend::Weight{};
}

backend::Weight BlockWeight(const gguf::File& file, int64_t layer, Str suffix,
                            bool* present = nullptr) {
  Name name;
  name.Add("blk."_str).Add(layer).Add("."_str).Add(suffix);
  return WeightOrEmpty(file, name.view(), present);
}

constexpr bool IsShape(const backend::Weight& w, int64_t rows, int64_t cols) {
  return w.rows == rows && w.cols == cols;
}

void RecordMissing(RecipeDiagnostic* diag, InitStatus status, Str key) {
  if (diag == nullptr) return;
  diag->status = status;
  diag->missing_key = {};
  diag->missing_key.Add(key);
}

bool LayerUsesSwa(const gguf::File& file, Str arch, int64_t layer,
                  int64_t sliding_window, double swa_pattern_override,
                  bool has_swa_pattern_override) {
  if (sliding_window <= 0) return false;
  const Name pat_key = ArchKey(arch, "attention.sliding_window_pattern"_str);
  if (has_swa_pattern_override) {
    const int64_t period = int64_t(swa_pattern_override);
    return period > 0 ? ((layer + 1) % period) != 0 : false;
  }
  const gguf::Kv* kv = gguf::FindKey(file, pat_key.view());
  if (kv != nullptr) {
    double val = 0.0;
    if (models::ArrayNumber(file, pat_key.view(), uint64_t(layer), &val)) {
      if (kv->type == gguf::ValueType::kArray) return val != 0.0;
      const int64_t period = int64_t(val);
      return period > 0 ? ((layer + 1) % period) != 0 : false;
    }
  }
  const Name swa_key = ArchKey(arch, "attention.sliding_window"_str);
  const gguf::Kv* swa_kv = gguf::FindKey(file, swa_key.view());
  if (swa_kv != nullptr && swa_kv->type == gguf::ValueType::kArray) {
    double v = 0.0;
    return models::ArrayNumber(file, swa_key.view(), uint64_t(layer), &v) &&
           v > 0.0;
  }
  // When sliding_window is a scalar and no pattern key exists, default to
  // 5 SWA : 1 global (Gemma 4 convention).
  return SameText(arch, "gemma4"_str) ? (((layer + 1) % 6) != 0) : true;
}

}  // namespace

const KvOverride* UnusableRecipeOverride(Str arch,
                                         Span<const KvOverride> overrides) {
  for (const KvOverride& o : overrides) {
    bool matched = false;
    for (const OverrideSpec& s : kOverrideSpecs) {
      const Name full = ArchKey(arch, s.suffix);
      if (SameText(full.view(), o.key)) {
        if (o.type != s.type) return &o;
        matched = true;
        break;
      }
    }
    if (!matched) return &o;
  }
  return nullptr;
}

InitStatus DeriveRecipeFromGguf(const gguf::File& file, Allocator& allocator,
                                ModelRecipe* out, RecipeDiagnostic* diag,
                                Span<const KvOverride> overrides,
                                bool is_dry_run, bool enable_mtp) {
  if (out == nullptr) return InitStatus::kMissingKey;
  *out = {};
  if (diag != nullptr) *diag = {};

  if (!ReadStringAsName(file, "general.architecture"_str, &out->arch) ||
      out->arch.view().size == 0) {
    RecordMissing(diag, InitStatus::kMissingKey, "general.architecture"_str);
    return InitStatus::kMissingKey;
  }
  const Str arch = out->arch.view();
  if (UnusableRecipeOverride(arch, overrides) != nullptr) {
    if (diag != nullptr) diag->status = InitStatus::kMissingKey;
    return InitStatus::kMissingKey;
  }

  const bool is_gemma4_math = SameText(arch, "gemma4"_str);

  double total_blocks_d = 0, nextn_d = 0, dim_d = 0, heads_d = 0, eps_d = 0;
  if (!ReadNumberWithOverride(file, overrides, arch, "block_count"_str,
                              &total_blocks_d) ||
      !IsFiniteF64(total_blocks_d) || total_blocks_d <= 0) {
    RecordMissing(diag, InitStatus::kMissingKey,
                  ArchKey(arch, "block_count"_str).view());
    return InitStatus::kMissingKey;
  }
  (void)ReadNumberWithOverride(file, overrides, arch,
                               "nextn_predict_layers"_str, &nextn_d);
  const int64_t nextn_layers = int64_t(nextn_d);
  const int64_t total_blocks = int64_t(total_blocks_d);
  if (nextn_layers < 0 || nextn_layers >= total_blocks) {
    RecordMissing(diag, InitStatus::kMissingKey,
                  ArchKey(arch, "nextn_predict_layers"_str).view());
    return InitStatus::kMissingKey;
  }
  if (!ReadNumberWithOverride(file, overrides, arch, "embedding_length"_str,
                              &dim_d) ||
      !IsFiniteF64(dim_d) || dim_d <= 0) {
    RecordMissing(diag, InitStatus::kMissingKey,
                  ArchKey(arch, "embedding_length"_str).view());
    return InitStatus::kMissingKey;
  }
  if (!ReadNumberWithOverride(file, overrides, arch, "attention.head_count"_str,
                              &heads_d) ||
      !IsFiniteF64(heads_d) || heads_d <= 0) {
    RecordMissing(diag, InitStatus::kMissingKey,
                  ArchKey(arch, "attention.head_count"_str).view());
    return InitStatus::kMissingKey;
  }
  const bool has_eps = ReadNumberWithOverride(
      file, overrides, arch, "attention.layer_norm_rms_epsilon"_str, &eps_d);
  if (!has_eps && is_gemma4_math) {
    eps_d = 1e-6;
  } else if (!has_eps || !IsFiniteF64(eps_d) || eps_d <= 0) {
    RecordMissing(diag, InitStatus::kMissingKey,
                  ArchKey(arch, "attention.layer_norm_rms_epsilon"_str).view());
    return InitStatus::kMissingKey;
  }

  out->nextn_layers = nextn_layers;
  out->layers_count = total_blocks - nextn_layers;
  out->dim = int64_t(dim_d);
  out->eps = float(eps_d);

  // Reject any unrecognized top-level or trunk tensor name so new ops are
  // never silently skipped.
  bool any_unrecognized = false;
  for (uint64_t i = 0; i < file.tensors.size; ++i) {
    const Name tname = TensorNameOf(file, file.tensors[i]);
    const Str v = tname.view();
    if (IsKnownTopLevel(v)) continue;
    Str suffix{};
    const int64_t blk = ParseBlockTensor(v, &suffix);
    if (blk >= 0 && blk >= out->layers_count && nextn_layers > 0) continue;
    if (blk >= 0 && IsKnownBlockSuffix(suffix)) continue;
    any_unrecognized = true;
    if (diag != nullptr) diag->AddUnrecognized(v);
  }
  if (any_unrecognized) {
    if (diag != nullptr) diag->status = InitStatus::kUnsupportedBackend;
    return InitStatus::kUnsupportedBackend;
  }

  double ctx_d = 0;
  if (ReadNumberWithOverride(file, overrides, arch, "context_length"_str,
                             &ctx_d) &&
      ctx_d > 0) {
    out->trained_context = int64_t(ctx_d);
  }
  double kv_heads_default_d = heads_d;
  (void)ReadNumberWithOverride(file, overrides, arch,
                               "attention.head_count_kv"_str,
                               &kv_heads_default_d);
  double key_len_d = 0;
  const bool has_key_len = ReadNumberWithOverride(
      file, overrides, arch, "attention.key_length"_str, &key_len_d);
  double key_len_swa_d = key_len_d;
  const bool has_key_len_swa = ReadNumberWithOverride(
      file, overrides, arch, "attention.key_length_swa"_str, &key_len_swa_d);
  double ffn_default_d = 0;
  (void)ReadNumberWithOverride(file, overrides, arch, "feed_forward_length"_str,
                               &ffn_default_d);

  double rope_base_d = is_gemma4_math ? 1000000.0 : 0.0;
  (void)ReadNumberWithOverride(file, overrides, arch, "rope.freq_base"_str,
                               &rope_base_d);
  double rope_base_swa_d = is_gemma4_math ? 10000.0 : rope_base_d;
  (void)ReadNumberWithOverride(file, overrides, arch, "rope.freq_base_swa"_str,
                               &rope_base_swa_d);
  double rope_dims_d = 0;
  const bool has_rope_dims = ReadNumberWithOverride(
      file, overrides, arch, "rope.dimension_count"_str, &rope_dims_d);
  double rope_dims_swa_d = 0;
  const bool has_rope_dims_swa = ReadNumberWithOverride(
      file, overrides, arch, "rope.dimension_count_swa"_str, &rope_dims_swa_d);
  bool rope_normal_pairs = false;
  (void)ReadBoolWithOverride(file, overrides, arch, "rope.normal_pairs"_str,
                             &rope_normal_pairs);
  out->rope_normal_pairs = rope_normal_pairs;

  double attn_scale_d = 0;
  const bool has_attn_scale = ReadNumberWithOverride(
      file, overrides, arch, "attention.scale"_str, &attn_scale_d);
  double attn_softcap_d = 0;
  (void)ReadNumberWithOverride(file, overrides, arch,
                               "attn_logit_softcapping"_str, &attn_softcap_d);
  double final_softcap_d = 0;
  (void)ReadNumberWithOverride(file, overrides, arch,
                               "final_logit_softcapping"_str, &final_softcap_d);
  out->final_softcap = final_softcap_d > 0 ? float(final_softcap_d) : 0.0f;

  double swa_scalar_d = 0;
  const Name swa_key = ArchKey(arch, "attention.sliding_window"_str);
  const gguf::Kv* swa_kv = gguf::FindKey(file, swa_key.view());
  if (swa_kv != nullptr && swa_kv->type != gguf::ValueType::kArray) {
    (void)ReadNumberWithOverride(file, overrides, arch,
                                 "attention.sliding_window"_str, &swa_scalar_d);
  }
  double swa_pattern_override_d = 0;
  const bool has_swa_pattern_override =
      FindOverride(overrides,
                   ArchKey(arch, "attention.sliding_window_pattern"_str)
                       .view()) != nullptr &&
      ReadNumberWithOverride(file, overrides, arch,
                             "attention.sliding_window_pattern"_str,
                             &swa_pattern_override_d);
  double shared_kv_d = 0;
  (void)ReadNumberWithOverride(file, overrides, arch,
                               "attention.shared_kv_layers"_str, &shared_kv_d);
  const int64_t shared_kv_layers = int64_t(shared_kv_d);
  double ple_dim_d = 0;
  (void)ReadNumberWithOverride(file, overrides, arch,
                               "embedding_length_per_layer_input"_str,
                               &ple_dim_d);
  out->ple.ple_dim = ple_dim_d > 0 ? int64_t(ple_dim_d) : 0;

  double fwht_d = 0;
  (void)ReadNumberWithOverride(file, overrides, arch, "hadamard_block_size"_str,
                               &fwht_d);
  out->hadamard_block_size = fwht_d > 0 ? int64_t(fwht_d) : 0;
  out->deltanet.hadamard_block_size = out->hadamard_block_size;

  double embed_scale_d = 0;
  if (ReadNumberWithOverride(file, overrides, arch, "embedding_scale"_str,
                             &embed_scale_d) &&
      embed_scale_d > 0) {
    out->embed_scale = float(embed_scale_d);
  } else if (is_gemma4_math || out->ple.ple_dim > 0 || shared_kv_layers > 0) {
    out->embed_scale = float(Sqrt(double(out->dim)));
  } else {
    out->embed_scale = 1.0f;
  }

  bool unweighted_v_norm = is_gemma4_math;
  (void)ReadBoolWithOverride(file, overrides, arch,
                             "attention.v_norm_unweighted"_str,
                             &unweighted_v_norm);

  Name act_name;
  const bool use_geglu =
      ReadStringWithOverride(file, overrides, arch, "ffn.activation"_str,
                             &act_name)
          ? IsGeluActivation(act_name.view())
          : is_gemma4_math;

  // Optional M-RoPE dimension sections.
  const Name sections_key = ArchKey(arch, "rope.dimension_sections"_str);
  for (uint64_t i = 0; i < 3; ++i) {
    double v = 0;
    if (models::ArrayNumber(file, sections_key.view(), i, &v)) {
      out->mrope_sections[i] = int64_t(v);
      if (v > 0) out->has_mrope = true;
    }
  }

  // Optional DeltaNet parameters.
  double conv_k_d = 0, ssm_state_d = 0, ssm_kh_d = 0, ssm_vh_d = 0,
         ssm_inner_d = 0;
  (void)ReadNumberWithOverride(file, overrides, arch, "ssm.conv_kernel"_str,
                               &conv_k_d);
  (void)ReadNumberWithOverride(file, overrides, arch, "ssm.state_size"_str,
                               &ssm_state_d);
  (void)ReadNumberWithOverride(file, overrides, arch, "ssm.group_count"_str,
                               &ssm_kh_d);
  (void)ReadNumberWithOverride(file, overrides, arch, "ssm.time_step_rank"_str,
                               &ssm_vh_d);
  (void)ReadNumberWithOverride(file, overrides, arch, "ssm.inner_size"_str,
                               &ssm_inner_d);
  out->deltanet.conv_kernel = int64_t(conv_k_d);
  out->deltanet.state = int64_t(ssm_state_d);
  out->deltanet.k_heads = int64_t(ssm_kh_d);
  out->deltanet.v_heads = int64_t(ssm_vh_d);
  out->deltanet.inner = int64_t(ssm_inner_d);

  bool found_top = true;
  out->embed = FindWeight(file, "token_embd.weight"_str, found_top);
  out->output_norm = FindWeight(file, "output_norm.weight"_str, found_top);
  if (!found_top) {
    if (diag != nullptr) diag->status = InitStatus::kMissingTensor;
    return InitStatus::kMissingTensor;
  }
  bool has_output = false;
  out->output = WeightOrEmpty(file, "output.weight"_str, &has_output);
  out->tied_output = !has_output;
  if (!has_output) out->output = out->embed;
  out->vocab = out->output.rows;
  if (out->embed.cols != out->dim || out->output_norm.cols != out->dim ||
      out->output.cols != out->dim) {
    if (diag != nullptr) diag->status = InitStatus::kShapeMismatch;
    return InitStatus::kShapeMismatch;
  }

  if (out->ple.ple_dim > 0) {
    bool ple_found = true;
    out->ple.tok_embd =
        FindWeight(file, "per_layer_token_embd.weight"_str, ple_found);
    out->ple.model_proj =
        FindWeight(file, "per_layer_model_proj.weight"_str, ple_found);
    out->ple.proj_norm =
        FindWeight(file, "per_layer_proj_norm.weight"_str, ple_found);
    if (!ple_found) {
      if (diag != nullptr) diag->status = InitStatus::kMissingTensor;
      return InitStatus::kMissingTensor;
    }
    const int64_t ple_total = out->layers_count * out->ple.ple_dim;
    if (out->ple.tok_embd.rows != out->embed.rows ||
        out->ple.tok_embd.cols != ple_total ||
        out->ple.model_proj.cols != out->dim ||
        out->ple.model_proj.rows != ple_total ||
        out->ple.proj_norm.cols != out->ple.ple_dim) {
      if (diag != nullptr) diag->status = InitStatus::kShapeMismatch;
      return InitStatus::kShapeMismatch;
    }
  }

  out->layers =
      AllocateSpan<LayerRecipe>(allocator, uint64_t(out->layers_count));
  if (out->layers.empty()) {
    if (diag != nullptr) diag->status = InitStatus::kOutOfMemory;
    return InitStatus::kOutOfMemory;
  }

  const int64_t first_shared =
      shared_kv_layers > 0 && shared_kv_layers < out->layers_count
          ? out->layers_count - shared_kv_layers
          : out->layers_count;
  int32_t last_swa_kv = -1;
  int32_t last_global_kv = -1;
  const Name kv_heads_key = ArchKey(arch, "attention.head_count_kv"_str);

  for (int64_t i = 0; i < out->layers_count; ++i) {
    LayerRecipe l{};
    l.heads = int64_t(heads_d);
    l.output_scale = 1.0f;
    l.kv_source = int32_t(i);
    double layer_kv_heads_d = kv_heads_default_d;
    (void)models::ArrayNumber(file, kv_heads_key.view(), uint64_t(i),
                              &layer_kv_heads_d);
    l.kv_heads = layer_kv_heads_d > 0 ? int64_t(layer_kv_heads_d) : l.heads;

    // Sliding window / SWA classification.
    if (swa_kv != nullptr && swa_kv->type == gguf::ValueType::kArray) {
      double swa_i = 0;
      if (models::ArrayNumber(file, swa_key.view(), uint64_t(i), &swa_i) &&
          swa_i > 0) {
        l.is_swa = true;
        l.sliding_window = int32_t(swa_i);
      }
    } else if (swa_scalar_d > 0) {
      l.is_swa = LayerUsesSwa(file, arch, i, int64_t(swa_scalar_d),
                              swa_pattern_override_d, has_swa_pattern_override);
      if (l.is_swa) l.sliding_window = int32_t(swa_scalar_d);
    }

    bool has_attn_norm = false, has_ffn_norm = false;
    bool has_post_attn = false, has_post_attn_alt = false;
    bool has_post_ffn = false, has_post_ffn_alt = false;
    l.attn_norm = BlockWeight(file, i, "attn_norm.weight"_str, &has_attn_norm);
    l.has_attn_norm = has_attn_norm;
    l.ffn_norm = BlockWeight(file, i, "ffn_norm.weight"_str, &has_ffn_norm);
    const backend::Weight post_attn_w =
        BlockWeight(file, i, "post_attention_norm.weight"_str, &has_post_attn);
    if (has_ffn_norm) {
      l.has_ffn_norm = true;
      if (has_post_attn) {
        l.post_attn_norm = post_attn_w;
        l.has_post_attn_norm = true;
      } else {
        l.post_attn_norm = BlockWeight(file, i, "post_attn_norm.weight"_str,
                                       &has_post_attn_alt);
        l.has_post_attn_norm = has_post_attn_alt;
      }
    } else if (has_post_attn) {
      // No ffn_norm.weight: post_attention_norm.weight is the pre-FFN norm
      // (Qwen3.5 convention).
      l.ffn_norm = post_attn_w;
      l.has_ffn_norm = true;
      l.has_post_attn_norm = false;
    }

    l.post_ffn_norm =
        BlockWeight(file, i, "post_ffw_norm.weight"_str, &has_post_ffn);
    if (!has_post_ffn) {
      l.post_ffn_norm =
          BlockWeight(file, i, "post_ffn_norm.weight"_str, &has_post_ffn_alt);
      has_post_ffn = has_post_ffn_alt;
    }
    l.has_post_ffn_norm = has_post_ffn;

    // Detect DeltaNet recurrent mixer vs attention mixer by tensor presence.
    bool has_ssm_conv = false, has_ssm_a = false, has_ssm_out = false;
    const backend::Weight ssm_conv =
        BlockWeight(file, i, "ssm_conv1d.weight"_str, &has_ssm_conv);
    const backend::Weight ssm_a = BlockWeight(file, i, "ssm_a"_str, &has_ssm_a);
    const backend::Weight ssm_out =
        BlockWeight(file, i, "ssm_out.weight"_str, &has_ssm_out);

    if (has_ssm_conv || has_ssm_a || has_ssm_out) {
      if (!out->deltanet.valid()) {
        if (diag != nullptr) diag->status = InitStatus::kMissingKey;
        return InitStatus::kMissingKey;
      }
      bool ok = true;
      l.mixer = MixerKind::kDeltaNet;
      l.deltanet.qkv = BlockWeight(file, i, "attn_qkv.weight"_str, &ok);
      l.deltanet.z = BlockWeight(file, i, "attn_gate.weight"_str, &ok);
      l.deltanet.alpha = BlockWeight(file, i, "ssm_alpha.weight"_str, &ok);
      l.deltanet.beta = BlockWeight(file, i, "ssm_beta.weight"_str, &ok);
      l.deltanet.conv = ssm_conv;
      l.deltanet.decay = ssm_a;
      l.deltanet.dt_bias = BlockWeight(file, i, "ssm_dt.bias"_str, &ok);
      l.deltanet.ssm_norm = BlockWeight(file, i, "ssm_norm.weight"_str, &ok);
      l.deltanet.ssm_out = ssm_out;
      if (!ok || !has_ssm_conv || !has_ssm_a || !has_ssm_out) {
        if (diag != nullptr) diag->status = InitStatus::kMissingTensor;
        return InitStatus::kMissingTensor;
      }
      const blocks::DeltaNetParams& p = out->deltanet;
      if (!IsShape(l.deltanet.qkv, p.conv_channels(), out->dim) ||
          !IsShape(l.deltanet.z, p.inner, out->dim) ||
          !IsShape(l.deltanet.alpha, p.v_heads, out->dim) ||
          !IsShape(l.deltanet.beta, p.v_heads, out->dim) ||
          !IsShape(l.deltanet.conv, p.conv_channels(), p.conv_kernel) ||
          l.deltanet.decay.cols != p.v_heads ||
          l.deltanet.dt_bias.cols != p.v_heads ||
          l.deltanet.ssm_norm.cols != p.state ||
          !IsShape(l.deltanet.ssm_out, out->dim, p.inner)) {
        if (diag != nullptr) diag->status = InitStatus::kShapeMismatch;
        return InitStatus::kShapeMismatch;
      }
      out->has_recurrent = true;
    } else {
      bool has_q = false, has_k = false, has_v = false, has_out = false;
      bool has_qb = false, has_kb = false, has_vb = false;
      bool has_qn = false, has_kn = false;
      l.q = BlockWeight(file, i, "attn_q.weight"_str, &has_q);
      l.k = BlockWeight(file, i, "attn_k.weight"_str, &has_k);
      l.v = BlockWeight(file, i, "attn_v.weight"_str, &has_v);
      l.q_bias = BlockWeight(file, i, "attn_q.bias"_str, &has_qb);
      l.k_bias = BlockWeight(file, i, "attn_k.bias"_str, &has_kb);
      l.v_bias = BlockWeight(file, i, "attn_v.bias"_str, &has_vb);
      l.q_norm = BlockWeight(file, i, "attn_q_norm.weight"_str, &has_qn);
      l.k_norm = BlockWeight(file, i, "attn_k_norm.weight"_str, &has_kn);
      l.out = BlockWeight(file, i, "attn_output.weight"_str, &has_out);
      l.has_v = has_v;
      l.has_qk_norm = has_qn && has_kn;
      l.has_qkv_bias = has_qb || has_kb || has_vb;
      l.unweighted_v_norm = unweighted_v_norm;

      if (has_q && has_out) {
        l.kv_shared = (i >= first_shared);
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
        if (!l.kv_shared && !has_k) {
          if (diag != nullptr) diag->status = InitStatus::kMissingTensor;
          return InitStatus::kMissingTensor;
        }
        if (l.heads <= 0 || l.kv_heads <= 0 || l.heads % l.kv_heads != 0) {
          if (diag != nullptr) diag->status = InitStatus::kShapeMismatch;
          return InitStatus::kShapeMismatch;
        }
        const double klen = (l.is_swa && has_key_len_swa) ? key_len_swa_d
                                                          : key_len_d;
        const bool has_klen = (l.is_swa && has_key_len_swa) || has_key_len;
        if (has_klen && klen > 0) {
          l.head_dim = int64_t(klen);
        } else if (!l.kv_shared && l.k.rows % l.kv_heads == 0) {
          l.head_dim = l.k.rows / l.kv_heads;
        } else if (out->dim % l.heads == 0) {
          l.head_dim = out->dim / l.heads;
        } else {
          if (diag != nullptr) diag->status = InitStatus::kShapeMismatch;
          return InitStatus::kShapeMismatch;
        }
        if (l.q.rows == 2 * l.heads * l.head_dim) {
          l.mixer = MixerKind::kGatedAttention;
        } else if (l.q.rows == l.heads * l.head_dim) {
          l.mixer = MixerKind::kAttention;
        } else {
          if (diag != nullptr) diag->status = InitStatus::kShapeMismatch;
          return InitStatus::kShapeMismatch;
        }
        if (!l.kv_shared) {
          if (!has_v) l.v = l.k;
          if (l.k.rows != l.kv_heads * l.head_dim ||
              l.v.rows != l.kv_heads * l.head_dim) {
            if (diag != nullptr) diag->status = InitStatus::kShapeMismatch;
            return InitStatus::kShapeMismatch;
          }
        }
        if (l.out.cols != l.heads * l.head_dim) {
          if (diag != nullptr) diag->status = InitStatus::kShapeMismatch;
          return InitStatus::kShapeMismatch;
        }
        l.attn_scale = has_attn_scale
                           ? float(attn_scale_d)
                           : (is_gemma4_math
                                  ? 1.0f
                                  : float(1.0 / Sqrt(double(l.head_dim))));
        l.attn_softcap = attn_softcap_d > 0 ? float(attn_softcap_d) : 0.0f;
        const double rb = l.is_swa ? rope_base_swa_d : rope_base_d;
        const bool has_rd = l.is_swa ? has_rope_dims_swa : has_rope_dims;
        const double rd = l.is_swa ? rope_dims_swa_d : rope_dims_d;
        if (rb > 0) {
          l.use_rope = true;
          l.rope_base = rb;
          l.rope_dims = (has_rd && rd > 0) ? int64_t(rd) : l.head_dim;
          if (l.rope_dims <= 0 || l.rope_dims > l.head_dim ||
              (l.rope_dims & 1) != 0) {
            if (diag != nullptr) diag->status = InitStatus::kShapeMismatch;
            return InitStatus::kShapeMismatch;
          }
        }
        l.kv_fp32_only = (l.head_dim > 256 || l.sliding_window > 0 ||
                          l.attn_softcap > 0.0f || l.unweighted_v_norm);
        if (l.kv_shared) {
          l.has_qk_norm = has_qn;
        }
      } else if (has_q || has_k || has_v || has_out) {
        if (diag != nullptr) diag->status = InitStatus::kMissingTensor;
        return InitStatus::kMissingTensor;
      }
    }

    bool has_gate = false, has_up = false, has_down = false;
    l.gate = BlockWeight(file, i, "ffn_gate.weight"_str, &has_gate);
    l.up = BlockWeight(file, i, "ffn_up.weight"_str, &has_up);
    l.down = BlockWeight(file, i, "ffn_down.weight"_str, &has_down);
    if (has_gate && has_up && has_down) {
      l.ffn = use_geglu ? FfnKind::kGeGlu : FfnKind::kSwiGlu;
      l.ffn_dim = l.up.rows;
      if (l.gate.rows != l.ffn_dim || l.down.cols != l.ffn_dim) {
        if (diag != nullptr) diag->status = InitStatus::kShapeMismatch;
        return InitStatus::kShapeMismatch;
      }
    } else if (!has_gate && has_up && has_down) {
      l.ffn = FfnKind::kRelu2;
      l.ffn_dim = l.up.rows;
      if (l.down.cols != l.ffn_dim) {
        if (diag != nullptr) diag->status = InitStatus::kShapeMismatch;
        return InitStatus::kShapeMismatch;
      }
    } else if (has_gate || has_up || has_down) {
      if (diag != nullptr) diag->status = InitStatus::kMissingTensor;
      return InitStatus::kMissingTensor;
    } else if (ffn_default_d > 0) {
      l.ffn_dim = int64_t(ffn_default_d);
    }

    if (out->ple.ple_dim > 0) {
      bool pf = true;
      l.ple.inp_gate = BlockWeight(file, i, "inp_gate.weight"_str, &pf);
      l.ple.proj = BlockWeight(file, i, "proj.weight"_str, &pf);
      l.ple.post_norm = BlockWeight(file, i, "post_norm.weight"_str, &pf);
      if (!pf) {
        if (diag != nullptr) diag->status = InitStatus::kMissingTensor;
        return InitStatus::kMissingTensor;
      }
      l.has_ple = true;
    }

    bool has_out_scale = false;
    const backend::Weight sc =
        BlockWeight(file, i, "layer_output_scale.weight"_str, &has_out_scale);
    l.output_scale =
        (!has_out_scale || is_dry_run) ? 1.0f : ReadScalarF32(file, sc, 1.0f);

    out->layers[uint64_t(i)] = l;
  }

  // Optional NextN MTP draft block at index `out->layers_count`.
  if (enable_mtp && nextn_layers >= 1) {
    bool ok = true;
    const int64_t mi = out->layers_count;
    LayerRecipe m{};
    m.mixer = MixerKind::kGatedAttention;
    m.heads = int64_t(heads_d);
    m.kv_heads = kv_heads_default_d > 0 ? int64_t(kv_heads_default_d) : m.heads;
    m.head_dim = has_key_len && key_len_d > 0 ? int64_t(key_len_d)
                                              : out->dim / m.heads;
    m.rope_base = rope_base_d;
    m.rope_dims = (has_rope_dims && rope_dims_d > 0) ? int64_t(rope_dims_d)
                                                     : m.head_dim;
    m.use_rope = m.rope_base > 0;
    m.attn_norm = BlockWeight(file, mi, "attn_norm.weight"_str, &ok);
    m.has_attn_norm = true;
    m.q = BlockWeight(file, mi, "attn_q.weight"_str, &ok);
    m.k = BlockWeight(file, mi, "attn_k.weight"_str, &ok);
    m.v = BlockWeight(file, mi, "attn_v.weight"_str, &ok);
    m.q_norm = BlockWeight(file, mi, "attn_q_norm.weight"_str, &ok);
    m.k_norm = BlockWeight(file, mi, "attn_k_norm.weight"_str, &ok);
    m.out = BlockWeight(file, mi, "attn_output.weight"_str, &ok);
    m.ffn_norm = BlockWeight(file, mi, "post_attention_norm.weight"_str, &ok);
    m.has_ffn_norm = true;
    m.gate = BlockWeight(file, mi, "ffn_gate.weight"_str, &ok);
    m.up = BlockWeight(file, mi, "ffn_up.weight"_str, &ok);
    m.down = BlockWeight(file, mi, "ffn_down.weight"_str, &ok);
    out->mtp.eh_proj = BlockWeight(file, mi, "nextn.eh_proj.weight"_str, &ok);
    out->mtp.enorm = BlockWeight(file, mi, "nextn.enorm.weight"_str, &ok);
    out->mtp.hnorm = BlockWeight(file, mi, "nextn.hnorm.weight"_str, &ok);
    out->mtp.shared_head_norm =
        BlockWeight(file, mi, "nextn.shared_head_norm.weight"_str, &ok);
    const int64_t qw = m.heads * m.head_dim;
    const int64_t kvw = m.kv_heads * m.head_dim;
    m.ffn = FfnKind::kSwiGlu;
    m.ffn_dim = m.up.rows;
    if (ok && m.attn_norm.cols == out->dim && m.ffn_norm.cols == out->dim &&
        IsShape(m.q, 2 * qw, out->dim) && IsShape(m.k, kvw, out->dim) &&
        IsShape(m.v, kvw, out->dim) && IsShape(m.out, out->dim, qw) &&
        m.q_norm.cols == m.head_dim && m.k_norm.cols == m.head_dim &&
        IsShape(m.gate, m.ffn_dim, out->dim) &&
        IsShape(m.down, out->dim, m.ffn_dim) &&
        IsShape(out->mtp.eh_proj, out->dim, 2 * out->dim) &&
        out->mtp.enorm.cols == out->dim && out->mtp.hnorm.cols == out->dim &&
        out->mtp.shared_head_norm.cols == out->dim) {
      out->has_mtp = true;
      out->mtp_block = m;
    }
  }

  if (diag != nullptr) diag->status = InitStatus::kOk;
  return InitStatus::kOk;
}

}  // namespace odana::models
