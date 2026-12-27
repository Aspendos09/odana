// Declarative header-only model recipe derived from GGUF metadata and tensor
// names (ARCHITECTURE 18.1, 18.4). Zero weight reads: inspects only
// gguf::File headers and produces a per-layer compute graph specification
// using method-oriented blocks (deltanet, ple, attention, gated attention,
// FFN) that GraphModel executes on any backend.
//
// No libc/STL headers (wasm32-freestanding safe; zero raw owning pointers).
//
// Extending: add a new recognized tensor suffix or mixer/FFN kind here and its
// execution branch in graph_model.cpp.

#pragma once

#include <stdint.h>

#include "backend/backend.h"
#include "base/bytes.h"
#include "base/heap.h"
#include "gguf/gguf.h"
#include "models/blocks/deltanet.h"
#include "models/blocks/ple.h"
#include "models/gguf_lookup.h"
#include "models/model.h"

namespace odana::models {

/// Per-layer sequence mixer block kind.
enum class MixerKind : uint8_t {
  kNone,
  kAttention,
  kGatedAttention,
  kDeltaNet,
};

/// Per-layer feed-forward block kind.
enum class FfnKind : uint8_t {
  kNone,
  kSwiGlu,
  kGeGlu,
  kRelu2,
};

/// Human-readable name for a MixerKind.
constexpr const char* MixerKindName(MixerKind kind) {
  switch (kind) {
    case MixerKind::kNone:
      return "none";
    case MixerKind::kAttention:
      return "attention";
    case MixerKind::kGatedAttention:
      return "gated_attention";
    case MixerKind::kDeltaNet:
      return "deltanet";
  }
  return "unknown";
}

/// Human-readable name for an FfnKind.
constexpr const char* FfnKindName(FfnKind kind) {
  switch (kind) {
    case FfnKind::kNone:
      return "none";
    case FfnKind::kSwiGlu:
      return "swiglu";
    case FfnKind::kGeGlu:
      return "geglu";
    case FfnKind::kRelu2:
      return "relu2";
  }
  return "unknown";
}

/// Trivial per-layer specification (safe for AllocateSpan).
struct LayerRecipe {
  MixerKind mixer;
  FfnKind ffn;
  bool has_attn_norm;
  bool has_post_attn_norm;
  bool has_ffn_norm;
  bool has_post_ffn_norm;
  bool has_qk_norm;
  bool has_v;
  bool has_qkv_bias;
  bool use_rope;
  bool is_swa;
  bool kv_shared;
  bool unweighted_v_norm;
  bool kv_fp32_only;
  bool has_ple;
  int32_t kv_source;
  int64_t heads;
  int64_t kv_heads;
  int64_t head_dim;
  int64_t rope_dims;
  int64_t ffn_dim;
  int32_t sliding_window;
  float attn_scale;
  float attn_softcap;
  float output_scale;
  double rope_base;
  backend::Weight attn_norm, q, k, v, q_bias, k_bias, v_bias, q_norm, k_norm,
      out, post_attn_norm;
  backend::Weight ffn_norm, gate, up, down, post_ffn_norm;
  blocks::DeltaNetWeights deltanet;
  blocks::DensePleLayerWeights ple;

  /// True when this layer matches Qwen3's fused QkvNormRope fast path.
  [[nodiscard]] constexpr bool uses_fused_qkv_norm_rope(
      bool rope_normal_pairs) const {
    return mixer == MixerKind::kAttention && has_qk_norm && use_rope &&
           !rope_normal_pairs && has_v && !has_qkv_bias &&
           !unweighted_v_norm && !kv_shared && !kv_fp32_only &&
           rope_dims == head_dim && !has_post_attn_norm && has_attn_norm;
  }

  /// True when this layer owns a KV cache pair.
  [[nodiscard]] constexpr bool owns_kv() const {
    return (mixer == MixerKind::kAttention && !kv_shared) ||
           mixer == MixerKind::kGatedAttention;
  }

  /// True when this layer uses any attention mixer (including shared KV).
  [[nodiscard]] constexpr bool uses_attention() const {
    return mixer == MixerKind::kAttention ||
           mixer == MixerKind::kGatedAttention;
  }
};

/// Whole-model declarative specification extracted from GGUF headers.
struct ModelRecipe {
  Name arch;
  int64_t dim = 0;
  int64_t layers_count = 0;
  int64_t nextn_layers = 0;
  int64_t trained_context = 0;
  int64_t vocab = 0;
  int64_t hadamard_block_size = 0;
  int64_t mrope_sections[3] = {};
  float eps = 0.0f;
  float final_softcap = 0.0f;
  float embed_scale = 1.0f;
  bool tied_output = false;
  bool rope_normal_pairs = false;
  bool has_recurrent = false;
  bool has_mrope = false;
  bool has_mtp = false;
  backend::Weight embed{}, output_norm{}, output{};
  blocks::DeltaNetParams deltanet{};
  blocks::DensePleWeights ple{};
  blocks::MtpWeights mtp{};
  LayerRecipe mtp_block{};
  Span<LayerRecipe> layers;
};

inline constexpr uint32_t kMaxUnrecognizedTensors = 16;

/// Strips a leading "blk.<digits>." prefix so diagnostics deduplicate
/// repeating block tensor families across layers (e.g. blk.0..blk.51).
inline Str StripBlockPrefix(Str s) {
  if (s.size > 5 && s.data[0] == 'b' && s.data[1] == 'l' && s.data[2] == 'k' &&
      s.data[3] == '.') {
    uint64_t p = 4;
    while (p < s.size && s.data[p] >= '0' && s.data[p] <= '9') ++p;
    if (p > 4 && p + 1 < s.size && s.data[p] == '.') {
      return {s.data + p + 1, s.size - (p + 1)};
    }
  }
  return s;
}

/// Diagnostics emitted by DeriveRecipeFromGguf on failure (no heap needed).
struct RecipeDiagnostic {
  InitStatus status = InitStatus::kOk;
  Name missing_key;
  Name unrecognized[kMaxUnrecognizedTensors] = {};
  uint32_t unrecognized_count = 0;

  void AddUnrecognized(Str name) {
    const Str suffix = StripBlockPrefix(name);
    for (uint32_t i = 0; i < unrecognized_count; ++i) {
      const Str existing = StripBlockPrefix(unrecognized[i].view());
      if (existing.size != suffix.size) continue;
      bool match = true;
      for (uint64_t c = 0; c < suffix.size; ++c) {
        if (existing.data[c] != suffix.data[c]) {
          match = false;
          break;
        }
      }
      if (match) return;
    }
    if (unrecognized_count >= kMaxUnrecognizedTensors) return;
    Name entry;
    entry.Add(name);
    unrecognized[unrecognized_count++] = entry;
  }
};

/// Returns the first override whose key is not supported for `arch` or whose
/// type does not match the expected field type; nullptr when all are valid.
[[nodiscard]] const KvOverride* UnusableRecipeOverride(
    Str arch, Span<const KvOverride> overrides);

/// Derives a complete ModelRecipe from GGUF headers alone (zero weight reads,
/// except optional scalar F32 layer_output_scale when `!is_dry_run`).
/// Returns InitStatus::kUnsupportedBackend when any trunk tensor name is
/// unrecognized, preventing silent omission of unknown ops/weights.
[[nodiscard]] InitStatus DeriveRecipeFromGguf(
    const gguf::File& file, Allocator& allocator, ModelRecipe* out,
    RecipeDiagnostic* diag = nullptr, Span<const KvOverride> overrides = {},
    bool is_dry_run = true, bool enable_mtp = false);

}  // namespace odana::models
