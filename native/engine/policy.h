// Property-based performance policy (ARCHITECTURE 16.6): derives KV cache
// format defaults, MoE expert VRAM placement, and context limits purely from
// generic ModelProperties extracted from GGUF headers and verified quality
// gates (docs/quality.md: KL < 0.01). No model architecture names in policy
// logic.
//
// Inputs: ModelProperties, free VRAM bytes, fast_math flag, QualityTable.
// Outputs: EnginePolicy (kv_q8_default, moe_gpu_layers, max_context).
// Leaves to others: applying the policy in Engine::Load (engine.cpp) and
// vk_plan.cpp.
//
// Extending: add a new quality-gated format or property field here without
// branching on general.architecture strings.

#ifndef ODANA_NATIVE_ENGINE_POLICY_H_
#define ODANA_NATIVE_ENGINE_POLICY_H_

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "gguf/gguf.h"

namespace odana::engine {

inline constexpr double kQualityKlThreshold = 0.01;
inline constexpr int64_t kPolicyActivationReserveBytes = int64_t(512) << 20;
inline constexpr double kPolicyF16KvBytesPerValue = 2.0;
inline constexpr double kPolicyQ8KvBytesPerValue = 144.0 / 128.0;

/// Generic, architecture-name-free properties read from GGUF metadata headers.
struct ModelProperties {
  std::string model_name;  // general.name or filename stem
  std::string file_stem;   // filename stem (often carries quant suffix)
  int64_t trunk_blocks = 0;
  int64_t nextn_layers = 0;
  int64_t trained_context = 0;
  int64_t total_weight_bytes = 0;
  int64_t non_expert_bytes = 0;
  std::vector<int64_t> expert_bytes_per_block;
  int64_t kv_values_per_token = 0;
  int64_t extra_context_bytes_per_token = 0;  // e.g. indexer raw + pooled keys
  bool has_moe_experts = false;
  bool host_only_embedding = false;  // PLE / massive table kept on host
};

struct QualityEntry {
  std::string model_pattern;
  std::string format;   // e.g. "kv_q8", "kv_f16"
  std::string backend;  // "vulkan", "cpu", or "" (generic)
  double max_kl = 1.0;
};

struct QualityTable {
  std::vector<QualityEntry> entries;

  /// Loads verified entries from docs/quality.md markdown table text.
  bool LoadFromMarkdown(std::string_view text);

  /// Loads compiled-in mirror of verified docs/quality.md rows.
  void LoadDefaults();

  /// Loads from `ODANA_QUALITY_FILE` if set (fail closed), else reads
  /// `docs/quality.md` if present, else falls back to `LoadDefaults()`.
  void LoadFromEnvOrDefaults();

  /// True when `model_name` has a verified `format` entry for `backend` with
  /// KL < 0.01 (and no matching entry >= 0.01).
  [[nodiscard]] bool AllowsDefault(std::string_view model_name,
                                   std::string_view format,
                                   std::string_view backend = "vulkan") const;

  /// True when `model_name` and/or `file_stem` match a verified `format` entry
  /// for `backend` with worst KL < 0.01 across all matches.
  [[nodiscard]] bool AllowsDefaultForModel(
      std::string_view model_name, std::string_view file_stem,
      std::string_view format, std::string_view backend = "vulkan") const;
};

struct EnginePolicy {
  bool kv_q8_default = false;
  bool hybrid_kv = false;
  int64_t kv_vram_budget_bytes = -1;  // -1 = unlimited (all KV in VRAM)
  int64_t moe_gpu_layers = -1;        // -1 = all experts in VRAM
  int32_t max_context = 0;
  int64_t context_bytes = 0;
};

/// Extracts ModelProperties from a GGUF header (reads zero weight bytes).
[[nodiscard]] ModelProperties ExtractModelProperties(
    const gguf::File& file, std::string_view file_path = {});

/// Bytes needed for `context` positions under the given KV value width.
[[nodiscard]] int64_t EstimateContextBytes(const ModelProperties& props,
                                           int64_t context,
                                           double kv_bytes_per_value);

/// Computes placement & KV default policy purely from properties + quality.
/// host_ram_bytes > 0 enables hybrid VRAM+RAM KV spill when context exceeds VRAM.
[[nodiscard]] EnginePolicy ComputePolicy(const ModelProperties& props,
                                         int64_t free_vram_bytes,
                                         bool fast_math,
                                         int32_t requested_context,
                                         const QualityTable& quality,
                                         int64_t host_ram_bytes = 0);

}  // namespace odana::engine

#endif  // ODANA_NATIVE_ENGINE_POLICY_H_
