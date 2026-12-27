// Runtime GLSL -> SPIR-V shader JIT with RAM-only compilation (/dev/shm) and
// optional opt-in disk cache (ARCHITECTURE 18.2). No Vulkan headers required.
//
// Inputs: ShaderJitKey (template filename under shader_dir + #define pairs).
// Outputs: validated SPIR-V word vector (magic 0x07230203) and cache stats.
// Leaves to others: turning SPIR-V words into VkPipeline (vk_pipelines.cpp).
//
// Zero NVMe wear by default: temporary SPIR-V outputs live in /dev/shm on Linux
// and are unlinked immediately via RAII. Disk caching activates only when
// explicitly requested (constructor arg or ODANA_SHADER_CACHE_DIR).
//
// Extending: add a new fused .comp template in native/vulkan/shaders/ and
// helper define builders here.

#ifndef ODANA_NATIVE_VULKAN_VK_SHADER_JIT_H_
#define ODANA_NATIVE_VULKAN_VK_SHADER_JIT_H_

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace odana::vulkan {

inline constexpr uint32_t kSpirvMagic = 0x07230203u;

/// Bitmask flags selecting stages in fused_pointwise.comp.
inline constexpr uint32_t kFpWithBias = 1u << 0;
inline constexpr uint32_t kFpActSilu = 1u << 1;
inline constexpr uint32_t kFpActGeluTanh = 1u << 2;
inline constexpr uint32_t kFpActRelu2 = 1u << 3;
inline constexpr uint32_t kFpWithScale = 1u << 4;
inline constexpr uint32_t kFpWithSoftcap = 1u << 5;
inline constexpr uint32_t kFpWithResidual = 1u << 6;

struct ShaderJitKey {
  std::string template_name;
  std::vector<std::pair<std::string, std::string>> defines;
};

struct ShaderJitStats {
  uint64_t compiles = 0;
  uint64_t mem_hits = 0;
  uint64_t disk_hits = 0;
};

/// Builds a ShaderJitKey for fused_pointwise.comp from FusedPointwiseFlags.
ShaderJitKey MakeFusedPointwiseKey(uint32_t flags);

/// Parses comma-separated "NAME=VALUE,NAME2" defines into key/value pairs.
std::vector<std::pair<std::string, std::string>> ParseDefinesCsv(
    std::string_view csv);

class ShaderJit {
 public:
  /// shader_dir: directory containing .comp templates (empty: auto-detect).
  /// disk_cache_dir: opt-in disk cache directory (empty: check
  /// ODANA_SHADER_CACHE_DIR, else RAM-only).
  explicit ShaderJit(std::string shader_dir = {},
                     std::string disk_cache_dir = {});

  /// Canonical order-independent 64-bit FNV-1a hash over template, source, and
  /// sorted defines.
  [[nodiscard]] uint64_t HashKey(const ShaderJitKey& key,
                                 std::string_view source) const;

  /// Loads `key.template_name` from shader_dir and compiles (or retrieves from
  /// memory / opt-in disk cache). Returns std::nullopt with *err_out on error.
  [[nodiscard]] std::optional<std::vector<uint32_t>> CompileFile(
      const ShaderJitKey& key, std::string* err_out = nullptr,
      uint64_t* hash_out = nullptr);

  /// Compiles GLSL source text directly with `defines`.
  [[nodiscard]] std::optional<std::vector<uint32_t>> CompileSource(
      std::string_view cache_tag, std::string_view glsl_source,
      const std::vector<std::pair<std::string, std::string>>& defines,
      std::string* err_out = nullptr, uint64_t* hash_out = nullptr);

  [[nodiscard]] const ShaderJitStats& stats() const { return stats_; }
  void ResetStats() { stats_ = {}; }

 private:
  [[nodiscard]] std::string ResolveShaderDir() const;
  [[nodiscard]] std::string ResolveGlslang() const;
  [[nodiscard]] std::string DiskCachePath(uint64_t hash) const;
  [[nodiscard]] std::optional<std::vector<uint32_t>> LoadFromDisk(
      uint64_t hash) const;
  void SaveToDisk(uint64_t hash, const std::vector<uint32_t>& words) const;

  std::string shader_dir_;
  std::string disk_cache_dir_;
  std::map<uint64_t, std::vector<uint32_t>> mem_cache_;
  ShaderJitStats stats_{};
};

}  // namespace odana::vulkan

#endif  // ODANA_NATIVE_VULKAN_VK_SHADER_JIT_H_
