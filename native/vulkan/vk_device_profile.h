// Device profile and per-family tuning for the Vulkan backend (ARCHITECTURE
// 5.3.11). Pure, constexpr, no Vulkan headers: CreateDevice fills DeviceFacts
// once, and everything else here is decided from those facts, so it is tested
// at compile time (vk_device_profile.cpp) without any GPU.
//
// Input: DeviceFacts (vendor id, subgroup sizes, features). Output: the GPU
// family, a Tuning (values kernels are tuned by), the subgroup size to require
// per pipeline, and whether a pipeline can run correctly at all.
// Leaves to others: reading the facts from Vulkan (vk_backend.cpp), creating
// pipelines with the chosen sizes (vk_pipelines.cpp).
//
// Extending: a new tunable is one Tuning field, its value per family in
// TuningFor, one key in ApplyTuneOverrides and static_asserts in
// vk_device_profile.cpp. A new family is one GpuFamily value, one branch in
// ClassifyFamily and one name in FamilyName.

#ifndef ODANA_NATIVE_VULKAN_VK_DEVICE_PROFILE_H_
#define ODANA_NATIVE_VULKAN_VK_DEVICE_PROFILE_H_

#include <cstdint>
#include <string>

namespace odana::vulkan {

// PCI / Khronos vendor ids (VkPhysicalDeviceProperties::vendorID).
inline constexpr uint32_t kVendorAmd = 0x1002;
inline constexpr uint32_t kVendorNvidia = 0x10DE;
inline constexpr uint32_t kVendorIntel = 0x8086;
inline constexpr uint32_t kVendorArm = 0x13B5;
inline constexpr uint32_t kVendorQualcomm = 0x5143;
inline constexpr uint32_t kVendorBroadcom = 0x14E4;
inline constexpr uint32_t kVendorApple = 0x106B;
inline constexpr uint32_t kVendorImagination = 0x1010;
inline constexpr uint32_t kVendorMesa = 0x10005;  // VK_VENDOR_ID_MESA

// Element-wise kernels (bias_gelu.comp): threads per workgroup by default
// (every kernel's value on the RX 6700 XT) and the smallest accepted (half a
// Mali/V3D subgroup group would leave lanes idle below this).
inline constexpr uint32_t kDefaultElementThreads = 256;
inline constexpr uint32_t kMinElementThreads = 16;

// FP16 GEMM (mul_mm_bf16_f16.comp) tile, rows = tokens per workgroup, set by
// specialization constants (ARCHITECTURE 5.3.11). Default: the RX 6700 XT
// tuning. Each thread holds 4 tokens and tile / 8 rows (8 thread rows), so
// threads = 2 x tile. Range: 16 is the smallest tile with a full 32-lane
// workgroup; 128 already needs 256 threads and 16.9 KB of shared memory.
inline constexpr uint32_t kDefaultGemmTile = 64;
inline constexpr uint32_t kMinGemmTile = 16;
inline constexpr uint32_t kMaxGemmTile = 128;
inline constexpr uint32_t kGemmTokensPerThread = 4;  // shader: t0 = tx * 4
inline constexpr uint32_t kGemmThreadRows = 8;       // threads along rows
inline constexpr uint32_t kGemmLoadLanes = 8;        // lanes per loaded row
inline constexpr uint32_t kGemmKPairs = 16;          // BK = 32 as FP16 pairs
inline constexpr uint32_t kGemmRowPad = 4;           // shared rows + 4 (banks)

/// Specialization constants 0, 1, 2 of mul_mm_bf16_f16.comp.
struct GemmSpec {
  uint32_t threads;  // 0: threads per workgroup (local_size_x_id)
  uint32_t tile;     // 1: rows = tokens per workgroup
  uint32_t tx_bits;  // 2: log2(threads along tokens)
};

/// Threads per workgroup of the FP16 GEMM with `tile`.
constexpr uint32_t GemmThreads(uint32_t tile) {
  return kGemmThreadRows * tile / kGemmTokensPerThread;
}

/// The specialization constants for `tile` (a power of two).
constexpr GemmSpec GemmSpecFor(uint32_t tile) {
  uint32_t bits = 0;
  while ((1u << bits) * kGemmTokensPerThread < tile) ++bits;
  return GemmSpec{GemmThreads(tile), tile, bits};
}

/// Shared memory of the FP16 GEMM with `tile`, bytes (shW + shX of uints).
constexpr uint32_t GemmSharedBytes(uint32_t tile) {
  return 2 * kGemmKPairs * (tile + kGemmRowPad) * uint32_t(sizeof(uint32_t));
}

/// True when the shader's layout holds for `tile` (the checks its #error
/// lines made when the tile was a macro): a power of two in [kMinGemmTile,
/// kMaxGemmTile] whose derived thread grid covers the tile exactly.
constexpr bool GemmTileValid(uint32_t tile) {
  if (tile < kMinGemmTile || tile > kMaxGemmTile || (tile & (tile - 1)) != 0) {
    return false;
  }
  const GemmSpec s = GemmSpecFor(tile);
  const uint32_t tx = 1u << s.tx_bits;
  const uint32_t ty = s.threads / tx;
  const uint32_t tm = s.tile / ty;
  const uint32_t load_rows = s.threads / kGemmLoadLanes;
  return tx * kGemmTokensPerThread == s.tile && ty * tm == s.tile &&
         load_rows * (s.tile / load_rows) == s.tile;
}

// AMD subgroup sizes: RDNA runs wave32 and wave64, GCN only wave64.
inline constexpr uint32_t kAmdWave32 = 32;
inline constexpr uint32_t kAmdWave64 = 64;

/// What the backend knows about the device, read once in CreateDevice.
struct DeviceFacts {
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;
  bool is_cpu = false;          // VK_PHYSICAL_DEVICE_TYPE_CPU (Lavapipe, ...)
  uint32_t subgroup_size = 0;   // default subgroup size, lanes
  uint32_t min_subgroup = 0;    // with size control: smallest requirable size
  uint32_t max_subgroup = 0;    // with size control: largest requirable size
  bool size_control = false;    // compute shaders may require a subgroup size
  bool fp16 = false;            // FP16 kernels enabled
  bool int_dot = false;         // DP4A (integer dot product) kernels enabled
  uint32_t max_workgroup_threads = 0;  // maxComputeWorkGroupInvocations, 0 = ?
  uint32_t max_shared_bytes = 0;       // maxComputeSharedMemorySize, 0 = ?
};

/// Coarse GPU family: enough to pick tuning values, not a model list.
enum class GpuFamily : uint8_t {
  kUnknown,
  kSoftware,
  kAmdRdna,
  kAmdGcn,
  kNvidia,
  kIntel,
  kArmMali,
  kQualcommAdreno,
  kBroadcomV3d,
  kApple,
  kImagination,
};

/// Values kernels are tuned by. Each field documents its unit.
struct Tuning {
  /// Subgroup size (lanes) required by the kernels tuned for wave32 on RDNA2
  /// (MMQ GEMM, attention, MoE decode, ...); 0 = the driver's choice.
  uint32_t wave = 0;
  /// Threads per workgroup of the element-wise kernels (bias_gelu.comp, a
  /// specialization constant): a power of two in [kMinElementThreads, the
  /// device's maxComputeWorkGroupInvocations].
  uint32_t element_threads = kDefaultElementThreads;
  /// FP16 GEMM tile, rows = tokens per workgroup (GemmTileValid; one SPIR-V,
  /// specialization constants GemmSpecFor).
  uint32_t gemm_tile = kDefaultGemmTile;
};

/// The family of a device, from its capabilities (vendor id plus subgroup
/// sizes) rather than a device-id table, so new cards need no table entry.
constexpr GpuFamily ClassifyFamily(const DeviceFacts& f) {
  if (f.is_cpu || f.vendor_id == kVendorMesa) return GpuFamily::kSoftware;
  switch (f.vendor_id) {
    case kVendorAmd: {
      // RDNA can run wave32; GCN reports (and only runs) wave64.
      const uint32_t smallest = f.size_control ? f.min_subgroup : f.subgroup_size;
      return smallest <= kAmdWave32 ? GpuFamily::kAmdRdna : GpuFamily::kAmdGcn;
    }
    case kVendorNvidia:
      return GpuFamily::kNvidia;
    case kVendorIntel:
      return GpuFamily::kIntel;
    case kVendorArm:
      return GpuFamily::kArmMali;
    case kVendorQualcomm:
      return GpuFamily::kQualcommAdreno;
    case kVendorBroadcom:
      return GpuFamily::kBroadcomV3d;
    case kVendorApple:
      return GpuFamily::kApple;
    case kVendorImagination:
      return GpuFamily::kImagination;
    default:
      return GpuFamily::kUnknown;
  }
}

/// Default tuning of a device. RDNA keeps the values every kernel was tuned
/// with on the RX 6700 XT, so its speed does not change.
constexpr Tuning TuningFor(const DeviceFacts& f) {
  Tuning t{};
  switch (ClassifyFamily(f)) {
    case GpuFamily::kAmdRdna:
    case GpuFamily::kNvidia:  // warps are 32 lanes
    case GpuFamily::kApple:   // SIMD groups are 32 lanes
      t.wave = 32;
      break;
    case GpuFamily::kAmdGcn:
    case GpuFamily::kQualcommAdreno:  // waves of 64 (or 128)
      t.wave = 64;
      break;
    case GpuFamily::kIntel:        // SIMD16 is the common compute width
    case GpuFamily::kArmMali:      // Valhall warps are 16 lanes
    case GpuFamily::kBroadcomV3d:  // 16-wide QPU groups (Raspberry Pi 5)
      t.wave = 16;
      break;
    case GpuFamily::kImagination:
    case GpuFamily::kSoftware:
    case GpuFamily::kUnknown:
      t.wave = 0;  // driver's choice
      break;
  }
  // Not measured per family yet (ARCHITECTURE 5.3.11): today's value, within
  // the device limit.
  if (f.max_workgroup_threads != 0 && t.element_threads > f.max_workgroup_threads) {
    t.element_threads = f.max_workgroup_threads;
  }
  return t;
}

/// True when t can run on the device: element_threads is a power of two in
/// [kMinElementThreads, max_workgroup_threads], gemm_tile passes
/// GemmTileValid and its threads and shared memory fit the device (limits
/// that are 0, i.e. unknown, are not checked).
constexpr bool TuningValid(const Tuning& t, const DeviceFacts& f) {
  const uint32_t e = t.element_threads;
  if (e < kMinElementThreads || (e & (e - 1)) != 0) return false;
  const uint32_t g = t.gemm_tile;
  if (!GemmTileValid(g)) return false;
  const uint32_t limit = f.max_workgroup_threads;
  if (limit != 0 && (e > limit || GemmThreads(g) > limit)) return false;
  return f.max_shared_bytes == 0 || GemmSharedBytes(g) <= f.max_shared_bytes;
}

namespace profile_detail {

constexpr bool IsSpace(char c) { return c == ' ' || c == '\t'; }

/// [begin, end) without surrounding spaces.
constexpr void Trim(const char*& begin, const char*& end) {
  while (begin < end && IsSpace(*begin)) ++begin;
  while (end > begin && IsSpace(end[-1])) --end;
}

/// True when [begin, end) spells word exactly.
constexpr bool Equals(const char* begin, const char* end, const char* word) {
  for (; begin < end; ++begin, ++word) {
    if (*word == '\0' || *word != *begin) return false;
  }
  return *word == '\0';
}

/// Decimal value of [begin, end); false when empty or not all digits.
constexpr bool ParseUint(const char* begin, const char* end, uint32_t* out) {
  if (begin == end) return false;
  uint64_t v = 0;
  for (; begin < end; ++begin) {
    if (*begin < '0' || *begin > '9') return false;
    v = v * 10 + uint64_t(*begin - '0');
    if (v > 0xFFFFFFFFu) return false;
  }
  *out = uint32_t(v);
  return true;
}

/// Applies one "key=value" item; false for an unknown key or a bad value.
constexpr bool ApplyItem(const char* begin, const char* end, Tuning* t) {
  Trim(begin, end);
  if (begin == end) return true;  // empty item (e.g. trailing comma)
  const char* eq = begin;
  while (eq < end && *eq != '=') ++eq;
  if (eq == end) return false;
  const char* key_end = eq;
  const char* value = eq + 1;
  const char* key = begin;
  Trim(key, key_end);
  Trim(value, end);
  uint32_t v = 0;
  if (!ParseUint(value, end, &v)) return false;
  if (Equals(key, key_end, "wave")) {
    t->wave = v;
    return true;
  }
  if (Equals(key, key_end, "element_threads")) {
    t->element_threads = v;
    return true;
  }
  if (Equals(key, key_end, "gemm_tile")) {
    t->gemm_tile = v;
    return true;
  }
  return false;
}

}  // namespace profile_detail

/// Applies ODANA_VK_TUNE text ("key=value,key=value") to t. Returns false at
/// the first unknown key or malformed value, so a typo is reported instead of
/// silently ignored. Null or empty text changes nothing.
constexpr bool ApplyTuneOverrides(const char* text, Tuning* t) {
  if (text == nullptr) return true;
  const char* item = text;
  const char* p = text;
  for (;; ++p) {
    if (*p == ',' || *p == '\0') {
      if (!profile_detail::ApplyItem(item, p, t)) return false;
      if (*p == '\0') return true;
      item = p + 1;
    }
  }
}

/// The subgroup size to require for one pipeline, and whether it can run.
struct SubgroupChoice {
  uint32_t require = 0;  // 0: require nothing (the driver's choice is safe)
  bool ok = false;       // false: the kernel would be wrong on this device
};

/// Picks the subgroup size for a pipeline that prefers `want` lanes (0 = no
/// preference) and is correct only with at least `min_needed` lanes (e.g. the
/// cluster size of its subgroupClustered* reductions; 1 = any).
/// With size control: `want` when it is requirable and >= min_needed; else
/// nothing when every requirable size is enough; else the smallest requirable
/// power of two >= min_needed. Without size control the fixed size must be
/// >= min_needed.
constexpr SubgroupChoice PickSubgroup(uint32_t want, uint32_t min_needed,
                                      const DeviceFacts& f) {
  if (!f.size_control) return {0, f.subgroup_size >= min_needed};
  if (want != 0 && want >= min_needed && f.min_subgroup <= want &&
      want <= f.max_subgroup) {
    return {want, true};
  }
  if (f.min_subgroup >= min_needed) return {0, true};
  for (uint32_t s = f.min_subgroup; s != 0 && s <= f.max_subgroup; s *= 2) {
    if (s >= min_needed) return {s, true};
  }
  return {0, false};
}

/// Short lowercase name of a family ("amd-rdna", "software", ...).
const char* FamilyName(GpuFamily family);

/// One line: family, ids, subgroup sizes, features and tuning values.
std::string DescribeProfile(const DeviceFacts& facts, const Tuning& tuning);

}  // namespace odana::vulkan

#endif  // ODANA_NATIVE_VULKAN_VK_DEVICE_PROFILE_H_
