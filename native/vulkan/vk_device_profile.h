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

// Int8 MMQ GEMM (mul_mmq_*.comp) tile, set by specialization constants
// (ARCHITECTURE 5.3.11). Default: the RX 6700 XT tuning (RESEARCH 11.8: 4 x 8
// per thread at ~107 VGPRs; 4 x 16 spilled). Threads = rows per workgroup
// (one weight row loaded per thread); each thread holds mmq_tm rows x mmq_tn
// tokens, so a workgroup covers threads rows x (tm * tn) tokens.
inline constexpr uint32_t kDefaultMmqThreads = 128;
inline constexpr uint32_t kDefaultMmqTm = 4;
inline constexpr uint32_t kDefaultMmqTn = 8;
// Fallback for devices with Vulkan's guaranteed 16 KB of shared memory (V3D,
// ...): the default needs up to 25 KB (MmqSharedBytes), 64 rows x 16 tokens
// about 12 KB.
inline constexpr uint32_t kSmallMmqThreads = 64;
inline constexpr uint32_t kSmallMmqTn = 4;
inline constexpr uint32_t kMinMmqThreads = 32;   // smallest row tile kept
inline constexpr uint32_t kMaxMmqThreads = 256;  // shared memory grows with it
inline constexpr uint32_t kMaxMmqTm = 8;         // register tile limits: the
inline constexpr uint32_t kMaxMmqTn = 16;        // accumulators are tm * tn
inline constexpr uint32_t kMmqBlocksPerStep = 4;  // kBkStep: blocks per barrier
inline constexpr uint32_t kMmqQ8Words = 9;        // uints per Q8_1 block
// Largest shared bytes per weight row and block step (mul_mmq_q5k/q6k: two
// uvec4 of quants + one vec2 of scales), and per token (q6k/q8_0 stage the
// Q8_1 input: kMmqBlocksPerStep blocks of kMmqQ8Words uints).
inline constexpr uint32_t kMmqRowBytes = 2 * 16 + 8;
inline constexpr uint32_t kMmqTokenBytes = kMmqBlocksPerStep * kMmqQ8Words * 4;

/// Specialization constants 0, 1, 2 of mul_mmq_*.comp.
struct MmqSpec {
  uint32_t threads;  // 0: threads = rows per workgroup (local_size_x_id)
  uint32_t tn;       // 1: tokens per thread
  uint32_t tm;       // 2: rows per thread
};

/// Tokens per workgroup of the MMQ GEMM (the shader's kBN).
constexpr uint32_t MmqTokenTile(const MmqSpec& s) { return s.tm * s.tn; }

/// Upper bound of the MMQ kernels' shared memory, bytes.
constexpr uint32_t MmqSharedBytes(const MmqSpec& s) {
  return kMmqBlocksPerStep * s.threads * kMmqRowBytes +
         MmqTokenTile(s) * kMmqTokenBytes;
}

/// True when the shaders' layout holds: threads a power of two in
/// [kMinMmqThreads, kMaxMmqThreads], tm a power of two up to kMaxMmqTm that
/// divides threads, tn in [1, kMaxMmqTn], and the Q8_1 staging loop of
/// mul_mmq_q6k / q8_0 ((kBN * 36 words) / threads iterations) exact.
constexpr bool MmqTileValid(const MmqSpec& s) {
  const auto pow2 = [](uint32_t v) { return v != 0 && (v & (v - 1)) == 0; };
  if (!pow2(s.threads) || s.threads < kMinMmqThreads ||
      s.threads > kMaxMmqThreads) {
    return false;
  }
  if (!pow2(s.tm) || s.tm > kMaxMmqTm || s.threads % s.tm != 0) return false;
  if (s.tn == 0 || s.tn > kMaxMmqTn) return false;
  const uint32_t words = MmqTokenTile(s) * kMmqBlocksPerStep * kMmqQ8Words;
  return words % s.threads == 0;
}

// Matvec kernels (linear_*, gate_up_q4k*, qkv_q4k*, moe_iq): rows per
// workgroup, one 32-lane group each (specialization constant 0). Default:
// the RX 6700 XT tuning (4 wave32s per workgroup); at most 16 (512 threads),
// and a power of two so it divides the 32 rows of a Q8_1 block that
// gate_up_q4k_dp4a counts workgroups over.
inline constexpr uint32_t kDefaultMatvecRows = 4;
inline constexpr uint32_t kMaxMatvecRows = 16;
inline constexpr uint32_t kMatvecLanes = 32;  // threads per row

/// True for a power of two in [1, kMaxMatvecRows].
constexpr bool MatvecRowsValid(uint32_t rows) {
  return rows != 0 && rows <= kMaxMatvecRows && (rows & (rows - 1)) == 0;
}

/// Workgroups for `rows` output rows at `per_group` rows per workgroup.
constexpr uint64_t MatvecGroups(uint64_t rows, uint32_t per_group) {
  return (rows + per_group - 1) / per_group;
}

// K-quant prompt GEMM (mul_mm_q4k/q5k/q6k[_f16]): same thread layout as the
// FP16 GEMM above (threads = 2 x tile, GemmTileValid), FP32 shared tiles of
// 32 x (tile + 1). Default 64 = the RX 6700 XT tuning; its 16.6 KB are above
// Vulkan's guaranteed 16 KB, so such devices get 32 (TuningFor).
inline constexpr uint32_t kDefaultMulMmTile = 64;
inline constexpr uint32_t kSmallMulMmTile = 32;
inline constexpr uint32_t kMulMmK = 32;  // BK: values per k step

/// Shared memory of mul_mm_q* with `tile` (the FP32 kernels; FP16 is half).
constexpr uint32_t MulMmSharedBytes(uint32_t tile) {
  return 2 * kMulMmK * (tile + 1) * uint32_t(sizeof(float));
}

// FlashAttention (attention_fa_f16, rel_attention_fa): query rows per
// workgroup (specialization constant 0). 128 threads = 16 row groups x 8
// lanes, so rows are a multiple of 16; default 32 = the RX 6700 XT tuning.
inline constexpr uint32_t kDefaultFaRows = 32;
inline constexpr uint32_t kFaRowGroups = 16;
inline constexpr uint32_t kMaxFaRows = 64;

/// True for 16, 32 or 64 query rows.
constexpr bool FaRowsValid(uint32_t rows) {
  return rows >= kFaRowGroups && rows <= kMaxFaRows &&
         (rows & (rows - 1)) == 0;
}

// Shared memory of the large optional kernels, bytes (their `shared` arrays;
// uint words of FP16 pairs, rows padded by 4 words against bank conflicts).
// A kernel that does not fit the device is left out and its fallback runs
// (CreatePipelines), instead of failing its whole group.
inline constexpr uint32_t kFaKeys = 32;          // kBk keys per tile
inline constexpr uint32_t kFaPairStride = 16 + 4;  // shP / shVt row, words
inline constexpr uint32_t kFaD128Stride = 64 + 4;  // shQ / shK row at d128
inline constexpr uint32_t kFaD256Stride = 128 + 4;  // shQ row at d256
inline constexpr uint32_t kFaChunkDims = 128;      // K / V^T staged per chunk
inline constexpr uint32_t kWord = 4;               // bytes per uint

/// attention_fa_f16 (and _kv8) at head_dim 128: Q, P, K and V^T tiles.
constexpr uint32_t FaSharedBytesD128(uint32_t rows) {
  return kWord * (rows * (kFaD128Stride + kFaPairStride) +
                  kFaKeys * kFaD128Stride + kFaChunkDims * kFaPairStride);
}

/// attention_fa_f16_d256 (and _kv8_d256): Q, P and one K-or-V^T chunk.
constexpr uint32_t FaSharedBytesD256(uint32_t rows) {
  const uint32_t k = kFaKeys * kFaD128Stride;
  const uint32_t vt = kFaChunkDims * kFaPairStride;
  return kWord * (rows * (kFaD256Stride + kFaPairStride) + (k > vt ? k : vt));
}

/// rel_attention_fa: the d128 tiles plus R (2 uvec4) and the sink per row.
constexpr uint32_t RelFaSharedBytes(uint32_t rows) {
  return FaSharedBytesD128(rows) + rows * (2 * 16 + 4);
}

/// attention_dec_f16 / rel_attention_dec (all builds): 4 heads x 1024 key
/// scores (also the slot sums, 4 x 8 x 128 floats) plus the reduction
/// partials. 16.5 KB: above Vulkan's guaranteed 16 KB, and not a pure number
/// (the slot-sum reuse fixes the size), so 16 KB devices use the split path.
inline constexpr uint32_t kDecSharedBytes = kWord * (4 * 1024 + 4 * 32);
// Decode attention key slice (attention_dec_f16 / rel_attention_dec spec 0).
inline constexpr uint32_t kDefaultDecSlice = 1024;
inline constexpr uint32_t kMinDecSlice = 1024;
inline constexpr uint32_t kMaxDecSlice = 4096;
constexpr bool DecSliceValid(uint32_t s) {
  return s >= kMinDecSlice && s <= kMaxDecSlice && (s & (s - 1)) == 0;
}
constexpr uint32_t DecSharedBytes(uint32_t slice) {
  return kWord * (4u * slice + 4u * 32u);
}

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

// RDNA 2 ISA (Section 3.6.4): wave32 VGPR allocation granularity is 16 VGPRs
// out of 1024 VGPRs per SIMD32 (capped at 16 active waves/SIMD32).
inline constexpr uint32_t kRdna2VgprGranularity = 16;
inline constexpr uint32_t kRdna2VgprsPerSimd = 1024;
inline constexpr uint32_t kRdna2MaxWavesPerSimd = 16;

/// Theoretical active wave32 occupancy per SIMD32 on RDNA 2 for `vgprs`.
constexpr uint32_t Rdna2Wave32Occupancy(uint32_t vgprs) {
  if (vgprs == 0) return kRdna2MaxWavesPerSimd;
  const uint32_t alloc =
      ((vgprs + kRdna2VgprGranularity - 1) / kRdna2VgprGranularity) *
      kRdna2VgprGranularity;
  if (alloc > 256) return 0;  // spills / exceeds per-wave hardware cap
  const uint32_t waves = kRdna2VgprsPerSimd / alloc;
  return waves > kRdna2MaxWavesPerSimd ? kRdna2MaxWavesPerSimd : waves;
}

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
  uint32_t sdma_queues = 0;            // dedicated transfer-only queues (SDMA)
  uint32_t async_compute_queues = 0;   // dedicated compute-only queues (ACE)
  bool tmu_rgba8_snorm = false;        // VK_FORMAT_R8G8B8A8_SNORM sampled image
  bool tmu_bc4_snorm = false;          // VK_FORMAT_BC4_SNORM_BLOCK sampled image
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
  /// Int8 MMQ GEMM tile (MmqTileValid): threads = rows per workgroup, rows
  /// and tokens per thread.
  uint32_t mmq_threads = kDefaultMmqThreads;
  uint32_t mmq_tm = kDefaultMmqTm;
  uint32_t mmq_tn = kDefaultMmqTn;
  /// K-quant prompt GEMM tile (GemmTileValid, MulMmSharedBytes).
  uint32_t mulmm_tile = kDefaultMulMmTile;
  /// Matvec rows per workgroup (MatvecRowsValid).
  uint32_t matvec_rows = kDefaultMatvecRows;
  /// FlashAttention query rows per workgroup (FaRowsValid).
  uint32_t fa_rows = kDefaultFaRows;
  /// Decode attention slice size (DecSliceValid; spec constant 0).
  uint32_t dec_slice = kDefaultDecSlice;
  /// Shared memory to assume per workgroup, bytes, when below the device's
  /// (0: the device's). Simulates small devices (16 KB: the Vulkan minimum,
  /// V3D) on a larger one; the defaults are then picked for that size.
  uint32_t shared_limit = 0;
};

/// The MMQ specialization constants of `t`.
constexpr MmqSpec MmqSpecOf(const Tuning& t) {
  return MmqSpec{t.mmq_threads, t.mmq_tn, t.mmq_tm};
}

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
  // The default MMQ tile does not fit 16 KB of shared memory: before this
  // check such devices lost the int8 path (pipeline creation failed).
  if (f.max_shared_bytes != 0 &&
      MmqSharedBytes(MmqSpecOf(t)) > f.max_shared_bytes) {
    t.mmq_threads = kSmallMmqThreads;
    t.mmq_tn = kSmallMmqTn;
  }
  // Same for the K-quant GEMM (16.6 KB): without it such devices failed Init,
  // since mul_mm_q4k is a required pipeline.
  if (f.max_shared_bytes != 0 &&
      MulMmSharedBytes(t.mulmm_tile) > f.max_shared_bytes) {
    t.mulmm_tile = kSmallMulMmTile;
  }
  return t;
}

/// True when t can run on the device: element_threads is a power of two in
/// [kMinElementThreads, max_workgroup_threads], gemm_tile passes
/// and mulmm_tile GemmTileValid, the mmq_* values MmqTileValid, matvec_rows
/// MatvecRowsValid, and their threads and shared
/// memory fit the device (limits that are 0, i.e. unknown, are not checked).
constexpr bool TuningValid(const Tuning& t, const DeviceFacts& f) {
  const uint32_t e = t.element_threads;
  if (e < kMinElementThreads || (e & (e - 1)) != 0) return false;
  const uint32_t g = t.gemm_tile;
  if (!GemmTileValid(g)) return false;
  const MmqSpec m = MmqSpecOf(t);
  if (!MmqTileValid(m) || !MatvecRowsValid(t.matvec_rows) ||
      !GemmTileValid(t.mulmm_tile) || !FaRowsValid(t.fa_rows) ||
      !DecSliceValid(t.dec_slice)) {
    return false;
  }
  const uint32_t limit = f.max_workgroup_threads;
  if (limit != 0 &&
      (e > limit || GemmThreads(g) > limit || m.threads > limit ||
       t.matvec_rows * kMatvecLanes > limit ||
       GemmThreads(t.mulmm_tile) > limit)) {
    return false;
  }
  const uint32_t shared = f.max_shared_bytes;
  return shared == 0 ||
         (GemmSharedBytes(g) <= shared && MmqSharedBytes(m) <= shared &&
          MulMmSharedBytes(t.mulmm_tile) <= shared);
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
  if (Equals(key, key_end, "mmq_threads")) {
    t->mmq_threads = v;
    return true;
  }
  if (Equals(key, key_end, "mmq_tm")) {
    t->mmq_tm = v;
    return true;
  }
  if (Equals(key, key_end, "mmq_tn")) {
    t->mmq_tn = v;
    return true;
  }
  if (Equals(key, key_end, "mulmm_tile")) {
    t->mulmm_tile = v;
    return true;
  }
  if (Equals(key, key_end, "fa_rows")) {
    t->fa_rows = v;
    return true;
  }
  if (Equals(key, key_end, "dec_slice")) {
    t->dec_slice = v;
    return true;
  }
  if (Equals(key, key_end, "shared_limit")) {
    t->shared_limit = v;
    return true;
  }
  if (Equals(key, key_end, "matvec_rows")) {
    t->matvec_rows = v;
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
