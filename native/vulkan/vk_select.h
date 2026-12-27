// Pure constexpr kernel selector for the Vulkan backend (ARCHITECTURE 16.1,
// 16.2). Every dispatch decision passes through Select(); non-fast selections
// under --fast are logged once per bucketed key with their rejection reasons
// ("perf fallback: ..."). No Vulkan headers and no model names, so the same
// selector runs in static_asserts, CPU tests, and --plan dry runs.
//
// Inputs: OpKey (op, ggml type, layout, shape, precision, flags), DeviceFacts,
// Tuning, and optional PerfDb*.
// Outputs: Choice (variant, tier, reason, rejected).
// Leaves to others: executing the selected pipeline (vk_ops.cpp, vk_qwen4.cpp,
// vk_vision_ops.cpp), loading Perf DB records (vk_perfdb.cpp).
//
// Extending: add a Variant enum entry, its Eligibility rule in Eligible(), its
// selection branch in Select(), its name in VariantName(), and static_asserts
// in vk_select.cpp.

#ifndef ODANA_NATIVE_VULKAN_VK_SELECT_H_
#define ODANA_NATIVE_VULKAN_VK_SELECT_H_

#include <cstdint>
#include <string>

#include "vulkan/vk_device_profile.h"

namespace odana::vulkan {

struct PerfDb;

// ggml type ids used by the selector (verified against vk_internal.h via
// static_assert in vk_ops.cpp).
inline constexpr uint32_t kSelTypeF32 = 0;
inline constexpr uint32_t kSelTypeF16 = 1;
inline constexpr uint32_t kSelTypeQ4_0 = 2;
inline constexpr uint32_t kSelTypeQ4_1 = 3;
inline constexpr uint32_t kSelTypeQ5_0 = 6;
inline constexpr uint32_t kSelTypeQ5_1 = 7;
inline constexpr uint32_t kSelTypeQ8_0 = 8;
inline constexpr uint32_t kSelTypeQ2K = 10;
inline constexpr uint32_t kSelTypeQ3K = 11;
inline constexpr uint32_t kSelTypeQ4K = 12;
inline constexpr uint32_t kSelTypeQ5K = 13;
inline constexpr uint32_t kSelTypeQ6K = 14;
inline constexpr uint32_t kSelTypeIq2Xxs = 16;
inline constexpr uint32_t kSelTypeIq2Xs = 17;
inline constexpr uint32_t kSelTypeIq3Xxs = 18;
inline constexpr uint32_t kSelTypeIq1S = 19;
inline constexpr uint32_t kSelTypeIq4Nl = 20;
inline constexpr uint32_t kSelTypeIq3S = 21;
inline constexpr uint32_t kSelTypeIq2S = 22;
inline constexpr uint32_t kSelTypeIq4Xs = 23;
inline constexpr uint32_t kSelTypeIq1M = 29;
inline constexpr uint32_t kSelTypeBf16 = 30;
inline constexpr uint32_t kSelTypeMxfp4 = 39;
inline constexpr uint32_t kSelTypeNvfp4 = 40;
inline constexpr uint32_t kSelTypeQ2_0 = 42;

// Shader/hardware limits mirrored from vk_internal.h / vk_pipelines.cpp.
inline constexpr uint32_t kSelClusterSubgroup = 8;
inline constexpr int64_t kSelGemmMinTokens = 4;
inline constexpr int64_t kSelBf16GemmMinRows = 8;
inline constexpr int64_t kSelSplitKMaxRows = 1024;
inline constexpr int64_t kSelMmqQ8_0ColStep = 128;
inline constexpr int64_t kSelSuperBlockValues = 256;
inline constexpr int64_t kSelMoeGemmMinTokens = 8;
inline constexpr int64_t kSelMoeSortMaxExperts = 256;
inline constexpr int64_t kSelMaxMoeExperts = 256;
inline constexpr int64_t kSelMoeGateActWords = 2304;
inline constexpr int64_t kSelMoeDownActWords = 4608;
inline constexpr int64_t kSelDecMaxGroup = 4;
inline constexpr int64_t kSelFaHeadDim = 128;
inline constexpr int64_t kSelFaHeadDimWide = 256;
inline constexpr int64_t kSelRelDecNRel = 16;
inline constexpr int64_t kSelFullAttentionMaxDim = 128;
inline constexpr int64_t kSelQsaMaxHeadDim = 256;
inline constexpr int64_t kSelQsaMaxIndexHeads = 8;
inline constexpr int64_t kSelIndexerMaxDim = 128;

enum class Op : uint8_t {
  kLinear,
  kLinearMany,
  kGateUp,
  kQkv,
  kMoeExperts,
  kAttention,
  kRelAttention,
  kQsaAttention,
  kFullAttention,
};

enum class Layout : uint8_t {
  kDefault,
  kFusedGateUp,
  kSplitGateUp,
  kKvF32,
  kKvF16,
  kKvQ8,
  kKvTurbo4,
};

enum class Tier : uint8_t {
  kFast,
  kGeneric,
  kSerial,
  kHost,
  kUnsupported,
};

enum class Variant : uint8_t {
  kMulMmq,
  kMulMmF16,
  kMulMmF32,
  kMulMmBf16F16,
  kMulMmBf16,
  kMulMmF32F16,
  kLinearDp4a,
  kLinearSplitK,
  kLinearMatvec,
  kLinearIq,
  kGateUpDp4a,
  kGateUpF32,
  kQkvDp4a,
  kQkvF32,
  kMoeMmF16,
  kMoeMmF32,
  kMoeDecDp4a,
  kMoeIq,
  kAttentionFa,
  kAttentionDec,
  kAttentionSplit,
  kAttentionSerial,
  kRelAttentionFa,
  kRelAttentionDec,
  kRelAttentionSerial,
  kQsaPromptTiled,
  kQsaDecodeGather,
  kQsaSerial,
  kFullAttentionF16,
  kFullAttentionF32,
  kUnsupported,
};

/// Power-of-two bucket ceil(log2(max(1, v))) for finite OpKey spaces.
constexpr uint8_t SizeBucket(int64_t v) {
  if (v <= 1) return 0;
  uint8_t b = 0;
  uint64_t p = 1;
  while (p < uint64_t(v) && b < 62) {
    p <<= 1;
    ++b;
  }
  return b;
}

/// Token-count bucket (ARCHITECTURE 16.1): 0: n=1, 1: 2..7, 2: 8..63,
/// 3: 64..511, 4: >=512.
constexpr uint8_t TokenBucket(int64_t n) {
  if (n <= 1) return 0;
  if (n <= 7) return 1;
  if (n <= 63) return 2;
  if (n <= 511) return 3;
  return 4;
}

/// Complete problem description passed to Select() for one kernel call.
struct OpKey {
  Op op = Op::kLinear;
  uint32_t ggml_type = 0;
  uint32_t ggml_type2 = 0;  // up type for kGateUp, down type for kMoeExperts
  Layout layout = Layout::kDefault;
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t n = 1;
  int64_t group = 0;      // Q heads per KV head (attention)
  int64_t experts = 0;    // total experts (MoE)
  int64_t used = 0;       // active experts per token (MoE)
  int64_t head_dim = 0;   // attention head width
  int64_t n_rel = 0;      // relative bias dims (RelAttention)
  int64_t index_heads = 0;
  int64_t index_dim = 0;
  bool fast_math = false;
  bool has_q8_input = false;
  bool bf16_gemm_enabled = true;
  bool force_serial_attn = false;  // ODANA_VK_ATTN=serial debug override
};

/// Finite bucketed key for Perf DB lookup and once-only fallback dedup.
struct OpKeyBucketed {
  Op op = Op::kLinear;
  uint32_t ggml_type = 0;
  Layout layout = Layout::kDefault;
  uint8_t rows_b = 0;
  uint8_t cols_b = 0;
  uint8_t n_b = 0;
  int32_t group = 0;
  int32_t experts = 0;
  int32_t head_dim = 0;
  bool fast_math = false;

  constexpr bool operator==(const OpKeyBucketed& o) const {
    return op == o.op && ggml_type == o.ggml_type && layout == o.layout &&
           rows_b == o.rows_b && cols_b == o.cols_b && n_b == o.n_b &&
           group == o.group && experts == o.experts && head_dim == o.head_dim &&
           fast_math == o.fast_math;
  }
};

constexpr OpKeyBucketed BucketKey(const OpKey& k) {
  return OpKeyBucketed{
      k.op,
      k.ggml_type,
      k.layout,
      SizeBucket(k.rows),
      SizeBucket(k.cols),
      TokenBucket(k.n),
      int32_t(k.group),
      int32_t(k.experts),
      int32_t(k.head_dim),
      k.fast_math,
  };
}

struct Eligibility {
  bool ok = false;
  const char* reason = "";
};

struct Choice {
  Variant variant = Variant::kUnsupported;
  Tier tier = Tier::kUnsupported;
  const char* reason = "";
  const char* rejected = "";
};

/// True for types handled by linear_iq.comp (including extended codecs).
constexpr bool IsIqLinearType(uint32_t type) {
  return type == kSelTypeIq2Xxs || type == kSelTypeIq2Xs ||
         type == kSelTypeIq1S || type == kSelTypeIq3Xxs ||
         type == kSelTypeIq3S || type == kSelTypeNvfp4 ||
         type == kSelTypeQ2_0 || type == kSelTypeBf16 || type == kSelTypeIq2S ||
         type == kSelTypeIq4Xs || type == kSelTypeF32 ||
         type == kSelTypeMxfp4 || type == kSelTypeIq4Nl ||
         type == 1001u || type == 1002u || type == 1003u || type == 1004u;
}

/// True for Q2_K / Q3_K / Q4_0 / Q4_1 / Q5_0 / Q5_1 handled by dedicated
/// linear_iq.comp pipelines (kept out of IsIqLinearType so MoE expert shader
/// matrices stay unchanged).
constexpr bool IsK23LinearType(uint32_t type) {
  return type == kSelTypeQ2K || type == kSelTypeQ3K ||
         type == kSelTypeQ4_0 || type == kSelTypeQ4_1 ||
         type == kSelTypeQ5_0 || type == kSelTypeQ5_1;
}

/// True for types handled by moe_iq.comp (fused Inkling uses kIqGgmlTypes +
/// kMoeKQuantTypes; split Qwen4 uses kMoeSplitGgmlTypes).
constexpr bool IsMoeExpertType(uint32_t type, Layout layout) {
  if (layout == Layout::kFusedGateUp) {
    return IsIqLinearType(type) || type == kSelTypeQ4K ||
           type == kSelTypeQ5K || type == kSelTypeQ6K || type == kSelTypeQ8_0;
  }
  return type == kSelTypeIq2Xxs || type == kSelTypeIq2Xs ||
         type == kSelTypeIq2S || type == kSelTypeIq1S ||
         type == kSelTypeIq1M || type == kSelTypeIq3Xxs ||
         type == kSelTypeIq3S || type == kSelTypeIq4Nl ||
         type == kSelTypeIq4Xs || type == kSelTypeQ4K ||
         type == kSelTypeQ5K || type == kSelTypeQ6K ||
         type == kSelTypeQ8_0 || type == kSelTypeMxfp4;
}

/// True for K-quant types (Q4_K, Q5_K, Q6_K).
constexpr bool IsKQuantType(uint32_t type) {
  return type == kSelTypeQ4K || type == kSelTypeQ5K || type == kSelTypeQ6K;
}

/// Effective shared-memory limit, bytes (0 = unknown).
constexpr uint32_t EffectiveShared(const DeviceFacts& facts,
                                   const Tuning& tuning) {
  if (tuning.shared_limit != 0 &&
      (facts.max_shared_bytes == 0 ||
       tuning.shared_limit < facts.max_shared_bytes)) {
    return tuning.shared_limit;
  }
  return facts.max_shared_bytes;
}

constexpr bool SubgroupOk(uint32_t min_needed, const DeviceFacts& facts,
                          const Tuning& tuning) {
  if (facts.subgroup_size == 0 && !facts.size_control) return true;
  return PickSubgroup(tuning.wave, min_needed, facts).ok;
}

/// True when `variant` can run correctly on `key` / `facts` / `tuning`.
constexpr Eligibility Eligible(Variant variant, const OpKey& key,
                               const DeviceFacts& facts, const Tuning& tuning) {
  const uint32_t shared = EffectiveShared(facts, tuning);
  const auto fits_shared = [&](uint32_t need) {
    return shared == 0 || need <= shared;
  };
  switch (variant) {
    case Variant::kMulMmq: {
      if (!facts.int_dot) return {false, "no integer dot product"};
      if (key.n < kSelGemmMinTokens) return {false, "n < 4"};
      if (!key.has_q8_input) return {false, "input not Q8_1"};
      const bool ok_type = key.ggml_type == kSelTypeQ8_0
                               ? (key.cols % kSelMmqQ8_0ColStep == 0)
                               : (IsKQuantType(key.ggml_type) &&
                                  key.cols % kSelSuperBlockValues == 0);
      if (!ok_type) return {false, "type/cols unsupported by MMQ"};
      if (!fits_shared(MmqSharedBytes(MmqSpecOf(tuning)))) {
        return {false, "MMQ shared memory exceeds device limit"};
      }
      return {true, "int8 MMQ GEMM"};
    }
    case Variant::kMulMmF16:
      if (!facts.fp16) return {false, "no FP16"};
      if (key.n < kSelGemmMinTokens) return {false, "n < 4"};
      if (key.ggml_type != kSelTypeQ4K && key.ggml_type != kSelTypeQ6K) {
        return {false, "no FP16 tile kernel for type"};
      }
      if (!fits_shared(MulMmSharedBytes(tuning.mulmm_tile) / 2)) {
        return {false, "FP16 tile shared memory exceeds device limit"};
      }
      return {true, "FP16 tiled K-quant GEMM"};
    case Variant::kMulMmF32:
      if (key.n < kSelGemmMinTokens) return {false, "n < 4"};
      if (!IsKQuantType(key.ggml_type)) return {false, "type not K-quant"};
      if (!fits_shared(MulMmSharedBytes(tuning.mulmm_tile))) {
        return {false, "FP32 tile shared memory exceeds device limit"};
      }
      return {true, "FP32 tiled K-quant GEMM"};
    case Variant::kMulMmF32F16:
      if (!key.fast_math || !facts.fp16) return {false, "requires --fast FP16"};
      if (key.ggml_type != kSelTypeF32) return {false, "type not F32"};
      if (key.n < kSelBf16GemmMinRows || key.cols % 4 != 0) {
        return {false, "shape below FP16 F32 GEMM threshold/alignment"};
      }
      if (!fits_shared(GemmSharedBytes(tuning.gemm_tile))) {
        return {false, "GEMM tile shared memory exceeds device limit"};
      }
      return {true, "FP16 tiled F32 GEMM"};
    case Variant::kMulMmBf16F16:
      if (!key.bf16_gemm_enabled || !key.fast_math || !facts.fp16) {
        return {false, "requires BF16 GEMM + --fast FP16"};
      }
      if (key.ggml_type != kSelTypeBf16) return {false, "type not BF16"};
      if (key.n < kSelBf16GemmMinRows || key.cols % 4 != 0) {
        return {false, "shape below BF16 FP16 GEMM threshold/alignment"};
      }
      if (!fits_shared(GemmSharedBytes(tuning.gemm_tile))) {
        return {false, "GEMM tile shared memory exceeds device limit"};
      }
      return {true, "FP16 tiled BF16 GEMM"};
    case Variant::kMulMmBf16:
      if (!key.bf16_gemm_enabled) return {false, "BF16 GEMM disabled"};
      if (key.ggml_type != kSelTypeBf16) return {false, "type not BF16"};
      if (key.n < kSelBf16GemmMinRows || key.cols % 2 != 0) {
        return {false, "shape below BF16 GEMM threshold/alignment"};
      }
      return {true, "FP32 tiled BF16 GEMM"};
    case Variant::kLinearDp4a:
      if (!facts.int_dot) return {false, "no integer dot product"};
      if (key.cols % kSelSuperBlockValues != 0) {
        return {false, "cols not multiple of 256"};
      }
      if (!IsKQuantType(key.ggml_type) && key.ggml_type != kSelTypeIq4Xs) {
        return {false, "type has no DP4A matvec"};
      }
      return {true, "DP4A Q8_1 matvec"};
    case Variant::kLinearSplitK:
      if (key.n != 1 || key.rows >= kSelSplitKMaxRows) {
        return {false, "not few-row decode"};
      }
      if (key.ggml_type != kSelTypeQ8_0 && key.ggml_type != kSelTypeF32 &&
          key.ggml_type != kSelTypeBf16) {
        return {false, "type has no split-K matvec"};
      }
      return {true, "split-K decode matvec"};
    case Variant::kLinearMatvec:
      if (IsKQuantType(key.ggml_type) || key.ggml_type == kSelTypeQ8_0) {
        return {true, "FP32 matvec"};
      }
      return {false, "type not handled by FP32 matvec"};
    case Variant::kLinearIq:
      if (IsIqLinearType(key.ggml_type) || IsK23LinearType(key.ggml_type)) {
        return {true, "IQ/generic matvec"};
      }
      return {false, "type has no linear_iq kernel"};
    case Variant::kGateUpDp4a:
      if (!facts.int_dot) return {false, "no integer dot product"};
      if (key.n >= kSelGemmMinTokens) return {false, "n >= 4"};
      if (key.ggml_type != kSelTypeQ4K || key.ggml_type2 != kSelTypeQ4K) {
        return {false, "fused gate_up requires Q4_K gate and up"};
      }
      if (key.cols % kSelSuperBlockValues != 0) {
        return {false, "cols not multiple of 256"};
      }
      return {true, "fused Q4_K DP4A gate_up"};
    case Variant::kGateUpF32:
      if (key.n >= kSelGemmMinTokens) return {false, "n >= 4"};
      if (key.ggml_type != kSelTypeQ4K || key.ggml_type2 != kSelTypeQ4K) {
        return {false, "fused gate_up requires Q4_K gate and up"};
      }
      return {true, "fused Q4_K FP32 gate_up"};
    case Variant::kQkvDp4a:
      if (!facts.int_dot) return {false, "no integer dot product"};
      if (key.n >= kSelGemmMinTokens) return {false, "n >= 4"};
      if (key.ggml_type != kSelTypeQ4K ||
          key.cols % kSelSuperBlockValues != 0) {
        return {false, "fused QKV requires Q4_K and cols % 256 == 0"};
      }
      return {true, "fused Q4_K DP4A QKV"};
    case Variant::kQkvF32:
      if (key.n >= kSelGemmMinTokens) return {false, "n >= 4"};
      if (key.ggml_type != kSelTypeQ4K) {
        return {false, "fused QKV requires Q4_K"};
      }
      return {true, "fused Q4_K FP32 QKV"};
    case Variant::kMoeMmF16:
      if (!key.fast_math || !facts.fp16) return {false, "requires --fast FP16"};
      if (key.n < kSelMoeGemmMinTokens) return {false, "n < 8"};
      if (key.experts > kSelMoeSortMaxExperts) {
        return {false, "experts > kMoeSortMaxExperts (256)"};
      }
      if (!IsMoeExpertType(key.ggml_type, key.layout) ||
          !IsMoeExpertType(key.ggml_type2, key.layout)) {
        return {false, "expert type unsupported"};
      }
      return {true, "MoE FP16 tiled prompt GEMM"};
    case Variant::kMoeMmF32:
      if (key.n < kSelMoeGemmMinTokens) return {false, "n < 8"};
      if (key.experts > kSelMoeSortMaxExperts) {
        return {false, "experts > kMoeSortMaxExperts (256)"};
      }
      if (!IsMoeExpertType(key.ggml_type, key.layout) ||
          !IsMoeExpertType(key.ggml_type2, key.layout)) {
        return {false, "expert type unsupported"};
      }
      return {true, "MoE FP32 tiled prompt GEMM"};
    case Variant::kMoeDecDp4a:
      if (key.layout != Layout::kFusedGateUp) {
        return {false, "split gate/up MoE has no DP4A decode kernel"};
      }
      if (!key.fast_math || !facts.int_dot) {
        return {false, "requires --fast DP4A"};
      }
      if (!SubgroupOk(kSelClusterSubgroup, facts, tuning)) {
        return {false, "subgroup < 8"};
      }
      if (key.n >= kSelMoeGemmMinTokens) return {false, "n >= 8"};
      if (!IsMoeExpertType(key.ggml_type, key.layout) ||
          !IsMoeExpertType(key.ggml_type2, key.layout)) {
        return {false, "expert type unsupported"};
      }
      if (key.cols % 32 != 0 || key.rows % 32 != 0) {
        return {false, "cols/ff not multiple of 32"};
      }
      if (key.cols / 32 * 9 > kSelMoeGateActWords ||
          key.used * key.rows / 32 * 9 > kSelMoeDownActWords) {
        return {false, "MoE decode LDS activation limit exceeded"};
      }
      return {true, "MoE DP4A decode"};
    case Variant::kMoeIq:
      if (key.experts > kSelMaxMoeExperts) {
        return {false, "experts > kMaxMoeExperts (256)"};
      }
      if (!IsMoeExpertType(key.ggml_type, key.layout) ||
          !IsMoeExpertType(key.ggml_type2, key.layout)) {
        return {false, "expert type unsupported"};
      }
      return {true, "MoE per-token IQ matvec"};
    case Variant::kAttentionFa: {
      if (key.force_serial_attn) return {false, "ODANA_VK_ATTN=serial"};
      if (!key.fast_math || !facts.fp16) return {false, "requires --fast FP16"};
      if (key.layout == Layout::kKvF32) return {false, "requires compressed KV"};
      if (key.n <= 1) return {false, "n == 1"};
      if (key.head_dim != kSelFaHeadDim &&
          key.head_dim != kSelFaHeadDimWide) {
        return {false, "head_dim not 128 or 256"};
      }
      if (key.group <= 0 || uint32_t(key.group) > tuning.fa_rows) {
        return {false, "group > fa_rows"};
      }
      if (!SubgroupOk(kSelClusterSubgroup, facts, tuning)) {
        return {false, "subgroup < 8"};
      }
      const uint32_t need = key.head_dim == kSelFaHeadDimWide
                                ? FaSharedBytesD256(tuning.fa_rows)
                                : FaSharedBytesD128(tuning.fa_rows);
      if (!fits_shared(need)) {
        return {false, "FA shared memory exceeds device limit"};
      }
      return {true, "FlashAttention tiled prompt"};
    }
    case Variant::kAttentionDec: {
      if (key.force_serial_attn) return {false, "ODANA_VK_ATTN=serial"};
      if (!key.fast_math || !facts.fp16) return {false, "requires --fast FP16"};
      if (key.layout == Layout::kKvF32) return {false, "requires compressed KV"};
      if (key.layout == Layout::kKvQ8 && !facts.int_dot) {
        return {false, "Q8 decode attention requires DP4A"};
      }
      if (key.n != 1) return {false, "n != 1"};
      if (key.head_dim != kSelFaHeadDim &&
          key.head_dim != kSelFaHeadDimWide) {
        return {false, "head_dim not 128 or 256"};
      }
      if (key.group <= 0) {
        return {false, "group <= 0"};
      }
      if (!SubgroupOk(kSelClusterSubgroup, facts, tuning)) {
        return {false, "subgroup < 8"};
      }
      if (!fits_shared(kDecSharedBytes)) {
        return {false, "decode attention LDS (16.5 KB) exceeds device limit"};
      }
      return {true, "split-KV decode attention"};
    }
    case Variant::kAttentionSplit:
      return {true, "generic split-KV attention"};
    case Variant::kAttentionSerial:
      return {true, "serial attention"};
    case Variant::kRelAttentionFa:
      if (key.force_serial_attn) return {false, "ODANA_VK_ATTN=serial"};
      if (key.layout == Layout::kKvF32) return {false, "requires compressed KV"};
      if (key.n <= 1) return {false, "n == 1"};
      if (key.n_rel != kSelRelDecNRel) return {false, "n_rel != 16"};
      if (key.group <= 0 || uint32_t(key.group) > tuning.fa_rows) {
        return {false, "group > fa_rows"};
      }
      if (!facts.fp16) return {false, "no FP16"};
      if (!SubgroupOk(kSelClusterSubgroup, facts, tuning)) {
        return {false, "subgroup < 8"};
      }
      if (!fits_shared(RelFaSharedBytes(tuning.fa_rows))) {
        return {false, "rel FA shared memory exceeds device limit"};
      }
      return {true, "relative FlashAttention prompt"};
    case Variant::kRelAttentionDec:
      if (key.force_serial_attn) return {false, "ODANA_VK_ATTN=serial"};
      if (key.layout == Layout::kKvF32) return {false, "requires compressed KV"};
      if (key.n != 1) return {false, "n != 1"};
      if (key.n_rel != kSelRelDecNRel) return {false, "n_rel != 16"};
      if (key.group <= 0 || key.group > kSelDecMaxGroup) {
        return {false, "group > kDecMaxGroup (4)"};
      }
      if (key.layout == Layout::kKvQ8 && !facts.int_dot) {
        return {false, "Q8 rel decode requires DP4A"};
      }
      if (key.layout != Layout::kKvQ8 && !facts.fp16) {
        return {false, "rel decode requires FP16"};
      }
      if (!SubgroupOk(kSelClusterSubgroup, facts, tuning)) {
        return {false, "subgroup < 8"};
      }
      if (!fits_shared(kDecSharedBytes)) {
        return {false, "rel decode LDS (16.5 KB) exceeds device limit"};
      }
      return {true, "relative decode attention"};
    case Variant::kRelAttentionSerial:
      return {true, "serial relative attention"};
    case Variant::kQsaPromptTiled:
      if (key.n <= 1) return {false, "n == 1"};
      if (key.layout == Layout::kKvTurbo4) {
        return {false, "turbo4 KV unsupported in QSA"};
      }
      if (key.head_dim > kSelQsaMaxHeadDim || key.head_dim % 4 != 0) {
        return {false, "QSA head_dim unsupported"};
      }
      if (key.index_heads > kSelQsaMaxIndexHeads ||
          key.index_dim > kSelIndexerMaxDim || key.index_dim % 4 != 0) {
        return {false, "QSA indexer shape unsupported"};
      }
      return {true, "tiled QSA prompt attention"};
    case Variant::kQsaDecodeGather:
      if (key.n != 1) return {false, "n != 1"};
      if (key.layout == Layout::kKvTurbo4) {
        return {false, "turbo4 KV unsupported in QSA"};
      }
      if (key.head_dim > kSelQsaMaxHeadDim || key.head_dim % 4 != 0) {
        return {false, "QSA head_dim unsupported"};
      }
      if (key.index_heads > kSelQsaMaxIndexHeads ||
          key.index_dim > kSelIndexerMaxDim || key.index_dim % 4 != 0) {
        return {false, "QSA indexer shape unsupported"};
      }
      return {true, "QSA gather + dense decode attention"};
    case Variant::kQsaSerial:
      return {false, "no serial QSA fallback"};
    case Variant::kFullAttentionF16:
      if (!key.fast_math || !facts.fp16) return {false, "requires --fast FP16"};
      if (key.head_dim > kSelFullAttentionMaxDim || key.head_dim % 8 != 0) {
        return {false, "head_dim unsupported by FP16 full attention"};
      }
      if (!SubgroupOk(kSelClusterSubgroup, facts, tuning)) {
        return {false, "subgroup < 8"};
      }
      return {true, "FP16 full attention"};
    case Variant::kFullAttentionF32:
      if (key.head_dim > kSelFullAttentionMaxDim) {
        return {false, "head_dim > kFullAttentionMaxDim (128)"};
      }
      return {true, "FP32 full attention"};
    case Variant::kUnsupported:
      return {false, "unsupported"};
  }
  return {false, "unknown variant"};
}

/// Pure selector matching existing RX 6700 XT dispatch decisions identically
/// while recording explicit fallback reasons (ARCHITECTURE 16.2).
constexpr Choice Select(const OpKey& key, const DeviceFacts& facts,
                        const Tuning& tuning, const PerfDb* db = nullptr) {
  (void)db;  // Perf DB lookup is wired in Milestone 2 (vk_perfdb.cpp).
  switch (key.op) {
    case Op::kLinear:
    case Op::kLinearMany: {
      // IQ4_XS with DP4A takes its dedicated matvec before the IQ table.
      if (key.ggml_type == kSelTypeIq4Xs) {
        const Eligibility dp4a =
            Eligible(Variant::kLinearDp4a, key, facts, tuning);
        if (dp4a.ok) return {Variant::kLinearDp4a, Tier::kFast, dp4a.reason, ""};
        const Eligibility iq = Eligible(Variant::kLinearIq, key, facts, tuning);
        if (iq.ok) {
          return {Variant::kLinearIq, Tier::kGeneric, iq.reason, dp4a.reason};
        }
        return {Variant::kUnsupported, Tier::kUnsupported, "no IQ4_XS kernel",
                dp4a.reason};
      }
      // F32 / BF16 tiled GEMM paths.
      if (key.ggml_type == kSelTypeF32 && key.n >= kSelBf16GemmMinRows) {
        const Eligibility e =
            Eligible(Variant::kMulMmF32F16, key, facts, tuning);
        if (e.ok) return {Variant::kMulMmF32F16, Tier::kFast, e.reason, ""};
        const Eligibility iq = Eligible(Variant::kLinearIq, key, facts, tuning);
        if (iq.ok) {
          return {Variant::kLinearIq, Tier::kGeneric, iq.reason, e.reason};
        }
      }
      if (key.ggml_type == kSelTypeBf16 && key.n >= kSelBf16GemmMinRows) {
        const Eligibility e16 =
            Eligible(Variant::kMulMmBf16F16, key, facts, tuning);
        if (e16.ok) {
          return {Variant::kMulMmBf16F16, Tier::kFast, e16.reason, ""};
        }
        const Eligibility e32 =
            Eligible(Variant::kMulMmBf16, key, facts, tuning);
        if (e32.ok) {
          return {Variant::kMulMmBf16,
                  key.fast_math ? Tier::kGeneric : Tier::kFast, e32.reason,
                  key.fast_math ? e16.reason : ""};
        }
        const Eligibility iq = Eligible(Variant::kLinearIq, key, facts, tuning);
        if (iq.ok) {
          return {Variant::kLinearIq, Tier::kGeneric, iq.reason, e16.reason};
        }
      }
      // Q2_K / Q3_K / Q4_0 / Q4_1 / Q5_0 / Q5_1 linear_iq.comp matvec.
      if (IsK23LinearType(key.ggml_type)) {
        return {Variant::kLinearIq, Tier::kFast,
                "Q2_K/Q3_K/Q4_0..Q5_1 matvec", ""};
      }
      // IQ / BF16 / F32 / MXFP4 / Q2_0 / IQ4_NL matvec + split-K for small F32/BF16.
      if (IsIqLinearType(key.ggml_type)) {
        if (key.ggml_type == kSelTypeF32 || key.ggml_type == kSelTypeBf16) {
          const Eligibility sk =
              Eligible(Variant::kLinearSplitK, key, facts, tuning);
          if (sk.ok) {
            return {Variant::kLinearSplitK, Tier::kFast, sk.reason, ""};
          }
        }
        return {Variant::kLinearIq, Tier::kFast, "IQ/generic matvec", ""};
      }
      // Q8_0: MMQ for prompts, split-K for few-row decode, else matvec.
      if (key.ggml_type == kSelTypeQ8_0) {
        if (key.n >= kSelGemmMinTokens) {
          const Eligibility mmq =
              Eligible(Variant::kMulMmq, key, facts, tuning);
          if (mmq.ok) {
            return {Variant::kMulMmq, Tier::kFast, mmq.reason, ""};
          }
          return {Variant::kLinearMatvec, Tier::kGeneric, "FP32 matvec",
                  mmq.reason};
        }
        const Eligibility sk =
            Eligible(Variant::kLinearSplitK, key, facts, tuning);
        if (sk.ok) return {Variant::kLinearSplitK, Tier::kFast, sk.reason, ""};
        return {Variant::kLinearMatvec, Tier::kFast, "Q8_0 matvec", ""};
      }
      // K-quants: prompt GEMM (MMQ -> FP16 -> FP32) or decode matvec (DP4A -> FP32).
      if (IsKQuantType(key.ggml_type)) {
        if (key.n >= kSelGemmMinTokens) {
          const Eligibility mmq =
              Eligible(Variant::kMulMmq, key, facts, tuning);
          if (mmq.ok) {
            return {Variant::kMulMmq, Tier::kFast, mmq.reason, ""};
          }
          const Eligibility f16 =
              Eligible(Variant::kMulMmF16, key, facts, tuning);
          if (f16.ok) {
            return {Variant::kMulMmF16, Tier::kFast, f16.reason,
                    key.fast_math ? mmq.reason : ""};
          }
          const Eligibility f32 =
              Eligible(Variant::kMulMmF32, key, facts, tuning);
          if (f32.ok) {
            return {Variant::kMulMmF32,
                    key.fast_math ? Tier::kGeneric : Tier::kFast, f32.reason,
                    key.fast_math ? mmq.reason : ""};
          }
          return {Variant::kLinearMatvec, Tier::kGeneric,
                  "matvec fallback for prompt GEMM", mmq.reason};
        }
        const Eligibility dp4a =
            Eligible(Variant::kLinearDp4a, key, facts, tuning);
        if (dp4a.ok) {
          return {Variant::kLinearDp4a, Tier::kFast, dp4a.reason, ""};
        }
        return {Variant::kLinearMatvec,
                key.fast_math ? Tier::kGeneric : Tier::kFast, "FP32 matvec",
                key.fast_math ? dp4a.reason : ""};
      }
      return {Variant::kUnsupported, Tier::kUnsupported,
              "no Vulkan linear kernel for weight type", ""};
    }
    case Op::kGateUp: {
      if (key.n < kSelGemmMinTokens) {
        if (key.fast_math) {
          const Eligibility dp4a =
              Eligible(Variant::kGateUpDp4a, key, facts, tuning);
          if (dp4a.ok) {
            return {Variant::kGateUpDp4a, Tier::kFast, dp4a.reason, ""};
          }
          const Eligibility f32 =
              Eligible(Variant::kGateUpF32, key, facts, tuning);
          if (f32.ok) {
            return {Variant::kGateUpF32, Tier::kGeneric, f32.reason,
                    dp4a.reason};
          }
          OpKey gkey = key;
          gkey.op = Op::kLinear;
          OpKey ukey = key;
          ukey.op = Op::kLinear;
          ukey.ggml_type = key.ggml_type2;
          const Choice g = Select(gkey, facts, tuning, db);
          const Choice u = Select(ukey, facts, tuning, db);
          const Tier tier =
              (g.tier == Tier::kFast && u.tier == Tier::kFast)
                  ? Tier::kFast
                  : (g.tier == Tier::kUnsupported ||
                             u.tier == Tier::kUnsupported
                         ? Tier::kUnsupported
                         : Tier::kGeneric);
          return {g.variant, tier, "two-linear + silu_mul", dp4a.reason};
        }
        const Eligibility f32 =
            Eligible(Variant::kGateUpF32, key, facts, tuning);
        if (f32.ok) return {Variant::kGateUpF32, Tier::kFast, f32.reason, ""};
        OpKey gkey = key;
        gkey.op = Op::kLinear;
        OpKey ukey = key;
        ukey.op = Op::kLinear;
        ukey.ggml_type = key.ggml_type2;
        const Choice g = Select(gkey, facts, tuning, db);
        const Choice u = Select(ukey, facts, tuning, db);
        const Tier tier =
            (g.tier == Tier::kFast && u.tier == Tier::kFast) ? Tier::kFast
                                                             : Tier::kGeneric;
        return {g.variant, tier, "two-linear + silu_mul", f32.reason};
      }
      // n >= 4: delegates each of gate and up to kLinear + silu_mul.
      OpKey sub = key;
      sub.op = Op::kLinear;
      const Choice g = Select(sub, facts, tuning, db);
      return {g.variant, g.tier, "two-GEMM + silu_mul", g.rejected};
    }
    case Op::kQkv: {
      if (key.n < kSelGemmMinTokens) {
        if (key.fast_math) {
          const Eligibility dp4a =
              Eligible(Variant::kQkvDp4a, key, facts, tuning);
          if (dp4a.ok) {
            return {Variant::kQkvDp4a, Tier::kFast, dp4a.reason, ""};
          }
          const Eligibility f32 = Eligible(Variant::kQkvF32, key, facts, tuning);
          if (f32.ok) {
            return {Variant::kQkvF32, Tier::kGeneric, f32.reason, dp4a.reason};
          }
          return {Variant::kLinearMatvec, Tier::kGeneric,
                  "unfused Q/K/V fallback", dp4a.reason};
        }
        const Eligibility f32 = Eligible(Variant::kQkvF32, key, facts, tuning);
        if (f32.ok) return {Variant::kQkvF32, Tier::kFast, f32.reason, ""};
        return {Variant::kLinearMatvec, Tier::kGeneric,
                "unfused Q/K/V fallback", f32.reason};
      }
      OpKey sub = key;
      sub.op = Op::kLinear;
      return Select(sub, facts, tuning, db);
    }
    case Op::kMoeExperts: {
      if (key.n >= kSelMoeGemmMinTokens) {
        const Eligibility f16 =
            Eligible(Variant::kMoeMmF16, key, facts, tuning);
        if (f16.ok) return {Variant::kMoeMmF16, Tier::kFast, f16.reason, ""};
        const Eligibility f32 =
            Eligible(Variant::kMoeMmF32, key, facts, tuning);
        if (f32.ok) {
          return {Variant::kMoeMmF32,
                  key.fast_math ? Tier::kGeneric : Tier::kFast, f32.reason,
                  key.fast_math ? f16.reason : ""};
        }
        const Eligibility iq = Eligible(Variant::kMoeIq, key, facts, tuning);
        if (iq.ok) {
          return {Variant::kMoeIq, Tier::kGeneric, iq.reason, f32.reason};
        }
        return {Variant::kUnsupported, Tier::kUnsupported,
                "no MoE kernel for shape/type", f32.reason};
      }
      if (key.layout == Layout::kFusedGateUp) {
        const Eligibility dec =
            Eligible(Variant::kMoeDecDp4a, key, facts, tuning);
        if (dec.ok) {
          return {Variant::kMoeDecDp4a, Tier::kFast, dec.reason, ""};
        }
        const Eligibility iq = Eligible(Variant::kMoeIq, key, facts, tuning);
        if (iq.ok) {
          return {Variant::kMoeIq,
                  key.fast_math ? Tier::kGeneric : Tier::kFast, iq.reason,
                  key.fast_math ? dec.reason : ""};
        }
        return {Variant::kUnsupported, Tier::kUnsupported,
                "no MoE kernel for shape/type", dec.reason};
      }
      // Split gate/up MoE decode (Qwen4): dedicated split-expert IQ kernels.
      const Eligibility iq = Eligible(Variant::kMoeIq, key, facts, tuning);
      if (iq.ok) {
        return {Variant::kMoeIq, Tier::kFast, "split-MoE decode matvec", ""};
      }
      return {Variant::kUnsupported, Tier::kUnsupported, iq.reason, ""};
    }
    case Op::kAttention: {
      if (key.n == 1) {
        const Eligibility dec =
            Eligible(Variant::kAttentionDec, key, facts, tuning);
        if (dec.ok) {
          return {Variant::kAttentionDec, Tier::kFast, dec.reason, ""};
        }
        if (key.layout != Layout::kKvQ8 && key.layout != Layout::kKvTurbo4) {
          return {Variant::kAttentionSplit,
                  key.fast_math ? Tier::kGeneric : Tier::kFast,
                  "split-KV attention", key.fast_math ? dec.reason : ""};
        }
        return {Variant::kAttentionSerial, Tier::kSerial,
                "serial attention fallback", dec.reason};
      }
      const Eligibility fa =
          Eligible(Variant::kAttentionFa, key, facts, tuning);
      if (fa.ok) return {Variant::kAttentionFa, Tier::kFast, fa.reason, ""};
      return {Variant::kAttentionSerial,
              key.fast_math ? Tier::kSerial : Tier::kFast,
              key.fast_math ? "serial attention fallback" : "exact attention",
              key.fast_math ? fa.reason : ""};
    }
    case Op::kRelAttention: {
      if (key.n == 1) {
        const Eligibility dec =
            Eligible(Variant::kRelAttentionDec, key, facts, tuning);
        if (dec.ok) {
          return {Variant::kRelAttentionDec, Tier::kFast, dec.reason, ""};
        }
        return {Variant::kRelAttentionSerial,
                key.fast_math ? Tier::kSerial : Tier::kFast,
                "serial relative attention", key.fast_math ? dec.reason : ""};
      }
      const Eligibility fa =
          Eligible(Variant::kRelAttentionFa, key, facts, tuning);
      if (fa.ok) {
        return {Variant::kRelAttentionFa, Tier::kFast, fa.reason, ""};
      }
      return {Variant::kRelAttentionSerial,
              key.fast_math ? Tier::kSerial : Tier::kFast,
              "serial relative attention", key.fast_math ? fa.reason : ""};
    }
    case Op::kQsaAttention: {
      if (key.n == 1) {
        const Eligibility e =
            Eligible(Variant::kQsaDecodeGather, key, facts, tuning);
        if (e.ok) {
          return {Variant::kQsaDecodeGather, Tier::kFast, e.reason, ""};
        }
        return {Variant::kUnsupported, Tier::kUnsupported, e.reason, ""};
      }
      const Eligibility e =
          Eligible(Variant::kQsaPromptTiled, key, facts, tuning);
      if (e.ok) {
        return {Variant::kQsaPromptTiled, Tier::kFast, e.reason, ""};
      }
      return {Variant::kUnsupported, Tier::kUnsupported, e.reason, ""};
    }
    case Op::kFullAttention: {
      const Eligibility f16 =
          Eligible(Variant::kFullAttentionF16, key, facts, tuning);
      if (f16.ok) {
        return {Variant::kFullAttentionF16, Tier::kFast, f16.reason, ""};
      }
      const Eligibility f32 =
          Eligible(Variant::kFullAttentionF32, key, facts, tuning);
      if (f32.ok) {
        return {Variant::kFullAttentionF32,
                key.fast_math ? Tier::kGeneric : Tier::kFast, f32.reason,
                key.fast_math ? f16.reason : ""};
      }
      return {Variant::kUnsupported, Tier::kUnsupported, f32.reason,
              f16.reason};
    }
  }
  return {Variant::kUnsupported, Tier::kUnsupported, "unknown op", ""};
}

[[nodiscard]] const char* OpName(Op op);
[[nodiscard]] const char* LayoutName(Layout layout);
[[nodiscard]] const char* TierName(Tier tier);
[[nodiscard]] const char* VariantName(Variant variant);

/// Prints a one-line "perf fallback: ..." diagnostic once per bucketed key
/// when fast_math is active and Select() chose a non-kFast tier.
void LogFallbackOnce(const OpKey& key, const Choice& choice);

/// Formats an OpKey for reports and fallback logs.
[[nodiscard]] std::string FormatOpKey(const OpKey& key);

}  // namespace odana::vulkan

#endif  // ODANA_NATIVE_VULKAN_VK_SELECT_H_
