// Pure constexpr kernel selector for native/cpu/ (ARCHITECTURE 5.1.1, 16.2).
// Every kernel choice goes through Select(); non-fast fallbacks are logged
// once per key with their reason ("perf fallback: ..."). No model names.
//
// Inputs: CpuFacts (runtime ISA flags, cores, page size) and CpuOpKey.
// Outputs: CpuChoice (variant, tier, reason).
// Leaves to others: executing the selected kernel (cpu_fast_backend.cpp).
//
// Extending: add a CpuVariant value, its Eligibility rule in Select(), and
// static_assert checks in cpu_select.cpp.

#pragma once

#include <cstdint>

namespace odana::cpu {

enum class CpuOp : uint8_t {
  kLinear,
  kLinearMany,
  kGateUp,
  kAttention,
  kDeltaNet,
  kNorm,
  kOther,
};

enum class CpuVariant : uint8_t {
  kArm64SdotMatvec,
  kArm64SdotGemmRepacked,
  kArm64SdotMatvecGeneric,
  kArm64NeonF16,
  kArm64NeonF32,
  kArm64SdotAttnQ8,
  kArm64NeonAttnF16,
  kArm64NeonDeltaNet,
  kX86Avx2F32,
  kX86Avx2F16,
  kX86Avx2Q4K,
  kX86Avx2Q5K,
  kX86Avx2Q6K,
  kX86Avx2Q8_0,
  kX86Avx2AttnF16,
  kGenericMt,
  kReferenceScalar,
};

enum class CpuTier : uint8_t {
  kFast,
  kGeneric,
  kFallback,
};

struct CpuFacts {
  int threads = 1;
  uint64_t page_size = 4096;
  bool is_arm64 = false;
  bool has_dotprod = false;  // ARMv8.2 SDOT/UDOT
  bool has_fp16 = false;     // ARMv8.2 fphp + asimdhp
  bool has_neon = false;
  bool has_avx2 = false;
  bool has_fma = false;
  bool has_avx512 = false;
};

struct CpuOpKey {
  CpuOp op = CpuOp::kLinear;
  uint32_t ggml_type =
      0;  // ggml tensor type (0=F32,1=F16,2=Q4_0,8=Q8_0,12=Q4_K,14=Q6_K)
  int64_t rows = 0;
  int64_t cols = 0;
  int64_t n = 1;
  bool repacked = false;
  bool kv_q8 = false;
  bool kv_f16 = false;
};

struct CpuChoice {
  CpuVariant variant = CpuVariant::kReferenceScalar;
  CpuTier tier = CpuTier::kFallback;
  const char* reason = "unspecialized";
};

// ggml type ids (matches core/gguf and core/quants/dequant.cpp).
inline constexpr uint32_t kTypeF32 = 0;
inline constexpr uint32_t kTypeF16 = 1;
inline constexpr uint32_t kTypeQ4_0 = 2;
inline constexpr uint32_t kTypeQ8_0 = 8;
inline constexpr uint32_t kTypeQ4_K = 12;
inline constexpr uint32_t kTypeQ5_K = 13;
inline constexpr uint32_t kTypeQ6_K = 14;
inline constexpr uint32_t kTypeBF16 = 30;

// The repacked tile GEMM runs every batch; one token takes the matvec path.
inline constexpr int64_t kGemmMinTokens = 2;

// Tile GEMM shape (ARCHITECTURE 5.1.1, sweep in RESEARCH 44). A tile is
// kGemmTilePanels panels of 4 tokens that share one unpack of each weight
// block; its activations for one column chunk stay below a 512 KB L2.
inline constexpr int64_t kGemmTilePanels = 32;
inline constexpr int64_t kGemmL2Bytes = 400 * 1024;

/// Weight blocks (256 columns each) per cache chunk of the tile GEMM. Chunks
/// have about equal size: every chunk writes y back once, so a short last
/// chunk would be pure overhead.
constexpr int64_t GemmChunkBlocks(int64_t nblocks, int64_t panels,
                                  int64_t panel_bytes) {
  const int64_t fit = kGemmL2Bytes / (panels * panel_bytes);
  const int64_t most = fit > 0 ? fit : 1;
  const int64_t chunks = (nblocks + most - 1) / most;
  return (nblocks + chunks - 1) / chunks;
}
static_assert(GemmChunkBlocks(10, kGemmTilePanels, 1104) == 10);
static_assert(GemmChunkBlocks(36, kGemmTilePanels, 1104) == 9);

/// Pure selector: picks the best eligible CPU kernel and records whether it is
/// a fallback with a human-readable reason (ARCHITECTURE 16.2).
constexpr CpuChoice Select(const CpuOpKey& key, const CpuFacts& facts) {
  if (key.op == CpuOp::kLinear || key.op == CpuOp::kLinearMany ||
      key.op == CpuOp::kGateUp) {
    const bool is_kquant = key.ggml_type == kTypeQ4_K ||
                           key.ggml_type == kTypeQ5_K ||
                           key.ggml_type == kTypeQ6_K;
    const bool is_8block =
        key.ggml_type == kTypeQ8_0 || key.ggml_type == kTypeQ4_0;
    if (facts.is_arm64 && facts.has_dotprod && (is_kquant || is_8block)) {
      if (key.n >= kGemmMinTokens && key.repacked &&
          is_kquant) {
        return {CpuVariant::kArm64SdotGemmRepacked, CpuTier::kFast,
                "repacked SDOT tile GEMM"};
      }
      if (key.n == 1) {
        return {CpuVariant::kArm64SdotMatvec, CpuTier::kFast,
                "ARM64 SDOT matvec"};
      }
      return {CpuVariant::kArm64SdotMatvecGeneric, CpuTier::kGeneric,
              "non-repacked multi-token SDOT"};
    }
    if (facts.is_arm64 && facts.has_neon && key.ggml_type == kTypeF16) {
      return {CpuVariant::kArm64NeonF16, CpuTier::kFast, "ARM64 NEON F16"};
    }
    if (facts.is_arm64 && facts.has_neon && key.ggml_type == kTypeF32) {
      return {CpuVariant::kArm64NeonF32, CpuTier::kFast, "ARM64 NEON F32"};
    }
    if (facts.has_avx2 && facts.has_fma) {
      if (key.ggml_type == kTypeF32) {
        return {CpuVariant::kX86Avx2F32, CpuTier::kFast, "x86 AVX2+FMA F32"};
      }
      if (key.ggml_type == kTypeF16) {
        return {CpuVariant::kX86Avx2F16, CpuTier::kFast, "x86 AVX2+F16C F16"};
      }
      if (key.ggml_type == kTypeQ4_K) {
        return {CpuVariant::kX86Avx2Q4K, CpuTier::kFast, "x86 AVX2 Q4_K"};
      }
      if (key.ggml_type == kTypeQ5_K) {
        return {CpuVariant::kX86Avx2Q5K, CpuTier::kFast, "x86 AVX2 Q5_K"};
      }
      if (key.ggml_type == kTypeQ6_K) {
        return {CpuVariant::kX86Avx2Q6K, CpuTier::kFast, "x86 AVX2 Q6_K"};
      }
      if (key.ggml_type == kTypeQ8_0) {
        return {CpuVariant::kX86Avx2Q8_0, CpuTier::kFast, "x86 AVX2 Q8_0"};
      }
    }
    if (facts.threads > 1) {
      return {CpuVariant::kGenericMt, CpuTier::kGeneric,
              "portable multi-threaded linear"};
    }
    return {CpuVariant::kReferenceScalar, CpuTier::kFallback,
            "no SIMD/threads eligible"};
  }

  if (key.op == CpuOp::kAttention) {
    if (facts.is_arm64 && facts.has_dotprod && key.kv_q8) {
      return {CpuVariant::kArm64SdotAttnQ8, CpuTier::kFast,
              "ARM64 SDOT Q8_0 KV attention"};
    }
    if (facts.is_arm64 && facts.has_neon && key.kv_f16) {
      return {CpuVariant::kArm64NeonAttnF16, CpuTier::kFast,
              "ARM64 NEON FP16 KV attention"};
    }
    return {CpuVariant::kGenericMt, CpuTier::kGeneric,
            "portable multi-threaded attention"};
  }

  if (key.op == CpuOp::kDeltaNet) {
    if (facts.is_arm64 && facts.has_neon) {
      return {CpuVariant::kArm64NeonDeltaNet, CpuTier::kFast,
              "ARM64 NEON GatedDeltaNet"};
    }
    return {CpuVariant::kGenericMt, CpuTier::kGeneric,
            "portable multi-threaded DeltaNet"};
  }

  return {CpuVariant::kGenericMt, CpuTier::kGeneric, "portable op"};
}

[[nodiscard]] const char* OpName(CpuOp op);
[[nodiscard]] const char* VariantName(CpuVariant v);
[[nodiscard]] const char* TierName(CpuTier t);

/// Detects host CPU capabilities at runtime (getauxval on Linux ARM64).
[[nodiscard]] CpuFacts DetectCpuFacts(int threads);

/// Formats a one-line description of CPU facts for startup logging.
void LogFallbackOnce(const CpuOpKey& key, const CpuChoice& choice);

}  // namespace odana::cpu
