// Runtime CPU feature detection, selector compile-time tests, and fallback
// logging (see cpu_select.h).

#include "cpu/cpu_select.h"

#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_set>

#if defined(__linux__)
#include <unistd.h>
#if defined(__aarch64__)
#include <sys/auxv.h>
#endif
#endif

namespace odana::cpu {
namespace {

// Compile-time checks of the selector (ARCHITECTURE 16.2).
constexpr CpuFacts kPi5{4, 16384, true, true, true, true, false};
constexpr CpuFacts kScalar{1, 4096, false, false, false, false, false};

static_assert(Select({CpuOp::kLinear, kTypeQ4_K, 2560, 2560, 1, false}, kPi5)
                  .variant == CpuVariant::kArm64SdotMatvec);
static_assert(Select({CpuOp::kLinear, kTypeQ4_K, 2560, 2560, 1, false}, kPi5)
                  .tier == CpuTier::kFast);
static_assert(Select({CpuOp::kLinear, kTypeQ4_K, 2560, 2560, 512, true}, kPi5)
                  .variant == CpuVariant::kArm64SdotGemmRepacked);
static_assert(Select({CpuOp::kLinear, kTypeQ4_K, 2560, 2560, 512, false}, kPi5)
                  .tier == CpuTier::kGeneric);
static_assert(Select({CpuOp::kLinear, kTypeQ6_K, 2560, 2560, 1, false}, kPi5)
                  .variant == CpuVariant::kArm64SdotMatvec);
static_assert(Select({CpuOp::kLinear, kTypeQ8_0, 2560, 2560, 1, false}, kPi5)
                  .variant == CpuVariant::kArm64SdotMatvec);
static_assert(Select({CpuOp::kLinear, kTypeQ4_K, 256, 256, 1, false}, kScalar)
                  .tier == CpuTier::kFallback);
static_assert(
    Select({CpuOp::kAttention, kTypeQ8_0, 0, 128, 1, false, true, false}, kPi5)
        .variant == CpuVariant::kArm64SdotAttnQ8);
static_assert(
    Select({CpuOp::kAttention, kTypeF16, 0, 128, 1, false, false, true}, kPi5)
        .variant == CpuVariant::kArm64NeonAttnF16);
static_assert(Select({CpuOp::kDeltaNet, kTypeF32, 0, 128, 1, false}, kPi5)
                  .variant == CpuVariant::kArm64NeonDeltaNet);
constexpr CpuFacts kX86Avx2{8, 4096, false, false, false, false, true, true, false};
static_assert(Select({CpuOp::kLinear, kTypeQ4_K, 2560, 2560, 1, false}, kX86Avx2)
                  .variant == CpuVariant::kX86Avx2Q4K);
static_assert(Select({CpuOp::kLinear, kTypeQ5_K, 2560, 2560, 1, false}, kX86Avx2)
                  .variant == CpuVariant::kX86Avx2Q5K);
static_assert(Select({CpuOp::kLinear, kTypeQ6_K, 2560, 2560, 1, false}, kX86Avx2)
                  .variant == CpuVariant::kX86Avx2Q6K);
static_assert(Select({CpuOp::kLinear, kTypeQ8_0, 2560, 2560, 1, false}, kX86Avx2)
                  .variant == CpuVariant::kX86Avx2Q8_0);
static_assert(Select({CpuOp::kLinear, kTypeF32, 256, 256, 1, false}, kX86Avx2)
                  .variant == CpuVariant::kX86Avx2F32);
static_assert(Select({CpuOp::kLinear, kTypeF16, 256, 256, 1, false}, kX86Avx2)
                  .variant == CpuVariant::kX86Avx2F16);

}  // namespace

const char* OpName(CpuOp op) {
  switch (op) {
    case CpuOp::kLinear:
      return "linear";
    case CpuOp::kLinearMany:
      return "linear_many";
    case CpuOp::kGateUp:
      return "gate_up";
    case CpuOp::kAttention:
      return "attention";
    case CpuOp::kDeltaNet:
      return "deltanet";
    case CpuOp::kNorm:
      return "norm";
    case CpuOp::kOther:
      return "other";
  }
  return "unknown";
}

const char* VariantName(CpuVariant v) {
  switch (v) {
    case CpuVariant::kArm64SdotMatvec:
      return "arm64_sdot_matvec";
    case CpuVariant::kArm64SdotGemmRepacked:
      return "arm64_sdot_gemm_4x4";
    case CpuVariant::kArm64SdotMatvecGeneric:
      return "arm64_sdot_matvec_mt";
    case CpuVariant::kArm64NeonF16:
      return "arm64_neon_f16";
    case CpuVariant::kArm64NeonF32:
      return "arm64_neon_f32";
    case CpuVariant::kArm64SdotAttnQ8:
      return "arm64_sdot_attn_q8";
    case CpuVariant::kArm64NeonAttnF16:
      return "arm64_neon_attn_f16";
    case CpuVariant::kArm64NeonDeltaNet:
      return "arm64_neon_deltanet";
    case CpuVariant::kX86Avx2F32:
      return "x86_avx2_f32";
    case CpuVariant::kX86Avx2F16:
      return "x86_avx2_f16";
    case CpuVariant::kX86Avx2Q4K:
      return "x86_avx2_q4k";
    case CpuVariant::kX86Avx2Q5K:
      return "x86_avx2_q5k";
    case CpuVariant::kX86Avx2Q6K:
      return "x86_avx2_q6k";
    case CpuVariant::kX86Avx2Q8_0:
      return "x86_avx2_q8_0";
    case CpuVariant::kX86Avx2AttnF16:
      return "x86_avx2_attn_f16";
    case CpuVariant::kGenericMt:
      return "generic_mt";
    case CpuVariant::kReferenceScalar:
      return "reference_scalar";
  }
  return "unknown";
}

const char* TierName(CpuTier t) {
  switch (t) {
    case CpuTier::kFast:
      return "fast";
    case CpuTier::kGeneric:
      return "generic";
    case CpuTier::kFallback:
      return "fallback";
  }
  return "unknown";
}

CpuFacts DetectCpuFacts(int threads) {
  CpuFacts f;
  f.threads = threads > 0 ? threads : 1;
#if defined(__linux__)
  const long ps = sysconf(_SC_PAGESIZE);
  if (ps > 0) f.page_size = uint64_t(ps);
#endif
#if defined(__aarch64__)
  f.is_arm64 = true;
  f.has_neon = true;
#if defined(__linux__)
  const unsigned long hwcap = getauxval(AT_HWCAP);
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1 << 9)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1 << 10)
#endif
  f.has_dotprod = (hwcap & HWCAP_ASIMDDP) != 0;
  f.has_fp16 = (hwcap & HWCAP_FPHP) != 0 && (hwcap & HWCAP_ASIMDHP) != 0;
#endif
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  __builtin_cpu_init();
  f.has_avx2 = __builtin_cpu_supports("avx2");
  f.has_fma = __builtin_cpu_supports("fma");
  f.has_avx512 = __builtin_cpu_supports("avx512f");
#endif
  return f;
}

void LogFallbackOnce(const CpuOpKey& key, const CpuChoice& choice) {
  if (choice.tier != CpuTier::kFallback) return;
  static std::mutex mu;
  static std::unordered_set<std::string> seen;
  const std::string tag = std::string(OpName(key.op)) + ":t" +
                          std::to_string(key.ggml_type) + ":n" +
                          std::to_string(key.n);
  std::lock_guard<std::mutex> lock(mu);
  if (!seen.insert(tag).second) return;
  std::fprintf(stderr, "perf fallback: %s type=%u n=%lld -> %s (%s)\n",
               OpName(key.op), key.ggml_type, static_cast<long long>(key.n),
               VariantName(choice.variant), choice.reason);
}

}  // namespace odana::cpu
