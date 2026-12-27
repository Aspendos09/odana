// Pure Vulkan kernel selector (ARCHITECTURE 16.2): names, once-only fallback
// logging, and compile-time static_assert tests pinning RX 6700 XT choices and
// explicit fallback reasons on constrained devices.
//
// Inputs: OpKey, Choice. Outputs: human-readable names and one stderr line per
// unique bucketed fallback key.
// Leaves to others: dispatch (vk_ops.cpp, vk_qwen4.cpp, vk_vision_ops.cpp).
//
// Extending: add a static_assert whenever a new Variant or limit is added.

#include "vulkan/vk_select.h"

#include <cstdio>
#include <vector>

namespace odana::vulkan {

namespace {

// --- Compile-time tests ----------------------------------------------------

constexpr DeviceFacts MakeRdna2() {
  DeviceFacts f{};
  f.vendor_id = kVendorAmd;
  f.subgroup_size = 32;
  f.min_subgroup = 32;
  f.max_subgroup = 64;
  f.size_control = true;
  f.fp16 = true;
  f.int_dot = true;
  f.max_workgroup_threads = 1024;
  f.max_shared_bytes = 65536;
  return f;
}

constexpr DeviceFacts MakeV3d() {
  DeviceFacts f{};
  f.vendor_id = kVendorBroadcom;
  f.subgroup_size = 16;
  f.min_subgroup = 16;
  f.max_subgroup = 16;
  f.fp16 = false;
  f.int_dot = false;
  f.max_workgroup_threads = 256;
  f.max_shared_bytes = 16384;
  return f;
}

constexpr DeviceFacts MakeSmallSubgroup() {
  DeviceFacts f = MakeRdna2();
  f.subgroup_size = 4;
  f.min_subgroup = 4;
  f.max_subgroup = 4;
  f.size_control = false;
  return f;
}

constexpr DeviceFacts kRdna2 = MakeRdna2();
constexpr Tuning kRdna2Tune = TuningFor(kRdna2);
constexpr DeviceFacts kV3d = MakeV3d();
constexpr Tuning kV3dTune = TuningFor(kV3d);

// Bucketing rules (ARCHITECTURE 16.1).
static_assert(SizeBucket(0) == 0 && SizeBucket(1) == 0);
static_assert(SizeBucket(256) == 8 && SizeBucket(257) == 9);
static_assert(TokenBucket(1) == 0 && TokenBucket(2) == 1 && TokenBucket(7) == 1);
static_assert(TokenBucket(8) == 2 && TokenBucket(64) == 3 &&
              TokenBucket(512) == 4);

// RDNA2 fast paths match existing dispatch rules identically.
constexpr OpKey LinearKey(uint32_t type, int64_t rows, int64_t cols, int64_t n,
                          bool fast = true, bool q8 = true) {
  OpKey k{};
  k.op = Op::kLinear;
  k.ggml_type = type;
  k.rows = rows;
  k.cols = cols;
  k.n = n;
  k.fast_math = fast;
  k.has_q8_input = q8;
  return k;
}

static_assert(Select(LinearKey(kSelTypeQ4K, 2560, 2560, 512), kRdna2,
                     kRdna2Tune)
                  .variant == Variant::kMulMmq);
static_assert(Select(LinearKey(kSelTypeQ4K, 2560, 2560, 512), kRdna2,
                     kRdna2Tune)
                  .tier == Tier::kFast);
static_assert(Select(LinearKey(kSelTypeQ4K, 2560, 2560, 1), kRdna2, kRdna2Tune)
                  .variant == Variant::kLinearDp4a);
static_assert(Select(LinearKey(kSelTypeQ8_0, 32, 2560, 1, true, false), kRdna2,
                     kRdna2Tune)
                  .variant == Variant::kLinearSplitK);
static_assert(Select(LinearKey(kSelTypeQ8_0, 32, 2560, 512, true, true), kRdna2,
                     kRdna2Tune)
                  .variant == Variant::kMulMmq);
static_assert(Select(LinearKey(kSelTypeIq4Xs, 200000, 2560, 1), kRdna2,
                     kRdna2Tune)
                  .variant == Variant::kLinearDp4a);
static_assert(Select(LinearKey(kSelTypeF32, 128, 2560, 1, true, false), kRdna2,
                     kRdna2Tune)
                  .variant == Variant::kLinearSplitK);
static_assert(Select(LinearKey(kSelTypeQ4_0, 2560, 2560, 1), kRdna2, kRdna2Tune)
                  .variant == Variant::kLinearIq);
static_assert(Select(LinearKey(kSelTypeQ4_0, 2560, 2560, 1), kRdna2, kRdna2Tune)
                  .tier == Tier::kFast);
static_assert(Select(LinearKey(kSelTypeQ4_1, 2560, 2560, 1), kRdna2, kRdna2Tune)
                  .variant == Variant::kLinearIq);
static_assert(Select(LinearKey(kSelTypeQ5_0, 2560, 2560, 1), kRdna2, kRdna2Tune)
                  .variant == Variant::kLinearIq);
static_assert(Select(LinearKey(kSelTypeQ5_1, 2560, 2560, 1), kRdna2, kRdna2Tune)
                  .variant == Variant::kLinearIq);

// GateUp guard: Q4_K uses fused DP4A, non-Q4_K falls back explicitly.
constexpr OpKey GateUpKey(uint32_t g, uint32_t u, int64_t n) {
  OpKey k{};
  k.op = Op::kGateUp;
  k.ggml_type = g;
  k.ggml_type2 = u;
  k.cols = 2560;
  k.n = n;
  k.fast_math = true;
  return k;
}
static_assert(Select(GateUpKey(kSelTypeQ4K, kSelTypeQ4K, 1), kRdna2, kRdna2Tune)
                  .variant == Variant::kGateUpDp4a);
static_assert(Select(GateUpKey(kSelTypeQ5K, kSelTypeQ4K, 1), kRdna2, kRdna2Tune)
                  .variant == Variant::kLinearDp4a);
static_assert(Select(GateUpKey(kSelTypeQ5K, kSelTypeQ4K, 1), kRdna2, kRdna2Tune)
                  .tier == Tier::kFast);
static_assert(Select(GateUpKey(999, kSelTypeQ4K, 1), kRdna2, kRdna2Tune).tier ==
              Tier::kUnsupported);

// MoE: 256 experts allowed in prompt GEMM; > 256 falls back with reason.
constexpr OpKey MoeKey(int64_t experts, int64_t n, Layout layout) {
  OpKey k{};
  k.op = Op::kMoeExperts;
  k.ggml_type = kSelTypeIq2Xxs;
  k.ggml_type2 = kSelTypeIq2Xs;
  k.layout = layout;
  k.rows = 512;
  k.cols = 2048;
  k.experts = experts;
  k.used = 8;
  k.n = n;
  k.fast_math = true;
  return k;
}
static_assert(Select(MoeKey(256, 512, Layout::kSplitGateUp), kRdna2, kRdna2Tune)
                  .variant == Variant::kMoeMmF16);
static_assert(Select(MoeKey(512, 512, Layout::kSplitGateUp), kRdna2, kRdna2Tune)
                  .tier == Tier::kUnsupported);
static_assert(Select(MoeKey(128, 1, Layout::kFusedGateUp), kRdna2, kRdna2Tune)
                  .variant == Variant::kMoeDecDp4a);
static_assert(Select(MoeKey(128, 1, Layout::kFusedGateUp), MakeSmallSubgroup(),
                     TuningFor(MakeSmallSubgroup()))
                  .tier == Tier::kGeneric);

// Attention: RDNA2 group 8 Q8 decode uses sliced kAttentionDec; group 5 falls
// back to serial; V3D (16 KB shared, no FP16) falls back with explicit reason.
constexpr OpKey AttnKey(int64_t group, int64_t n, Layout kv,
                        int64_t head_dim = 128) {
  OpKey k{};
  k.op = Op::kAttention;
  k.layout = kv;
  k.group = group;
  k.head_dim = head_dim;
  k.n = n;
  k.fast_math = true;
  return k;
}
static_assert(Select(AttnKey(3, 1, Layout::kKvQ8), kRdna2, kRdna2Tune)
                  .variant == Variant::kAttentionDec);
static_assert(Select(AttnKey(5, 1, Layout::kKvQ8), kRdna2, kRdna2Tune)
                  .variant == Variant::kAttentionDec);
static_assert(Select(AttnKey(6, 1, Layout::kKvQ8), kRdna2, kRdna2Tune)
                  .variant == Variant::kAttentionDec);
static_assert(Select(AttnKey(8, 1, Layout::kKvQ8), kRdna2, kRdna2Tune)
                  .variant == Variant::kAttentionDec);
static_assert(Select(AttnKey(3, 512, Layout::kKvF16), kRdna2, kRdna2Tune)
                  .variant == Variant::kAttentionFa);
static_assert(Select(AttnKey(4, 512, Layout::kKvF16), kRdna2, kRdna2Tune)
                  .variant == Variant::kAttentionFa);
static_assert(Select(AttnKey(6, 512, Layout::kKvF16), kRdna2, kRdna2Tune)
                  .variant == Variant::kAttentionFa);
static_assert(Select(AttnKey(33, 512, Layout::kKvF16), kRdna2, kRdna2Tune).tier ==
              Tier::kSerial);
static_assert(Select(AttnKey(4, 512, Layout::kKvF16), kV3d, kV3dTune).tier ==
              Tier::kSerial);
static_assert(Select(AttnKey(4, 1, Layout::kKvF16), kV3d, kV3dTune).tier ==
              Tier::kGeneric);
// Unsupported quant type returns kUnsupported.
static_assert(Select(LinearKey(999, 256, 256, 1), kRdna2, kRdna2Tune).tier ==
              Tier::kUnsupported);

}  // namespace

const char* OpName(Op op) {
  switch (op) {
    case Op::kLinear:
      return "linear";
    case Op::kLinearMany:
      return "linear_many";
    case Op::kGateUp:
      return "gate_up";
    case Op::kQkv:
      return "qkv";
    case Op::kMoeExperts:
      return "moe_experts";
    case Op::kAttention:
      return "attention";
    case Op::kRelAttention:
      return "rel_attention";
    case Op::kQsaAttention:
      return "qsa_attention";
    case Op::kFullAttention:
      return "full_attention";
  }
  return "unknown";
}

const char* LayoutName(Layout layout) {
  switch (layout) {
    case Layout::kDefault:
      return "default";
    case Layout::kFusedGateUp:
      return "fused_gate_up";
    case Layout::kSplitGateUp:
      return "split_gate_up";
    case Layout::kKvF32:
      return "kv_f32";
    case Layout::kKvF16:
      return "kv_f16";
    case Layout::kKvQ8:
      return "kv_q8";
    case Layout::kKvTurbo4:
      return "kv_turbo4";
  }
  return "unknown";
}

const char* TierName(Tier tier) {
  switch (tier) {
    case Tier::kFast:
      return "fast";
    case Tier::kGeneric:
      return "generic";
    case Tier::kSerial:
      return "serial";
    case Tier::kHost:
      return "host";
    case Tier::kUnsupported:
      return "unsupported";
  }
  return "unknown";
}

const char* VariantName(Variant variant) {
  switch (variant) {
    case Variant::kMulMmq:
      return "mul_mmq";
    case Variant::kMulMmF16:
      return "mul_mm_f16";
    case Variant::kMulMmF32:
      return "mul_mm_f32";
    case Variant::kMulMmBf16F16:
      return "mul_mm_bf16_f16";
    case Variant::kMulMmBf16:
      return "mul_mm_bf16";
    case Variant::kMulMmF32F16:
      return "mul_mm_f32_f16";
    case Variant::kLinearDp4a:
      return "linear_dp4a";
    case Variant::kLinearSplitK:
      return "linear_split_k";
    case Variant::kLinearMatvec:
      return "linear_matvec";
    case Variant::kLinearIq:
      return "linear_iq";
    case Variant::kGateUpDp4a:
      return "gate_up_dp4a";
    case Variant::kGateUpF32:
      return "gate_up_f32";
    case Variant::kQkvDp4a:
      return "qkv_dp4a";
    case Variant::kQkvF32:
      return "qkv_f32";
    case Variant::kMoeMmF16:
      return "moe_mm_f16";
    case Variant::kMoeMmF32:
      return "moe_mm_f32";
    case Variant::kMoeDecDp4a:
      return "moe_dec_dp4a";
    case Variant::kMoeIq:
      return "moe_iq";
    case Variant::kAttentionFa:
      return "attention_fa";
    case Variant::kAttentionDec:
      return "attention_dec";
    case Variant::kAttentionSplit:
      return "attention_split";
    case Variant::kAttentionSerial:
      return "attention_serial";
    case Variant::kRelAttentionFa:
      return "rel_attention_fa";
    case Variant::kRelAttentionDec:
      return "rel_attention_dec";
    case Variant::kRelAttentionSerial:
      return "rel_attention_serial";
    case Variant::kQsaPromptTiled:
      return "qsa_prompt_tiled";
    case Variant::kQsaDecodeGather:
      return "qsa_decode_gather";
    case Variant::kQsaSerial:
      return "qsa_serial";
    case Variant::kFullAttentionF16:
      return "full_attention_f16";
    case Variant::kFullAttentionF32:
      return "full_attention_f32";
    case Variant::kUnsupported:
      return "unsupported";
  }
  return "unknown";
}

std::string FormatOpKey(const OpKey& key) {
  char buf[192]{};
  std::snprintf(buf, sizeof(buf),
                "type=%u layout=%s r=%lld c=%lld n=%lld grp=%lld exp=%lld "
                "hd=%lld",
                key.ggml_type, LayoutName(key.layout),
                static_cast<long long>(key.rows),
                static_cast<long long>(key.cols),
                static_cast<long long>(key.n),
                static_cast<long long>(key.group),
                static_cast<long long>(key.experts),
                static_cast<long long>(key.head_dim));
  return buf;
}

void LogFallbackOnce(const OpKey& key, const Choice& choice) {
  if (!key.fast_math || choice.tier == Tier::kFast) return;
  static std::vector<OpKeyBucketed> seen;
  const OpKeyBucketed bucket = BucketKey(key);
  for (const OpKeyBucketed& prev : seen) {
    if (prev == bucket) return;
  }
  seen.push_back(bucket);
  const std::string desc = FormatOpKey(key);
  if (choice.rejected != nullptr && choice.rejected[0] != '\0') {
    std::fprintf(stderr, "perf fallback: %s %s: %s (%s; rejected: %s)\n",
                 OpName(key.op), desc.c_str(), VariantName(choice.variant),
                 choice.reason, choice.rejected);
  } else {
    std::fprintf(stderr, "perf fallback: %s %s: %s (%s)\n", OpName(key.op),
                 desc.c_str(), VariantName(choice.variant), choice.reason);
  }
}

}  // namespace odana::vulkan
