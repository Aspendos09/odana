"""FlashAttention rows as a specialization constant, per-kernel shared-memory
fit (large optional kernels are left out instead of failing their group) and
the shared_limit tunable that simulates a small device (one-off patch)."""


def sub(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == count, (path, old[:70], s.count(old))
    open(path, "w", encoding="utf-8").write(s.replace(old, new))


sub("native/vulkan/shaders/attention_fa_f16.comp",
    "const uint kRows = 32u;         // query rows per workgroup\n",
    "// Query rows per workgroup: specialization constant 0 (Tuning::fa_rows,\n"
    "// ARCHITECTURE 5.3.11; FaRowsValid: a multiple of kRowGroups up to 64).\n"
    "layout(constant_id = 0) const uint kRows = 32u;\n")
sub("native/vulkan/shaders/rel_attention_fa.comp",
    "const uint kRows = 32u;\n",
    "// Query rows per workgroup: specialization constant 0 (Tuning::fa_rows,\n"
    "// ARCHITECTURE 5.3.11; FaRowsValid: a multiple of kRowGroups up to 64).\n"
    "layout(constant_id = 0) const uint kRows = 32u;\n")
sub("native/vulkan/shaders/rel_attention_fa.comp",
    "shared float shSink[kRows];          // 128 B (Sink * kLog2E) -> total 31,360 B < 32 KB",
    "shared float shSink[kRows];          // 128 B (Sink * kLog2E) -> total 31,360 B < 32 KB\n"
    "                                     // at 32 rows (RelFaSharedBytes)")

H = "native/vulkan/vk_device_profile.h"
sub(H, """/// Threads per workgroup of the FP16 GEMM with `tile`.""", """// FlashAttention (attention_fa_f16, rel_attention_fa): query rows per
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

/// Threads per workgroup of the FP16 GEMM with `tile`.""")
sub(H, """  /// Matvec rows per workgroup (MatvecRowsValid).
  uint32_t matvec_rows = kDefaultMatvecRows;
};""", """  /// Matvec rows per workgroup (MatvecRowsValid).
  uint32_t matvec_rows = kDefaultMatvecRows;
  /// FlashAttention query rows per workgroup (FaRowsValid).
  uint32_t fa_rows = kDefaultFaRows;
  /// Shared memory to assume per workgroup, bytes, when below the device's
  /// (0: the device's). Simulates small devices (16 KB: the Vulkan minimum,
  /// V3D) on a larger one; the defaults are then picked for that size.
  uint32_t shared_limit = 0;
};""")
sub(H, """      !GemmTileValid(t.mulmm_tile)) {
    return false;
  }""", """      !GemmTileValid(t.mulmm_tile) || !FaRowsValid(t.fa_rows)) {
    return false;
  }""")
sub(H, """  if (Equals(key, key_end, "matvec_rows")) {""", """  if (Equals(key, key_end, "fa_rows")) {
    t->fa_rows = v;
    return true;
  }
  if (Equals(key, key_end, "shared_limit")) {
    t->shared_limit = v;
    return true;
  }
  if (Equals(key, key_end, "matvec_rows")) {""")

C = "native/vulkan/vk_device_profile.cpp"
sub(C, """static_assert(TuningFor(kShared16).mulmm_tile == 32);""", """static_assert(TuningFor(kShared16).mulmm_tile == 32);
// Shared memory of the large optional kernels: the totals their shaders state.
static_assert(RelFaSharedBytes(32) == 31360);   // rel_attention_fa.comp
static_assert(FaSharedBytesD256(32) == 29696);  // attention_fa_f16 d256: 29.7 KB
static_assert(FaSharedBytesD128(32) == 30208);
static_assert(kDecSharedBytes == 16896 && kDecSharedBytes > 16384);
static_assert(RelFaSharedBytes(16) > 16384);  // no FA row count fits 16 KB
static_assert(TuningFor(kRdna).fa_rows == 32 && FaRowsValid(16) &&
              FaRowsValid(64) && !FaRowsValid(48) && !FaRowsValid(8));""")

B = "native/vulkan/vk_backend.cpp"
sub(B, """  tuning_ = TuningFor(facts_);
  // Older name of the "wave" tunable, kept so existing scripts still work.
  if (const char* env = std::getenv("ODANA_VK_MMQ_SUBGROUP")) {
    tuning_.wave = uint32_t(std::atoi(env));
  }
  const char* tune = std::getenv("ODANA_VK_TUNE");
  if (!ApplyTuneOverrides(tune, &tuning_)) {""", """  const char* tune = std::getenv("ODANA_VK_TUNE");
  // Defaults for the device, then the overrides. A shared_limit below the
  // device's makes it a smaller device: the defaults are picked again for
  // that size, then the overrides applied again on top.
  bool tune_ok = ApplyDeviceTuning(tune);
  if (tune_ok && tuning_.shared_limit != 0 &&
      (facts_.max_shared_bytes == 0 ||
       tuning_.shared_limit < facts_.max_shared_bytes)) {
    facts_.max_shared_bytes = tuning_.shared_limit;
    tune_ok = ApplyDeviceTuning(tune);
  }
  if (!tune_ok) {""")
sub(B, """\"mmq_tn, mulmm_tile, matvec_rows)";""", """\"mmq_tn, mulmm_tile, matvec_rows, fa_rows, shared_limit)";""")
sub(B, """bool VkBackend::ReadDeviceProfile(bool is_cpu_dev) {""", """bool VkBackend::ApplyDeviceTuning(const char* tune) {
  tuning_ = TuningFor(facts_);
  // Older name of the "wave" tunable, kept so existing scripts still work.
  if (const char* env = std::getenv("ODANA_VK_MMQ_SUBGROUP")) {
    tuning_.wave = uint32_t(std::atoi(env));
  }
  return ApplyTuneOverrides(tune, &tuning_);
}

bool VkBackend::ReadDeviceProfile(bool is_cpu_dev) {""")

BH = "native/vulkan/vk_backend.h"
s = open(BH, encoding="utf-8").read()
import re
m = re.search(r"\n(\s*)bool ReadDeviceProfile\(bool is_cpu_dev\);", s)
assert m, "ReadDeviceProfile decl"
indent = m.group(1)
s = s.replace(m.group(0), f"""
{indent}/// tuning_ = TuningFor(facts_) plus ODANA_VK_MMQ_SUBGROUP and the
{indent}/// ODANA_VK_TUNE overrides `tune`; false for a bad override.
{indent}bool ApplyDeviceTuning(const char* tune);{m.group(0)}""")
open(BH, "w", encoding="utf-8").write(s)

P = "native/vulkan/vk_pipelines.cpp"
sub(P, """    std::span<const uint32_t> spec{};  // specialization constants 0, 1, ...
  };""", """    std::span<const uint32_t> spec{};  // specialization constants 0, 1, ...
    uint32_t shared_bytes = 0;  // optional kernels: left out when above the
                                // device's shared memory (0: always fits)
  };
  // True when an optional kernel's shared memory fits the device.
  const auto fits = [&](const Spec& s) {
    return s.shared_bytes == 0 || facts_.max_shared_bytes == 0 ||
           s.shared_bytes <= facts_.max_shared_bytes;
  };""")
sub(P, """  const std::array<uint32_t, 1> mv = {tuning_.matvec_rows};
""", """  const std::array<uint32_t, 1> mv = {tuning_.matvec_rows};
  // FlashAttention query rows (specialization constant 0).
  const std::array<uint32_t, 1> fa = {tuning_.fa_rows};
  const uint32_t fa_d128 = FaSharedBytesD128(tuning_.fa_rows);
  const uint32_t fa_d256 = FaSharedBytesD256(tuning_.fa_rows);
  const uint32_t fa_rel = RelFaSharedBytes(tuning_.fa_rows);
""")
# Optional large kernels: shared bytes (and rows for FA).
ENTRIES = {
    # name: (old tail, new tail)
    '"attention_dec_kv8", &p_attention_dec_kv8_, kSpvAttentionDecKv8, 4,\n         sizeof(AttentionDecPC), wave, kClusterSubgroup},':
    '"attention_dec_kv8", &p_attention_dec_kv8_, kSpvAttentionDecKv8, 4,\n         sizeof(AttentionDecPC), wave, kClusterSubgroup, {}, kDecSharedBytes},',
    '"attention_dec_kv8_d256", &p_attention_dec_kv8_d256_,\n         kSpvAttentionDecKv8D256, 4, sizeof(AttentionDecPC), wave, kClusterSubgroup},':
    '"attention_dec_kv8_d256", &p_attention_dec_kv8_d256_,\n         kSpvAttentionDecKv8D256, 4, sizeof(AttentionDecPC), wave, kClusterSubgroup,\n         {}, kDecSharedBytes},',
    '"rel_attention_dec_kv8", &p_rel_attention_dec_kv8_,\n         kSpvRelAttentionDecKv8, 7, sizeof(RelAttentionDecPC), wave, kClusterSubgroup},':
    '"rel_attention_dec_kv8", &p_rel_attention_dec_kv8_,\n         kSpvRelAttentionDecKv8, 7, sizeof(RelAttentionDecPC), wave, kClusterSubgroup,\n         {}, kDecSharedBytes},',
    '"attention_fa_f16", &p_attention_fa_f16_, kSpvAttentionFaF16, 4,\n         sizeof(AttentionFaPC), wave, kClusterSubgroup},':
    '"attention_fa_f16", &p_attention_fa_f16_, kSpvAttentionFaF16, 4,\n         sizeof(AttentionFaPC), wave, kClusterSubgroup, fa, fa_d128},',
    '"attention_fa_f16_d256", &p_attention_fa_f16_d256_,\n         kSpvAttentionFaF16D256, 4, sizeof(AttentionFaPC), wave, kClusterSubgroup},':
    '"attention_fa_f16_d256", &p_attention_fa_f16_d256_,\n         kSpvAttentionFaF16D256, 4, sizeof(AttentionFaPC), wave, kClusterSubgroup,\n         fa, fa_d256},',
    '"attention_dec_f16", &p_attention_dec_f16_, kSpvAttentionDecF16, 4,\n         sizeof(AttentionDecPC), wave, kClusterSubgroup},':
    '"attention_dec_f16", &p_attention_dec_f16_, kSpvAttentionDecF16, 4,\n         sizeof(AttentionDecPC), wave, kClusterSubgroup, {}, kDecSharedBytes},',
    '"attention_dec_f16_d256", &p_attention_dec_f16_d256_,\n         kSpvAttentionDecF16D256, 4, sizeof(AttentionDecPC), wave, kClusterSubgroup},':
    '"attention_dec_f16_d256", &p_attention_dec_f16_d256_,\n         kSpvAttentionDecF16D256, 4, sizeof(AttentionDecPC), wave, kClusterSubgroup,\n         {}, kDecSharedBytes},',
    '"rel_attention_fa_f16", &p_rel_attention_fa_f16_,\n         kSpvRelAttentionFaF16, 7, sizeof(RelAttentionFaPC), wave, kClusterSubgroup},':
    '"rel_attention_fa_f16", &p_rel_attention_fa_f16_,\n         kSpvRelAttentionFaF16, 7, sizeof(RelAttentionFaPC), wave, kClusterSubgroup,\n         fa, fa_rel},',
    '"rel_attention_fa_kv8", &p_rel_attention_fa_kv8_,\n         kSpvRelAttentionFaKv8, 7, sizeof(RelAttentionFaPC), wave, kClusterSubgroup},':
    '"rel_attention_fa_kv8", &p_rel_attention_fa_kv8_,\n         kSpvRelAttentionFaKv8, 7, sizeof(RelAttentionFaPC), wave, kClusterSubgroup,\n         fa, fa_rel},',
    '"rel_attention_dec", &p_rel_attention_dec_, kSpvRelAttentionDec, 7,\n         sizeof(RelAttentionDecPC), wave, kClusterSubgroup},':
    '"rel_attention_dec", &p_rel_attention_dec_, kSpvRelAttentionDec, 7,\n         sizeof(RelAttentionDecPC), wave, kClusterSubgroup, {}, kDecSharedBytes},',
}
for old, new in ENTRIES.items():
    sub(P, old, new)
print("entries ok")
