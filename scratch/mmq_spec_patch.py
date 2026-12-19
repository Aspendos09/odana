"""MMQ (mul_mmq_*) tile as specialization constants (one-off patch)."""


def sub(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == count, (path, old[:70], s.count(old))
    open(path, "w", encoding="utf-8").write(s.replace(old, new))


SPEC_NOTE = (
    "// Tile: specialization constants (ARCHITECTURE 5.3.11; defaults = the RX\n"
    "// 6700 XT tuning, host check MmqTileValid): 0 = threads = rows per\n"
    "// workgroup (local_size_x_id; one load row each), 1 = kTN tokens and\n"
    "// 2 = kTM rows per thread, so kBN = kTM * kTN tokens per workgroup.\n"
)
for q in ("q4k", "q5k", "q6k", "q8_0"):
    p = f"native/vulkan/shaders/mul_mmq_{q}.comp"
    sub(p, "layout(local_size_x = 128) in;\n",
        SPEC_NOTE + "layout(local_size_x = 128, local_size_x_id = 0) in;\n")
    sub(p, "const uint kThreads = 128u;\n",
        "const uint kThreads = gl_WorkGroupSize.x;  // specialization constant 0\n")
    sub(p, "const uint kBM = 128u;          // rows per workgroup (= threads: one load row each)\n",
        "const uint kBM = kThreads;      // rows per workgroup (= threads: one load row each)\n")
    sub(p, "const uint kTN = 8u;             // tokens per thread\n",
        "layout(constant_id = 1) const uint kTN = 8u;  // tokens per thread\n")
    sub(p, "const uint kTM = 4u;             // rows per thread\n",
        "layout(constant_id = 2) const uint kTM = 4u;  // rows per thread\n")
    sub(p, "const uint kRowStride = kBM / kTM;  // distance between a thread's rows (32)\n",
        "const uint kRowStride = kBM / kTM;  // distance between a thread's rows (default 32)\n")
    sub(p, "const uint kBN = kTN * (kThreads / (kBM / kTM));  // tokens per workgroup (32)\n",
        "const uint kBN = kTN * (kThreads / (kBM / kTM));  // tokens per workgroup (default 32)\n")

H = "native/vulkan/vk_device_profile.h"
sub(H, """/// Threads per workgroup of the FP16 GEMM with `tile`.""", """// Int8 MMQ GEMM (mul_mmq_*.comp) tile, set by specialization constants
// (ARCHITECTURE 5.3.11). Default: the RX 6700 XT tuning (RESEARCH 11.8: 4 x 8
// per thread at ~107 VGPRs; 4 x 16 spilled). Threads = rows per workgroup
// (one weight row loaded per thread); each thread holds mmq_tm rows x mmq_tn
// tokens, so a workgroup covers threads rows x (tm * tn) tokens.
inline constexpr uint32_t kDefaultMmqThreads = 128;
inline constexpr uint32_t kDefaultMmqTm = 4;
inline constexpr uint32_t kDefaultMmqTn = 8;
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

/// Threads per workgroup of the FP16 GEMM with `tile`.""")
sub(H, """  uint32_t gemm_tile = kDefaultGemmTile;
};""", """  uint32_t gemm_tile = kDefaultGemmTile;
  /// Int8 MMQ GEMM tile (MmqTileValid): threads = rows per workgroup, rows
  /// and tokens per thread.
  uint32_t mmq_threads = kDefaultMmqThreads;
  uint32_t mmq_tm = kDefaultMmqTm;
  uint32_t mmq_tn = kDefaultMmqTn;
};

/// The MMQ specialization constants of `t`.
constexpr MmqSpec MmqSpecOf(const Tuning& t) {
  return MmqSpec{t.mmq_threads, t.mmq_tn, t.mmq_tm};
}""")
sub(H, """  const uint32_t limit = f.max_workgroup_threads;
  if (limit != 0 && (e > limit || GemmThreads(g) > limit)) return false;
  return f.max_shared_bytes == 0 || GemmSharedBytes(g) <= f.max_shared_bytes;
}""", """  const MmqSpec m = MmqSpecOf(t);
  if (!MmqTileValid(m)) return false;
  const uint32_t limit = f.max_workgroup_threads;
  if (limit != 0 &&
      (e > limit || GemmThreads(g) > limit || m.threads > limit)) {
    return false;
  }
  const uint32_t shared = f.max_shared_bytes;
  return shared == 0 ||
         (GemmSharedBytes(g) <= shared && MmqSharedBytes(m) <= shared);
}""")
sub(H, """  if (Equals(key, key_end, "gemm_tile")) {
    t->gemm_tile = v;
    return true;
  }""", """  if (Equals(key, key_end, "gemm_tile")) {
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
  }""")
sub(H, """/// True when t can run on the device: element_threads is a power of two in
/// [kMinElementThreads, max_workgroup_threads], gemm_tile passes
/// GemmTileValid and its threads and shared memory fit the device (limits
/// that are 0, i.e. unknown, are not checked).""", """/// True when t can run on the device: element_threads is a power of two in
/// [kMinElementThreads, max_workgroup_threads], gemm_tile passes
/// GemmTileValid, the mmq_* values MmqTileValid, and their threads and shared
/// memory fit the device (limits that are 0, i.e. unknown, are not checked).""")

C = "native/vulkan/vk_device_profile.cpp"
sub(C, """static_assert(GemmTileValid(16) && GemmTileValid(128) && !GemmTileValid(8));""",
"""static_assert(GemmTileValid(16) && GemmTileValid(128) && !GemmTileValid(8));

// MMQ tile: the RX 6700 XT values (128 rows x 32 tokens, the old
// kMmqRowTile / kMmqTokenTile) everywhere until measured per family.
static_assert(TuningFor(kRdna).mmq_threads == 128 &&
              MmqTokenTile(MmqSpecOf(TuningFor(kRdna))) == 32);
static_assert(MmqTileValid(MmqSpec{128, 8, 4}));   // default
static_assert(MmqTileValid(MmqSpec{64, 4, 4}));    // 64 rows x 16 tokens
static_assert(MmqTileValid(MmqSpec{256, 8, 8}));   // 256 rows x 64 tokens
static_assert(!MmqTileValid(MmqSpec{256, 8, 4}));  // staging loop not exact
static_assert(!MmqTileValid(MmqSpec{96, 8, 4}));   // not a power of two
static_assert(!MmqTileValid(MmqSpec{128, 8, 3}));  // tm not a power of two
static_assert(!MmqTileValid(MmqSpec{128, 32, 4})); // too many accumulators
static_assert(MmqSharedBytes(MmqSpec{128, 8, 4}) == 20480 + 4608);
constexpr Tuning MmqTuned(const char* text) {
  bool ok = false;
  return Tuned(text, &ok);
}
static_assert(MmqTuned("mmq_threads=64,mmq_tm=2,mmq_tn=16").mmq_tm == 2);
static_assert(!TuningValid(MmqTuned("mmq_threads=256,mmq_tm=8,mmq_tn=8"),
                           Small(128)));  // 256 threads above the limit""")

B = "native/vulkan/vk_backend.cpp"
sub(B, """\\" (keys: wave, element_threads, gemm_tile)";""",
    """\\" (keys: wave, element_threads, gemm_tile, mmq_threads, mmq_tm, \"
                  \"mmq_tn)";""")
sub(B, """                  "] (2 x tile threads and its shared memory within limits)";""",
    """                  "] (2 x tile threads and its shared memory within limits), "
                  "mmq_* see MmqTileValid (ARCHITECTURE 5.3.11)";""")

P = "native/vulkan/vk_pipelines.cpp"
sub(P, """  if (has_int_dot_) {
    const std::array<Spec, 13> dp4a_specs = {{""", """  if (has_int_dot_) {
    // MMQ tile from Tuning::mmq_* (specialization constants 0-2).
    const MmqSpec mmq = MmqSpecOf(tuning_);
    const std::array<uint32_t, 3> mmq_spec = {mmq.threads, mmq.tn, mmq.tm};
    const std::array<Spec, 13> dp4a_specs = {{""")
for q, sym in (("q4k", "Q4k"), ("q6k", "Q6k"), ("q8_0", "Q8_0"), ("q5k", "Q5k")):
    old = f"""{{"mul_mmq_{q}", &p_mul_mmq_{q}_, kSpvMulMmq{sym}, 3, sizeof(MulMmPC),
         wave}},"""
    sub(P, old, f"""{{"mul_mmq_{q}", &p_mul_mmq_{q}_, kSpvMulMmq{sym}, 3, sizeof(MulMmPC),
         wave, 1, mmq_spec}},""")

O = "native/vulkan/vk_ops.cpp"
sub(O, """  const uint32_t row_tile = mmq ? kMmqRowTile : kMulMmTile;
  const uint32_t token_tile = mmq ? kMmqTokenTile : kMulMmTile;""", """  // MMQ tiles follow Tuning::mmq_* (the pipelines' specialization constants).
  static_assert(kDefaultMmqThreads == kMmqRowTile &&
                kDefaultMmqTm * kDefaultMmqTn == kMmqTokenTile);
  const MmqSpec mmq_tile = MmqSpecOf(tuning_);
  const uint32_t row_tile = mmq ? mmq_tile.threads : kMulMmTile;
  const uint32_t token_tile = mmq ? MmqTokenTile(mmq_tile) : kMulMmTile;""")

I = "native/vulkan/vk_internal.h"
sub(I, """constexpr uint32_t kMmqRowTile = 128;   // mul_mmq_*: kBM
constexpr uint32_t kMmqTokenTile = 32;  // mul_mmq_*: kBN""", """// mul_mmq_* default kBM / kBN; the dispatch uses Tuning::mmq_* (5.3.11).
constexpr uint32_t kMmqRowTile = 128;
constexpr uint32_t kMmqTokenTile = 32;""")
print("ok")
