// Device profile (ARCHITECTURE 5.3.11): the text form for logs and
// odana_kernel_check --device-profile, plus compile-time tests of the pure
// functions in vk_device_profile.h (classification, tuning table, override
// parsing, subgroup choice).
//
// Input: DeviceFacts / Tuning values. Output: one line of text.
// Leaves to others: filling DeviceFacts from Vulkan (vk_backend.cpp) and using
// the tuning (vk_pipelines.cpp).
//
// Extending: a new tuning key gets a static_assert below for its default on
// RDNA and for its ODANA_VK_TUNE override.

#include "vulkan/vk_device_profile.h"

#include <cstdio>

namespace odana::vulkan {

namespace {

// --- Compile-time tests ----------------------------------------------------

/// Facts of a discrete GPU with subgroup size control [lo, hi].
constexpr DeviceFacts Gpu(uint32_t vendor, uint32_t lo, uint32_t hi) {
  DeviceFacts f{};
  f.vendor_id = vendor;
  f.subgroup_size = lo;
  f.min_subgroup = lo;
  f.max_subgroup = hi;
  f.size_control = lo != hi;
  return f;
}

/// Facts of a device whose subgroup size is fixed (no size control).
constexpr DeviceFacts Fixed(uint32_t vendor, uint32_t size, bool cpu = false) {
  DeviceFacts f{};
  f.vendor_id = vendor;
  f.subgroup_size = size;
  f.min_subgroup = size;
  f.max_subgroup = size;
  f.is_cpu = cpu;
  return f;
}

constexpr DeviceFacts kRdna = Gpu(kVendorAmd, 32, 64);
constexpr DeviceFacts kGcn = Fixed(kVendorAmd, 64);
constexpr DeviceFacts kNvidia = Fixed(kVendorNvidia, 32);
constexpr DeviceFacts kIntel = Gpu(kVendorIntel, 8, 32);
constexpr DeviceFacts kMali = Fixed(kVendorArm, 16);
constexpr DeviceFacts kV3d = Fixed(kVendorBroadcom, 16);
constexpr DeviceFacts kLavapipe = Fixed(kVendorMesa, 8, /*cpu=*/true);
constexpr DeviceFacts kArm64Lavapipe = Fixed(kVendorMesa, 4, /*cpu=*/true);
constexpr DeviceFacts kAdreno = Fixed(kVendorQualcomm, 64);

// Families come from capabilities, not device-id tables.
static_assert(ClassifyFamily(kRdna) == GpuFamily::kAmdRdna);
static_assert(ClassifyFamily(kGcn) == GpuFamily::kAmdGcn);
static_assert(ClassifyFamily(kNvidia) == GpuFamily::kNvidia);
static_assert(ClassifyFamily(kIntel) == GpuFamily::kIntel);
static_assert(ClassifyFamily(kMali) == GpuFamily::kArmMali);
static_assert(ClassifyFamily(kV3d) == GpuFamily::kBroadcomV3d);
static_assert(ClassifyFamily(kAdreno) == GpuFamily::kQualcommAdreno);
static_assert(ClassifyFamily(kLavapipe) == GpuFamily::kSoftware);
static_assert(ClassifyFamily(kArm64Lavapipe) == GpuFamily::kSoftware);
static_assert(PickSubgroup(0, 4, kArm64Lavapipe).ok);
static_assert(!PickSubgroup(0, 8, kArm64Lavapipe).ok);
static_assert(DecSliceValid(1024) && DecSliceValid(2048) && !DecSliceValid(512));
static_assert(DecSharedBytes(1024) == kDecSharedBytes);
static_assert(ClassifyFamily(Fixed(0x1234, 32)) == GpuFamily::kUnknown);

// RDNA keeps today's RX 6700 XT value (no speed change there).
static_assert(TuningFor(kRdna).wave == 32);
static_assert(TuningFor(kGcn).wave == 64);
static_assert(TuningFor(kNvidia).wave == 32);
static_assert(TuningFor(kMali).wave == 16);
static_assert(TuningFor(kLavapipe).wave == 0);

// Element-wise workgroups: 256 threads everywhere (today's value), never more
// than the device allows (Vulkan only guarantees 128 invocations).
static_assert(TuningFor(kRdna).element_threads == 256);
static_assert(TuningFor(kMali).element_threads == 256);
constexpr DeviceFacts Small(uint32_t max_threads) {
  DeviceFacts f = kV3d;
  f.max_workgroup_threads = max_threads;
  return f;
}
static_assert(TuningFor(Small(128)).element_threads == 128);
static_assert(TuningFor(Small(0)).element_threads == 256);  // limit unknown

// Clamping after overrides: a power of two within [kMinElementThreads, the
// device limit]; other values are rejected by TuningValid.
static_assert(TuningValid(TuningFor(kRdna), kRdna));
static_assert(!TuningValid(Tuning{32, 96}, kRdna));    // not a power of two
static_assert(!TuningValid(Tuning{32, 8}, kRdna));     // below the minimum
static_assert(!TuningValid(Tuning{32, 256}, Small(128)));
static_assert(TuningValid(Tuning{32, 1024}, Small(0)));

// ODANA_VK_TUNE parsing: known keys apply, unknown keys and bad numbers fail.
constexpr Tuning Tuned(const char* text, bool* ok) {
  Tuning t = TuningFor(kRdna);
  *ok = ApplyTuneOverrides(text, &t);
  return t;
}
constexpr bool OverrideOk(const char* text) {
  bool ok = false;
  Tuned(text, &ok);
  return ok;
}
constexpr uint32_t OverrideWave(const char* text) {
  bool ok = false;
  return Tuned(text, &ok).wave;
}
static_assert(OverrideOk("") && OverrideWave("") == 32);
static_assert(OverrideOk("wave=64") && OverrideWave("wave=64") == 64);
static_assert(OverrideOk(" wave = 16 ,") && OverrideWave(" wave = 16 ,") == 16);
static_assert(!OverrideOk("wav=64"));
static_assert(OverrideOk("wave=16,element_threads=64"));
constexpr uint32_t OverrideElement(const char* text) {
  bool ok = false;
  return Tuned(text, &ok).element_threads;
}
static_assert(OverrideElement("element_threads=64") == 64);
static_assert(OverrideElement("wave=16") == 256);
static_assert(!OverrideOk("wave=x"));
static_assert(!OverrideOk("wave"));

// PickSubgroup: the wanted size when possible, else the smallest size that
// meets the kernel's minimum, else refuse.
static_assert(PickSubgroup(32, 1, kRdna).ok && PickSubgroup(32, 1, kRdna).require == 32);
static_assert(PickSubgroup(64, 8, kRdna).require == 64);
static_assert(PickSubgroup(32, 8, kIntel).require == 32);
static_assert(PickSubgroup(64, 16, kIntel).ok && PickSubgroup(64, 16, kIntel).require == 16);
static_assert(PickSubgroup(0, 8, kIntel).ok && PickSubgroup(0, 8, kIntel).require == 0);
static_assert(PickSubgroup(0, 16, kIntel).require == 16);  // driver might pick 8
static_assert(PickSubgroup(32, 8, kMali).ok && PickSubgroup(32, 8, kMali).require == 0);
static_assert(!PickSubgroup(32, 16, kLavapipe).ok);
static_assert(PickSubgroup(32, 8, kLavapipe).ok);
static_assert(PickSubgroup(0, 1, kLavapipe).ok);

// No change where the old code worked: the rule before ARCHITECTURE 5.3.11
// required `want` when it was requirable and nothing otherwise. On every
// device where that kernel was correct (subgroup >= its cluster), the new
// choice is the same, for every request the pipelines make (want 0 or the
// tuned wave, minimum 1 or kClusterSubgroup = 8).
constexpr uint32_t OldRequire(uint32_t want, const DeviceFacts& f) {
  return want != 0 && f.size_control && f.min_subgroup <= want &&
                 want <= f.max_subgroup
             ? want
             : 0;
}
constexpr bool SameAsOld(const DeviceFacts& f) {
  const uint32_t wants[] = {0, TuningFor(f).wave, 32};
  const uint32_t mins[] = {1, 8};
  for (uint32_t want : wants) {
    for (uint32_t min : mins) {
      const SubgroupChoice c = PickSubgroup(want, min, f);
      if (!c.ok || c.require != OldRequire(want, f)) return false;
    }
  }
  return true;
}
static_assert(SameAsOld(kRdna));    // RX 6700 XT: wave 32 as before
static_assert(SameAsOld(kNvidia));
static_assert(SameAsOld(kGcn));
static_assert(SameAsOld(kMali));
static_assert(TuningFor(kRdna).wave == 32);  // the old kMmqSubgroupSize

// AllowIntDot truth table: real GPUs require hardware-accelerated packed
// signed dot4 unless forced; CPU devices (Lavapipe) allow software DP4A for
// test coverage.
static_assert(AllowIntDot(false, true, true, false, false));    // RDNA2
static_assert(!AllowIntDot(false, true, false, false, false));  // GCN3/RADV
static_assert(AllowIntDot(false, true, false, true, false));    // forced A/B
static_assert(!AllowIntDot(false, true, true, false, true));    // NO_INT_DOT
static_assert(!AllowIntDot(false, false, false, true, false));  // missing ext
static_assert(AllowIntDot(true, true, false, false, false));    // Lavapipe
static_assert(!AllowIntDot(true, true, false, false, true));    // Lavapipe off

// GCN3 (RX 580 / Polaris / gfx803): fixed wave64, 32 KB max LDS/WG, native
// non-packed FP16 VALU, no hardware DP4A.
constexpr DeviceFacts MakeGcn32k() {
  DeviceFacts f = kGcn;
  f.max_workgroup_threads = 1024;
  f.max_shared_bytes = 32768;
  f.fp16 = true;
  f.int_dot = false;
  return f;
}
constexpr DeviceFacts kGcn32k = MakeGcn32k();
static_assert(ClassifyFamily(kGcn32k) == GpuFamily::kAmdGcn);
static_assert(TuningValid(TuningFor(kGcn32k), kGcn32k));
static_assert(TuningFor(kGcn32k).wave == 64);
static_assert(FaSharedBytesD128(TuningFor(kGcn32k).fa_rows) <= 32768);
static_assert(FaSharedBytesD256(TuningFor(kGcn32k).fa_rows) <= 32768);
static_assert(RelFaSharedBytes(TuningFor(kGcn32k).fa_rows) <= 32768);
static_assert(DecSharedBytes(TuningFor(kGcn32k).dec_slice) <= 32768);
static_assert(MulMmSharedBytes(TuningFor(kGcn32k).mulmm_tile) <= 32768);
static_assert(GemmSharedBytes(TuningFor(kGcn32k).gemm_tile) <= 32768);

// FP16 GEMM tile (mul_mm_bf16_f16 rows = tokens per workgroup): 64 everywhere
// (today's kernel), 32 or 128 only when asked; 128 needs 256 threads.
static_assert(TuningFor(kRdna).gemm_tile == 64);
static_assert(TuningFor(kV3d).gemm_tile == 64);
constexpr uint32_t OverrideTile(const char* text) {
  bool ok = false;
  return Tuned(text, &ok).gemm_tile;
}
static_assert(OverrideTile("gemm_tile=32") == 32);
static_assert(TuningValid(Tuning{32, 256, 32}, kRdna));
static_assert(TuningValid(Tuning{32, 256, 128}, Small(256)));
static_assert(!TuningValid(Tuning{32, 128, 128}, Small(128)));  // 256 threads
static_assert(!TuningValid(Tuning{32, 256, 48}, kRdna));       // no such tile
static_assert(!TuningValid(Tuning{32, 256, 256}, kRdna));      // above max
constexpr DeviceFacts SmallShared(uint32_t bytes) {
  DeviceFacts f = kRdna;
  f.max_shared_bytes = bytes;
  return f;
}
// Vulkan's guaranteed 16 KB: GEMM tile 64 (8.7 KB) fits, 128 (16.9 KB) not;
// the default MMQ tile (25 KB) not either, so TuningFor picks the small one.
constexpr Tuning With(uint32_t gemm_tile, const Tuning& base) {
  Tuning t = base;
  t.gemm_tile = gemm_tile;
  return t;
}
constexpr DeviceFacts kShared16 = SmallShared(16384);
static_assert(TuningValid(TuningFor(kShared16), kShared16));
static_assert(TuningFor(kShared16).mmq_threads == 64 &&
              MmqTokenTile(MmqSpecOf(TuningFor(kShared16))) == 16);
static_assert(!TuningValid(With(128, TuningFor(kShared16)), kShared16));
static_assert(!TuningValid(Tuning{}, kShared16));  // default MMQ tile
static_assert(TuningFor(kRdna).mmq_threads == 128);  // limit unknown here
// K-quant GEMM: 64 (the old kMulMmTile) where it fits, 32 on 16 KB devices.
static_assert(MulMmSharedBytes(64) == 16640 && MulMmSharedBytes(32) == 8448);
static_assert(TuningFor(kRdna).mulmm_tile == 64);
static_assert(TuningFor(kShared16).mulmm_tile == 32);
// Shared memory of the large optional kernels: the totals their shaders state.
static_assert(RelFaSharedBytes(32) == 31360);   // rel_attention_fa.comp
static_assert(FaSharedBytesD256(32) == 29696);  // attention_fa_f16 d256: 29.7 KB
static_assert(FaSharedBytesD128(32) == 30208);
static_assert(kDecSharedBytes == 16896 && kDecSharedBytes > 16384);
static_assert(RelFaSharedBytes(16) > 16384);  // no FA row count fits 16 KB
static_assert(TuningFor(kRdna).fa_rows == 32 && FaRowsValid(16) &&
              FaRowsValid(64) && !FaRowsValid(48) && !FaRowsValid(8));

// Matvec rows per workgroup: 4 (the old (rows + 3) / 4 grid) everywhere.
static_assert(TuningFor(kRdna).matvec_rows == 4 && TuningFor(kV3d).matvec_rows == 4);
static_assert(MatvecGroups(10, 4) == (10 + 3) / 4 && MatvecGroups(10, 1) == 10);
static_assert(MatvecRowsValid(1) && MatvecRowsValid(16) && !MatvecRowsValid(3) &&
              !MatvecRowsValid(32) && !MatvecRowsValid(0));
constexpr Tuning RowsTuned(const char* text) {
  bool ok = false;
  return Tuned(text, &ok);
}
static_assert(RowsTuned("matvec_rows=8").matvec_rows == 8);
static_assert(!TuningValid(RowsTuned("matvec_rows=8"), Small(128)));  // 256 threads
static_assert(GemmSharedBytes(64) == 8704);
// The values the separate macro builds used (build.zig before the
// specialization constants), so tile 32/64/128 run the same grid as then.
constexpr bool SpecIs(uint32_t tile, uint32_t threads, uint32_t bits) {
  const GemmSpec s = GemmSpecFor(tile);
  return s.threads == threads && s.tile == tile && s.tx_bits == bits;
}
static_assert(SpecIs(64, 128, 4));  // the RX 6700 XT tuning
static_assert(SpecIs(32, 64, 3));
static_assert(SpecIs(128, 256, 5));
static_assert(SpecIs(16, 32, 2));
static_assert(GemmTileValid(16) && GemmTileValid(128) && !GemmTileValid(8));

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
                           Small(128)));  // 256 threads above the limit

}  // namespace

const char* FamilyName(GpuFamily family) {
  switch (family) {
    case GpuFamily::kSoftware:
      return "software";
    case GpuFamily::kAmdRdna:
      return "amd-rdna";
    case GpuFamily::kAmdGcn:
      return "amd-gcn";
    case GpuFamily::kNvidia:
      return "nvidia";
    case GpuFamily::kIntel:
      return "intel";
    case GpuFamily::kArmMali:
      return "arm-mali";
    case GpuFamily::kQualcommAdreno:
      return "qualcomm-adreno";
    case GpuFamily::kBroadcomV3d:
      return "broadcom-v3d";
    case GpuFamily::kApple:
      return "apple";
    case GpuFamily::kImagination:
      return "imagination";
    case GpuFamily::kUnknown:
      break;
  }
  return "unknown";
}

std::string DescribeProfile(const DeviceFacts& facts, const Tuning& tuning) {
  char line[256];
  std::snprintf(line, sizeof(line),
                "family=%s vendor=0x%04x device=0x%04x subgroup=%u "
                "range=%u-%u size_control=%d fp16=%d int_dot=%d "
                "element_threads=%u gemm_tile=%u wave=%u",
                FamilyName(ClassifyFamily(facts)), facts.vendor_id,
                facts.device_id, facts.subgroup_size, facts.min_subgroup,
                facts.max_subgroup, facts.size_control ? 1 : 0,
                facts.fp16 ? 1 : 0, facts.int_dot ? 1 : 0,
                tuning.element_threads, tuning.gemm_tile, tuning.wave);
  return line;
}

}  // namespace odana::vulkan
