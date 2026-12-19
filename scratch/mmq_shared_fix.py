"""TuningFor: an MMQ tile that fits the device's shared memory (one-off)."""


def sub(path, old, new):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == 1, (path, old[:70], s.count(old))
    open(path, "w", encoding="utf-8").write(s.replace(old, new))


H = "native/vulkan/vk_device_profile.h"
sub(H, """inline constexpr uint32_t kMinMmqThreads = 32;   // smallest row tile kept""",
"""// Fallback for devices with Vulkan's guaranteed 16 KB of shared memory (V3D,
// ...): the default needs up to 25 KB (MmqSharedBytes), 64 rows x 16 tokens
// about 12 KB.
inline constexpr uint32_t kSmallMmqThreads = 64;
inline constexpr uint32_t kSmallMmqTn = 4;
inline constexpr uint32_t kMinMmqThreads = 32;   // smallest row tile kept""")
sub(H, """  if (f.max_workgroup_threads != 0 && t.element_threads > f.max_workgroup_threads) {
    t.element_threads = f.max_workgroup_threads;
  }
  return t;""", """  if (f.max_workgroup_threads != 0 && t.element_threads > f.max_workgroup_threads) {
    t.element_threads = f.max_workgroup_threads;
  }
  // The default MMQ tile does not fit 16 KB of shared memory: before this
  // check such devices lost the int8 path (pipeline creation failed).
  if (f.max_shared_bytes != 0 &&
      MmqSharedBytes(MmqSpecOf(t)) > f.max_shared_bytes) {
    t.mmq_threads = kSmallMmqThreads;
    t.mmq_tn = kSmallMmqTn;
  }
  return t;""")

C = "native/vulkan/vk_device_profile.cpp"
sub(C, """// Vulkan's guaranteed 16 KB: tile 64 (8.7 KB) fits, tile 128 (16.9 KB) not.
static_assert(TuningValid(Tuning{32, 256, 64}, SmallShared(16384)));
static_assert(!TuningValid(Tuning{32, 256, 128}, SmallShared(16384)));""",
"""// Vulkan's guaranteed 16 KB: GEMM tile 64 (8.7 KB) fits, 128 (16.9 KB) not;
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
static_assert(TuningFor(kRdna).mmq_threads == 128);  // limit unknown here""")
print("ok")
