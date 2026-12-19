"""One-off edit: roofline rows roof_dispatch / roof_dispatch_free (GPU time
per tiny dispatch with and without a barrier; ARCHITECTURE 5.3.3)."""


def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


c = "native/vulkan/vk_backend.cpp"
s = open(c).read()
s = rep(
    s,
    """constexpr RoofSizes kRoofGpu{4096, 32768, 1024, VkDeviceSize(512) << 20};
constexpr RoofSizes kRoofCpu{8, 64, 8, VkDeviceSize(4) << 20};
""",
    """constexpr RoofSizes kRoofGpu{4096, 32768, 1024, VkDeviceSize(512) << 20};
constexpr RoofSizes kRoofCpu{8, 64, 8, VkDeviceSize(4) << 20};
// Dispatch chain: one roof_read workgroup reading kTinyReadVec4 vec4 (4 KB,
// cache resident) per dispatch, the cost of the dispatch itself; decode runs
// ~1800 such small dispatches per Inkling token (RESEARCH 21).
constexpr uint32_t kChainGpu = 1000;
constexpr uint32_t kChainCpu = 10;
constexpr uint32_t kTinyReadVec4 = kRoofThreads;
""",
)
s = rep(
    s,
    """std::string VkBackend::RooflineCsv() {""",
    """double VkBackend::TimeDispatchChain(const char* name, const VkPipelineObj& p,
                                    std::span<const VkBuffer> bufs,
                                    std::span<const std::byte> push,
                                    uint32_t count, bool barriers) {
  double best = std::numeric_limits<double>::infinity();
  for (int r = 0; r <= kRoofRepeats; ++r) {
    ResetProfile();
    BeginCmd();
    const VkDescriptorSet set = BindBuffers(p, bufs);
    StampBegin(Stamp{name, ProfileKind::kOther, 0, 0, 0, 0, 0});
    for (uint32_t i = 0; i < count; ++i) {
      g_vk.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
      g_vk.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   p.layout(), 0, 1, &set, 0, nullptr);
      g_vk.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                              uint32_t(push.size()), push.data());
      g_vk.vkCmdDispatch(cmd_, 1, 1, 1);
      if (barriers) Barrier();  // profiling_ is on: never an early submit
    }
    StampEnd();
    Flush();
    if (r == 0) continue;  // warm-up
    double us = 0;
    for (const auto& [key, totals] : profile_) us += totals.us;
    best = std::min(best, us);
  }
  ClearDescCache();
  return best;
}

std::string VkBackend::RooflineCsv() {""",
)
s = rep(
    s,
    """    add_row("roof_read", "byte", double(sz.read_bytes), us,
            sum == double(sz.read_bytes / sizeof(float)));
  }
""",
    """    add_row("roof_read", "byte", double(sz.read_bytes), us,
            sum == double(sz.read_bytes / sizeof(float)));

    // Dispatch cost: chains of one-workgroup reads of the first 4 KB.
    const uint32_t chain = is_cpu_device_ ? kChainCpu : kChainGpu;
    const RoofReadPC tiny{kTinyReadVec4};
    const auto tiny_ok = [&] {
      const std::vector<float> part = out_floats(kRoofThreads);
      double total = 0;
      for (float x : part) total += x;
      return total == double(kTinyReadVec4 * 4);
    };
    for (const bool barriers : {true, false}) {
      const char* name = barriers ? "roof_dispatch" : "roof_dispatch_free";
      const double chain_us = TimeDispatchChain(
          name, *p_read, bufs, std::as_bytes(std::span(&tiny, 1)), chain,
          barriers);
      add_row(name, "dispatch", double(chain), chain_us, tiny_ok());
    }
  }
""",
)
open(c, "w").write(s)

h = "native/vulkan/vk_backend.h"
s = open(h).read()
key = "  double TimeRoofKernel("
assert s.count(key) == 1, key
s = s.replace(
    key,
    """  /// GPU time (us, best of kRoofRepeats) of `count` one-workgroup
  /// dispatches of p in one command buffer, with a compute barrier after
  /// each when `barriers` (roofline roof_dispatch rows).
  double TimeDispatchChain(const char* name, const VkPipelineObj& p,
                           std::span<const VkBuffer> bufs,
                           std::span<const std::byte> push, uint32_t count,
                           bool barriers);
"""
    + key,
)
open(h, "w").write(s)
print("ok")
