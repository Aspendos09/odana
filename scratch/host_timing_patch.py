"""One-off edit: ODANA_VK_HOST_TIMING=1 host-side timers in VkBackend
(command recording, vkQueueSubmit, fence waits, flush count; RESEARCH 21)."""

h = "native/vulkan/vk_backend.h"
c = "native/vulkan/vk_backend.cpp"


def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


s = open(h).read()
s = rep(
    s,
    "  uint32_t submit_every_ = 0;\n",
    """  uint32_t submit_every_ = 0;
  // ODANA_VK_HOST_TIMING=1: host time spent recording command buffers (from
  // BeginCmd to submit), in vkQueueSubmit and waiting on fences in Flush,
  // printed at shutdown; locates GPU idle time between tokens (RESEARCH 21).
  struct HostTiming {
    bool on = false;
    double record_us = 0, submit_us = 0, wait_us = 0;
    uint64_t submits = 0, flushes = 0;
    std::chrono::steady_clock::time_point record_start{};
  } host_timing_;
""",
)
if "#include <chrono>" not in s:
    s = rep(s, "#include <array>\n", "#include <array>\n#include <chrono>\n")
open(h, "w").write(s)

s = open(c).read()
s = rep(
    s,
    """  if (const char* env = std::getenv("ODANA_VK_SUBMIT_EVERY")) {
    submit_every_ = uint32_t(std::max(0, std::atoi(env)));
  }
""",
    """  if (const char* env = std::getenv("ODANA_VK_SUBMIT_EVERY")) {
    submit_every_ = uint32_t(std::max(0, std::atoi(env)));
  }
  if (const char* env = std::getenv("ODANA_VK_HOST_TIMING")) {
    host_timing_.on = std::strcmp(env, "1") == 0;
  }
""",
)
s = rep(
    s,
    """  g_vk.vkBeginCommandBuffer(cmd_, &bi);
  barriers_since_submit_ = 0;""",
    """  g_vk.vkBeginCommandBuffer(cmd_, &bi);
  barriers_since_submit_ = 0;
  if (host_timing_.on) host_timing_.record_start = std::chrono::steady_clock::now();""",
)
s = rep(
    s,
    """void VkBackend::SubmitCurrent() {
  g_vk.vkEndCommandBuffer(cmd_);
  g_vk.vkResetFences(device_, 1, &fence_);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  g_vk.vkQueueSubmit(queue_, 1, &si, fence_);""",
    """void VkBackend::SubmitCurrent() {
  using Clock = std::chrono::steady_clock;
  const Clock::time_point t0 = Clock::now();
  g_vk.vkEndCommandBuffer(cmd_);
  g_vk.vkResetFences(device_, 1, &fence_);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  g_vk.vkQueueSubmit(queue_, 1, &si, fence_);
  if (host_timing_.on) {
    const auto us = [](Clock::duration d) {
      return std::chrono::duration<double, std::micro>(d).count();
    };
    host_timing_.record_us += us(t0 - host_timing_.record_start);
    host_timing_.submit_us += us(Clock::now() - t0);
    ++host_timing_.submits;
  }""",
)
s = rep(
    s,
    """void VkBackend::Flush() {
  if (recording_) SubmitCurrent();
  bool any = false;
  for (int i = 0; i < kCmdRing; ++i) {
    if (!in_flight_[i]) continue;
    any = true;
    g_vk.vkWaitForFences(device_, 1, &fences_[i], VK_TRUE, UINT64_MAX);
  }""",
    """void VkBackend::Flush() {
  if (recording_) SubmitCurrent();
  bool any = false;
  const auto wait_start = std::chrono::steady_clock::now();
  for (int i = 0; i < kCmdRing; ++i) {
    if (!in_flight_[i]) continue;
    any = true;
    g_vk.vkWaitForFences(device_, 1, &fences_[i], VK_TRUE, UINT64_MAX);
  }
  if (host_timing_.on && any) {
    host_timing_.wait_us += std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - wait_start)
                                .count();
    ++host_timing_.flushes;
  }""",
)
s = rep(
    s,
    """VkBackend::~VkBackend() {
  if (device_ != VK_NULL_HANDLE) {""",
    """VkBackend::~VkBackend() {
  if (host_timing_.on && host_timing_.flushes > 0) {
    const double f = double(host_timing_.flushes);
    std::fprintf(stderr,
                 "[host timing: %llu flushes, %llu submits; per flush: record "
                 "%.1f us, submit %.1f us, fence wait %.1f us]\\n",
                 (unsigned long long)host_timing_.flushes,
                 (unsigned long long)host_timing_.submits,
                 host_timing_.record_us / f, host_timing_.submit_us / f,
                 host_timing_.wait_us / f);
  }
  if (device_ != VK_NULL_HANDLE) {""",
)
open(c, "w").write(s)
print("ok")
