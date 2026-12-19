"""One-off edit: ODANA_VK_SUBMIT_FIRST=k, one early submit per step after
its first k barriers (ARCHITECTURE 5.3.7, RESEARCH 21)."""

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
  // ODANA_VK_SUBMIT_FIRST=k: submit once per step, after its first k
  // barriers (the GPU starts while the rest is recorded; one extra command
  // buffer boundary per step). first_submitted_ resets in Flush.
  uint32_t submit_first_ = 0;
  bool first_submitted_ = false;
""",
)
open(h, "w").write(s)

s = open(c).read()
s = rep(
    s,
    """  if (const char* env = std::getenv("ODANA_VK_HOST_TIMING")) {""",
    """  if (const char* env = std::getenv("ODANA_VK_SUBMIT_FIRST")) {
    submit_first_ = uint32_t(std::max(0, std::atoi(env)));
  }
  if (const char* env = std::getenv("ODANA_VK_HOST_TIMING")) {""",
)
s = rep(
    s,
    """  if (submit_every_ > 0 && !profiling_ &&
      ++barriers_since_submit_ >= submit_every_) {
    SubmitCurrent();
    NextCmdSlot();
    BeginCmd();
  }""",
    """  ++barriers_since_submit_;
  const bool every = submit_every_ > 0 && barriers_since_submit_ >= submit_every_;
  const bool first = submit_first_ > 0 && !first_submitted_ &&
                     barriers_since_submit_ >= submit_first_;
  if (!profiling_ && (every || first)) {
    first_submitted_ = true;
    SubmitCurrent();
    NextCmdSlot();
    BeginCmd();
  }""",
)
s = rep(
    s,
    """void VkBackend::Flush() {
  if (recording_) SubmitCurrent();""",
    """void VkBackend::Flush() {
  first_submitted_ = false;  // the next step may submit early again
  if (recording_) SubmitCurrent();""",
)
open(c, "w").write(s)
print("ok")
