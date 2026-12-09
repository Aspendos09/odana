"""Temporary instrumentation (not for commit): counts how many requested
compute barriers could be skipped because the next dispatch touches none of
the buffers the dispatches since the last barrier touched. Behavior is
unchanged; counts print at backend destruction.

usage: python3 scratch/barrier_count_patch.py   (edits native/vulkan in place;
       restore with git checkout -- native/vulkan/vk_backend.cpp native/vulkan/vk_backend.h)
"""

from pathlib import Path

cpp = Path("native/vulkan/vk_backend.cpp")
s = cpp.read_text()
s = s.replace(
    """void VkBackend::Barrier() {""",
    """void VkBackend::Barrier() {
  bc_pending_ = true;""",
    1,
)
old = """VkDescriptorSet VkBackend::BindBuffers(const VkPipelineObj& p,
                                       std::span<const VkBuffer> bufs) {"""
assert old in s
s = s.replace(
    old,
    old
    + """
  {
    bool hit = false;
    for (VkBuffer b : bufs) {
      for (VkBuffer d : bc_dirty_) hit = hit || (b == d);
    }
    if (bc_pending_) {
      ++(hit ? bc_needed_ : bc_skippable_);
      bc_dirty_.clear();
      if ((bc_needed_ + bc_skippable_) % 200 == 0)
        std::fprintf(stderr, "BARRIERS needed=%llu skippable=%llu\\n",
                     (unsigned long long)bc_needed_, (unsigned long long)bc_skippable_);
    }
    bc_pending_ = false;
    for (VkBuffer b : bufs) bc_dirty_.push_back(b);
  }""",
    1,
)
s = s.replace(
    "    fns_.vkDeviceWaitIdle(device_);\n    // Release RAII children",
    '    std::fprintf(stderr, "BARRIERS needed=%llu skippable=%llu\\n",\n'
    "                 (unsigned long long)bc_needed_, (unsigned long long)bc_skippable_);\n"
    "    fns_.vkDeviceWaitIdle(device_);\n    // Release RAII children",
    1,
)
cpp.write_text(s)
h = Path("native/vulkan/vk_backend.h")
t = h.read_text()
t = t.replace(
    "  VkBufferAlloc staging_{};",
    "  bool bc_pending_ = false;\n  std::vector<VkBuffer> bc_dirty_;\n"
    "  uint64_t bc_needed_ = 0, bc_skippable_ = 0;\n  VkBufferAlloc staging_{};",
    1,
)
h.write_text(t)
print("patched")
