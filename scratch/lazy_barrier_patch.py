"""Applies the lazy compute barrier (ARCHITECTURE 5.3.12) to native/vulkan.
One-off edit script kept for the record; the result is committed.

usage: python3 scratch/lazy_barrier_patch.py
"""

from pathlib import Path


def sub(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old[:80]
    return text.replace(old, new)


h = Path("native/vulkan/vk_backend.h")
s = h.read_text()
s = sub(
    s,
    """  void BeginCmd();
  void Barrier();
  /// Barrier() plus the transfer stage: around buffer copies and fills.
  void TransferBarrier();""",
    """  void BeginCmd();
  /// Requests a compute-to-compute barrier after the dispatches recorded so
  /// far. With lazy barriers (ARCHITECTURE 5.3.12) it is only recorded when
  /// the next dispatch touches a buffer one of those dispatches touched
  /// (BindBuffers), or before any other command, submit or host read.
  void Barrier();
  /// Records the compute-to-compute barrier now and forgets the touched
  /// buffers (the body of the eager Barrier).
  void EmitBarrier();
  /// Records the requested barrier if one is pending.
  void EmitPendingBarrier() {
    if (barrier_pending_) EmitBarrier();
  }
  /// Barrier() plus the transfer stage: around buffer copies and fills.
  void TransferBarrier();""",
)
s = sub(
    s,
    """  uint32_t barriers_since_submit_ = 0;""",
    """  uint32_t barriers_since_submit_ = 0;
  // Lazy barriers (ARCHITECTURE 5.3.12; ODANA_VK_LAZY_BARRIER=0 turns them
  // off, profiling turns them off): a requested barrier not yet recorded, and
  // the buffers bound by the dispatches since the last recorded barrier.
  bool lazy_barriers_ = true;
  bool barrier_pending_ = false;
  std::vector<VkBuffer> touched_;""",
)
h.write_text(s)

c = Path("native/vulkan/vk_backend.cpp")
s = c.read_text()
s = sub(
    s,
    """  if (const char* env = std::getenv("ODANA_VK_HOST_TIMING")) {""",
    """  if (const char* env = std::getenv("ODANA_VK_LAZY_BARRIER")) {
    lazy_barriers_ = std::strcmp(env, "0") != 0;
  }
  if (const char* env = std::getenv("ODANA_VK_HOST_TIMING")) {""",
)
s = sub(
    s,
    """void VkBackend::Barrier() {
  // Compute to compute only""",
    """void VkBackend::Barrier() {
  // Timestamps need every dispatch on its own: no lazy barriers while
  // profiling.
  if (lazy_barriers_ && !profiling_) {
    barrier_pending_ = true;
  } else {
    EmitBarrier();
  }
  // Early submit (ARCHITECTURE 5.3.7) counts requested barriers, so its
  // cadence does not depend on how many are elided; SubmitCurrent records a
  // pending one first. Off while profiling: the timestamp queries of a step
  // live in one command buffer.
  ++barriers_since_submit_;
  const bool every =
      submit_every_ > 0 && barriers_since_submit_ >= submit_every_;
  const bool first = submit_first_ > 0 && !first_submitted_ &&
                     barriers_since_submit_ >= submit_first_;
  if (!profiling_ && (every || first)) {
    first_submitted_ = true;
    SubmitCurrent();
    NextCmdSlot();
    BeginCmd();
  }
}

void VkBackend::EmitBarrier() {
  // Compute to compute only""",
)
# The old Barrier body ends with the early-submit block; it moved to Barrier.
s = sub(
    s,
    """                            nullptr, 0, nullptr);
  // Early submit (ARCHITECTURE 5.3.7). Off while profiling: the timestamp
  // queries of a step live in one command buffer.
  ++barriers_since_submit_;
  const bool every =
      submit_every_ > 0 && barriers_since_submit_ >= submit_every_;
  const bool first = submit_first_ > 0 && !first_submitted_ &&
                     barriers_since_submit_ >= submit_first_;
  if (!profiling_ && (every || first)) {
    first_submitted_ = true;
    SubmitCurrent();
    NextCmdSlot();
    BeginCmd();
  }
}""",
    """                            nullptr, 0, nullptr);
  barrier_pending_ = false;
  touched_.clear();
}""",
)
s = sub(
    s,
    """void VkBackend::SubmitCurrent() {
  using Clock = std::chrono::steady_clock;
  const Clock::time_point t0 = Clock::now();""",
    """void VkBackend::SubmitCurrent() {
  // A requested barrier also orders this command buffer before the next
  // one (barriers act across command buffers in submission order).
  EmitPendingBarrier();
  touched_.clear();
  using Clock = std::chrono::steady_clock;
  const Clock::time_point t0 = Clock::now();""",
)
s = sub(
    s,
    """void VkBackend::TransferBarrier() {
""",
    """void VkBackend::TransferBarrier() {
  barrier_pending_ = false;  // the barrier below covers compute to compute
  touched_.clear();
""",
)
s = sub(
    s,
    """void VkBackend::HostReadBarrier() {
""",
    """void VkBackend::HostReadBarrier() {
  EmitPendingBarrier();
""",
)
s = sub(
    s,
    """VkDescriptorSet VkBackend::BindBuffers(const VkPipelineObj& p,
                                       std::span<const VkBuffer> bufs) {
""",
    """VkDescriptorSet VkBackend::BindBuffers(const VkPipelineObj& p,
                                       std::span<const VkBuffer> bufs) {
  // Lazy barrier: record the pending one only if this dispatch shares a
  // buffer with the dispatches since the last barrier (any shared buffer,
  // read or write: conservative). Every dispatch binds its buffers here
  // right before vkCmdDispatch.
  if (barrier_pending_) {
    for (const VkBuffer b : bufs) {
      if (std::find(touched_.begin(), touched_.end(), b) != touched_.end()) {
        EmitBarrier();
        break;
      }
    }
  }
  for (const VkBuffer b : bufs) {
    if (std::find(touched_.begin(), touched_.end(), b) == touched_.end()) {
      touched_.push_back(b);
    }
  }
""",
)
c.write_text(s)
print("patched")
