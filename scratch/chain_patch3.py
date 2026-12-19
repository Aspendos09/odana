"""One-off edit: Vulkan side of chained greedy decode (ARCHITECTURE 5.3.10)."""


def rep(path, a, b, count=1):
    s = open(path).read()
    assert s.count(a) == count, (path, a)
    open(path, "w").write(s.replace(a, b))


Z = "build.zig"
rep(Z, """    .{ .file = "native/vulkan/shaders/argmax.comp", .header = "spv_argmax.h", .symbol = "kSpvArgmax" },""",
    """    .{ .file = "native/vulkan/shaders/argmax.comp", .header = "spv_argmax.h", .symbol = "kSpvArgmax" },
    .{ .file = "native/vulkan/shaders/argmax_final.comp", .header = "spv_argmax_final.h", .symbol = "kSpvArgmaxFinal" },
    .{ .file = "native/vulkan/shaders/embed_iq.comp", .header = "spv_embed_iq4_xs.h", .symbol = "kSpvEmbedIq4Xs", .define = "-DQTYPE_IQ4_XS" },""")

H = "native/vulkan/vk_backend.h"
rep(H, """  [[nodiscard]] bool Supports(backend::Feature feature) const override {
    return feature == backend::Feature::kRecurrent ||
           feature == backend::Feature::kInkling;
  }""", """  [[nodiscard]] bool Supports(backend::Feature feature) const override {
    return feature == backend::Feature::kRecurrent ||
           feature == backend::Feature::kInkling ||
           feature == backend::Feature::kDeviceTokens;
  }

  // Feature::kDeviceTokens: chained greedy decode (ARCHITECTURE 5.3.10).
  void ArgmaxToDevice(backend::Tensor t, int64_t row) override;
  [[nodiscard]] bool CanEmbedFromDevice(uint32_t type) const override;
  void EmbedFromDevice(const backend::Weight& w, backend::Tensor out) override;
  [[nodiscard]] backend::StepTicket SubmitStep() override;
  [[nodiscard]] int32_t WaitToken(backend::StepTicket ticket) override;
  /// Host waits on submitted work since the last reset (Flush with work in
  /// flight, WaitToken on a step not yet reclaimed), and how many WaitToken
  /// calls found a later step already submitted (chained decode overlaps).
  struct HostWaits {
    int64_t waits = 0;
    int64_t overlapped = 0;
  };
  [[nodiscard]] HostWaits host_waits() const { return host_waits_; }
  void ResetHostWaits() { host_waits_ = {}; }""")
rep(H, """  static constexpr int kCmdRing = 3;""", """  // Command buffer ring: two per decode step (early submit, 5.3.7) times two
  // chained steps in flight (5.3.10), plus one being recorded.
  static constexpr int kCmdRing = 6;
  // Serial number of the last submission from each slot (SubmitCurrent),
  // so a StepTicket can tell whether its slot was reused (then it is done).
  std::array<uint64_t, kCmdRing> slot_serial_{};
  uint64_t submit_serial_ = 0;
  // Device token ring (ARCHITECTURE 5.3.10): argmax_final writes slot
  // token_serial_ % kTokenRing; EmbedFromDevice reads last_token_slot_.
  static constexpr uint32_t kTokenRing = 4;
  uint64_t token_serial_ = 0;
  uint32_t last_token_slot_ = 0;
  HostWaits host_waits_{};
  /// argmax.comp partial (value, index) pairs of row `row` of t into
  /// argmax_out_; returns the number of pairs (workgroups).
  uint32_t RecordArgmaxPartials(backend::Tensor t, int64_t row);
  /// Compute-to-host barrier: shader writes visible to host reads after the
  /// fence (the device token ring).
  void HostReadBarrier();""")
rep(H, """  VkPipelineObj p_argmax_{};""", """  VkPipelineObj p_argmax_{};
  VkPipelineObj p_argmax_final_{}, p_embed_iq4_xs_{};""")
rep(H, """  VkBufferAlloc argmax_out_{};""", """  VkBufferAlloc argmax_out_{};
  VkBufferAlloc device_tokens_{};  // kTokenRing uint32, host-visible""")

C = "native/vulkan/vk_backend.cpp"
rep(C, """    p_argmax_.Reset();""", """    p_argmax_.Reset();
    p_argmax_final_.Reset();
    p_embed_iq4_xs_.Reset();""")
rep(C, """      {"argmax", &p_argmax_, kSpvArgmax, 2, sizeof(ArgmaxPC)},""",
    """      {"argmax", &p_argmax_, kSpvArgmax, 2, sizeof(ArgmaxPC)},
      {"argmax_final", &p_argmax_final_, kSpvArgmaxFinal, 2,
       sizeof(ArgmaxFinalPC)},
      {"embed_iq4_xs", &p_embed_iq4_xs_, kSpvEmbedIq4Xs, 4,
       sizeof(EmbedPC)},""")
rep(C, """  const std::array<Spec, 31> specs = {{""", """  const std::array<Spec, 33> specs = {{""")
rep(C, """struct ArgmaxPC {
  uint32_t base;
  uint32_t size;
};
""", """struct ArgmaxPC {
  uint32_t base;
  uint32_t size;
};

// argmax_final.comp push constants (ARCHITECTURE 5.3.10).
struct ArgmaxFinalPC {
  uint32_t groups;
  uint32_t slot;
};

// embed_iq.comp push constants.
struct EmbedPC {
  uint32_t cols;
  uint32_t slot;
  uint32_t row_bytes;
};
""")
rep(C, """  if (!argmax) return "failed to allocate argmax buffer";
  argmax_out_ = std::move(*argmax);
""", """  if (!argmax) return "failed to allocate argmax buffer";
  argmax_out_ = std::move(*argmax);
  auto tokens = CreateBuffer(
      kTokenRing * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      (rebar_active_ ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0) |
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      true);
  if (!tokens) return "failed to allocate the device token ring";
  device_tokens_ = std::move(*tokens);
""")
# SubmitCurrent: serial per submission.
rep(C, """  in_flight_[cmd_slot_] = true;
  recording_ = false;
}""", """  in_flight_[cmd_slot_] = true;
  slot_serial_[cmd_slot_] = ++submit_serial_;
  recording_ = false;
}""")
# Flush counts host waits.
rep(C, """  if (host_timing_.on && any) {""", """  if (any) ++host_waits_.waits;
  if (host_timing_.on && any) {""")
# Argmax split into partials + host reduction.
rep(C, """int32_t VkBackend::Argmax(backend::Tensor t, int64_t row) {
  BeginCmd();""", """uint32_t VkBackend::RecordArgmaxPartials(backend::Tensor t, int64_t row) {
  BeginCmd();""")
rep(C, """  StampBegin(RowsStamp("argmax", ProfileKind::kOther, 1, t.cols));
  g_vk.vkCmdDispatch(cmd_, groups, 1, 1);
  StampEnd();
  Flush();""", """  StampBegin(RowsStamp("argmax", ProfileKind::kOther, 1, t.cols));
  g_vk.vkCmdDispatch(cmd_, groups, 1, 1);
  StampEnd();
  return groups;
}

int32_t VkBackend::Argmax(backend::Tensor t, int64_t row) {
  const uint32_t groups = RecordArgmaxPartials(t, row);
  Flush();""")
rep(C, """void VkBackend::Embed(const backend::Weight& w, Span<const int32_t> tokens,
                      backend::Tensor out) {""", """void VkBackend::HostReadBarrier() {
  VkMemoryBarrier mb{};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  g_vk.vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                            0, nullptr);
}

void VkBackend::ArgmaxToDevice(backend::Tensor t, int64_t row) {
  const uint32_t groups = RecordArgmaxPartials(t, row);
  Barrier();
  const uint32_t slot = uint32_t(token_serial_ % kTokenRing);
  const std::array<VkBuffer, 2> bufs = {argmax_out_.handle(),
                                        device_tokens_.handle()};
  const ArgmaxFinalPC pc{groups, slot};
  DispatchSimple(p_argmax_final_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("argmax_final", ProfileKind::kOther, 1, groups), 1,
                 1, 1, /*with_barrier=*/true);
  HostReadBarrier();
  last_token_slot_ = slot;
  ++token_serial_;
}

bool VkBackend::CanEmbedFromDevice(uint32_t type) const {
  return type == kGgmlIq4Xs &&
         p_embed_iq4_xs_.handle() != VK_NULL_HANDLE;
}

void VkBackend::EmbedFromDevice(const backend::Weight& w, backend::Tensor out) {
  const gguf::TensorInfo& ti = tensor_infos_[w.index];
  const uint32_t row_bytes = uint32_t(ti.nbytes / uint64_t(w.rows));
  const std::array<VkBuffer, 4> bufs = {
      weights_[w.index].buf.handle(), device_tokens_.handle(),
      tensors_[out.id].buf.handle(), iq_grid_.handle()};
  const EmbedPC pc{uint32_t(w.cols), last_token_slot_, row_bytes};
  DispatchSimple(p_embed_iq4_xs_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("embed_iq4_xs", ProfileKind::kOther, 1, w.cols), 1,
                 1, 1, /*with_barrier=*/true);
  ++tensors_[out.id].version;
}

backend::StepTicket VkBackend::SubmitStep() {
  const uint32_t token_slot = last_token_slot_;
  if (profiling_) {
    // Timestamps are read per Flush (5.3.10): no overlap while profiling.
    Flush();
    return {uint32_t(cmd_slot_), 0, token_slot};
  }
  first_submitted_ = false;  // the next step may submit early again
  if (recording_) SubmitCurrent();
  const backend::StepTicket ticket{uint32_t(cmd_slot_), submit_serial_,
                                   token_slot};
  NextCmdSlot();
  return ticket;
}

int32_t VkBackend::WaitToken(backend::StepTicket ticket) {
  const int slot = int(ticket.cmd_slot);
  if (ticket.serial != 0 && in_flight_[slot] &&
      slot_serial_[slot] == ticket.serial) {
    ++host_waits_.waits;
    if (submit_serial_ > ticket.serial) ++host_waits_.overlapped;
    g_vk.vkWaitForFences(device_, 1, &fences_[slot], VK_TRUE, UINT64_MAX);
  }
  uint32_t token = 0;
  std::memcpy(&token,
              device_tokens_.mapped().data() + ticket.token_slot * sizeof(uint32_t),
              sizeof(token));
  return int32_t(token);
}

void VkBackend::Embed(const backend::Weight& w, Span<const int32_t> tokens,
                      backend::Tensor out) {""")
print("vulkan ok")
