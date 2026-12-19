"""One-off edit: chained greedy decode (ARCHITECTURE 5.3.10), interfaces,
Vulkan backend, Inkling2, engine and odana_eval --chain."""


def rep(path, a, b, count=1):
    s = open(path).read()
    assert s.count(a) == count, (path, a)
    open(path, "w").write(s.replace(a, b))


# --- core/backend/backend.h ------------------------------------------------
H = "core/backend/backend.h"
rep(H, """  kInkling,    // MoeFfn and the Inkling 2 Mini operations (ARCHITECTURE 5.3.8)
};""", """  kInkling,    // MoeFfn and the Inkling 2 Mini operations (ARCHITECTURE 5.3.8)
  kDeviceTokens,  // ArgmaxToDevice, EmbedFromDevice, SubmitStep, WaitToken
                  // (chained greedy decode, ARCHITECTURE 5.3.10)
};

/// A submitted decode step (Feature::kDeviceTokens): its command slot, the
/// submission's serial number and the device token ring slot it writes.
struct StepTicket {
  uint32_t cmd_slot;
  uint64_t serial;
  uint32_t token_slot;
};""")
rep(H, """  /// Row r of out = row tokens[r] of w as float32.
  virtual void Embed(const Weight& w, Span<const int32_t> tokens,
                     Tensor out) = 0;""", """  /// Row r of out = row tokens[r] of w as float32.
  virtual void Embed(const Weight& w, Span<const int32_t> tokens,
                     Tensor out) = 0;

  // Feature::kDeviceTokens (ARCHITECTURE 5.3.10): the greedy token stays on
  // the device, so a decode step can be queued before the previous one ends.
  /// Records the argmax of row `row` of t into the next slot of the device
  /// token ring; does not wait.
  virtual void ArgmaxToDevice(Tensor t, int64_t row) {
    (void)t;
    (void)row;
  }
  /// Whether EmbedFromDevice handles weights of ggml type `type`.
  [[nodiscard]] virtual bool CanEmbedFromDevice(uint32_t type) const {
    (void)type;
    return false;
  }
  /// Row 0 of out = the row of w named by the token ArgmaxToDevice wrote last.
  virtual void EmbedFromDevice(const Weight& w, Tensor out) {
    (void)w;
    (void)out;
  }
  /// Submits what was recorded without waiting; the ticket names the step.
  [[nodiscard]] virtual StepTicket SubmitStep() { return {}; }
  /// Waits for the step and returns its token (-1 when unsupported).
  [[nodiscard]] virtual int32_t WaitToken(StepTicket ticket) {
    (void)ticket;
    return -1;
  }""")

# --- core/models/model.h ---------------------------------------------------
M = "core/models/model.h"
rep(M, """  /// Forward of one token.
  [[nodiscard]] int32_t Step(int32_t token, int32_t position) {
    return Forward({&token, 1}, position);
  }""", """  /// Forward of one token.
  [[nodiscard]] int32_t Step(int32_t token, int32_t position) {
    return Forward({&token, 1}, position);
  }

  // Chained greedy decode (ARCHITECTURE 5.3.10): the token Forward or the
  // last ChainStep picked stays on the device and feeds the next step, so the
  // host queues step i + 1 before it waits for step i. A queued step writes
  // its position's caches and states even if its token is not used.
  /// Whether ChainStep / ChainWait work on this model and backend.
  [[nodiscard]] virtual bool CanChain() const { return false; }
  /// Queues one greedy step at `position` (the next position) whose input is
  /// the last picked token; false when unsupported, out of range or full.
  [[nodiscard]] virtual bool ChainStep(int32_t position) {
    (void)position;
    return false;
  }
  /// Waits for the oldest queued step; its token, or kInvalidInput.
  [[nodiscard]] virtual int32_t ChainWait() { return kInvalidInput; }""")

# --- core/models/inkling2.h / .cpp -----------------------------------------
IH = "core/models/inkling2.h"
s = open(IH).read()
assert "Forward(Span<const int32_t> tokens" in s
open(IH, "w").write(s)
print("interfaces ok")
