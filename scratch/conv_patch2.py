s = ""


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


# --- interface: LinearManyConvSilu with a composing default.
p = "core/backend/backend.h"
s = open(p).read()
rep(
    """  /// For r < n: out row r = silu(Wg h) * (Wu h), h = norm(x row r).""",
    """  /// LinearMany, then CausalConvSilu(outputs[0].tensor, n, kernel, state,
  /// conv_out): Qwen3.5's qkv projection feeds the convolution. A backend may
  /// apply the convolution as the first product's epilogue (one channel per
  /// output row) and save a pass and a barrier.
  virtual void LinearManyConvSilu(Span<const Weight> weights, Rows x, int64_t n,
                                  Norm norm, Span<const Rows> outputs,
                                  const Weight& kernel, Tensor state,
                                  Tensor conv_out) {
    LinearMany(weights, x, n, norm, outputs);
    CausalConvSilu(outputs[0].tensor, n, kernel, state, conv_out);
  }
  /// For r < n: out row r = silu(Wg h) * (Wu h), h = norm(x row r).""",
)
open(p, "w").write(s)

# --- model: one call.
p = "core/models/qwen35.cpp"
s = open(p).read()
rep(
    """  b.LinearMany(SpanOf(weights), {x_}, n, in, SpanOf(outputs));
  b.CausalConvSilu(qkv_, n, l.conv, l.conv_state, mixed_);""",
    """  b.LinearManyConvSilu(SpanOf(weights), {x_}, n, in, SpanOf(outputs), l.conv,
                       l.conv_state, mixed_);""",
)
open(p, "w").write(s)

# --- Vulkan header.
p = "native/vulkan/vk_backend.h"
s = open(p).read()
rep(
    """  [[nodiscard]] VkBuffer GateUpCounters(int64_t count);
""",
    """  [[nodiscard]] VkBuffer GateUpCounters(int64_t count);
  /// Causal conv + SiLU applied by a matvec to its own output rows (one
  /// channel per row; linear_q5k_conv_dp4a, decode only).
  struct ConvEpilogue {
    VkBuffer kernel;
    VkBuffer state;
    VkBuffer out;
    uint32_t taps;
  };
""",
)
rep(
    """  VkPipelineObj p_linear_q5k_dp4a_;""",
    """  VkPipelineObj p_linear_q5k_dp4a_;
  VkPipelineObj p_linear_q5k_conv_dp4a_;""",
)
open(p, "w").write(s)
print("header ok")
