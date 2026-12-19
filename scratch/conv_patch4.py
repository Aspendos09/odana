s = ""


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


p = "native/vulkan/shaders/linear_q5k_dp4a.comp"
s = open(p).read()
rep(
    """// Channel c gets input `current`: Conv[c] = silu(sum_j K[c][j] * window[j]),
// window = state rows (oldest first) then current; the state then drops its
// oldest row and appends current.
void ConvolveChannel(uint c, float current) {
  uint history = pc.taps - 1u;
  float sum = 0.0;
  for (uint j = 0u; j < history; ++j) {
    sum += K[c * pc.taps + j] * State[j * pc.rows + c];
  }
  sum += K[c * pc.taps + history] * current;
  Conv[c] = sum / (1.0 + exp(-sum));
  for (uint j = 0u; j + 1u < history; ++j) {
    State[j * pc.rows + c] = State[(j + 1u) * pc.rows + c];
  }
  State[(history - 1u) * pc.rows + c] = current;
}""",
    """const uint kMaxTaps = 8u;  // kConvMaxTaps on the host

// Kernel taps and state rows of channel c, loaded before the dot product so
// their latency hides behind it (loaded after the reduction they made every
// wave wait: decode 103.8 -> 103.0 t/s).
float conv_k[kMaxTaps];
float conv_s[kMaxTaps];

void LoadChannel(uint c) {
  for (uint j = 0u; j < kMaxTaps; ++j) {
    conv_k[j] = (j < pc.taps) ? K[c * pc.taps + j] : 0.0;
    conv_s[j] = (j + 1u < pc.taps) ? State[j * pc.rows + c] : 0.0;
  }
}

// Channel c gets input `current`: Conv[c] = silu(sum_j K[c][j] * window[j]),
// window = state rows (oldest first) then current; the state then drops its
// oldest row and appends current.
void ConvolveChannel(uint c, float current) {
  uint history = pc.taps - 1u;
  float sum = 0.0;
  for (uint j = 0u; j < kMaxTaps; ++j) {
    if (j < history) sum += conv_k[j] * conv_s[j];
  }
  for (uint j = 0u; j < kMaxTaps; ++j) {
    if (j == history) sum += conv_k[j] * current;
  }
  Conv[c] = sum / (1.0 + exp(-sum));
  for (uint j = 0u; j + 1u < kMaxTaps; ++j) {
    if (j + 1u < history) State[j * pc.rows + c] = conv_s[j + 1u];
  }
  State[(history - 1u) * pc.rows + c] = current;
}""",
)
rep(
    """  float acc = 0.0;
""",
    """#ifdef CONV_EPILOGUE
  if (tid == 0u && row < pc.rows) LoadChannel(row);
#endif
  float acc = 0.0;
""",
)
open(p, "w").write(s)
print("ok")
