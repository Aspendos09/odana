p = "native/vulkan/shaders/gated_delta_net.comp"
s = open(p).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


rep(
    """  for (uint r = 0u; r < pc.n; ++r) {
    uint row = r * pc.qkv_cols;
    for (uint i = flat_id; i < kMaxKeyDim; i += kColumns * kSlices) {
      bool key = i < pc.k_dim;
      s_q[i] = key ? Qkv[row + kh * pc.k_dim + i] : 0.0;
      s_k[i] = key ? Qkv[row + key_width + kh * pc.k_dim + i] : 0.0;
    }
    barrier();  // A: q, k of token r loaded
""",
    """  // Global loads run a token ahead (prompt: the recurrence is sequential, so
  // load latency would otherwise sit on its critical path every token). One
  // q and one k value per invocation: kColumns * kSlices == kMaxKeyDim.
  bool key = flat_id < pc.k_dim;
  float next_q = key ? Qkv[kh * pc.k_dim + flat_id] : 0.0;
  float next_k = key ? Qkv[key_width + kh * pc.k_dim + flat_id] : 0.0;
  for (uint r = 0u; r < pc.n; ++r) {
    uint row = r * pc.qkv_cols;
    s_q[flat_id] = next_q;
    s_k[flat_id] = next_k;
    // This token's gate inputs and value, then the next token's q and k: all
    // in flight while the barriers and the key-dot below run.
    float alpha = Alpha[r * pc.v_heads + h];
    float beta_raw = BetaRaw[r * pc.v_heads + h];
    float v = in_range ? Qkv[row + 2u * key_width + h * pc.v_dim + j] : 0.0;
    if (r + 1u < pc.n) {
      uint next_row = row + pc.qkv_cols;
      next_q = key ? Qkv[next_row + kh * pc.k_dim + flat_id] : 0.0;
      next_k = key ? Qkv[next_row + key_width + kh * pc.k_dim + flat_id] : 0.0;
    }
    barrier();  // A: q, k of token r in shared memory
""",
)
rep(
    """    float decay = exp(Softplus(Alpha[r * pc.v_heads + h] + dt_bias) * a);
    float beta = 1.0 / (1.0 + exp(-BetaRaw[r * pc.v_heads + h]));
    float v = in_range ? Qkv[row + 2u * key_width + h * pc.v_dim + j] : 0.0;
""",
    """    float decay = exp(Softplus(alpha + dt_bias) * a);
    float beta = 1.0 / (1.0 + exp(-beta_raw));
""",
)
open(p, "w").write(s)
print("ok")
