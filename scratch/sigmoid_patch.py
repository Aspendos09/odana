s = ""


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


p = "native/vulkan/shaders/sigmoid_gate.comp"
s = open(p).read()
rep(
    """layout(set = 0, binding = 1) readonly buffer BufGate { float Gate[]; };
""",
    """layout(set = 0, binding = 1) readonly buffer BufGate { float Gate[]; };
// Q8_1 form of Y (9 words per 32 values: half2 (d, d * sum q), then 32 int8),
// written when y_cols % 32 == 0 so the output projection skips its quantize
// pass and barrier. Same arithmetic as quantize_q8_1.comp (bit-identical).
layout(set = 0, binding = 2) writeonly buffer BufXq { uint Xq[]; };
""",
)
rep(
    """void main() {
  uint index = gl_GlobalInvocationID.x;
  if (index >= pc.n * pc.y_cols) return;
  uint r = index / pc.y_cols;
  uint col = index - r * pc.y_cols;
  uint head = col / pc.head_dim;
  uint i = col - head * pc.head_dim;
  float g = Gate[r * pc.gate_cols + pc.gate_offset + head * pc.gate_stride + i];
  Y[index] *= 1.0 / (1.0 + exp(-g));
}""",
    """const uint kThreads = 256u;     // local_size_x: 8 whole Q8_1 blocks
const uint kQ8Block = 32u;      // values per Q8_1 block
const uint kQ8BlockWords = 9u;  // half2 (d, s) + 32 int8

shared float s_y[kThreads];
shared int s_q[kThreads];

void main() {
  uint index = gl_GlobalInvocationID.x;
  bool in_range = index < pc.n * pc.y_cols;
  float v = 0.0;
  if (in_range) {
    uint r = index / pc.y_cols;
    uint col = index - r * pc.y_cols;
    uint head = col / pc.head_dim;
    uint i = col - head * pc.head_dim;
    float g =
        Gate[r * pc.gate_cols + pc.gate_offset + head * pc.gate_stride + i];
    v = Y[index] * (1.0 / (1.0 + exp(-g)));
    Y[index] = v;
  }
  if (pc.y_cols % kQ8Block != 0u) return;  // uniform: no Q8_1 form
  // Blocks are 32 consecutive indices (rows hold whole blocks).
  uint lid = gl_LocalInvocationID.x;
  uint first = lid - lid % kQ8Block;  // block start in shared memory
  s_y[lid] = v;
  barrier();
  float amax = 0.0;
  for (uint k = 0u; k < kQ8Block; ++k) amax = max(amax, abs(s_y[first + k]));
  float d = amax / 127.0;
  float inv_d = (amax > 0.0) ? (127.0 / amax) : 0.0;
  s_q[lid] = clamp(int(round(v * inv_d)), -127, 127);
  barrier();
  if (!in_range) return;
  uint lane = lid % kQ8Block;
  uint out_base = (index / kQ8Block) * kQ8BlockWords;
  if (lane < kQ8Block / 4u) {
    uint k = first + lane * 4u;
    Xq[out_base + 1u + lane] =
        (uint(s_q[k]) & 0xffu) | ((uint(s_q[k + 1u]) & 0xffu) << 8u) |
        ((uint(s_q[k + 2u]) & 0xffu) << 16u) |
        ((uint(s_q[k + 3u]) & 0xffu) << 24u);
  }
  if (lane == 0u) {
    int qsum = 0;
    for (uint k = 0u; k < kQ8Block; ++k) qsum += s_q[first + k];
    Xq[out_base] = packHalf2x16(vec2(d, d * float(qsum)));
  }
}""",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.cpp"
s = open(p).read()
rep(
    """  const std::array<VkBuffer, 2> bufs = {tensors_[y.id].buf.handle(),
                                        tensors_[gate.tensor.id].buf.handle()};
  const SigmoidGatePC pc{""",
    """  // The kernel also writes the Q8_1 form of y for the output projection
  // (q8_shadow_) when y.cols is a multiple of 32.
  constexpr int64_t kQ8Block = 32;
  const bool writes_q8 = y.cols % kQ8Block == 0;
  EnsureQ8Shadow(VkDeviceSize(n * (y.cols / kQ8Block) * 9) * sizeof(uint32_t));
  const std::array<VkBuffer, 3> bufs = {tensors_[y.id].buf.handle(),
                                        tensors_[gate.tensor.id].buf.handle(),
                                        q8_shadow_.handle()};
  const SigmoidGatePC pc{""",
)
rep(
    """      uint32_t((elements + kElementwiseThreads - 1) / kElementwiseThreads), 1,
      1);
  ++tensors_[y.id].version;
}""",
    """      uint32_t((elements + kElementwiseThreads - 1) / kElementwiseThreads), 1,
      1);
  ++tensors_[y.id].version;
  q8_shadow_key_ = {y.id, tensors_[y.id].version, 0, n, 0, 0.0f, writes_q8};
}""",
)
rep(
    """{"sigmoid_gate", &p_sigmoid_gate_, kSpvSigmoidGate, 2,""",
    """{"sigmoid_gate", &p_sigmoid_gate_, kSpvSigmoidGate, 3,""",
)
open(p, "w").write(s)
print("ok")
