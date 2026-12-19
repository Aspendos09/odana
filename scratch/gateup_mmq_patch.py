import re

s = ""


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


# --- shader: -DGATE_UP builds the fused gate/up GEMM from mul_mmq_q4k.comp.
p = "native/vulkan/shaders/mul_mmq_q4k.comp"
s = open(p).read()
rep(
    """// with the same math; tune TM/TN with ODANA_VK_PIPELINE_STATS (VGPR/LDS).
layout(local_size_x = 128) in;
""",
    """// with the same math; tune TM/TN with ODANA_VK_PIPELINE_STATS (VGPR/LDS).
// Built a second time with -DGATE_UP (mul_mmq_gate_up_q4k): Y = silu(Wg x) *
// (Wu x) for the FFN. A-tile rows 0..63 are gate rows, 64..127 the up rows of
// the same 64 outputs, so a thread's accumulators m = 0, 1 (gate) and m = 2, 3
// (up) belong to the same two output rows: the same registers, one B tile for
// both products, and no gate scratch, silu_mul pass or barrier.
layout(local_size_x = 128) in;
""",
)
rep(
    """layout(set = 0, binding = 2) buffer BufY { float Y[]; };
""",
    """layout(set = 0, binding = 2) buffer BufY { float Y[]; };
#ifdef GATE_UP
layout(set = 0, binding = 3) readonly buffer BufWu { uvec4 Wu4[]; };
#endif
""",
)
rep(
    """  uint r_glob = r_base + r_loc;
""",
    """#ifdef GATE_UP
  bool up_half = r_loc >= kBMOut;  // wave-uniform: waves 2, 3 load up rows
  uint r_glob = r_base + (r_loc % kBMOut);
#define A_WORD(i) (up_half ? Wu4[i] : W4[i])
#else
  uint r_glob = r_base + r_loc;
#define A_WORD(i) W4[i]
#endif
""",
)
rep("  uvec4 head = W4[base4];\n", "  uvec4 head = A_WORD(base4);\n")
rep(
    """    uvec4 q0 = W4[base4 + 1u + 2u * c];
    uvec4 q1 = W4[base4 + 2u + 2u * c];
""",
    """    uvec4 q0 = A_WORD(base4 + 1u + 2u * c);
    uvec4 q1 = A_WORD(base4 + 2u + 2u * c);
""",
)
rep(
    """  uint r_base = gl_WorkGroupID.y * kBM;""",
    """  uint r_base = gl_WorkGroupID.y * kBMOut;""",
)
rep(
    """const uint kBM = 128u;""",
    """const uint kBM = 128u;
#ifdef GATE_UP
const uint kBMOut = kBM / 2u;  // output rows per workgroup (gate + up rows)
#else
const uint kBMOut = kBM;
#endif""",
)
m = re.search(
    r"  \[\[unroll\]\] for \(uint c = 0u; c < kTN; \+\+c\) \{\n    uint t = t_base \+ tok0 \+ c;\n.*?\n  \}\n\}",
    s,
    re.S,
)
assert m, "output loop"
old_out = m.group(0)
s = s.replace(
    old_out,
    """#ifdef GATE_UP
  [[unroll]] for (uint c = 0u; c < kTN; ++c) {
    uint t = t_base + tok0 + c;
    if (t >= pc.n) break;
    [[unroll]] for (uint m = 0u; m < kTM / 2u; ++m) {
      uint r = r_base + row0 + m * kRowStride;
      if (r >= pc.rows) continue;
      float g = sums[m * kTN + c];
      float u = sums[(m + kTM / 2u) * kTN + c];
      Y[(pc.y_first + t) * pc.rows + r] = (g / (1.0 + exp(-g))) * u;  // silu_mul
    }
  }
}
#else
"""
    + old_out[: -len("\n}")]
    + "\n}\n#endif",
)
open(p, "w").write(s)

# --- build.zig: define support + entry.
b = "build.zig"
s = open(b).read()
rep(
    """    symbol: []const u8,
};
""",
    """    symbol: []const u8,
    /// Optional glslang -D option (one source built as two kernels).
    define: ?[]const u8 = null,
};
""",
)
rep(
    """            "--vn",
            s.symbol,
            "-o",
        });
""",
    """            "--vn",
            s.symbol,
        });
        if (s.define) |d| run.addArg(d);
        run.addArg("-o");
""",
)
m = re.search(r"    \.\{ \.file = \"native/vulkan/shaders/mul_mmq_q4k\.comp\".*\n", s)
line = m.group(0)
s = s.replace(
    line,
    line
    + """    .{ .file = "native/vulkan/shaders/mul_mmq_q4k.comp", .header = "spv_mul_mmq_gate_up_q4k.h", .symbol = "kSpvMulMmqGateUpQ4k", .define = "-DGATE_UP" },
""",
)
open(b, "w").write(s)

# --- host.
p = "native/vulkan/vk_backend.h"
s = open(p).read()
m = re.search(r"  VkPipelineObj p_mul_mmq_q4k_\{\};[^\n]*\n", s)
assert m, "mmq decl"
s = s.replace(
    m.group(0),
    m.group(0)
    + "  VkPipelineObj p_mul_mmq_gate_up_q4k_{};  // -DGATE_UP: silu(Wg x) * (Wu x)\n",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.cpp"
s = open(p).read()
m = re.search(r"    p_mul_mmq_q4k_\.Reset\(\);\n", s)
assert m, "reset"
s = s.replace(m.group(0), m.group(0) + "    p_mul_mmq_gate_up_q4k_.Reset();\n")
rep(
    """        {"mul_mmq_q4k", &p_mul_mmq_q4k_, kSpvMulMmqQ4k, 3, sizeof(MulMmPC),
         MmqSubgroupSize()},""",
    """        {"mul_mmq_q4k", &p_mul_mmq_q4k_, kSpvMulMmqQ4k, 3, sizeof(MulMmPC),
         MmqSubgroupSize()},
        {"mul_mmq_gate_up_q4k", &p_mul_mmq_gate_up_q4k_, kSpvMulMmqGateUpQ4k, 4,
         sizeof(MulMmPC), MmqSubgroupSize()},""",
)
rep(
    """    const InputBinding in = (q8_buf != VK_NULL_HANDLE)
                                ? InputBinding{q8_buf, 0u}
                                : PrepareInput(x.id, 0, n, norm);
    DispatchMulMm(gate, in, n, backend::Output::kOverwrite,""",
    """    const InputBinding in = (q8_buf != VK_NULL_HANDLE)
                                ? InputBinding{q8_buf, 0u}
                                : PrepareInput(x.id, 0, n, norm);
    if (q8_buf != VK_NULL_HANDLE && gate.type == kGgmlQ4K &&
        up.type == kGgmlQ4K && UseMmq(up, n)) {
      DispatchGateUpMmq(gate, up, q8_buf, n, out);
      return;
    }
    DispatchMulMm(gate, in, n, backend::Output::kOverwrite,""",
)
rep(
    """void VkBackend::DispatchMulMm(const backend::Weight& w, InputBinding in,""",
    """void VkBackend::DispatchGateUpMmq(const backend::Weight& gate,
                                  const backend::Weight& up, VkBuffer q8_buf,
                                  int64_t n, backend::Tensor out) {
  // One fused GEMM (mul_mmq_q4k.comp -DGATE_UP): kMmqRowTile / 2 outputs per
  // workgroup, their gate and up rows in one A tile.
  const VkPipelineObj& p = p_mul_mmq_gate_up_q4k_;
  BeginCmd();
  const std::array<VkBuffer, 4> bufs = {
      weights_[gate.index].buf.handle(), q8_buf, tensors_[out.id].buf.handle(),
      weights_[up.index].buf.handle()};
  const VkDescriptorSet set = BindBuffers(p, bufs);
  g_vk.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
  g_vk.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(),
                               0, 1, &set, 0, nullptr);
  const MulMmPC pc{uint32_t(gate.rows), uint32_t(gate.cols), uint32_t(n), 0u,
                   0u, 0u};
  g_vk.vkCmdPushConstants(cmd_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(pc), &pc);
  const uint32_t out_tile = kMmqRowTile / 2;
  const uint32_t gx = uint32_t((gate.rows + out_tile - 1) / out_tile);
  const uint32_t gy = uint32_t((n + kMmqTokenTile - 1) / kMmqTokenTile);
  StampBegin(SumStamps(MatmulStamp("mul_mmq_gate_up_q4k", gate, n),
                       MatmulStamp("", up, n)));
  g_vk.vkCmdDispatch(cmd_, gy, gx, 1);  // token tiles in x, as mul_mmq_*
  StampEnd();
  Barrier();
  ++tensors_[out.id].version;
}

void VkBackend::DispatchMulMm(const backend::Weight& w, InputBinding in,""",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.h"
s = open(p).read()
m = re.search(r"  void DispatchMulMm\(", s)
assert m
s = s.replace(
    m.group(0),
    """  /// FFN gate/up GEMM fused (Q4_K both, Q8_1 input, n >= 4): out =
  /// silu(Wg x) * (Wu x).
  void DispatchGateUpMmq(const backend::Weight& gate, const backend::Weight& up,
                         VkBuffer q8_buf, int64_t n, backend::Tensor out);
"""
    + m.group(0),
    1,
)
open(p, "w").write(s)
print("ok")
