import re

s = ""


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


# --- shader.
p = "native/vulkan/shaders/gated_delta_net.comp"
s = open(p).read()
rep(
    """layout(set = 0, binding = 6) writeonly buffer BufOut { float Out[]; };
""",
    """#ifdef NORM_EPILOGUE
// Built a second time with -DNORM_EPILOGUE (gated_delta_net_norm, decode,
// n = 1): the last of a head's workgroups (Count[h]) also applies the gated
// RMSNorm to the head, x = RMSNorm(x) * G * silu(z), with gated_rms_norm.comp's
// loop and reduction (bit-identical), and writes its Q8_1 form to Xq, so that
// pass and its barrier go away (ARCHITECTURE 5.3.6).
layout(set = 0, binding = 6) coherent buffer BufOut { float Out[]; };
layout(set = 0, binding = 7) readonly buffer BufG { float G[]; };
layout(set = 0, binding = 8) readonly buffer BufZ { float Z[]; };
layout(set = 0, binding = 9) writeonly buffer BufXq { uint Xq[]; };
layout(set = 0, binding = 10) coherent buffer BufCount { uint Count[]; };
#else
layout(set = 0, binding = 6) writeonly buffer BufOut { float Out[]; };
#endif
""",
)
rep(
    """  float scale;  // 1 / sqrt(k_dim)
} pc;
""",
    """  float scale;  // 1 / sqrt(k_dim)
#ifdef NORM_EPILOGUE
  float norm_eps;  // eps of the gated RMSNorm
#endif
} pc;
""",
)
rep(
    """float Softplus(float x) { return x > kSoftplusLinear ? x : log(1.0 + exp(x)); }
""",
    """float Softplus(float x) { return x > kSoftplusLinear ? x : log(1.0 + exp(x)); }

#ifdef NORM_EPILOGUE
const uint kQ8Block = 32u;      // values per Q8_1 block (= kColumns)
const uint kQ8BlockWords = 9u;  // half2 (d, s) + 32 int8

shared bool s_last;
shared float s_np[kColumns];  // per-subgroup sums when subgroups < 32
shared float s_y[kQ8Block];
shared int s_q[kQ8Block];

// Quantizes one block whose value x is v (lanes of wave y = 0); every
// invocation of the workgroup calls it (barriers). quantize_q8_1.comp's math.
void WriteQ8(float v, uint block, uint x, uint y) {
  if (y == 0u) s_y[x] = v;
  barrier();
  float amax = 0.0;
  for (uint i = 0u; i < kQ8Block; ++i) amax = max(amax, abs(s_y[i]));
  float d = amax / 127.0;
  float inv_d = (amax > 0.0) ? (127.0 / amax) : 0.0;
  if (y == 0u) s_q[x] = clamp(int(round(v * inv_d)), -127, 127);
  barrier();
  uint out_base = block * kQ8BlockWords;
  if (y == 0u && x < kQ8Block / 4u) {
    uint k = x * 4u;
    Xq[out_base + 1u + x] =
        (uint(s_q[k]) & 0xffu) | ((uint(s_q[k + 1u]) & 0xffu) << 8u) |
        ((uint(s_q[k + 2u]) & 0xffu) << 16u) |
        ((uint(s_q[k + 3u]) & 0xffu) << 24u);
  }
  if (y == 0u && x == 0u) {
    int qsum = 0;
    for (uint i = 0u; i < kQ8Block; ++i) qsum += s_q[i];
    Xq[out_base] = packHalf2x16(vec2(d, d * float(qsum)));
  }
  barrier();
}

// The head's last workgroup normalizes all v_dim outputs of head h (one
// token): wave y = 0 runs gated_rms_norm.comp's loops.
void NormEpilogue(uint h, uint x, uint y) {
  memoryBarrierBuffer();  // release this workgroup's outputs
  barrier();
  if (x == 0u && y == 0u) {
    s_last = atomicAdd(Count[h], 1u) == gl_NumWorkGroups.y - 1u;
  }
  barrier();
  if (!s_last) return;  // workgroup-uniform
  memoryBarrierBuffer();  // acquire the other workgroups' outputs
  uint base = h * pc.v_dim;
  float sum = 0.0;
  if (y == 0u) {
    for (uint i = x; i < pc.v_dim; i += kColumns) {
      float v = Out[base + i];
      sum += v * v;
    }
  }
  float total = subgroupAdd(sum);
  if (gl_SubgroupSize < kColumns) {
    if (gl_SubgroupInvocationID == 0u && gl_SubgroupID < kColumns) {
      s_np[gl_SubgroupID] = total;
    }
    barrier();
    total = 0.0;
    for (uint i = 0u; i < kColumns / gl_SubgroupSize; ++i) total += s_np[i];
  }
  float inv = inversesqrt(total / float(pc.v_dim) + pc.norm_eps);
  bool q8 = pc.v_dim % kQ8Block == 0u;
  for (uint m = 0u; m * kColumns < pc.v_dim; ++m) {  // uniform trip count
    uint i = m * kColumns + x;
    float v = 0.0;
    if (y == 0u && i < pc.v_dim) {
      float z = Z[base + i];
      v = Out[base + i] * inv * G[i] * (z / (1.0 + exp(-z)));
      Out[base + i] = v;
    }
    if (q8) WriteQ8(v, (base + m * kColumns) / kQ8Block, x, y);
  }
  if (x == 0u && y == 0u) Count[h] = 0u;  // every other workgroup counted
}
#endif
""",
)
m = re.search(
    r"  \[\[unroll\]\] for \(uint i = 0u; i < kSliceRows; \+\+i\) \{\n    if \(in_range && first_row \+ i < pc\.k_dim\)\n      State\[state_base \+ i \* pc\.v_dim\] = s\[i\];\n  \}\n\}",
    s,
)
assert m, "state write tail"
s = s.replace(
    m.group(0),
    m.group(0)[: -len("\n}")]
    + """
#ifdef NORM_EPILOGUE
  NormEpilogue(h, x, y);
#endif
}""",
)
if "GL_KHR_shader_subgroup_arithmetic" not in s:
    s = s.replace("#version 450\n", "#version 450\n#extension GL_KHR_shader_subgroup_arithmetic : require\n", 1)
open(p, "w").write(s)

# --- build.zig.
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
rep(
    """    .{ .file = "native/vulkan/shaders/gated_delta_net.comp", .header = "spv_gated_delta_net.h", .symbol = "kSpvGatedDeltaNet" },
""",
    """    .{ .file = "native/vulkan/shaders/gated_delta_net.comp", .header = "spv_gated_delta_net.h", .symbol = "kSpvGatedDeltaNet" },
    .{ .file = "native/vulkan/shaders/gated_delta_net.comp", .header = "spv_gated_delta_net_norm.h", .symbol = "kSpvGatedDeltaNetNorm", .define = "-DNORM_EPILOGUE" },
""",
)
open(b, "w").write(s)

# --- interface.
p = "core/backend/backend.h"
s = open(p).read()
rep(
    """  /// In place, for r < n and each head of head_dim values of x:""",
    """  /// GatedDeltaNet, then GatedRmsNorm(out, n, norm, shape.v_dim, z): a
  /// backend may apply the norm as the delta rule's epilogue.
  virtual void GatedDeltaNetNorm(Tensor qkv, Tensor alpha, Tensor beta,
                                 int64_t n, const Weight& dt_bias,
                                 const Weight& decay, const DeltaNetShape& shape,
                                 Tensor state, Tensor out, Norm norm, Tensor z) {
    GatedDeltaNet(qkv, alpha, beta, n, dt_bias, decay, shape, state, out);
    GatedRmsNorm(out, n, norm, shape.v_dim, z);
  }
  /// In place, for r < n and each head of head_dim values of x:""",
)
open(p, "w").write(s)
print("shader, build, interface ok")
