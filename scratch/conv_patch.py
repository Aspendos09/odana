import re

s = ""


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


p = "native/vulkan/shaders/linear_q5k_dp4a.comp"
s = open(p).read()
rep(
    """// value l of sub-block j is bit j of qh byte l; quants 0..31 fit int8.
""",
    """// value l of sub-block j is bit j of qh byte l; quants 0..31 fit int8.
// Built a second time with -DCONV_EPILOGUE (linear_q5k_conv_dp4a, decode
// only, n = 1): the wave of row c then also applies Qwen3.5's causal conv +
// SiLU to channel c (causal_conv_silu.comp, same arithmetic order) and shifts
// that channel's state. One writer per channel, so no pass and no barrier.
""",
)
rep(
    """layout(set = 0, binding = 2) buffer BufY { float Y[]; };

layout(push_constant) uniform PC {
  uint rows;
  uint cols;
  uint x_first;
  uint y_first;
  uint add;
} pc;
""",
    """layout(set = 0, binding = 2) buffer BufY { float Y[]; };
#ifdef CONV_EPILOGUE
layout(set = 0, binding = 3) readonly buffer BufK { float K[]; };  // [c][tap]
layout(set = 0, binding = 4) buffer BufState { float State[]; };  // [tap][c]
layout(set = 0, binding = 5) writeonly buffer BufConv { float Conv[]; };
#endif

layout(push_constant) uniform PC {
  uint rows;
  uint cols;
  uint x_first;
  uint y_first;
  uint add;
#ifdef CONV_EPILOGUE
  uint taps;  // conv kernel taps; state holds taps - 1 rows, oldest first
#endif
} pc;

#ifdef CONV_EPILOGUE
// Channel c gets input `current`: Conv[c] = silu(sum_j K[c][j] * window[j]),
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
}
#endif
""",
)
rep(
    """    Y[yi] = (pc.add != 0u) ? (Y[yi] + total) : total;
  }
}""",
    """    Y[yi] = (pc.add != 0u) ? (Y[yi] + total) : total;
#ifdef CONV_EPILOGUE
    ConvolveChannel(row, Y[yi]);
#endif
  }
}""",
)
open(p, "w").write(s)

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
m = re.search(r"    \.\{ \.file = \"native/vulkan/shaders/linear_q5k_dp4a\.comp\".*\n", s)
line = m.group(0)
s = s.replace(
    line,
    line
    + """    .{ .file = "native/vulkan/shaders/linear_q5k_dp4a.comp", .header = "spv_linear_q5k_conv_dp4a.h", .symbol = "kSpvLinearQ5kConvDp4a", .define = "-DCONV_EPILOGUE" },
""",
)
open(b, "w").write(s)
print("ok")
