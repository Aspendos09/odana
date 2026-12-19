import re

s = ""


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old)
    s = s.replace(old, new)


# --- shaders: the three DP4A matvecs get an optional norm epilogue.
for name in ("linear_q4k_dp4a", "linear_q5k_dp4a", "linear_q6k_dp4a"):
    p = f"native/vulkan/shaders/{name}.comp"
    s = open(p).read()
    rep(
        "#extension GL_EXT_integer_dot_product : require\n",
        """#extension GL_EXT_integer_dot_product : require
#ifdef NORM_EPILOGUE
#extension GL_GOOGLE_include_directive : require
#endif
""",
    )
    rep(
        "layout(set = 0, binding = 2) buffer BufY { float Y[]; };\n",
        """#ifdef NORM_EPILOGUE  // the last workgroup reads every row of Y
layout(set = 0, binding = 2) coherent buffer BufY { float Y[]; };
#else
layout(set = 0, binding = 2) buffer BufY { float Y[]; };
#endif
""",
    )
    rep(
        "  uint add;\n} pc;\n",
        """  uint add;
#ifdef NORM_EPILOGUE
  float next_eps;  // eps of the norm the residual row is read through next
#endif
} pc;
#ifdef NORM_EPILOGUE
#include "norm_q8_epilogue.glsl"
#endif
""",
    )
    rep(
        """    Y[yi] = (pc.add != 0u) ? (Y[yi] + total) : total;
  }
}""",
        """    Y[yi] = (pc.add != 0u) ? (Y[yi] + total) : total;
  }
#ifdef NORM_EPILOGUE
  NormEpilogue();
#endif
}""",
    )
    open(p, "w").write(s)

# --- build.zig: optional -D per shader entry.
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
for name, sym in (
    ("q4k", "Q4k"),
    ("q5k", "Q5k"),
    ("q6k", "Q6k"),
):
    m = re.search(
        rf"    \.\{{ \.file = \"native/vulkan/shaders/linear_{name}_dp4a\.comp\".*\n", s
    )
    line = m.group(0)
    s = s.replace(
        line,
        line
        + f"""    .{{ .file = "native/vulkan/shaders/linear_{name}_dp4a.comp", .header = "spv_linear_{name}_norm_dp4a.h", .symbol = "kSpvLinear{sym}NormDp4a", .define = "-DNORM_EPILOGUE" }},
""",
    )
open(b, "w").write(s)

# --- interface.
p = "core/backend/backend.h"
s = open(p).read()
rep(
    """  /// For r < n: out row r = silu(Wg h) * (Wu h), h = norm(x row r).""",
    """  /// y rows += W x rows (Linear with Output::kAdd and no input norm). `next`
  /// is the norm y will be read through next (a hint: a backend may compute
  /// that norm while it still holds y and skip a pass and a barrier).
  virtual void LinearResidual(const Weight& w, Rows x, int64_t n, Rows y,
                              Norm next) {
    (void)next;
    Linear(w, x, n, Norm::None(), Output::kAdd, y);
  }
  /// For r < n: out row r = silu(Wg h) * (Wu h), h = norm(x row r).""",
)
open(p, "w").write(s)

# --- model.
p = "core/models/qwen35.cpp"
s = open(p).read()
rep(
    """  b.Linear(l.out, {attention_}, n, Norm::None(), Output::kAdd, {x_});""",
    """  b.LinearResidual(l.out, {attention_}, n, {x_}, NormOf(l.ffn_norm));""",
)
rep(
    """  b.Linear(l.ssm_out, {delta_out_}, n, Norm::None(), Output::kAdd, {x_});""",
    """  b.LinearResidual(l.ssm_out, {delta_out_}, n, {x_}, NormOf(l.ffn_norm));""",
)
rep(
    """void Qwen35::FeedForward(const Layer& l, int64_t n) {
  backend::Backend& b = *backend_;
  b.GateUp(l.gate, l.up, x_, n, NormOf(l.ffn_norm), ffn_hidden_);
  b.Linear(l.down, {ffn_hidden_}, n, Norm::None(), Output::kAdd, {x_});
}""",
    """void Qwen35::FeedForward(const Layer& l, int64_t n, Norm next) {
  backend::Backend& b = *backend_;
  b.GateUp(l.gate, l.up, x_, n, NormOf(l.ffn_norm), ffn_hidden_);
  b.LinearResidual(l.down, {ffn_hidden_}, n, {x_}, next);
}""",
)
rep(
    """  for (const Layer& l : layers_) {
    if (l.full_attention) {
      GatedAttention(l, n, first_position);
    } else {
      DeltaNet(l, n);
    }
    FeedForward(l, n);
  }""",
    """  for (uint64_t i = 0; i < layers_.size; ++i) {
    const Layer& l = layers_[i];
    if (l.full_attention) {
      GatedAttention(l, n, first_position);
    } else {
      DeltaNet(l, n);
    }
    // The residual is next read through the next layer's input norm, or the
    // output norm after the last layer.
    const Norm next = (i + 1 < layers_.size) ? NormOf(layers_[i + 1].attn_norm)
                                             : NormOf(output_norm_);
    FeedForward(l, n, next);
  }""",
)
open(p, "w").write(s)
p = "core/models/qwen35.h"
s = open(p).read()
m = re.search(r"  void FeedForward\(const Layer& l, int64_t n\);", s)
assert m, "FeedForward decl"
s = s.replace(m.group(0), "  void FeedForward(const Layer& l, int64_t n, backend::Norm next);")
open(p, "w").write(s)
print("ok")
