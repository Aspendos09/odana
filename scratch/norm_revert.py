"""Reverts norm_patch.py / norm_patch2.py / norm_test_patch.py (residual norm epilogue)."""

import os
import re

ns = {}


def run(path, stop=None, skip=None):
    src = open(path).read()
    if stop:
        src = src[: src.index(stop)]
    src = src.replace("def rep(old, new, count=1):", "def rep(new, old, count=1):")
    exec(src, ns)


# norm_patch2 last section re-reads vk_backend.h; reversing in file order works
# because each replacement is unique in both directions.
src2 = open("scratch/norm_patch2.py").read()
src2 = src2.replace("def rep(old, new, count=1):", "def rep(new, old, count=1):")
# The spec-size line: reverse is fine. Header Counters block was added last:
# reverse it first by running the whole script with swapped arguments, but the
# first header edit (NormEpilogue struct anchor on GateUpCounters) must see the
# Counters declaration removed first, so undo that one up front.
h = "native/vulkan/vk_backend.h"
s = open(h).read()
counters_decl = """  /// `count` zeroed uints in `counters` (allocated or grown here); kernels
  /// that count workgroups leave them at 0 again.
  [[nodiscard]] VkBuffer Counters(backend::Tensor& counters, int64_t count);
"""
assert s.count(counters_decl) == 1
s = s.replace(counters_decl, "")
open(h, "w").write(s)
src2 = src2[: src2.index('p = "native/vulkan/vk_backend.h"\ns = open(p).read()\nrep(\n    """  [[nodiscard]] VkBuffer GateUpCounters(int64_t count);\n""",\n    """  [[nodiscard]] VkBuffer GateUpCounters(int64_t count);\n  /// `count`')]
exec(src2, ns)

# norm_patch.py: shaders, interface, model reverse; build.zig handled by hand.
src1 = open("scratch/norm_patch.py").read()
src1 = src1.replace("def rep(old, new, count=1):", "def rep(new, old, count=1):")
a = src1.index("# --- build.zig")
b = src1.index("# --- interface.")
src1 = src1[:a] + src1[b:]
# FeedForward header regex step: undo by hand afterwards.
src1 = src1[: src1.index('p = "core/models/qwen35.h"')]
exec(src1, ns)
p = "core/models/qwen35.h"
s = open(p).read()
s = s.replace(
    "  void FeedForward(const Layer& l, int64_t n, backend::Norm next);",
    "  void FeedForward(const Layer& l, int64_t n);",
)
open(p, "w").write(s)

b = "build.zig"
s = open(b).read()
s = re.sub(r"    \.\{ \.file = [^\n]*_norm_dp4a\.h[^\n]*\n", "", s)
for old, new in [
    (
        """    symbol: []const u8,
    /// Optional glslang -D option (one source built as two kernels).
    define: ?[]const u8 = null,
};
""",
        """    symbol: []const u8,
};
""",
    ),
    (
        """            "--vn",
            s.symbol,
        });
        if (s.define) |d| run.addArg(d);
        run.addArg("-o");
""",
        """            "--vn",
            s.symbol,
            "-o",
        });
""",
    ),
]:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open(b, "w").write(s)

os.remove("native/vulkan/shaders/norm_q8_epilogue.glsl")

t = "tests/test_vulkan_qwen35.py"
s = open(t).read()
a = s.index("def test_vulkan_fast_decode_norms_inside_residual_matvecs(")
e = s.index("def test_vulkan_fast_runs_mmq_and_matches_q8_oracle(")
s = s[:a] + s[e:]
open(t, "w").write(s)
print("reverted")
