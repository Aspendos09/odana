"""Reverts conv_patch*.py (the conv epilogue experiment) by swapping each replacement."""

import re

ns = {}


def run(path, stop=None):
    src = open(path).read()
    if stop:
        src = src[: src.index(stop)]
    src = src.replace("def rep(old, new):", "def rep(new, old):")
    exec(src, ns)


run("scratch/conv_patch4.py")
run("scratch/conv_patch3.py")
p = "native/vulkan/vk_backend.cpp"
s = open(p).read()
s = s.replace("std::array<Spec, 9> dp4a_specs", "std::array<Spec, 8> dp4a_specs")
open(p, "w").write(s)
run("scratch/conv_patch2.py", stop="# --- Vulkan header.")
run("scratch/conv_patch.py", stop="b = \"build.zig\"")
b = "build.zig"
s = open(b).read()
s = re.sub(r"    \.\{ \.file = \"native/vulkan/shaders/linear_q5k_dp4a\.comp\", \.header = \"spv_linear_q5k_conv_dp4a\.h\".*\n", "", s)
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

t = "tests/test_vulkan_qwen35.py"
s = open(t).read()
a = s.index("def test_vulkan_fast_decode_convolves_inside_qkv(")
e = s.index("def test_vulkan_fast_runs_mmq_and_matches_q8_oracle(")
s = s[:a] + s[e:]
open(t, "w").write(s)
print("reverted")
