import os

src = open("scratch/gdn_chunk_patch.py").read().replace(
    "def rep(old, new):", "def rep(new, old):"
)
exec(src, {})
p = "native/vulkan/vk_backend.cpp"
s = open(p).read()
assert s.count("std::array<Spec, 27> specs") == 1
s = s.replace("std::array<Spec, 27> specs", "std::array<Spec, 26> specs")
open(p, "w").write(s)
os.remove("native/vulkan/shaders/gated_delta_net_chunk.comp")
t = "tests/test_vulkan_qwen35.py"
s = open(t).read()
a = s.index("def test_vulkan_prompt_runs_chunked_delta_net(")
e = s.index("def test_vulkan_fast_runs_mmq_and_matches_q8_oracle(")
open(t, "w").write(s[:a] + s[e:])
print("reverted")
