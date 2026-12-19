"""bias_gelu.comp: one SPIR-V with the threads as a specialization constant."""


def sub(path, old, new):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == 1, (path, old[:60], s.count(old))
    open(path, "w", encoding="utf-8").write(s.replace(old, new))


S = "native/vulkan/shaders/bias_gelu.comp"
sub(S, """// floats starting at Y[first], one thread each, on a 2D grid (x: up to
// 65535 workgroups, y: further slices) so counts above 16M fit. Threads
// per workgroup: 256; with -DTUNABLE_THREADS specialization constant 0
// (Tuning::element_threads, ARCHITECTURE 5.3.11). The default build stays
// the exact SPIR-V every device ran before; the tunable one is only used for
// another value:""", """// floats starting at Y[first], one thread each, on a 2D grid (x: up to
// 65535 workgroups, y: further slices) so counts above 16M fit. Threads
// per workgroup: specialization constant 0 (local_size_x_id), default 256,
// set from Tuning::element_threads (ARCHITECTURE 5.3.11):""")
sub(S, """#ifdef TUNABLE_THREADS
layout(local_size_x_id = 0) in;
#else
layout(local_size_x = 256) in;
#endif""", """layout(local_size_x = 256, local_size_x_id = 0) in;""")
sub(S, """#ifdef TUNABLE_THREADS
const uint kThreads = gl_WorkGroupSize.x;
#else
const uint kThreads = 256u;
#endif""", """const uint kThreads = gl_WorkGroupSize.x;""")

Z = "build.zig"
s = open(Z, encoding="utf-8").read()
lines = [l for l in s.split("\n") if "TUNABLE_THREADS" not in l]
assert len(s.split("\n")) - len(lines) == 3
open(Z, "w", encoding="utf-8").write("\n".join(lines))

P = "native/vulkan/vk_pipelines.cpp"
s = open(P, encoding="utf-8").read()
a = s.index("  // bias_gelu.comp: the original fixed-256 SPIR-V by default;")
b = s.index("  const std::array<Spec, 8> vision_specs")
s = s[:a] + """  // bias_gelu.comp threads per workgroup (specialization constant 0).
  const std::array<uint32_t, 1> element_spec = {tuning_.element_threads};
""" + s[b:]
for name, sym in (("AddBias", "kSpvAddBias"), ("AddScaled", "kSpvAddScaled"), ("Gelu", "kSpvGelu")):
    old = f"element_spv({sym}, {sym}Tuned)"
    assert s.count(old) == 1, old
    s = s.replace(old, sym)
open(P, "w", encoding="utf-8").write(s)
print("ok")
