"""Tuning::element_threads (ARCHITECTURE 5.3.11): header, backend facts,
specialization constants in CreateComputePipeline, bias_gelu.comp workgroup
size from local_size_x_id, ElementGrid from the tuning."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch(rel: str, pairs: list[tuple[str, str]]) -> None:
    p = ROOT / rel
    s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (rel, old[:70], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)


patch("native/vulkan/vk_device_profile.h", [
    ("""// AMD subgroup sizes: RDNA runs wave32 and wave64, GCN only wave64.""",
     """// Element-wise kernels (bias_gelu.comp): threads per workgroup by default
// (every kernel's value on the RX 6700 XT) and the smallest accepted (half a
// Mali/V3D subgroup group would leave lanes idle below this).
inline constexpr uint32_t kDefaultElementThreads = 256;
inline constexpr uint32_t kMinElementThreads = 16;

// AMD subgroup sizes: RDNA runs wave32 and wave64, GCN only wave64."""),
    ("""  bool int_dot = false;         // DP4A (integer dot product) kernels enabled
};""",
     """  bool int_dot = false;         // DP4A (integer dot product) kernels enabled
  uint32_t max_workgroup_threads = 0;  // maxComputeWorkGroupInvocations, 0 = ?
};"""),
    ("""  uint32_t wave = 0;
};""",
     """  uint32_t wave = 0;
  /// Threads per workgroup of the element-wise kernels (bias_gelu.comp, a
  /// specialization constant): a power of two in [kMinElementThreads, the
  /// device's maxComputeWorkGroupInvocations].
  uint32_t element_threads = kDefaultElementThreads;
};"""),
    ("""    case GpuFamily::kUnknown:
      t.wave = 0;  // driver's choice
      break;
  }
  return t;
}""",
     """    case GpuFamily::kUnknown:
      t.wave = 0;  // driver's choice
      break;
  }
  // Not measured per family yet (ARCHITECTURE 5.3.11): today's value, within
  // the device limit.
  if (f.max_workgroup_threads != 0 && t.element_threads > f.max_workgroup_threads) {
    t.element_threads = f.max_workgroup_threads;
  }
  return t;
}

/// True when t can run on the device: element_threads is a power of two in
/// [kMinElementThreads, max_workgroup_threads (when known)].
constexpr bool TuningValid(const Tuning& t, const DeviceFacts& f) {
  const uint32_t e = t.element_threads;
  if (e < kMinElementThreads || (e & (e - 1)) != 0) return false;
  return f.max_workgroup_threads == 0 || e <= f.max_workgroup_threads;
}"""),
    ("""  if (Equals(key, key_end, "wave")) {
    t->wave = v;
    return true;
  }
  return false;""",
     """  if (Equals(key, key_end, "wave")) {
    t->wave = v;
    return true;
  }
  if (Equals(key, key_end, "element_threads")) {
    t->element_threads = v;
    return true;
  }
  return false;"""),
])

patch("native/vulkan/vk_device_profile.cpp", [
    ('"range=%u-%u size_control=%d fp16=%d int_dot=%d wave=%u",',
     '"range=%u-%u size_control=%d fp16=%d int_dot=%d "\n'
     '                "element_threads=%u wave=%u",'),
    ("facts.fp16 ? 1 : 0, facts.int_dot ? 1 : 0, tuning.wave);",
     "facts.fp16 ? 1 : 0, facts.int_dot ? 1 : 0,\n"
     "                tuning.element_threads, tuning.wave);"),
])

patch("native/vulkan/vk_backend.cpp", [
    ("      facts_.device_id = props.deviceID;\n",
     "      facts_.device_id = props.deviceID;\n"
     "      facts_.max_workgroup_threads =\n"
     "          props.limits.maxComputeWorkGroupInvocations;\n"),
    ("""    tune_error_ = std::string("ODANA_VK_TUNE: unknown key or bad value in \\"") +
                  tune + "\\" (keys: wave)";
    return false;
  }
  return true;""",
     """    tune_error_ = std::string("ODANA_VK_TUNE: unknown key or bad value in \\"") +
                  tune + "\\" (keys: wave, element_threads)";
    return false;
  }
  if (!TuningValid(tuning_, facts_)) {
    tune_error_ = "ODANA_VK_TUNE: element_threads must be a power of two in [" +
                  std::to_string(kMinElementThreads) + ", " +
                  std::to_string(facts_.max_workgroup_threads) + "]";
    return false;
  }
  return true;"""),
])

patch("native/vulkan/vk_backend.h", [
    ("""      uint32_t push_bytes, uint32_t subgroup_size = 0,
      uint32_t min_subgroup = 1);""",
     """      uint32_t push_bytes, uint32_t subgroup_size = 0,
      uint32_t min_subgroup = 1, std::span<const uint32_t> spec = {});"""),
    ("""  /// wrong kernel (ARCHITECTURE 5.3.11).
  [[nodiscard]] std::optional<VkPipelineObj> CreateComputePipeline(""",
     """  /// wrong kernel (ARCHITECTURE 5.3.11). `spec` gives specialization
  /// constants 0 .. spec.size() - 1 (uint32 each; tuned tile / workgroup
  /// sizes, e.g. local_size_x_id = 0).
  [[nodiscard]] std::optional<VkPipelineObj> CreateComputePipeline("""),
])

patch("native/vulkan/vk_pipelines.cpp", [
    ("    uint32_t push_bytes, uint32_t subgroup_size, uint32_t min_subgroup) {",
     "    uint32_t push_bytes, uint32_t subgroup_size, uint32_t min_subgroup,\n"
     "    std::span<const uint32_t> spec) {"),
    ("""  cpci.stage.pName = "main";
  cpci.layout = layout;""",
     """  cpci.stage.pName = "main";
  cpci.layout = layout;
  // Specialization constants: id i is spec[i] (tuning, ARCHITECTURE 5.3.11).
  std::array<VkSpecializationMapEntry, kMaxSpecConstants> spec_map{};
  VkSpecializationInfo spec_info{};
  if (!spec.empty()) {
    if (spec.size() > kMaxSpecConstants) {
      fns_.vkDestroyPipelineLayout(device_, layout, nullptr);
      fns_.vkDestroyDescriptorSetLayout(device_, set_layout, nullptr);
      fns_.vkDestroyShaderModule(device_, mod, nullptr);
      return std::nullopt;
    }
    for (uint32_t i = 0; i < spec.size(); ++i) {
      spec_map[i] = {i, uint32_t(i * sizeof(uint32_t)), sizeof(uint32_t)};
    }
    spec_info.mapEntryCount = uint32_t(spec.size());
    spec_info.pMapEntries = spec_map.data();
    spec_info.dataSize = spec.size_bytes();
    spec_info.pData = spec.data();
    cpci.stage.pSpecializationInfo = &spec_info;
  }"""),
    ("""    uint32_t min_subgroup = 1;   // smallest correct lanes (kClusterSubgroup)
  };""",
     """    uint32_t min_subgroup = 1;   // smallest correct lanes (kClusterSubgroup)
    std::span<const uint32_t> spec{};  // specialization constants 0, 1, ...
  };"""),
    ("""      {"add_bias", &p_add_bias_, kSpvAddBias, 2, sizeof(BiasGeluPC), 0},
      {"add_scaled", &p_add_scaled_, kSpvAddScaled, 3, sizeof(BiasGeluPC), 0},
      {"gelu", &p_gelu_, kSpvGelu, 1, sizeof(BiasGeluPC), 0},""",
     """      {"add_bias", &p_add_bias_, kSpvAddBias, 2, sizeof(BiasGeluPC), 0, 1,
       element_spec},
      {"add_scaled", &p_add_scaled_, kSpvAddScaled, 3, sizeof(BiasGeluPC), 0, 1,
       element_spec},
      {"gelu", &p_gelu_, kSpvGelu, 1, sizeof(BiasGeluPC), 0, 1, element_spec},"""),
    ("""  const std::array<Spec, 8> vision_specs = {{""",
     """  // bias_gelu.comp: local_size_x_id = 0 (Tuning::element_threads).
  const std::array<uint32_t, 1> element_spec = {tuning_.element_threads};
  const std::array<Spec, 8> vision_specs = {{"""),
])

s = (ROOT / "native/vulkan/vk_pipelines.cpp").read_text()
n = s.count("s.subgroup_size, s.min_subgroup);")
s = s.replace("s.subgroup_size, s.min_subgroup);", "s.subgroup_size, s.min_subgroup,\n                                      s.spec);")
assert n >= 5, n
(ROOT / "native/vulkan/vk_pipelines.cpp").write_text(s)

patch("native/vulkan/vk_internal.h", [
    ("// bias_gelu.comp: threads per workgroup and workgroups per grid row.\nconstexpr int64_t kElementThreads = 256;\n",
     "// bias_gelu.comp: workgroups per grid row (threads per workgroup are\n"
     "// Tuning::element_threads, a specialization constant).\n"),
    ("constexpr uint32_t kClusterSubgroup = 8;\n",
     "constexpr uint32_t kClusterSubgroup = 8;\n"
     "// Most specialization constants one pipeline takes.\n"
     "constexpr uint32_t kMaxSpecConstants = 8;\n"),
])

patch("native/vulkan/vk_vision_ops.cpp", [
    ("""/// Workgroups (x, y) covering count threads of bias_gelu.comp's 2D grid.
static std::array<uint32_t, 2> ElementGrid(int64_t count) {
  const int64_t groups = (count + kElementThreads - 1) / kElementThreads;""",
     """/// Workgroups (x, y) covering count threads of bias_gelu.comp's 2D grid of
/// `threads`-thread workgroups (Tuning::element_threads).
static std::array<uint32_t, 2> ElementGrid(int64_t count, int64_t threads) {
  const int64_t groups = (count + threads - 1) / threads;"""),
])
s = (ROOT / "native/vulkan/vk_vision_ops.cpp").read_text()
n = s.count("ElementGrid(count)")
assert n >= 3, n
s = s.replace("ElementGrid(count)", "ElementGrid(count, tuning_.element_threads)")
(ROOT / "native/vulkan/vk_vision_ops.cpp").write_text(s)

patch("native/vulkan/shaders/bias_gelu.comp", [
    ("// floats starting at Y[first], one thread each, on a 2D grid (x: up to\n"
     "// 65535 workgroups of 256, y: further slices) so counts above 16M fit:\n",
     "// floats starting at Y[first], one thread each, on a 2D grid (x: up to\n"
     "// 65535 workgroups, y: further slices) so counts above 16M fit. Threads\n"
     "// per workgroup: specialization constant 0 (Tuning::element_threads,\n"
     "// ARCHITECTURE 5.3.11; 256 unless tuned):\n"),
    ("layout(local_size_x = 256) in;\n", "layout(local_size_x_id = 0) in;\n"),
    ("const uint kThreads = 256u;\n", "const uint kThreads = gl_WorkGroupSize.x;\n"),
])
print("ok")
