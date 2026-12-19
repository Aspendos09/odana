"""Wires vk_device_profile.h into VkBackend (ARCHITECTURE 5.3.11):
DeviceFacts + Tuning members, ODANA_VK_TUNE, PickSubgroup in
CreateComputePipeline, per-pipeline minimum subgroup sizes, tuning_.wave in
place of the RDNA constant kMmqSubgroupSize."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch(rel: str, pairs: list[tuple[str, str]], regex: bool = False) -> None:
    p = ROOT / rel
    s = p.read_text()
    for old, new in pairs:
        if regex:
            s, n = re.subn(old, new, s)
            assert n > 0, (rel, old)
        else:
            assert s.count(old) == 1, (rel, old[:70], s.count(old))
            s = s.replace(old, new)
    p.write_text(s)


patch("native/vulkan/vk_backend.h", [
    ('#include "vulkan/vk_fns.h"\n',
     '#include "vulkan/vk_device_profile.h"\n#include "vulkan/vk_fns.h"\n'),
    ("  [[nodiscard]] const std::string& device_name() const { return device_name_; }\n",
     "  [[nodiscard]] const std::string& device_name() const { return device_name_; }\n"
     "  /// One line: GPU family, subgroup sizes, features and the tuning in use\n"
     "  /// (ARCHITECTURE 5.3.11).\n"
     "  [[nodiscard]] std::string device_profile() const {\n"
     "    return DescribeProfile(facts_, tuning_);\n"
     "  }\n"),
    ("""  /// Builds a compute pipeline; `name` labels its statistics. A non-zero
  /// `subgroup_size` is required of the driver when the device allows it
  /// (VK_EXT_subgroup_size_control), else ignored.
  [[nodiscard]] std::optional<VkPipelineObj> CreateComputePipeline(
      const char* name, std::span<const uint32_t> spv, uint32_t binding_count,
      uint32_t push_bytes, uint32_t subgroup_size = 0);
  /// Subgroup size asked for the MMQ GEMM (kMmqSubgroupSize, or the
  /// ODANA_VK_MMQ_SUBGROUP override for tuning; 0 = the driver's choice).
  uint32_t MmqSubgroupSize() const;""",
     """  /// Builds a compute pipeline; `name` labels its statistics.
  /// `subgroup_size` (lanes, 0 = no preference) is the size the kernel is
  /// tuned for; `min_subgroup` the smallest size it is correct with (e.g. its
  /// subgroupClustered* cluster). PickSubgroup decides what to require; when
  /// no size the device offers is correct, no pipeline is built (nullopt,
  /// with a message), so the caller falls back or fails instead of running a
  /// wrong kernel (ARCHITECTURE 5.3.11).
  [[nodiscard]] std::optional<VkPipelineObj> CreateComputePipeline(
      const char* name, std::span<const uint32_t> spv, uint32_t binding_count,
      uint32_t push_bytes, uint32_t subgroup_size = 0,
      uint32_t min_subgroup = 1);
  /// Subgroup size asked for by the kernels tuned for wave32 on RDNA2:
  /// tuning_.wave (TuningFor the device, ODANA_VK_TUNE / ODANA_VK_MMQ_SUBGROUP
  /// overrides; 0 = the driver's choice).
  uint32_t MmqSubgroupSize() const;
  /// Fills facts_ and tuning_ from the chosen device and the environment;
  /// false (tune_error_ set) for a malformed ODANA_VK_TUNE.
  bool ReadDeviceProfile(bool is_cpu_dev);"""),
    ("  uint32_t max_subgroup_size_ = 0;\n",
     "  uint32_t max_subgroup_size_ = 0;\n"
     "  // Device profile and tuning (ARCHITECTURE 5.3.11): set in CreateDevice.\n"
     "  DeviceFacts facts_{};\n"
     "  Tuning tuning_{};\n"
     "  std::string tune_error_;  // malformed ODANA_VK_TUNE\n"),
])

patch("native/vulkan/vk_backend.cpp", [
    ("      is_cpu_dev = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);\n",
     "      is_cpu_dev = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);\n"
     "      facts_.vendor_id = props.vendorID;\n"
     "      facts_.device_id = props.deviceID;\n"),
    ("  dci.enabledExtensionCount = dev_ext_count;\n",
     "  if (!ReadDeviceProfile(is_cpu_dev)) return false;\n"
     "  dci.enabledExtensionCount = dev_ext_count;\n"),
    ("""  if (!CreateDevice()) return "no Vulkan 1.1+ compute device available";
  if (!CreatePipelines()) return "failed to create Vulkan compute pipelines";
""",
     """  if (!CreateDevice()) {
    return tune_error_.empty() ? "no Vulkan 1.1+ compute device available"
                               : tune_error_;
  }
  if (!CreatePipelines()) return "failed to create Vulkan compute pipelines";
  // CreatePipelines turns a feature group off when one of its kernels cannot
  // be built on this device; the profile reports what is really in use.
  facts_.fp16 = has_fp16_;
  facts_.int_dot = has_int_dot_;
"""),
])

# ReadDeviceProfile definition, before Init.
patch("native/vulkan/vk_backend.cpp", [
    ("std::string VkBackend::Init(const gguf::File& file, Bytes tensor_data,\n",
     """bool VkBackend::ReadDeviceProfile(bool is_cpu_dev) {
  facts_.is_cpu = is_cpu_dev;
  facts_.subgroup_size = subgroup_size_;
  facts_.size_control = max_subgroup_size_ != 0;
  facts_.min_subgroup = facts_.size_control ? min_subgroup_size_ : subgroup_size_;
  facts_.max_subgroup = facts_.size_control ? max_subgroup_size_ : subgroup_size_;
  facts_.fp16 = has_fp16_;
  facts_.int_dot = has_int_dot_;
  tuning_ = TuningFor(facts_);
  // Older name of the "wave" tunable, kept so existing scripts still work.
  if (const char* env = std::getenv("ODANA_VK_MMQ_SUBGROUP")) {
    tuning_.wave = uint32_t(std::atoi(env));
  }
  const char* tune = std::getenv("ODANA_VK_TUNE");
  if (!ApplyTuneOverrides(tune, &tuning_)) {
    tune_error_ = std::string("ODANA_VK_TUNE: unknown key or bad value in \\"") +
                  tune + "\\" (keys: wave)";
    return false;
  }
  return true;
}

std::string VkBackend::Init(const gguf::File& file, Bytes tensor_data,
"""),
])

patch("native/vulkan/vk_ops.cpp", [
    ("""uint32_t VkBackend::MmqSubgroupSize() const {
  // ODANA_VK_MMQ_SUBGROUP overrides for tuning (0 = driver's choice).
  const char* env = std::getenv("ODANA_VK_MMQ_SUBGROUP");
  return env ? uint32_t(std::atoi(env)) : kMmqSubgroupSize;
}""",
     """uint32_t VkBackend::MmqSubgroupSize() const { return tuning_.wave; }"""),
])

patch("native/vulkan/vk_internal.h", [
    (re.escape("constexpr uint32_t kMmqSubgroupSize = 32;"),
     "// Smallest subgroup (lanes) the kernels with subgroupClustered*(x, 8)\n"
     "// reductions are correct with (ARCHITECTURE 5.3.11).\n"
     "constexpr uint32_t kClusterSubgroup = 8;"),
], regex=True)

# vk_pipelines.cpp
p = ROOT / "native/vulkan/vk_pipelines.cpp"
s = p.read_text()
old_sg = """  VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT sg_size{};
  sg_size.sType =
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
  if (subgroup_size != 0 && min_subgroup_size_ <= subgroup_size &&
      subgroup_size <= max_subgroup_size_) {
    sg_size.requiredSubgroupSize = subgroup_size;
    cpci.stage.pNext = &sg_size;
  }"""
new_sg = """  VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT sg_size{};
  sg_size.sType =
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
  if (choice.require != 0) {
    sg_size.requiredSubgroupSize = choice.require;
    cpci.stage.pNext = &sg_size;
  }"""
assert s.count(old_sg) == 1
s = s.replace(old_sg, new_sg)
old_head = """    uint32_t push_bytes, uint32_t subgroup_size) {
  VkShaderModuleCreateInfo smci{};"""
new_head = """    uint32_t push_bytes, uint32_t subgroup_size, uint32_t min_subgroup) {
  const SubgroupChoice choice = PickSubgroup(subgroup_size, min_subgroup, facts_);
  if (!choice.ok) {
    std::fprintf(stderr,
                 "[vulkan] %s needs subgroups of >= %u lanes; device has "
                 "%u (range %u-%u): not built\\n",
                 name, min_subgroup, facts_.subgroup_size, facts_.min_subgroup,
                 facts_.max_subgroup);
    return std::nullopt;
  }
  VkShaderModuleCreateInfo smci{};"""
assert s.count(old_head) == 1
s = s.replace(old_head, new_head)
s = s.replace("""    uint32_t subgroup_size = 0;  // 0: driver's choice
  };""", """    uint32_t subgroup_size = 0;  // preferred lanes, 0: driver's choice
    uint32_t min_subgroup = 1;   // smallest correct lanes (kClusterSubgroup)
  };""")
n_calls = s.count("s.subgroup_size);")
s = s.replace("s.subgroup_size);", "s.subgroup_size, s.min_subgroup);")
assert n_calls >= 5, n_calls
# Tuned wave instead of the RDNA constant.
s = s.replace("MmqSubgroupSize()", "wave")
s = s.replace("kMmqSubgroupSize", "wave")
for fn in ("bool VkBackend::CreatePipelines() {\n", "bool VkBackend::CreateMoeDecPipelines() {\n"):
    assert s.count(fn) == 1, fn
    s = s.replace(fn, fn + "  const uint32_t wave = MmqSubgroupSize();  // tuned (ARCHITECTURE 5.3.11)\n")
# Kernels with subgroupClustered*(x, <= 8): the 7th Spec field.
clustered = [
    "clip_qkv", "clip_qkv_kv16", "clip_qkv_kv8", "head_norm_rope_kv8",
    "attention_dec_kv8", "attention_dec_kv8_d256", "rel_attention_dec_kv8",
    "full_attention_f16", "full_attention_f16_d64", "attention_fa_f16",
    "attention_fa_f16_d256", "attention_fa_kv8", "attention_fa_kv8_d256",
    "attention_dec_f16", "attention_dec_f16_d256", "rel_attention_fa_f16",
    "rel_attention_fa_kv8", "rel_attention_dec",
]
for name in clustered:
    pat = re.compile(r'(\{"' + re.escape(name) + r'",[^{}]*?, wave)\}')
    s, n = pat.subn(r"\1, kClusterSubgroup}", s)
    assert n == 1, (name, n)
# moe_dec.comp: clusters of 8 (or 4) lanes.
old_dec = """    auto gate = CreateComputePipeline("moe_gate_up_dp4a", d.gate_up, 7,
                                      sizeof(MoePC), wave);
    auto down = CreateComputePipeline("moe_down_dp4a", d.down, 7,
                                      sizeof(MoePC), wave);"""
assert s.count(old_dec) == 1
s = s.replace(old_dec, """    auto gate = CreateComputePipeline("moe_gate_up_dp4a", d.gate_up, 7,
                                      sizeof(MoePC), wave, kClusterSubgroup);
    auto down = CreateComputePipeline("moe_down_dp4a", d.down, 7,
                                      sizeof(MoePC), wave, kClusterSubgroup);""")
s = s.replace("    // 32-lane subgroups: the row clusters of moe_dec.comp assume wave32.\n",
              "    // Tuned for wave32; correct from 8 lanes (row clusters of 8 or 4).\n")
p.write_text(s)
print("ok")
