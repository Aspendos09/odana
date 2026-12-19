"""odana_kernel_check --device-profile: prints VkBackend::device_profile()
after Init and exits (ARCHITECTURE 5.3.11)."""

from pathlib import Path

p = Path(__file__).resolve().parents[1] / "native/kernel_check.cpp"
s = p.read_text()


def rep(old: str, new: str) -> None:
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)


rep("// --two-backends (Vulkan):",
    "// --device-profile (Vulkan): after Init, prints \"profile: <family, subgroup\n"
    "// sizes, features, tuning>\" (VkBackend::device_profile, ARCHITECTURE\n"
    "// 5.3.11) and exits; X.bin, N and Y.bin are not used. ODANA_VK_TUNE applies.\n"
    "// --two-backends (Vulkan):")
rep("  bool use_vulkan = false, fast = false, profile = false, two = false;\n",
    "  bool use_vulkan = false, fast = false, profile = false, two = false;\n"
    "  bool device_profile = false;\n")
rep("    two = two || std::strcmp(argv[i], \"--two-backends\") == 0;\n",
    "    two = two || std::strcmp(argv[i], \"--two-backends\") == 0;\n"
    "    device_profile =\n"
    "        device_profile || std::strcmp(argv[i], \"--device-profile\") == 0;\n")
rep("  const int64_t cols = InputCols(op, file);\n  if (cols == 0) return Fail(\"missing weight tensor\");\n",
    "  const Bytes tensor_data{bytes.data + file.data_offset,\n"
    "                          bytes.size - file.data_offset};\n"
    "  if (device_profile) {\n"
    "#ifdef ODANA_WITH_VULKAN\n"
    "    static odana::vulkan::VkBackend vk;  // large: keep it off the stack\n"
    "    if (std::string err = vk.Init(file, tensor_data, fast); !err.empty()) {\n"
    "      return Fail(\"Vulkan: \" + err);\n"
    "    }\n"
    "    std::printf(\"profile: %s\\nok on %s\\n\", vk.device_profile().c_str(),\n"
    "                vk.device_name().c_str());\n"
    "    return 0;\n"
    "#else\n"
    "    return Fail(\"built without Vulkan\");\n"
    "#endif\n"
    "  }\n"
    "  const int64_t cols = InputCols(op, file);\n  if (cols == 0) return Fail(\"missing weight tensor\");\n")
rep("""  const Bytes tensor_data{bytes.data + file.data_offset,
                          bytes.size - file.data_offset};
  std::vector<float> y;""", "  std::vector<float> y;")
p.write_text(s)
print("ok")
