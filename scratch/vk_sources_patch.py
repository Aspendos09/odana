"""build.zig: one vk_backend_sources list instead of eight copies, plus
native/vulkan/vk_device_profile.cpp (ARCHITECTURE 5.3.11)."""

import re
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "build.zig"
s = p.read_text()
files = [
    "native/vulkan/vk_backend.cpp",
    "native/vulkan/vk_pipelines.cpp",
    "native/vulkan/vk_ops.cpp",
    "native/vulkan/vk_vision_ops.cpp",
    "native/vulkan/vk_roofline.cpp",
]
quoted = r",\s*".join(re.escape(f'"{f}"') for f in files)
# The five backend files, optionally followed by one program file.
pattern = re.compile(
    r"addCSourceFiles\(\.\{ \.files = &\.\{\s*" + quoted
    + r'(?:,\s*("native/[a-z_]+\.cpp"))?\s*\}, \.flags = ([a-z_]+) \}\);'
)


def repl(m: re.Match) -> str:
    out = f"addCSourceFiles(.{{ .files = vk_backend_sources, .flags = {m.group(2)} }});"
    if m.group(1):
        out += f"\n    {_owner(m)}.addCSourceFiles(.{{ .files = &.{{{m.group(1)}}}, .flags = {m.group(2)} }});"
    return out


def _owner(m: re.Match) -> str:
    line_start = s.rfind("\n", 0, m.start()) + 1
    return s[line_start:m.start()].strip().rstrip(".")


new, count = pattern.subn(repl, s)
assert count == 8, count
decl = """// Vulkan backend translation units, shared by every Vulkan target
// (ARCHITECTURE 5.3, 5.3.11).
const vk_backend_sources: []const []const u8 = &.{
""" + "".join(f'    "{f}",\n' for f in files + ["native/vulkan/vk_device_profile.cpp"]) + "};\n\n"
anchor = "pub fn build("
assert new.count(anchor) == 1
new = new.replace(anchor, decl + anchor)
p.write_text(new)
print("patched", count)
