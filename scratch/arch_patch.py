"""-Dlinux-arch for the Linux native and Vulkan builds (ARCHITECTURE 5.3.11)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch(rel: str, pairs: list[tuple[str, str]]) -> None:
    p = ROOT / rel
    s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (rel, old[:70], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)


patch("build.zig", [
    ("//   zig build native       -> libodana.so, odana (Linux x86_64 CPU)\n",
     "//   zig build native       -> libodana.so, odana (Linux CPU; x86_64 unless\n"
     "//                             -Dlinux-arch=aarch64, e.g. Raspberry Pi 5)\n"),
    ("//   zig build vulkan       -> libodana_vk.so, odana_vk (Linux x86_64 + Vulkan)\n",
     "//   zig build vulkan       -> libodana_vk.so, odana_vk (Linux + Vulkan; same\n"
     "//                             -Dlinux-arch)\n"),
    ("//   -Dvk-inc=/path/to/vulkan/headers      (default: /usr/include)\n",
     "//   -Dvk-inc=/path/to/vulkan/headers      (default: /usr/include)\n"
     "//   -Dlinux-arch=x86_64|aarch64           (default: x86_64; Linux targets only)\n"),
    ("""pub fn build(b: *std.Build) void {
    const linux_target = b.resolveTargetQuery(.{
        .cpu_arch = .x86_64,""",
     """pub fn build(b: *std.Build) void {
    // CPU architecture of the Linux builds (the C++ has no ISA intrinsics, so
    // any Zig target works; aarch64 is the Raspberry Pi 5, ARCHITECTURE 1.4).
    const linux_arch = b.option(
        std.Target.Cpu.Arch,
        "linux-arch",
        "CPU architecture of the Linux native/vulkan builds (default x86_64)",
    ) orelse .x86_64;
    const linux_target = b.resolveTargetQuery(.{
        .cpu_arch = linux_arch,"""),
])

patch("tools/build.py", [
    ('''def _zig_build(step: str, out_dir: Path, extra: list[str] | None = None) -> None:''',
     '''def _arch_args(arch: str | None) -> list[str]:
    """-Dlinux-arch for a Linux build for another CPU (None: this machine's
    default, x86_64)."""
    return [f"-Dlinux-arch={arch}"] if arch else []


def _zig_build(step: str, out_dir: Path, extra: list[str] | None = None) -> None:'''),
    ('''def build_native(out_dir: Path = DEFAULT_OUT) -> dict[str, Path]:
    out = Path(out_dir)
    _zig_build("native", out)''',
     '''def build_native(out_dir: Path = DEFAULT_OUT, arch: str | None = None) -> dict[str, Path]:
    """Linux CPU engine; `arch` (e.g. "aarch64") cross-compiles."""
    out = Path(out_dir)
    _zig_build("native", out, _arch_args(arch))'''),
    ('''def build_vulkan(out_dir: Path = DEFAULT_OUT) -> dict[str, Path]:
    out = Path(out_dir)
    glslang = find_glslang()
    vk_inc = _ensure_vk_inc(out)
    _zig_build("vulkan", out, [f"-Dglslang={glslang}", f"-Dvk-inc={vk_inc}"])''',
     '''def build_vulkan(out_dir: Path = DEFAULT_OUT, arch: str | None = None) -> dict[str, Path]:
    """Linux Vulkan engine; `arch` (e.g. "aarch64") cross-compiles."""
    out = Path(out_dir)
    glslang = find_glslang()
    vk_inc = _ensure_vk_inc(out)
    _zig_build(
        "vulkan", out, [f"-Dglslang={glslang}", f"-Dvk-inc={vk_inc}", *_arch_args(arch)]
    )'''),
])
print("ok")
