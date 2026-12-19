"""One-off edit: odana_eval build targets (Linux Vulkan + Windows) and build.py."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def edit(rel: str, pairs: list[tuple[str, str]]) -> None:
    path = ROOT / rel
    text = path.read_text()
    for old, new in pairs:
        assert text.count(old) == 1, (rel, old)
        text = text.replace(old, new)
    path.write_text(text)


linux = '''    installFlat(b, vulkan_step, vk_check, "odana_kernel_check");
'''
linux_new = linux + '''
    // Whole-model logits for tests (ARCHITECTURE 5.3.8 step 4).
    const vk_eval_mod = b.createModule(.{
        .target = linux_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    vk_eval_mod.addIncludePath(b.path("core"));
    vk_eval_mod.addIncludePath(b.path("native"));
    vk_eval_mod.addIncludePath(shader_dir);
    if (vk_inc_opt) |inc| vk_eval_mod.addIncludePath(.{ .cwd_relative = inc });
    vk_eval_mod.addCSourceFiles(.{ .files = core_sources, .flags = native_vk_flags });
    vk_eval_mod.addCSourceFiles(.{ .files = engine_sources, .flags = native_vk_flags });
    vk_eval_mod.addCSourceFiles(.{ .files = &.{ "native/vulkan/vk_backend.cpp", "native/eval.cpp" }, .flags = native_vk_flags });
    vk_eval_mod.linkSystemLibrary("dl", .{});
    const vk_eval = b.addExecutable(.{
        .name = "odana_eval",
        .root_module = vk_eval_mod,
    });
    installFlat(b, vulkan_step, vk_eval, "odana_eval");
'''
win = '''    installFlat(b, vulkan_win_step, win_check, "odana_kernel_check.exe");
'''
win_new = win + '''
    const win_eval_mod = b.createModule(.{
        .target = win_target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .link_libcpp = true,
    });
    win_eval_mod.addIncludePath(b.path("core"));
    win_eval_mod.addIncludePath(b.path("native"));
    win_eval_mod.addIncludePath(shader_dir);
    if (vk_inc_opt) |inc| win_eval_mod.addIncludePath(.{ .cwd_relative = inc });
    win_eval_mod.addCSourceFiles(.{ .files = core_sources, .flags = win_vk_flags });
    win_eval_mod.addCSourceFiles(.{ .files = engine_sources, .flags = win_vk_flags });
    win_eval_mod.addCSourceFiles(.{ .files = &.{ "native/vulkan/vk_backend.cpp", "native/eval.cpp" }, .flags = win_vk_flags });
    const win_eval = b.addExecutable(.{
        .name = "odana_eval",
        .root_module = win_eval_mod,
    });
    win_eval.win32_manifest = b.path("native/windows/odana.manifest");
    installFlat(b, vulkan_win_step, win_eval, "odana_eval.exe");
'''
edit("build.zig", [(linux, linux_new), (win, win_new)])
edit(
    "tools/build.py",
    [
        (
            '        "kernel_check": out / "odana_kernel_check",\n',
            '        "kernel_check": out / "odana_kernel_check",\n        "eval": out / "odana_eval",\n',
        ),
        (
            '        "kernel_check": out / "odana_kernel_check.exe",\n',
            '        "kernel_check": out / "odana_kernel_check.exe",\n        "eval": out / "odana_eval.exe",\n',
        ),
    ],
)
print("ok")
