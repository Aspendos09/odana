"""Build and cache hygiene regression tests."""

import os
import re
import time
from pathlib import Path

from tools import build, prune_zig_cache

REPO = Path(__file__).resolve().parent.parent


def test_build_zig_tracks_all_shader_includes():
    zig_src = (REPO / "build.zig").read_text(encoding="utf-8")
    shader_dir = REPO / "native" / "vulkan" / "shaders"
    inc_re = re.compile(r'^\s*#include\s+"([^"]+)"', re.MULTILINE)

    found_includes: set[str] = set()
    for comp in sorted(shader_dir.glob("*.comp")):
        for inc in inc_re.findall(comp.read_text(encoding="utf-8")):
            found_includes.add(inc)
    assert "quant_decode.glsl" in found_includes
    assert "kv_turbo.glsl" in found_includes

    for inc in sorted(found_includes):
        assert f"native/vulkan/shaders/{inc}" in zig_src, (
            f"build.zig does not track shared GLSL include {inc}"
        )


def test_prune_zig_cache_preserves_fresh_manifests(tmp_path):
    o_dir = tmp_path / "o"
    h_dir = tmp_path / "h"
    o_dir.mkdir()
    h_dir.mkdir()

    old_o = o_dir / "old_entry"
    old_o.mkdir()
    old_file = old_o / "vk_shaders.h"
    old_file.write_text("stale")
    old_mtime = time.time() - 7200
    os.utime(old_file, (old_mtime, old_mtime))
    os.utime(old_o, (old_mtime, old_mtime))

    fresh_h = h_dir / "fresh_manifest"
    fresh_h.write_text("active build")
    old_h = h_dir / "old_manifest"
    old_h.write_text("stale build")
    os.utime(old_h, (old_mtime, old_mtime))

    rc = prune_zig_cache.prune_cache(
        cache_dir=tmp_path,
        max_gb=0.0,
        max_age_days=0.0,
        min_age_seconds=600.0,
        cooldown_seconds=0.0,
        force=True,
    )
    assert rc == 0
    assert not old_o.exists()
    assert not old_h.exists()
    assert h_dir.is_dir()
    assert fresh_h.exists()


def test_ensure_vk_inc_repairs_dangling_symlink(tmp_path):
    vk_inc = tmp_path / "vk_inc"
    vk_inc.mkdir()
    dangling = vk_inc / "vulkan"
    dangling.symlink_to(tmp_path / "nonexistent_target")
    assert dangling.is_symlink() and not dangling.exists()

    out = build._ensure_vk_inc(tmp_path)
    assert out == vk_inc
    if Path("/usr/include/vulkan").exists():
        assert dangling.exists()
    else:
        assert not dangling.is_symlink()


def test_build_vulkan_uses_canonical_vk_inc_path(tmp_path, monkeypatch):
    build.clear_session_cache()
    seen_vk_incs: list[str] = []

    def fake_zig(step, out_dir, extra=None):
        assert step == "vulkan"
        for arg in extra or []:
            if arg.startswith("-Dvk-inc="):
                seen_vk_incs.append(arg.split("=", 1)[1])
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("libodana_vk.so", "odana_vk", "odana_kernel_check", "odana_eval"):
            (out_dir / name).write_bytes(b"ok")

    monkeypatch.setattr(build, "find_glslang", lambda: Path("/bin/true"))
    monkeypatch.setattr(build, "_zig_build", fake_zig)
    monkeypatch.setenv("ODANA_BUILD_CACHE", "0")
    build.build_vulkan(tmp_path / "m1")
    build.build_vulkan(tmp_path / "m2")
    assert len(seen_vk_incs) == 2
    assert seen_vk_incs[0] == seen_vk_incs[1] == str(build.DEFAULT_VK_INC)


def test_session_build_cache_reuses_outputs_across_dirs(tmp_path, monkeypatch):
    build.clear_session_cache()
    calls = 0

    def fake_zig(step, out_dir, extra=None):
        nonlocal calls
        calls += 1
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("libodana.so", "odana", "odana_server"):
            (out_dir / name).write_bytes(f"bin-{calls}".encode())

    monkeypatch.setattr(build, "_zig_build", fake_zig)
    monkeypatch.delenv("ODANA_BUILD_CACHE", raising=False)
    first = build.build_native(tmp_path / "a")
    second = build.build_native(tmp_path / "b")
    assert calls == 1
    assert first["lib"] != second["lib"]
    assert second["lib"].read_bytes() == b"bin-1"
    build.clear_session_cache()


def test_no_raw_ownership_or_const_cast_outside_whitelist():
    """Enforces the tightened No-Raw-Pointer rule (CLAUDE.md, ARCHITECTURE 17.5)."""
    whitelist_prefixes = (
        "core/base/heap.cpp",
        "core/gguf/gguf_c_api.cpp",
        "core/wasm/",
        "native/c_api.cpp",
        "native/cpu/cpu_kernels_",
        "native/cpu/cpu_gemm_arm64.",
        "native/cpu/cpu_fast_backend.cpp",  # isolated AlignedDeleter / posix_memalign seam
        "native/vulkan/",
        "native/server/http.cpp",
        "native/third_party/",
    )
    banned = re.compile(
        r"\b(new\s+\w|delete\s|delete\[\]|malloc\(|calloc\(|realloc\(|free\(|posix_memalign|const_cast)\b"
    )
    violations: list[str] = []
    for root in ("core", "native"):
        for path in sorted((REPO / root).rglob("*")):
            if path.suffix not in (".h", ".cpp"):
                continue
            rel = path.relative_to(REPO).as_posix()
            if any(rel.startswith(prefix) for prefix in whitelist_prefixes):
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("//", 1)[0]
                if "= delete" in code or "new (" in code or "std::nothrow" in code:
                    continue
                if "delete" in code and any(
                    tok in code for tok in ('"delete"', '"delete_file"')
                ):
                    continue
                if banned.search(code):
                    violations.append(f"{rel}:{lineno}: {line.strip()}")
    assert not violations, "Disallowed raw memory/cast usage:\n" + "\n".join(violations)
