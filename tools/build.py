"""Thin Python wrapper around build.zig + single-file HTML inlining.

All C++, WASM, and SPIR-V compilation is owned by build.zig (incremental,
cached, parallel via `zig build`). This script exists for:
  1. Pytest fixtures (build_kernels, build_core, build_native, build_web,
     build_vulkan, build_probe) with ZigNotFoundError / GlslangNotFoundError.
  2. Single-file HTML bundling (probe.html, engine_demo.html) with inlined JS,
     CSS, and base64 WASM so pages open directly from file://.

Usage: python tools/build.py {kernels,probe,core,native,vulkan,vulkan-win,web} [--out DIR]
"""

import argparse
import base64
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "dist"
DEFAULT_VK_INC = REPO / ".zig-cache" / "vk_inc"
DEFAULT_ZIG = Path.home() / ".local/opt/zig-x86_64-linux-0.17.1/zig"
DEFAULT_GLSLANG = Path.home() / ".local/opt/glslang-16.7.0/bin/glslangValidator"
PROBE_DIR = REPO / "probe"
PROBE_PAGE = "index.html"
PROBE_OUTPUT = "probe.html"
WEB_DIR = REPO / "web"

# In-process session cache so pytest modules share one Zig build per (step, arch)
# while still getting distinct output paths (isolated ctypes/dlopen globals).
_SESSION_BUILDS: dict[tuple[str, str | None], dict[str, Path]] = {}


def clear_session_cache() -> None:
    """Clears the in-process build memoization cache."""
    _SESSION_BUILDS.clear()


def _materialize_cached(
    cached: dict[str, Path], out_dir: Path
) -> dict[str, Path] | None:
    """Links (or copies) cached outputs into out_dir; None if any file vanished."""
    if not cached or not all(p.is_file() for p in cached.values()):
        return None
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    for key, src in cached.items():
        dst = out_dir / src.name
        if dst.resolve() == src.resolve():
            result[key] = dst
            continue
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        result[key] = dst
    return result


def _build_cached(
    key: tuple[str, str | None],
    out_dir: Path,
    builder,
) -> dict[str, Path]:
    """Builds once per process for `key` (opt out with ODANA_BUILD_CACHE=0)."""
    use_cache = os.environ.get("ODANA_BUILD_CACHE", "1") != "0"
    if use_cache and key in _SESSION_BUILDS:
        mat = _materialize_cached(_SESSION_BUILDS[key], out_dir)
        if mat is not None:
            return mat
        _SESSION_BUILDS.pop(key, None)
    paths = builder()
    if use_cache:
        _SESSION_BUILDS[key] = {k: p.resolve() for k, p in paths.items()}
    return paths

SCRIPT_TAG = re.compile(
    r'<script(?P<before>[^>]*?)\s+src="(?P<src>[^"]+)"(?P<after>[^>]*)></script>'
)
STYLE_TAG = re.compile(r'<link rel="stylesheet" href="(?P<href>[^"]+)">')
SCRIPT_END = "</script"


class ZigNotFoundError(RuntimeError):
    """The Zig compiler is not where $ZIG or the default path says."""


class GlslangNotFoundError(RuntimeError):
    """glslangValidator is not where $GLSLANG or the default path says."""


def find_zig() -> Path:
    """Returns the Zig executable: $ZIG if set, else DEFAULT_ZIG."""
    zig = Path(os.environ.get("ZIG", DEFAULT_ZIG))
    if not (zig.is_file() and os.access(zig, os.X_OK)):
        raise ZigNotFoundError(f"no executable Zig at {zig} (set ZIG to override)")
    return zig


def find_glslang() -> Path:
    """Returns glslangValidator: $GLSLANG if set, else DEFAULT_GLSLANG."""
    exe = Path(os.environ.get("GLSLANG", DEFAULT_GLSLANG))
    if not (exe.is_file() and os.access(exe, os.X_OK)):
        raise GlslangNotFoundError(
            f"no executable glslangValidator at {exe} (set GLSLANG to override)"
        )
    return exe


def _ensure_vk_inc(out_dir: Path) -> Path:
    """Creates an isolated include dir exposing only vulkan/ and vk_video/."""
    vk_inc = out_dir / "vk_inc"
    vk_inc.mkdir(parents=True, exist_ok=True)
    for sub in ("vulkan", "vk_video"):
        link = vk_inc / sub
        if link.is_symlink() and not link.exists():
            link.unlink()
        if not link.exists() and Path(f"/usr/include/{sub}").exists():
            link.symlink_to(f"/usr/include/{sub}")
    return vk_inc


def _arch_args(arch: str | None) -> list[str]:
    """-Dlinux-arch for a Linux build for another CPU (None: this machine's
    default, x86_64)."""
    return [f"-Dlinux-arch={arch}"] if arch else []


def _zig_build(step: str, out_dir: Path, extra: list[str] | None = None) -> None:
    """Invokes `zig build <step> --prefix <out_dir>` from the repo root."""
    zig = find_zig()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(zig), "build", step, "--prefix", str(out_dir), *(extra or [])]
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"zig build {step} failed:\n{res.stderr}\n{res.stdout}")


def build_kernels(out_dir: Path = DEFAULT_OUT) -> dict[str, Path]:
    out = Path(out_dir)

    def _run() -> dict[str, Path]:
        _zig_build("kernels", out)
        return {"simd": out / "q4_simd.wasm", "relaxed": out / "q4_relaxed.wasm"}

    return _build_cached(("kernels", None), out, _run)


def build_core(out_dir: Path = DEFAULT_OUT) -> dict[str, Path]:
    out = Path(out_dir)

    def _run() -> dict[str, Path]:
        _zig_build("core", out)
        return {"wasm": out / "odana_core.wasm", "native": out / "libodana_core.so"}

    return _build_cached(("core", None), out, _run)


def build_native(
    out_dir: Path = DEFAULT_OUT, arch: str | None = None
) -> dict[str, Path]:
    """Linux CPU engine; `arch` (e.g. "aarch64") cross-compiles."""
    out = Path(out_dir)

    def _run() -> dict[str, Path]:
        _zig_build("native", out, _arch_args(arch))
        return {
            "lib": out / "libodana.so",
            "cli": out / "odana",
            "server": out / "odana_server",
        }

    return _build_cached(("native", arch), out, _run)


def build_vulkan(
    out_dir: Path = DEFAULT_OUT, arch: str | None = None
) -> dict[str, Path]:
    """Linux Vulkan engine; `arch` (e.g. "aarch64") cross-compiles."""
    out = Path(out_dir)

    def _run() -> dict[str, Path]:
        glslang = find_glslang()
        vk_inc = _ensure_vk_inc(DEFAULT_VK_INC.parent)
        _zig_build(
            "vulkan",
            out,
            [f"-Dglslang={glslang}", f"-Dvk-inc={vk_inc}", *_arch_args(arch)],
        )
        return {
            "lib": out / "libodana_vk.so",
            "cli": out / "odana_vk",
            "kernel_check": out / "odana_kernel_check",
            "eval": out / "odana_eval",
        }

    return _build_cached(("vulkan", arch), out, _run)


def build_vulkan_win(out_dir: Path = DEFAULT_OUT) -> dict[str, Path]:
    out = Path(out_dir)

    def _run() -> dict[str, Path]:
        glslang = find_glslang()
        vk_inc = _ensure_vk_inc(DEFAULT_VK_INC.parent)
        _zig_build("vulkan-win", out, [f"-Dglslang={glslang}", f"-Dvk-inc={vk_inc}"])
        return {
            "cli": out / "odana_vk.exe",
            "server": out / "odana_server.exe",
            "kernel_check": out / "odana_kernel_check.exe",
            "eval": out / "odana_eval.exe",
        }

    return _build_cached(("vulkan-win", None), out, _run)


def inline_text(path: Path) -> str:
    """Returns a file's text for an inline tag, or base64 for a .wasm file."""
    if path.suffix == ".wasm":
        return base64.b64encode(path.read_bytes()).decode("ascii")
    text = path.read_text(encoding="utf-8")
    if SCRIPT_END in text.lower():
        raise ValueError(f"{path.name} contains '{SCRIPT_END}' and cannot be inlined")
    return text


def inline_page(html: str, source_dir: Path, wasm_dir: Path) -> str:
    """Replaces script/stylesheet references with their contents."""

    def script(match: re.Match) -> str:
        src = match["src"]
        folder = wasm_dir if src.endswith(".wasm") else source_dir
        text = inline_text(folder / src)
        return f"<script{match['before']}{match['after']}>\n{text}\n</script>"

    def style(match: re.Match) -> str:
        return f"<style>\n{inline_text(source_dir / match['href'])}\n</style>"

    return STYLE_TAG.sub(style, SCRIPT_TAG.sub(script, html))


def build_web(out_dir: Path = DEFAULT_OUT) -> dict[str, Path]:
    out = Path(out_dir)

    def _run() -> dict[str, Path]:
        _zig_build("web", out)
        demo = out / "engine_demo.html"
        html = (WEB_DIR / "demo.html").read_text(encoding="utf-8")
        demo.write_text(inline_page(html, WEB_DIR, out), encoding="utf-8")
        return {"wasm": out / "odana_engine.wasm", "demo": demo}

    return _build_cached(("web", None), out, _run)


def build_probe(out_dir: Path = DEFAULT_OUT) -> Path:
    out = Path(out_dir)
    build_kernels(out)
    html = (PROBE_DIR / PROBE_PAGE).read_text(encoding="utf-8")
    output = out / PROBE_OUTPUT
    output.write_text(inline_page(html, PROBE_DIR, out), encoding="utf-8")
    return output


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Build Od Ana outputs via build.zig.")
    parser.add_argument(
        "target",
        choices=["kernels", "probe", "core", "native", "vulkan", "vulkan-win", "web"],
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--arch", choices=["x86_64", "aarch64"], default=None)
    args = parser.parse_args(argv)
    try:
        if args.target == "probe":
            print(build_probe(args.out))
            return 0
        if args.target == "native":
            paths = build_native(args.out, arch=args.arch)
        elif args.target == "vulkan":
            paths = build_vulkan(args.out, arch=args.arch)
        else:
            builders = {
                "kernels": build_kernels,
                "core": build_core,
                "vulkan-win": build_vulkan_win,
                "web": build_web,
            }
            paths = builders[args.target](args.out)
        for path in paths.values():
            print(path)
    except (ZigNotFoundError, GlslangNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
