"""Builds Od Ana's WebAssembly outputs with Zig (zig c++) and packs the probe page.

What it builds today:
  kernels  -> <out>/q4_simd.wasm and <out>/q4_relaxed.wasm from kernels/q4.cpp
              (wasm32-freestanding, SIMD128; the second adds relaxed SIMD and
              defines ODANA_RELAXED_SIMD). Default <out> is dist/.
  probe    -> the kernels plus <out>/probe.html: probe/index.html with every
              <link rel="stylesheet" href=...> and <script src=...> inlined
              (.wasm files as base64), so the page opens from file:// alone.
  core     -> <out>/odana_core.wasm and <out>/libodana_core.so from every
              core/**/*.cpp (today: the GGUF reader), the same sources for
              the browser and for native use (tests load the .so via ctypes).
              Compile-time tests (static_assert) run during this build.
Flags and their reasons: docs/ARCHITECTURE.md section 14; the page layout:
section 10.1.

Inputs: the C++ sources and probe/; the compiler at $ZIG, else the pinned
archive under ~/.local/opt. Outputs: files in <out>;
nothing is installed. A missing compiler raises ZigNotFoundError (tests report
it as a skip).

What it leaves to others: testing the outputs (tests/).

Extending: a new WASM output is one entry in a table like KERNEL_VARIANTS plus a
build_<target>() function and a CLI choice; keep compiler flags in the shared
lists so every output is built the same way. A new page file only needs a
<script src> or <link href> tag in probe/index.html.

Usage: python tools/build.py {kernels,probe,core} [--out DIR]
"""

import argparse
import base64
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "dist"
DEFAULT_ZIG = Path.home() / ".local/opt/zig-x86_64-linux-0.17.1/zig"
KERNEL_SOURCE = REPO / "kernels" / "q4.cpp"
CORE_DIR = REPO / "core"
CORE_WASM = "odana_core.wasm"
CORE_NATIVE = "libodana_core.so"
PROBE_DIR = REPO / "probe"
PROBE_PAGE = "index.html"
PROBE_OUTPUT = "probe.html"

# <script ... src="file" ...></script> and <link rel="stylesheet" href="file">,
# exactly as probe/index.html writes them (one tag per line, double quotes).
SCRIPT_TAG = re.compile(
    r'<script(?P<before>[^>]*?)\s+src="(?P<src>[^"]+)"(?P<after>[^>]*)></script>'
)
STYLE_TAG = re.compile(r'<link rel="stylesheet" href="(?P<href>[^"]+)">')
SCRIPT_END = "</script"  # inlined text must not contain it, or the page breaks

# 4 GiB minus one 64 KiB page: exactly 4294967296 overflows in wasm-ld.
WASM_MAX_MEMORY_BYTES = 4294901760

COMMON_FLAGS = [
    "-std=c++20",  # the core is C++20 (concepts, consteval)
    "-fno-exceptions",  # no exceptions, no RTTI
    "-fno-rtti",
    "-Wall",
    "-Wextra",
    "-Werror",  # everything compiles warning-free; keep it that way
]
WASM_FLAGS = [
    "-target",
    "wasm32-freestanding",
    "-O3",
    "-msimd128",
    "-nostdlib",  # no libc in WASM
    "-Wl,--no-entry",  # a library of exports, no main()
    f"-Wl,--max-memory={WASM_MAX_MEMORY_BYTES}",
    *COMMON_FLAGS,
]
# Native shared library for tests (and later the local server); libc allowed.
NATIVE_FLAGS = [
    "-target",
    "x86_64-linux-gnu",
    "-O2",
    "-shared",
    "-fPIC",
    "-fvisibility=hidden",  # only ODANA_EXPORT functions are exported
    *COMMON_FLAGS,
]

# Output name -> extra flags. Keys are the variant names tests use.
KERNEL_VARIANTS = {
    "simd": [],
    "relaxed": ["-mrelaxed-simd", "-DODANA_RELAXED_SIMD"],
}


class ZigNotFoundError(RuntimeError):
    """The Zig compiler is not where $ZIG or the default path says."""


def find_zig() -> Path:
    """Returns the Zig executable: $ZIG if set, else DEFAULT_ZIG.

    Raises ZigNotFoundError naming the path tried, so the message says what to fix.
    """
    zig = Path(os.environ.get("ZIG", DEFAULT_ZIG))
    if not (zig.is_file() and os.access(zig, os.X_OK)):
        raise ZigNotFoundError(f"no executable Zig at {zig} (set ZIG to override)")
    return zig


def compile_cpp(zig: Path, sources: list[Path], output: Path, flags: list[str]) -> None:
    """Compiles and links C++ sources into one output; raises on errors.

    Warnings are errors (-Werror), so the compiler's stderr appears in the
    raised RuntimeError whenever anything is wrong (including failed
    static_assert compile-time tests).
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(zig), "c++", *flags, "-o", str(output), *map(str, sources)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"zig c++ failed for {output.name}:\n{result.stderr}")


def build_kernels(out_dir: Path = DEFAULT_OUT) -> dict[str, Path]:
    """Builds every kernel variant into out_dir.

    Returns {variant: path}, e.g. {"simd": out_dir / "q4_simd.wasm", ...}.
    """
    zig = find_zig()
    outputs = {}
    for variant, flags in KERNEL_VARIANTS.items():
        output = Path(out_dir) / f"q4_{variant}.wasm"
        compile_cpp(zig, [KERNEL_SOURCE], output, [*WASM_FLAGS, *flags])
        outputs[variant] = output
    return outputs


def build_core(out_dir: Path = DEFAULT_OUT) -> dict[str, Path]:
    """Builds core/ for the browser and natively.

    Returns {"wasm": out_dir / odana_core.wasm, "native": out_dir /
    libodana_core.so}. Headers are included relative to core/.
    """
    zig = find_zig()
    sources = sorted(CORE_DIR.rglob("*.cpp"))
    include = ["-I", str(CORE_DIR)]
    outputs = {
        "wasm": Path(out_dir) / CORE_WASM,
        "native": Path(out_dir) / CORE_NATIVE,
    }
    compile_cpp(zig, sources, outputs["wasm"], [*WASM_FLAGS, *include])
    compile_cpp(zig, sources, outputs["native"], [*NATIVE_FLAGS, *include])
    return outputs


NATIVE_DIR = REPO / "native"
NATIVE_EXE_FLAGS = [f for f in NATIVE_FLAGS if f not in ("-shared", "-fPIC")]


def build_native(out_dir: Path = DEFAULT_OUT) -> dict[str, Path]:
    """Builds the minimal native engine (ARCHITECTURE 4.3).

    Returns {"lib": libodana.so (core + native/engine, for tests),
    "cli": odana (command line)}. x86_64-linux, CPU only.
    """
    zig = find_zig()
    engine = sorted(CORE_DIR.rglob("*.cpp")) + sorted(
        (NATIVE_DIR / "engine").glob("*.cpp")
    )
    include = ["-I", str(CORE_DIR), "-I", str(NATIVE_DIR)]
    outputs = {"lib": Path(out_dir) / "libodana.so", "cli": Path(out_dir) / "odana"}
    compile_cpp(zig, engine, outputs["lib"], [*NATIVE_FLAGS, *include])
    compile_cpp(
        zig,
        [*engine, NATIVE_DIR / "cli.cpp"],
        outputs["cli"],
        [*NATIVE_EXE_FLAGS, *include],
    )
    return outputs


WEB_DIR = REPO / "web"


def build_web(out_dir: Path = DEFAULT_OUT) -> dict[str, Path]:
    """Builds the browser engine (ARCHITECTURE 4.4).

    Returns {"wasm": odana_engine.wasm (core + web/wasm), "demo":
    engine_demo.html (web/demo.html with engine.js and the WASM inlined)}.
    """
    zig = find_zig()
    sources = sorted(CORE_DIR.rglob("*.cpp")) + sorted((WEB_DIR / "wasm").glob("*.cpp"))
    outputs = {
        "wasm": Path(out_dir) / "odana_engine.wasm",
        "demo": Path(out_dir) / "engine_demo.html",
    }
    compile_cpp(zig, sources, outputs["wasm"], [*WASM_FLAGS, "-I", str(CORE_DIR)])
    html = (WEB_DIR / "demo.html").read_text(encoding="utf-8")
    outputs["demo"].write_text(
        inline_page(html, WEB_DIR, Path(out_dir)), encoding="utf-8"
    )
    return outputs


def inline_text(path: Path) -> str:
    """Returns a file's text for an inline tag, or base64 for a .wasm file.

    Raises ValueError when the text would end its own <script> tag early.
    """
    if path.suffix == ".wasm":
        return base64.b64encode(path.read_bytes()).decode("ascii")
    text = path.read_text(encoding="utf-8")
    if SCRIPT_END in text.lower():
        raise ValueError(f"{path.name} contains '{SCRIPT_END}' and cannot be inlined")
    return text


def inline_page(html: str, source_dir: Path, wasm_dir: Path) -> str:
    """Replaces script/stylesheet references with their contents.

    Scripts keep their other attributes (type, id): the page reads worker
    sources and WASM bytes from such tags. .wasm files come from wasm_dir (the
    fresh build), everything else from source_dir.
    """

    def script(match: re.Match) -> str:
        src = match["src"]
        folder = wasm_dir if src.endswith(".wasm") else source_dir
        text = inline_text(folder / src)
        return f"<script{match['before']}{match['after']}>\n{text}\n</script>"

    def style(match: re.Match) -> str:
        return f"<style>\n{inline_text(source_dir / match['href'])}\n</style>"

    return STYLE_TAG.sub(style, SCRIPT_TAG.sub(script, html))


def build_probe(out_dir: Path = DEFAULT_OUT) -> Path:
    """Builds the kernels and the one-file measurement page into out_dir.

    Returns the path of probe.html.
    """
    build_kernels(out_dir)
    html = (PROBE_DIR / PROBE_PAGE).read_text(encoding="utf-8")
    output = Path(out_dir) / PROBE_OUTPUT
    output.write_text(inline_page(html, PROBE_DIR, Path(out_dir)), encoding="utf-8")
    return output


def main(argv: list[str]) -> int:
    """Command line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description="Build Od Ana outputs.")
    parser.add_argument("target", choices=["kernels", "probe", "core", "native", "web"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        if args.target == "probe":
            print(build_probe(args.out))
            return 0
        builders = {"core": build_core, "native": build_native, "web": build_web}
        build = builders.get(args.target, build_kernels)
        for path in build(args.out).values():
            print(path)
    except ZigNotFoundError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
