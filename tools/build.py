"""Builds Od Ana's WebAssembly outputs with Zig (zig c++).

What it builds today:
  kernels  -> <out>/q4_simd.wasm and <out>/q4_relaxed.wasm from kernels/q4.cpp
              (wasm32-freestanding, SIMD128; the second adds relaxed SIMD and
              defines ODANA_RELAXED_SIMD). Default <out> is dist/.
Flags and their reasons: docs/ARCHITECTURE.md section 14.

Inputs: the C++ sources; the compiler at $ZIG, else the pinned archive under
~/.local/opt. Outputs: .wasm files; nothing is installed.
A missing compiler raises ZigNotFoundError (tests report it as a skip).

What it leaves to others: testing the outputs (tests/), packing them into the
probe page (`probe` target, not written yet).

Extending: a new WASM output is one entry in a table like KERNEL_VARIANTS plus a
build_<target>() function and a CLI choice; keep compiler flags in the shared
lists so every output is built the same way.

Usage: python tools/build.py kernels [--out DIR]
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "dist"
DEFAULT_ZIG = Path.home() / ".local/opt/zig-x86_64-linux-0.17.1/zig"
KERNEL_SOURCE = REPO / "kernels" / "q4.cpp"

# 4 GiB minus one 64 KiB page: exactly 4294967296 overflows in wasm-ld.
WASM_MAX_MEMORY_BYTES = 4294901760

WASM_FLAGS = [
    "-target",
    "wasm32-freestanding",
    "-O3",
    "-msimd128",
    "-fno-exceptions",  # WASM builds: no exceptions, no RTTI, no libc
    "-fno-rtti",
    "-nostdlib",
    "-Wl,--no-entry",  # a library of exports, no main()
    f"-Wl,--max-memory={WASM_MAX_MEMORY_BYTES}",
    "-Wall",
    "-Wextra",
    "-Werror",  # the kernels compile warning-free; keep it that way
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


def compile_wasm(zig: Path, source: Path, output: Path, extra_flags: list[str]) -> None:
    """Compiles one C++ source to one .wasm file; raises on compiler errors.

    Warnings are errors (-Werror), so the compiler's stderr appears in the
    raised RuntimeError whenever anything is wrong.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(zig),
        "c++",
        *WASM_FLAGS,
        *extra_flags,
        "-o",
        str(output),
        str(source),
    ]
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
        compile_wasm(zig, KERNEL_SOURCE, output, flags)
        outputs[variant] = output
    return outputs


def main(argv: list[str]) -> int:
    """Command line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description="Build Od Ana WASM outputs.")
    parser.add_argument("target", choices=["kernels"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        for path in build_kernels(args.out).values():
            print(path)
    except ZigNotFoundError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
