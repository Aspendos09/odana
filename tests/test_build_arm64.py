"""Linux builds for other CPU architectures (ARCHITECTURE 5.3.11, 1.4).

What it checks: `zig build native|vulkan -Dlinux-arch=aarch64` (tools/build.py
arch="aarch64") cross-compiles the CPU engine and the Vulkan engine for 64-bit
ARM Linux (the Raspberry Pi 5 target) from this x86_64 machine, and the
results really are AArch64 ELF files. Nothing runs: the code has no
architecture-specific intrinsics, so building is the portability check; the
Pi runs them.

Where it runs: anywhere Zig runs (no GPU, no Vulkan driver).

Extending: another architecture is one more entry in ARCHES.
"""

from pathlib import Path

import pytest

ELF_MAGIC = b"\x7fELF"
E_MACHINE_OFFSET = 18  # little-endian u16 in the ELF header
# ELF e_machine values (System V ABI).
ARCHES = {"aarch64": 0xB7, "x86_64": 0x3E}


def _machine(path: Path) -> int:
    head = path.read_bytes()[:20]
    assert head[:4] == ELF_MAGIC, path
    return int.from_bytes(head[E_MACHINE_OFFSET:E_MACHINE_OFFSET + 2], "little")


@pytest.mark.parametrize("step", ["native", "vulkan"])
def test_linux_build_for_aarch64(tmp_path, step):
    from tools import build

    try:
        if step == "native":
            paths = build.build_native(tmp_path, arch="aarch64")
            files = [paths["lib"], paths["cli"]]
        else:
            paths = build.build_vulkan(tmp_path, arch="aarch64")
            files = [paths["lib"], paths["cli"], paths["kernel_check"]]
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")
    for f in files:
        assert _machine(f) == ARCHES["aarch64"], f
