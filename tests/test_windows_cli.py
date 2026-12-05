"""The Windows CLI (odana_vk.exe) reads a non-ASCII prompt as UTF-8.

What it checks: Windows hands a C/C++ program its argv in the process's ANSI
code page (cp1254 on a Turkish system) unless the executable's manifest asks for
UTF-8. The tokenizer expects UTF-8, so a Turkish prompt would turn into
different tokens and the model would answer a garbled question. The test runs
`--ids` on the same Turkish prompt with the Linux CLI and with the
cross-compiled Windows exe (through WSL interop) and requires identical token
ids. Only `--ids` runs, so no GPU is touched.

Skipped when WSL interop (cmd.exe) or the real Qwen3 GGUF is missing; the tiny
test model's dummy vocabulary cannot tokenize real text.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

TURKISH_PROMPT = "Türkiyenin başkenti neresidir? Tek cümleyle cevap ver."
REAL_MODEL = Path.home() / "models/qwen3-1.7b/Qwen3-1.7B-Q4_K_M.gguf"
CLI_TIMEOUT_S = 120  # model load + tokenization only


def _windows_path(path: Path) -> str:
    """Returns the Windows (\\\\wsl.localhost\\...) form of a WSL path."""
    return subprocess.run(
        ["wslpath", "-w", str(path)], check=True, capture_output=True, text=True
    ).stdout.strip()


def _ids(cli: list[str], model: str) -> str:
    """Runs a CLI with --ids on the Turkish prompt; returns the id line."""
    result = subprocess.run(
        [*cli, model, TURKISH_PROMPT, "1", "--ids"],
        capture_output=True,
        timeout=CLI_TIMEOUT_S,
        stdin=subprocess.DEVNULL,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    return result.stdout.decode().strip().splitlines()[-1]


def test_windows_cli_tokenizes_turkish_prompt_like_linux(tmp_path):
    if shutil.which("wslpath") is None or not Path("/mnt/c/Windows").exists():
        pytest.skip("no WSL interop")
    if not REAL_MODEL.exists():
        pytest.skip(f"real model missing: {REAL_MODEL}")
    from tools import build

    try:
        linux = build.build_native(tmp_path / "linux")
        windows = build.build_vulkan_win(tmp_path / "win")
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")

    want = _ids([str(linux["cli"])], str(REAL_MODEL))
    # The exe is a Windows process: it needs the model's Windows path.
    got = _ids([str(windows["cli"])], _windows_path(REAL_MODEL))
    assert got == want
