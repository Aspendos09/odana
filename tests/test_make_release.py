"""The local release package (tools/make_release.py, ARCHITECTURE 14.1).

What it checks, with the Windows build replaced by a stub that writes empty
executables (no toolchain, no GPU): the package holds the three executables,
the two start scripts, the Turkish readme and VERSION.txt; start_inkling.ps1
starts odana_server.exe with the flags the server takes for Inkling 2 Mini
(--vulkan --fast --kv-q8, context, port, alias) and the model from a
parameter; VERSION.txt names the commit; no model file is copied.

Extending: a new start script gets its own flag check here.
"""

import re
import subprocess
from pathlib import Path

from tools import make_release

EXES = ("odana_server.exe", "odana_vk.exe", "odana_kernel_check.exe")


def _fake_build(out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, name in zip(("server", "cli", "kernel_check"), EXES):
        (out / name).write_bytes(b"MZ")
        paths[key] = out / name
    return paths


def test_package_layout_and_scripts(tmp_path):
    out = tmp_path / "pkg"
    make_release.make_release(out, build=_fake_build)

    names = {p.name for p in out.iterdir()}
    assert set(EXES) <= names
    assert {
        "start_inkling.ps1",
        "start_server.ps1",
        "BENIOKU.md",
        "VERSION.txt",
    } <= names
    assert not any(n.endswith(".gguf") for n in names)

    inkling = (out / "start_inkling.ps1").read_text(encoding="utf-8")
    assert "odana_server.exe" in inkling
    for flag in (
        "--vulkan",
        "--fast",
        "--kv-q8",
        "--ctx",
        "--port",
        "--alias",
        "--max-tokens",
    ):
        assert flag in inkling, flag
    assert re.search(r"param\(.*\$Model", inkling, re.S)
    assert "65536" in inkling and "inkling-2-mini" in inkling

    server = (out / "start_server.ps1").read_text(encoding="utf-8")
    assert "odana_server.exe" in server and "$Model" in server

    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert head in (out / "VERSION.txt").read_text(encoding="utf-8")

    readme = (out / "BENIOKU.md").read_text(encoding="utf-8")
    assert "http://127.0.0.1:8080/v1" in readme  # the Cline base URL
    # Claude Code: the Anthropic API root (no /v1) and a dummy token.
    assert 'ANTHROPIC_BASE_URL = "http://127.0.0.1:8080"' in readme
    assert "ANTHROPIC_AUTH_TOKEN" in readme
