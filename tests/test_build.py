"""Tests for tools/build.py that need no compiler.

What it checks: a missing Zig gives a clear ZigNotFoundError naming the path it
tried (the kernel tests turn that into "skipped: Zig not found"), and the ZIG
environment variable overrides the default location.

Extending: build steps that can be checked without compiling (flag lists, output
names) get their tests here; compiling tests live with the code they build.
"""

import pytest

from tools import build

MISSING_ZIG = "/nonexistent/zig"


def test_missing_zig_raises_clear_error(monkeypatch):
    monkeypatch.setenv("ZIG", MISSING_ZIG)

    with pytest.raises(build.ZigNotFoundError, match=MISSING_ZIG):
        build.find_zig()


def test_zig_env_overrides_default(monkeypatch, tmp_path):
    fake_zig = tmp_path / "zig"
    fake_zig.write_text("#!/bin/sh\n")
    fake_zig.chmod(0o755)
    monkeypatch.setenv("ZIG", str(fake_zig))

    assert build.find_zig() == fake_zig
