"""Tests for Perf DB loading, user overrides, and --tune CLI (ARCHITECTURE 16.5)."""

import subprocess

import pytest

from tests import tiny_qwen3


@pytest.fixture(scope="module")
def native_build(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("native_perfdb")
    try:
        return build.build_native(out)
    except build.ZigNotFoundError as error:
        pytest.skip(f"toolchain missing: {error}")


def test_tune_cli_writes_user_perfdb_and_plan_reads_it(native_build, tmp_path):
    q3 = tiny_qwen3.write(tmp_path / "q3_tune.gguf")
    db_path = tmp_path / "user_rdna2.txt"
    proc = subprocess.run(
        [
            str(native_build["cli"]),
            str(q3),
            "--tune",
            "--fast",
            "--ctx",
            "2048",
            "--device-profile",
            "rdna2",
            "--perfdb",
            str(db_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "dry-run" in proc.stdout and "left untouched" in proc.stdout
    assert not db_path.exists()

    # Valid record plus malformed line should warn once and not break --plan.
    db_path.write_text(
        "# odana-perfdb v1\n"
        "family=amd-rdna op=linear type=12 layout=default r=8 c=8 n=4 grp=0 exp=0 hd=0 fast=1 "
        "-> variant=mul_mm_f16 mulmm_tile=64\n"
        "this is not a valid record\n"
    )
    plan_proc = subprocess.run(
        [
            str(native_build["cli"]),
            str(q3),
            "--plan",
            "--fast",
            "--ctx",
            "2048",
            "--device-profile",
            "rdna2",
            "--perfdb",
            str(db_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert plan_proc.returncode == 0, plan_proc.stderr + plan_proc.stdout
    assert "perfdb" in plan_proc.stdout
    assert "malformed" in plan_proc.stderr
    assert "fallbacks=0 unsupported=0" in plan_proc.stdout


def test_user_perfdb_overrides_default_variant(native_build, tmp_path):
    q3 = tiny_qwen3.write(tmp_path / "q3_override.gguf")
    db_path = tmp_path / "override.txt"
    # Force Q4_K prompt linear (256x256 -> bucket r=8 c=8 n=4) to mul_mm_f16.
    db_path.write_text(
        "# odana-perfdb v1\n"
        "family=amd-rdna op=linear type=12 layout=default r=8 c=8 n=4 grp=0 exp=0 hd=0 fast=1 "
        "-> variant=mul_mm_f16 mulmm_tile=64\n"
    )
    proc = subprocess.run(
        [
            str(native_build["cli"]),
            str(q3),
            "--plan",
            "--fast",
            "--ctx",
            "2048",
            "--device-profile",
            "rdna2",
            "--perfdb",
            str(db_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "mul_mm_f16" in proc.stdout
    assert "reason=perfdb" in proc.stdout
