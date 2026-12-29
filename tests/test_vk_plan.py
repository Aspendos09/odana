"""Tests for Vulkan selector dry-run --plan and host timing in LostCsv.

Checks (docs/ARCHITECTURE.md 16.2, 16.3, 16.4, 16.10):
  - odana_plan_report runs header-only without a GPU across qwen3, qwen35,
    inkling2, and qwen4exp with zero fallbacks and zero unsupported ops on the
    synthetic rdna2 profile.
  - Constrained profiles (v3d: 16 KB shared, no FP16/DP4A) report fallbacks
    with explicit rejection reasons.
  - CLI `odana MODEL --plan --fast --device-profile rdna2` exits 0 and prints
    the summary line.
  - ODANA_VK_HOST_TIMING=1 adds a host_record_submit row to odana_lost_report.
  - Real models under ~/models/ (marked real_models) run --plan in < 2 s each.
"""

import ctypes
from pathlib import Path
import re
import subprocess
import time

import pytest

from tests import tiny_inkling, tiny_qwen3, tiny_qwen35, tiny_qwen4

SUMMARY_RE = re.compile(
    r"^plan: arch=(\S+) profile=(\S+) fast=(\d+) ctx=(\d+) "
    r"fallbacks=(\d+) unsupported=(\d+)$",
    re.MULTILINE,
)

LOST_COLUMNS = [
    "kernel",
    "kind",
    "rows",
    "cols",
    "n",
    "calls",
    "us",
    "flops",
    "bytes",
    "roof_us",
    "lost_us",
    "efficiency",
]


@pytest.fixture(scope="module")
def native_build(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("native_plan")
    try:
        return build.build_native(out)
    except build.ZigNotFoundError as error:
        pytest.skip(f"toolchain missing: {error}")


@pytest.fixture(scope="module")
def vk_build(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("vk_plan")
    try:
        return build.build_vulkan(out)
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")


def _call_plan(
    lib_path: Path, model: Path, fast: int, context: int, profile: str
) -> str:
    lib = ctypes.CDLL(str(lib_path))
    lib.odana_plan_report.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_plan_report.restype = ctypes.c_double
    need = int(
        lib.odana_plan_report(
            str(model).encode(), fast, context, profile.encode(), None, 0
        )
    )
    assert need > 0, f"odana_plan_report returned {need}"
    buf = ctypes.create_string_buffer(need)
    got = int(
        lib.odana_plan_report(
            str(model).encode(), fast, context, profile.encode(), buf, need
        )
    )
    assert got == need
    return buf.raw[:need].decode("utf-8", errors="replace")


def _parse_summary(report: str) -> dict[str, str | int]:
    m = SUMMARY_RE.search(report)
    assert m, f"missing plan summary line in:\n{report}"
    return {
        "arch": m.group(1),
        "profile": m.group(2),
        "fast": int(m.group(3)),
        "ctx": int(m.group(4)),
        "fallbacks": int(m.group(5)),
        "unsupported": int(m.group(6)),
    }


def test_plan_zero_fallbacks_all_architectures(native_build, tmp_path):
    q3 = tiny_qwen3.write(tmp_path / "q3.gguf")
    q35 = tiny_qwen35.write(tmp_path / "q35.gguf")
    ink = tiny_inkling.write(tmp_path / "ink.gguf").path
    q4 = tiny_qwen4.write(tmp_path / "q4.gguf").path

    cases = [
        (q3, "qwen3", ("mul_mmq", "attention_dec", "attention_fa")),
        (q35, "qwen35", ("mul_mmq", "attention_dec", "attention_fa")),
        (ink, "inkling2_loop", ("moe_mm_f16", "moe_dec_dp4a", "rel_attention")),
        (q4, "qwen4exp", ("moe_mm_f16", "attention_dec")),
    ]
    for path, arch, expected_variants in cases:
        report = _call_plan(native_build["lib"], path, 1, 4096, "rdna2")
        s = _parse_summary(report)
        assert s["arch"] == arch, report
        assert s["fast"] == 1
        assert s["fallbacks"] == 0, report
        assert s["unsupported"] == 0, report
        for variant in expected_variants:
            assert variant in report, f"missing {variant} in:\n{report}"


def test_plan_reports_fallbacks_on_constrained_device(native_build, tmp_path):
    q35 = tiny_qwen35.write(tmp_path / "q35_v3d.gguf")
    report = _call_plan(native_build["lib"], q35, 1, 4096, "v3d")
    s = _parse_summary(report)
    assert s["arch"] == "qwen35"
    assert s["profile"] == "broadcom-v3d"
    assert s["fallbacks"] > 0, report
    assert s["unsupported"] == 0, report
    assert "reason=" in report or "no " in report, report


def _selected_variants(report: str) -> set[str]:
    """Extract the selected variant column from --plan report rows."""
    variants: set[str] = set()
    for line in report.splitlines():
        if line.startswith(("plan:", "op ", "memory:", "  ", "---", "decode", "prompt")):
            continue
        parts = line.split()
        # Data rows look like: <op> <calls> <rows> <cols> <n> <d> <variant> <tier> ...
        if len(parts) >= 8 and parts[1].isdigit() and parts[2].isdigit():
            variants.add(parts[6])
    return variants


def test_plan_gcn3_profile(native_build, tmp_path):
    q3 = tiny_qwen3.write(tmp_path / "q3_gcn3.gguf")
    q35 = tiny_qwen35.write(tmp_path / "q35_gcn3.gguf")
    ink = tiny_inkling.write(tmp_path / "ink_gcn3.gguf").path

    dp4a_variants = {
        "mul_mmq",
        "linear_dp4a",
        "gate_up_dp4a",
        "qkv_dp4a",
        "moe_dec_dp4a",
    }

    for alias in ("gcn3", "polaris", "amd-gcn"):
        report = _call_plan(native_build["lib"], q3, 1, 4096, alias)
        s = _parse_summary(report)
        assert s["arch"] == "qwen3", report
        assert s["profile"] == "amd-gcn", report
        assert s["unsupported"] == 0, report
        variants = _selected_variants(report)
        assert variants, f"failed to parse variants from:\n{report}"
        assert not (variants & dp4a_variants), (
            f"software-emulated DP4A selected on {alias}: {variants & dp4a_variants}\n{report}"
        )
        for expected in ("mul_mm_f16", "attention_fa", "attention_dec"):
            assert expected in variants, f"missing {expected} in {variants}\n{report}"

    for model, expected_arch in ((q35, "qwen35"), (ink, "inkling2_loop")):
        report = _call_plan(native_build["lib"], model, 1, 4096, "gcn3")
        s = _parse_summary(report)
        assert s["arch"] == expected_arch, report
        assert s["profile"] == "amd-gcn", report
        assert s["unsupported"] == 0, report
        variants = _selected_variants(report)
        assert not (variants & dp4a_variants), (
            f"software-emulated DP4A selected on {expected_arch}/gcn3: {variants & dp4a_variants}\n{report}"
        )


def test_cli_plan_flag(native_build, tmp_path):
    q3 = tiny_qwen3.write(tmp_path / "q3_cli.gguf")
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
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    s = _parse_summary(proc.stdout)
    assert s["arch"] == "qwen3"
    assert s["ctx"] == 2048
    assert s["fallbacks"] == 0
    assert s["unsupported"] == 0


def test_host_timing_row_in_lost_report(vk_build, tmp_path, monkeypatch):
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_HOST_TIMING", "1")
    model = tiny_qwen3.write(tmp_path / "q3_host.gguf")
    lib = ctypes.CDLL(str(vk_build["lib"]))
    lib.odana_model_load_vulkan.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_vulkan.restype = ctypes.c_int32
    lib.odana_model_forward.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_lost_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_lost_report.restype = ctypes.c_double

    assert lib.odana_model_load_vulkan(str(model).encode()) == 0
    lib.odana_profile_enable(1)
    prompt = [1, 2, 3, 4]
    ids = (ctypes.c_int32 * len(prompt))(*prompt)
    assert lib.odana_model_forward(ids, len(prompt), 0) >= 0

    need = int(lib.odana_lost_report(None, 0))
    buf = ctypes.create_string_buffer(need)
    assert int(lib.odana_lost_report(buf, need)) == need
    lines = buf.raw[:need].decode().strip().splitlines()
    assert lines[0].split(",") == LOST_COLUMNS
    rows = [dict(zip(LOST_COLUMNS, line.split(","))) for line in lines[1:]]
    host_rows = [r for r in rows if r["kernel"] == "host_record_submit"]
    assert len(host_rows) == 1, lines
    assert float(host_rows[0]["us"]) >= 0.0
    assert float(host_rows[0]["lost_us"]) == pytest.approx(
        float(host_rows[0]["us"]), abs=1e-3
    )


@pytest.mark.real_models
def test_plan_real_models_zero_fallbacks(native_build):
    models_dir = Path.home() / "models"
    if not models_dir.is_dir():
        pytest.skip("no ~/models directory")
    ggufs = sorted(models_dir.rglob("*.gguf"))
    ggufs = [p for p in ggufs if "-00002-of-" not in p.name and "mmproj" not in p.name]
    if not ggufs:
        pytest.skip("no GGUF models under ~/models")
    for path in ggufs:
        t0 = time.monotonic()
        report = _call_plan(native_build["lib"], path, 1, 8192, "rdna2")
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0, f"--plan too slow on {path.name}: {elapsed:.2f}s"
        s = _parse_summary(report)
        assert s["unsupported"] == 0, f"{path.name}:\n{report}"
