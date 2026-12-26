"""Tests for property-based engine policy (ARCHITECTURE 16.6)."""

import ctypes
from pathlib import Path

import pytest

from tests import tiny_qwen35, tiny_qwen4


@pytest.fixture(scope="module")
def native_build(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("native_policy")
    try:
        return build.build_native(out)
    except build.ZigNotFoundError as error:
        pytest.skip(f"toolchain missing: {error}")


def _policy(lib_path: Path, model: Path, free_vram: float, fast: int, ctx: int) -> dict[str, int]:
    lib = ctypes.CDLL(str(lib_path))
    lib.odana_policy_summary.argtypes = [
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_policy_summary.restype = ctypes.c_double
    need = int(lib.odana_policy_summary(str(model).encode(), free_vram, fast, ctx, None, 0))
    assert need > 0
    buf = ctypes.create_string_buffer(need)
    assert int(lib.odana_policy_summary(str(model).encode(), free_vram, fast, ctx, buf, need)) == need
    text = buf.raw[:need].decode()
    out = {}
    for tok in text.split():
        k, v = tok.split("=")
        out[k] = int(v)
    return out


def test_policy_gates_kv_q8_on_quality_table(native_build, tmp_path, monkeypatch):
    q35 = tiny_qwen35.write(tmp_path / "Qwen3.5-4B-Q4_K_M.gguf")
    # Default quality table has Qwen3.5-4B-Q4_K_M KL=0.000214 < 0.01 -> allowed.
    pol_ok = _policy(native_build["lib"], q35, 12e9, 1, 4096)
    assert pol_ok["kv_q8"] == 1
    assert pol_ok["moe_gpu_layers"] == -1

    # With a quality table recording KL >= 0.01 -> rejected!
    qfile = tmp_path / "bad_quality.md"
    qfile.write_text(
        "| Model | Format | Prompt | KL |\n"
        "|---|---|---|---|\n"
        "| Qwen3.5-4B-Q4_K_M | `--fast`, Q8_0 KV | 20 token | 0,025 |\n"
    )
    monkeypatch.setenv("ODANA_QUALITY_FILE", str(qfile))
    pol_bad = _policy(native_build["lib"], q35, 12e9, 1, 4096)
    assert pol_bad["kv_q8"] == 0

    # Under exact mode (fast=0), kv_q8 is always 0 regardless of quality table.
    monkeypatch.delenv("ODANA_QUALITY_FILE", raising=False)
    pol_exact = _policy(native_build["lib"], q35, 12e9, 0, 4096)
    assert pol_exact["kv_q8"] == 0

    # Short/generic name must NOT reverse-match a longer row in the table.
    q_short = tiny_qwen35.write(tmp_path / "Qwen3.5.gguf")
    pol_short = _policy(native_build["lib"], q_short, 12e9, 1, 4096)
    assert pol_short["kv_q8"] == 0

    # If ANY matching row has KL >= 0.01, default Q8 KV must be rejected.
    qmixed = tmp_path / "mixed_quality.md"
    qmixed.write_text(
        "| Model | Format | Prompt | KL |\n"
        "|---|---|---|---|\n"
        "| Qwen3.5-4B-Q4_K_M | `--fast`, Q8_0 KV | 20 token | 0,002 |\n"
        "| Qwen3.5-4B-Q4_K_M | `--fast`, Q8_0 KV | 4096 token | 0,030 |\n"
    )
    monkeypatch.setenv("ODANA_QUALITY_FILE", str(qmixed))
    pol_mixed = _policy(native_build["lib"], q35, 12e9, 1, 4096)
    assert pol_mixed["kv_q8"] == 0


def test_policy_places_moe_experts_by_vram(native_build, tmp_path):
    q4 = tiny_qwen4.write(tmp_path / "Qwen4-35B-A3B.gguf").path
    # Huge free VRAM -> all experts fit (-1).
    pol_big = _policy(native_build["lib"], q4, 16e9, 1, 4096)
    assert pol_big["has_moe"] == 1
    assert pol_big["moe_gpu_layers"] == -1
    assert pol_big["context_bytes"] > 0

    # Tight free VRAM (only reserve + small space) -> spills experts to host (>= 0).
    pol_small = _policy(native_build["lib"], q4, 513 * 1024 * 1024, 1, 4096)
    assert pol_small["moe_gpu_layers"] >= 0


def test_policy_rejects_negative_or_nonfinite_kl(native_build, tmp_path, monkeypatch):
    q35 = tiny_qwen35.write(tmp_path / "Qwen3.5-4B-Q4_K_M.gguf")
    for bad_kl in ("-0,001", "nan", "inf", "-inf", "abc"):
        qfile = tmp_path / f"kl_{bad_kl.replace(',', '_')}.md"
        qfile.write_text(
            "| Model | Format | Prompt | KL |\n"
            "|---|---|---|---|\n"
            f"| Qwen3.5-4B-Q4_K_M | `--fast`, Q8_0 KV | 20 token | {bad_kl} |\n"
        )
        monkeypatch.setenv("ODANA_QUALITY_FILE", str(qfile))
        pol = _policy(native_build["lib"], q35, 12e9, 1, 4096)
        assert pol["kv_q8"] == 0, f"expected negative/nonfinite KL {bad_kl!r} rejected"


def test_policy_turkish_decimal_independent_of_locale(native_build, tmp_path, monkeypatch):
    import locale

    q35 = tiny_qwen35.write(tmp_path / "Qwen3.5-4B-Q4_K_M.gguf")
    old = locale.setlocale(locale.LC_NUMERIC)
    try:
        try:
            locale.setlocale(locale.LC_NUMERIC, "tr_TR.UTF-8")
        except locale.Error:
            try:
                locale.setlocale(locale.LC_NUMERIC, "de_DE.UTF-8")
            except locale.Error:
                locale.setlocale(locale.LC_NUMERIC, "C")
        pol = _policy(native_build["lib"], q35, 12e9, 1, 4096)
        assert pol["kv_q8"] == 1
    finally:
        locale.setlocale(locale.LC_NUMERIC, old)
