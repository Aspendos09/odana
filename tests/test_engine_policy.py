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


def _write_minimal_gguf_with_name(path: Path, general_name: str) -> Path:
    import numpy as np
    from gguf import GGUFWriter

    w = GGUFWriter(path, "qwen35")
    if general_name:
        w.add_name(general_name)
    w.add_block_count(1)
    w.add_context_length(4096)
    w.add_embedding_length(64)
    w.add_head_count(2)
    w.add_head_count_kv(1)
    w.add_key_length(32)
    w.add_tensor("token_embd.weight", np.zeros((16, 64), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_policy_matches_filename_quant_even_when_general_name_is_present(
    native_build, tmp_path, monkeypatch
):
    """Real GGUF files set general.name='Qwen3.5-4B' while the quant lives in
    the filename 'Qwen3.5-4B-Q4_K_M.gguf'; policy must inspect both."""
    qfile = tmp_path / "quality.md"
    qfile.write_text(
        "| Model | Format | Prompt | KL |\n"
        "|---|---|---|---|\n"
        "| Qwen3.5-4B-Q4_K_M | `--fast`, Q8 KV | 1122 token | 0,00210 |\n"
    )
    monkeypatch.setenv("ODANA_QUALITY_FILE", str(qfile))
    model = _write_minimal_gguf_with_name(
        tmp_path / "Qwen3.5-4B-Q4_K_M.gguf", "Qwen3.5-4B"
    )
    pol = _policy(native_build["lib"], model, 12e9, 1, 4096)
    assert pol["kv_q8"] == 1

    # If either general.name or file stem matches a KL >= 0.01 row, reject.
    qbad = tmp_path / "quality_bad.md"
    qbad.write_text(
        "| Model | Format | Prompt | KL |\n"
        "|---|---|---|---|\n"
        "| Qwen3.5-4B-Q4_K_M | `--fast`, Q8 KV | 1122 token | 0,00210 |\n"
        "| Qwen3.5-4B | `--fast`, Q8 KV | 4096 token | 0,025 |\n"
    )
    monkeypatch.setenv("ODANA_QUALITY_FILE", str(qbad))
    pol_bad = _policy(native_build["lib"], model, 12e9, 1, 4096)
    assert pol_bad["kv_q8"] == 0


def test_policy_does_not_apply_cpu_fast_measurement_to_vulkan(
    native_build, tmp_path, monkeypatch
):
    """A Pi 5 / cpu-fast KL row must not flip Vulkan's default KV format."""
    qfile = tmp_path / "cpu_only_quality.md"
    qfile.write_text(
        "| Model | Format | Prompt | KL |\n"
        "|---|---|---|---|\n"
        "| Qwen3.5-2B-Q4_K_M | `cpu-fast` (Pi 5), Q8_0 KV | 20 token | 0,001911 |\n"
    )
    monkeypatch.setenv("ODANA_QUALITY_FILE", str(qfile))
    model = tiny_qwen35.write(tmp_path / "Qwen3.5-2B-Q4_K_M.gguf")
    pol = _policy(native_build["lib"], model, 12e9, 1, 4096)
    assert pol["kv_q8"] == 0

    # Even with default built-in table (which only has cpu-fast for 2B), Vulkan
    # must NOT default to Q8 KV.
    monkeypatch.delenv("ODANA_QUALITY_FILE", raising=False)
    pol_def = _policy(native_build["lib"], model, 12e9, 1, 4096)
    assert pol_def["kv_q8"] == 0


def test_policy_reads_docs_quality_md_at_runtime(native_build, tmp_path, monkeypatch):
    """Without ODANA_QUALITY_FILE, policy reads ./docs/quality.md if present."""
    monkeypatch.delenv("ODANA_QUALITY_FILE", raising=False)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "quality.md").write_text(
        "| Model | Format | Prompt | KL |\n"
        "|---|---|---|---|\n"
        "| RuntimeCustom-7B-Q4_K_M | `--fast`, Q8 KV | 512 token | 0,0012 |\n"
    )
    model = _write_minimal_gguf_with_name(
        tmp_path / "RuntimeCustom-7B-Q4_K_M.gguf", "RuntimeCustom-7B"
    )
    monkeypatch.chdir(tmp_path)
    pol = _policy(native_build["lib"], model, 12e9, 1, 4096)
    assert pol["kv_q8"] == 1

