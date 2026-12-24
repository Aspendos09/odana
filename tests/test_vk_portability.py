"""Tests for Vulkan cross-architecture portability (ARCHITECTURE 5.3.11):
  - shared_limit=16384 (Broadcom V3D / Mali minimum guaranteed LDS)
  - element_threads=64 (specialized rms_norm / layer_norm / bias_gelu)
  - mulmm_tile=32 (small-LDS K-quant prompt GEMM)
  - dec_slice=2048 (specialized decode attention slice size)
Verifies tiny Qwen3 and tiny Qwen3.5 match CPU oracle on Lavapipe.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest

from tests import tiny_qwen3, tiny_qwen35

ROOT = Path(__file__).resolve().parent.parent
VK_LIB = ROOT / "dist" / "libodana_vk.so"
CPU_LIB = ROOT / "dist" / "libodana.so"


def _bind(lib):
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_load.restype = ctypes.c_int32
    lib.odana_model_load_vulkan.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_vulkan.restype = ctypes.c_int32
    lib.odana_model_forward.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_logits.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_double]
    lib.odana_model_logits.restype = ctypes.c_double
    return lib


def _run_logits(lib, path: Path, vocab: int, vulkan: bool) -> np.ndarray:
    rc = (
        lib.odana_model_load_vulkan(str(path).encode())
        if vulkan
        else lib.odana_model_load(str(path).encode())
    )
    assert rc == 0
    prompt = np.array([1, 5, 9, 13, 17], dtype=np.int32)
    assert (
        int(
            lib.odana_model_forward(
                prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(prompt),
                0,
            )
        )
        >= 0
    )
    out = np.zeros(vocab, dtype=np.float32)
    assert (
        int(
            lib.odana_model_logits(
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), float(vocab)
            )
        )
        == vocab
    )
    return out


@pytest.mark.parametrize(
    "tune",
    [
        "shared_limit=16384",
        "element_threads=64,mulmm_tile=32",
        "dec_slice=2048",
    ],
)
def test_vulkan_tuning_overrides_match_cpu_lavapipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tune: str
) -> None:
    if not VK_LIB.exists() or not CPU_LIB.exists():
        pytest.skip("libraries not built")
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_TUNE", tune)
    model = tiny_qwen3.write(tmp_path / "tiny-qwen3.gguf")
    cpu = _bind(ctypes.CDLL(str(CPU_LIB)))
    vk = _bind(ctypes.CDLL(str(VK_LIB)))
    ref = _run_logits(cpu, model, tiny_qwen3.VOCAB, vulkan=False)
    got = _run_logits(vk, model, tiny_qwen3.VOCAB, vulkan=True)
    rel = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    assert rel < 1e-4, f"tune={tune} rel={rel}"


def test_vulkan_small_shared_qwen35_matches_cpu_lavapipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not VK_LIB.exists() or not CPU_LIB.exists():
        pytest.skip("libraries not built")
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_TUNE", "shared_limit=16384,element_threads=64")
    model = tiny_qwen35.write(tmp_path / "tiny-qwen35.gguf")
    cpu = _bind(ctypes.CDLL(str(CPU_LIB)))
    vk = _bind(ctypes.CDLL(str(VK_LIB)))
    ref = _run_logits(cpu, model, tiny_qwen35.VOCAB, vulkan=False)
    got = _run_logits(vk, model, tiny_qwen35.VOCAB, vulkan=True)
    rel = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    assert rel < 1e-4, f"qwen35 small-shared rel={rel}"
