"""Tests for Gemma 4 Vision encoder (gemma4v) + bidirectional LLM integration."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest

from tests import tiny_gemma4

ROOT = Path(__file__).resolve().parent.parent
F32P = ctypes.POINTER(ctypes.c_float)
I32 = ctypes.c_int32


def _load(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.odana_vision_load.argtypes = [ctypes.c_char_p, I32]
    lib.odana_vision_load.restype = I32
    lib.odana_vision_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_vision_error.restype = ctypes.c_double
    lib.odana_vision_encode.argtypes = [F32P, I32, I32, F32P, ctypes.c_double]
    lib.odana_vision_encode.restype = ctypes.c_double
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_load.restype = I32
    lib.odana_model_forward_embeddings_ex.argtypes = [
        F32P,
        I32,
        ctypes.POINTER(I32),
        I32,
        I32,
        I32,
    ]
    lib.odana_model_forward_embeddings_ex.restype = I32
    lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_logits.restype = ctypes.c_double
    return lib


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(1e-6, float(np.max(np.abs(b)))))


@pytest.mark.parametrize(
    ("lib_name", "backend_id", "tol"),
    [
        ("libodana.so", 0, 1e-4),
        ("libodana.so", 3, 5e-3),
        ("libodana_vk.so", 1, 1e-4),
        ("libodana_vk.so", 2, 5e-3),
    ],
)
def test_gemma4_vision_parity(tmp_path: Path, lib_name: str, backend_id: int, tol: float) -> None:
    mm_path = tmp_path / "gemma4v.gguf"
    spec = tiny_gemma4.make_gemma4_vision(mm_path, seed=404)
    rng = np.random.default_rng(19)
    gh, gw = 4, 4
    n = gh * gw
    patch_vals = 3 * spec["patch"] * spec["patch"]
    patches = (rng.standard_normal((n, patch_vals)) * 0.5).astype(np.float32)
    oracle = tiny_gemma4.oracle_gemma4_vision(spec, patches, gh, gw)

    lib = _load(ROOT / "dist" / lib_name)
    assert lib.odana_vision_load(str(mm_path).encode(), backend_id) == 0
    tokens = n // (spec["merge"] * spec["merge"])
    out = np.zeros((tokens, spec["projection"]), dtype=np.float32)
    written = int(lib.odana_vision_encode(patches.ctypes.data_as(F32P), gh, gw, out.ctypes.data_as(F32P), out.size))
    assert written == out.size
    assert _max_rel(out, oracle) < tol, f"{lib_name}/{backend_id}: rel={_max_rel(out, oracle)}"


def test_gemma4_vision_to_llm_e2e(tmp_path: Path) -> None:
    mm_path = tmp_path / "gemma4v.gguf"
    llm_path = tmp_path / "gemma4.gguf"
    v_spec = tiny_gemma4.make_gemma4_vision(mm_path, seed=505, projection=64)
    l_spec = tiny_gemma4.make_gemma4_llm(llm_path, seed=606, dim=64, ple_dim=0)
    rng = np.random.default_rng(23)
    patches = (rng.standard_normal((16, 3 * 4 * 4)) * 0.5).astype(np.float32)
    v_oracle = tiny_gemma4.oracle_gemma4_vision(v_spec, patches, 4, 4)
    l_oracle = tiny_gemma4.oracle_gemma4_llm(l_spec, embeddings=v_oracle, bidirectional=True)

    lib = _load(ROOT / "dist" / "libodana.so")
    assert lib.odana_vision_load(str(mm_path).encode(), 0) == 0
    v_out = np.zeros((4, 64), dtype=np.float32)
    assert int(lib.odana_vision_encode(patches.ctypes.data_as(F32P), 4, 4, v_out.ctypes.data_as(F32P), v_out.size)) == v_out.size
    assert lib.odana_model_load(str(llm_path).encode()) == 0
    pos = (I32 * 12)(*([i for i in range(4) for _ in range(3)]))
    assert int(lib.odana_model_forward_embeddings_ex(v_out.ctypes.data_as(F32P), 4, pos, 4, 0, 1)) >= 0
    logits = np.zeros(l_spec["vocab"], dtype=np.float32)
    assert int(lib.odana_model_logits(logits.ctypes.data, logits.size)) == l_spec["vocab"]
    assert _max_rel(logits, l_oracle) < 1e-4
