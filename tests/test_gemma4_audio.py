"""Tests for Gemma 4 Audio Conformer (gemma4a) + WAV -> LLM integration."""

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
    lib.odana_audio_load.argtypes = [ctypes.c_char_p, I32]
    lib.odana_audio_load.restype = I32
    lib.odana_audio_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_audio_error.restype = ctypes.c_double
    lib.odana_audio_encode_mel.argtypes = [F32P, I32, F32P, ctypes.c_double]
    lib.odana_audio_encode_mel.restype = ctypes.c_double
    lib.odana_audio_encode_wav.argtypes = [ctypes.c_void_p, ctypes.c_double, F32P, ctypes.c_double]
    lib.odana_audio_encode_wav.restype = ctypes.c_double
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
def test_gemma4_audio_mel_parity(tmp_path: Path, lib_name: str, backend_id: int, tol: float) -> None:
    mm_path = tmp_path / "gemma4a.gguf"
    spec = tiny_gemma4.make_gemma4_audio(mm_path, seed=707)
    rng = np.random.default_rng(31)
    frames = 16
    mel = (rng.standard_normal((frames, spec["mel_bins"])) * 0.4).astype(np.float32)
    oracle = tiny_gemma4.oracle_gemma4_audio(spec, mel)

    lib = _load(ROOT / "dist" / lib_name)
    assert lib.odana_audio_load(str(mm_path).encode(), backend_id) == 0
    out = np.zeros_like(oracle, dtype=np.float32)
    written = int(lib.odana_audio_encode_mel(mel.ctypes.data_as(F32P), frames, out.ctypes.data_as(F32P), out.size))
    assert written == out.size
    assert _max_rel(out, oracle) < tol, f"{lib_name}/{backend_id}: rel={_max_rel(out, oracle)}"


def test_gemma4_wav_to_llm_e2e(tmp_path: Path) -> None:
    mm_path = tmp_path / "gemma4a.gguf"
    llm_path = tmp_path / "gemma4.gguf"
    a_spec = tiny_gemma4.make_gemma4_audio(mm_path, seed=808, projection=64)
    l_spec = tiny_gemma4.make_gemma4_llm(llm_path, seed=909, dim=64, ple_dim=0)
    wav_bytes = tiny_gemma4.make_sine_wav(duration_s=0.16, freq_hz=440.0)

    lib = _load(ROOT / "dist" / "libodana.so")
    assert lib.odana_audio_load(str(mm_path).encode(), 0) == 0
    out_buf = np.zeros((1024, a_spec["projection"]), dtype=np.float32)
    floats = int(lib.odana_audio_encode_wav(wav_bytes, len(wav_bytes), out_buf.ctypes.data_as(F32P), out_buf.size))
    assert floats > 0
    assert floats % a_spec["projection"] == 0
    n_tok = floats // a_spec["projection"]
    rows = out_buf.reshape(-1)[:floats].reshape(n_tok, a_spec["projection"]).copy()
    assert np.all(np.isfinite(rows))

    assert lib.odana_model_load(str(llm_path).encode()) == 0
    pos = (I32 * (n_tok * 3))(*([i for i in range(n_tok) for _ in range(3)]))
    assert int(lib.odana_model_forward_embeddings_ex(rows.ctypes.data_as(F32P), n_tok, pos, n_tok, 0, 0)) >= 0
    logits = np.zeros(l_spec["vocab"], dtype=np.float32)
    assert int(lib.odana_model_logits(logits.ctypes.data, logits.size)) == l_spec["vocab"]
    assert np.all(np.isfinite(logits))
