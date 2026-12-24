"""Tests for Gemma 4 LLM (core/models/gemma4.{h,cpp}) across CPU, CpuFast, Vulkan."""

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
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_load.restype = I32
    lib.odana_model_load_ex.argtypes = [ctypes.c_char_p, I32, I32, I32]
    lib.odana_model_load_ex.restype = I32
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_forward.argtypes = [ctypes.c_void_p, I32, I32]
    lib.odana_model_forward.restype = I32
    lib.odana_model_step.argtypes = [I32, I32]
    lib.odana_model_step.restype = I32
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


def _err(lib: ctypes.CDLL) -> str:
    n = int(lib.odana_model_error(None, 0))
    if n <= 0:
        return ""
    buf = ctypes.create_string_buffer(n)
    lib.odana_model_error(buf, n)
    return buf.raw[:n].decode("utf-8", errors="replace")


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(1e-6, float(np.max(np.abs(b)))))


@pytest.mark.parametrize("mode", ["cpu", "cpu_fast", "vk_exact", "vk_fast"])
def test_gemma4_llm_parity(tmp_path: Path, mode: str) -> None:
    model_path = tmp_path / "gemma4.gguf"
    spec = tiny_gemma4.make_gemma4_llm(model_path, seed=101)
    tokens = [1, 7, 3, 15, 4, 9]
    oracle = tiny_gemma4.oracle_gemma4_llm(spec, tokens=tokens)

    lib_path = ROOT / "dist" / ("libodana_vk.so" if mode.startswith("vk") else "libodana.so")
    lib = _load(lib_path)
    use_vk, fast = {
        "cpu": (0, 0),
        "cpu_fast": (0, 1),
        "vk_exact": (1, 0),
        "vk_fast": (1, 1),
    }[mode]
    rc = lib.odana_model_load_ex(str(model_path).encode(), use_vk, fast, 0)
    assert rc == 0, _err(lib)

    arr = (I32 * len(tokens))(*tokens)
    assert int(lib.odana_model_forward(arr, len(tokens), 0)) >= 0
    out = np.zeros(spec["vocab"], dtype=np.float32)
    assert int(lib.odana_model_logits(out.ctypes.data, out.size)) == spec["vocab"]
    tol = 5e-3 if mode.endswith("fast") else 1e-4
    assert _max_rel(out, oracle) < tol, f"{mode}: rel={_max_rel(out, oracle)}"


@pytest.mark.parametrize("lib_name,use_vk", [("libodana.so", 0), ("libodana_vk.so", 1)])
def test_gemma4_prompt_plus_decode_step(tmp_path: Path, lib_name: str, use_vk: int) -> None:
    model_path = tmp_path / "gemma4_step.gguf"
    spec = tiny_gemma4.make_gemma4_llm(model_path, seed=151)
    tokens = [1, 7, 3, 15, 4, 9]
    oracle = tiny_gemma4.oracle_gemma4_llm(spec, tokens=tokens)

    lib = _load(ROOT / "dist" / lib_name)
    assert lib.odana_model_load_ex(str(model_path).encode(), use_vk, 0, 0) == 0, _err(lib)
    prefix = tokens[:-1]
    arr = (I32 * len(prefix))(*prefix)
    assert int(lib.odana_model_forward(arr, len(prefix), 0)) >= 0
    assert int(lib.odana_model_step(tokens[-1], len(prefix))) >= 0
    out = np.zeros(spec["vocab"], dtype=np.float32)
    assert int(lib.odana_model_logits(out.ctypes.data, out.size)) == spec["vocab"]
    assert _max_rel(out, oracle) < 1e-4, f"{lib_name}: rel={_max_rel(out, oracle)}"


def test_gemma4_kv_eq_v_and_head512(tmp_path: Path) -> None:
    model_path = tmp_path / "gemma4_512.gguf"
    spec = tiny_gemma4.make_gemma4_llm(
        model_path,
        seed=202,
        dim=64,
        ffn=128,
        heads=1,
        kv_heads=1,
        head_dim_swa=32,
        head_dim_global=512,
        layers=2,
        shared_kv_layers=0,
        ple_dim=0,
        use_kv_eq_v=True,
    )
    tokens = [2, 5, 11, 8]
    oracle = tiny_gemma4.oracle_gemma4_llm(spec, tokens=tokens)

    for lib_name, use_vk in [("libodana.so", 0), ("libodana_vk.so", 1)]:
        lib = _load(ROOT / "dist" / lib_name)
        assert lib.odana_model_load_ex(str(model_path).encode(), use_vk, 0, 0) == 0, _err(lib)
        arr = (I32 * len(tokens))(*tokens)
        assert int(lib.odana_model_forward(arr, len(tokens), 0)) >= 0
        out = np.zeros(spec["vocab"], dtype=np.float32)
        assert int(lib.odana_model_logits(out.ctypes.data, out.size)) == spec["vocab"]
        assert _max_rel(out, oracle) < 1e-4, f"{lib_name}: rel={_max_rel(out, oracle)}"


def test_gemma4_bidirectional_embeddings(tmp_path: Path) -> None:
    model_path = tmp_path / "gemma4_bidir.gguf"
    spec = tiny_gemma4.make_gemma4_llm(model_path, seed=303, ple_dim=0)
    rng = np.random.default_rng(77)
    emb = (rng.standard_normal((5, spec["dim"])) * 0.25).astype(np.float32)
    pos = (I32 * (5 * 3))(*([i for i in range(5) for _ in range(3)]))

    oracle_causal = tiny_gemma4.oracle_gemma4_llm(spec, embeddings=emb, bidirectional=False)
    oracle_bidir = tiny_gemma4.oracle_gemma4_llm(spec, embeddings=emb, bidirectional=True)
    # Sanity check: masks actually differ numerically.
    assert _max_rel(oracle_causal, oracle_bidir) > 1e-3

    for lib_name, use_vk in [("libodana.so", 0), ("libodana_vk.so", 1)]:
        lib = _load(ROOT / "dist" / lib_name)
        assert lib.odana_model_load_ex(str(model_path).encode(), use_vk, 0, 0) == 0, _err(lib)
        for bidir, oracle in [(0, oracle_causal), (1, oracle_bidir)]:
            assert (
                int(
                    lib.odana_model_forward_embeddings_ex(
                        emb.ctypes.data_as(F32P), 5, pos, 5, 0, bidir
                    )
                )
                >= 0
            )
            out = np.zeros(spec["vocab"], dtype=np.float32)
            assert int(lib.odana_model_logits(out.ctypes.data, out.size)) == spec["vocab"]
            assert _max_rel(out, oracle) < 1e-4, f"{lib_name} bidir={bidir}: rel={_max_rel(out, oracle)}"
