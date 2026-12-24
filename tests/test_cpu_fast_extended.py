"""Extended tests for CpuFastBackend (ARCHITECTURE 5.1.1, Milestone C):

Verifies on tiny synthetic models:
  - x86-64 AVX2+FMA+F16C / multi-threaded parity vs CpuBackend on Qwen3, Qwen3.5.
  - Feature::kVision parity via odana_vision_load(path, 3) vs odana_vision_load(path, 0)
    on tiny_qwen35_vision.
  - Feature::kQwen4 parity via odana_model_load_fast vs odana_model_load on tiny_qwen4.
  - Feature::kInkling parity via odana_model_load_fast vs Vulkan Lavapipe exact on tiny_inkling.
  - ODANA_GDN_FP16=1 FP16 GatedDeltaNet state storage on tiny_qwen35:
      * strictly smaller state snapshot bytes than FP32 GDN,
      * logits match FP32 GDN within 5e-3,
      * state save/restore round-trip is exact.
"""

import ctypes
from pathlib import Path

import numpy as np
import pytest

from tests import tiny_inkling, tiny_qwen3, tiny_qwen35, tiny_qwen35_vision, tiny_qwen4

F32P = ctypes.POINTER(ctypes.c_float)
I32 = ctypes.c_int32


def _load_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_load.restype = I32
    lib.odana_model_load_fast.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_fast.restype = I32
    lib.odana_model_load_ex.argtypes = [ctypes.c_char_p, I32, I32, I32]
    lib.odana_model_load_ex.restype = I32
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_forward.argtypes = [ctypes.c_void_p, I32, I32]
    lib.odana_model_forward.restype = I32
    lib.odana_model_step.argtypes = [I32, I32]
    lib.odana_model_step.restype = I32
    lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_model_state_bytes.restype = ctypes.c_double
    lib.odana_model_state_save.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_state_save.restype = I32
    lib.odana_model_state_restore.argtypes = [ctypes.c_void_p, ctypes.c_double, I32]
    lib.odana_model_state_restore.restype = I32
    lib.odana_vision_load.argtypes = [ctypes.c_char_p, I32]
    lib.odana_vision_load.restype = I32
    lib.odana_vision_error.argtypes = [ctypes.c_char_p, ctypes.c_double]
    lib.odana_vision_error.restype = ctypes.c_double
    lib.odana_vision_encode.argtypes = [F32P, I32, I32, F32P, ctypes.c_double]
    lib.odana_vision_encode.restype = ctypes.c_double
    return lib


def _err(lib: ctypes.CDLL, fn) -> str:
    n = int(fn(None, 0))
    if n <= 0:
        return ""
    buf = ctypes.create_string_buffer(n)
    fn(buf, n)
    return buf.raw[:n].decode("utf-8", errors="replace")


def _run_logits(lib: ctypes.CDLL, ids: list[int], vocab: int) -> np.ndarray:
    arr = (I32 * len(ids))(*ids)
    assert int(lib.odana_model_forward(arr, len(ids), 0)) >= 0
    out = np.zeros(vocab, dtype=np.float32)
    assert int(lib.odana_model_logits(out.ctypes.data, out.size)) == vocab
    return out


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(1e-6, float(np.max(np.abs(b)))))


@pytest.fixture(scope="module")
def native_lib_path(tmp_path_factory) -> Path:
    from tools import build

    try:
        return build.build_native(tmp_path_factory.mktemp("cpu_fast_ext"))["lib"]
    except build.ZigNotFoundError as error:
        pytest.skip(f"toolchain missing: {error}")


def test_cpu_fast_qwen3_and_qwen35_match_ref(tmp_path, native_lib_path):
    q3_path = tiny_qwen3.write(tmp_path / "q3.gguf")
    q35_path = tiny_qwen35.write(tmp_path / "q35.gguf")
    for path, vocab in [(q3_path, tiny_qwen3.VOCAB), (q35_path, tiny_qwen35.VOCAB)]:
        lib = _load_lib(native_lib_path)
        assert lib.odana_model_load(str(path).encode()) == 0, _err(lib, lib.odana_model_error)
        ref = _run_logits(lib, [1, 2, 3, 4, 5], vocab)
        assert lib.odana_model_load_fast(str(path).encode()) == 0, _err(lib, lib.odana_model_error)
        got = _run_logits(lib, [1, 2, 3, 4, 5], vocab)
        assert _max_rel(got, ref) < 5e-3


def test_cpu_fast_gdn_fp16_state_and_snapshot(tmp_path, native_lib_path, monkeypatch):
    q35_path = tiny_qwen35.write(tmp_path / "q35_gdn.gguf")
    prompt = [1, 2, 3, 4, 5, 6, 7]

    monkeypatch.delenv("ODANA_GDN_FP16", raising=False)
    lib = _load_lib(native_lib_path)
    assert lib.odana_model_load_fast(str(q35_path).encode()) == 0, _err(lib, lib.odana_model_error)
    fp32_state_bytes = int(lib.odana_model_state_bytes())
    ref = _run_logits(lib, prompt, tiny_qwen35.VOCAB)

    monkeypatch.setenv("ODANA_GDN_FP16", "1")
    assert lib.odana_model_load_fast(str(q35_path).encode()) == 0, _err(lib, lib.odana_model_error)
    fp16_state_bytes = int(lib.odana_model_state_bytes())
    assert fp16_state_bytes < fp32_state_bytes

    got = _run_logits(lib, prompt, tiny_qwen35.VOCAB)
    assert _max_rel(got, ref) < 5e-3

    # Save / restore round-trip on FP16 GDN state.
    snap = ctypes.create_string_buffer(fp16_state_bytes)
    assert lib.odana_model_state_save(snap, fp16_state_bytes) == 0
    tok1 = int(lib.odana_model_step(8, len(prompt)))
    step1 = np.zeros(tiny_qwen35.VOCAB, dtype=np.float32)
    lib.odana_model_logits(step1.ctypes.data, step1.size)

    assert lib.odana_model_state_restore(snap, fp16_state_bytes, len(prompt)) == 0
    tok2 = int(lib.odana_model_step(8, len(prompt)))
    step2 = np.zeros(tiny_qwen35.VOCAB, dtype=np.float32)
    lib.odana_model_logits(step2.ctypes.data, step2.size)
    assert tok1 == tok2
    assert np.allclose(step1, step2, atol=0.0, rtol=0.0)


def test_cpu_fast_vision_matches_ref(tmp_path, native_lib_path):
    mmproj = tiny_qwen35_vision.write(tmp_path / "tiny-mmproj.gguf")
    rng = np.random.default_rng(7)
    gh, gw = 4, 4
    rows = gh * gw
    patch_cols = 3 * tiny_qwen35_vision.PATCH * tiny_qwen35_vision.PATCH
    patches = rng.standard_normal((rows, patch_cols)).astype(np.float32)
    tokens = (gh // tiny_qwen35_vision.MERGE) * (gw // tiny_qwen35_vision.MERGE)
    out_cols = tiny_qwen35_vision.PROJ

    lib = _load_lib(native_lib_path)
    assert lib.odana_vision_load(str(mmproj).encode(), 0) == 0, _err(lib, lib.odana_vision_error)
    ref = np.zeros(tokens * out_cols, dtype=np.float32)
    assert int(
        lib.odana_vision_encode(
            patches.ctypes.data_as(F32P), gh, gw, ref.ctypes.data_as(F32P), ref.size
        )
    ) == ref.size

    assert lib.odana_vision_load(str(mmproj).encode(), 3) == 0, _err(lib, lib.odana_vision_error)
    got = np.zeros(tokens * out_cols, dtype=np.float32)
    assert int(
        lib.odana_vision_encode(
            patches.ctypes.data_as(F32P), gh, gw, got.ctypes.data_as(F32P), got.size
        )
    ) == got.size
    assert _max_rel(got, ref) < 1e-4


def test_cpu_fast_qwen4_matches_ref(tmp_path, native_lib_path):
    q4 = tiny_qwen4.write(tmp_path / "tiny-qwen4.gguf")
    prompt = [3, 50, 7, 120, 9, 9, 200, 7, 7, 15, 260, 31]
    lib = _load_lib(native_lib_path)
    assert lib.odana_model_load(str(q4.path).encode()) == 0, _err(lib, lib.odana_model_error)
    ref = _run_logits(lib, prompt, tiny_qwen4.VOCAB)

    assert lib.odana_model_load_fast(str(q4.path).encode()) == 0, _err(lib, lib.odana_model_error)
    got = _run_logits(lib, prompt, tiny_qwen4.VOCAB)
    assert _max_rel(got, ref) < 5e-3


def test_cpu_fast_inkling_matches_oracle_and_vulkan(tmp_path_factory, monkeypatch):
    from tests import inkling_reference
    from tools import build

    try:
        vk_lib_path = build.build_vulkan(tmp_path_factory.mktemp("cpu_fast_ink_vk"))["lib"]
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")

    ink = tiny_inkling.write(tmp_path_factory.mktemp("tiny_ink") / "tiny-inkling.gguf")
    prompt = [1, 2, 3, 4, 5, 6]
    oracle_all = inkling_reference.Oracle(ink.weights).forward(prompt)[-1].astype(
        np.float32
    )

    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    lib = _load_lib(vk_lib_path)
    assert lib.odana_model_load_fast(str(ink.path).encode()) == 0, _err(
        lib, lib.odana_model_error
    )
    fast_logits = _run_logits(lib, prompt, tiny_inkling.VOCAB_UNPADDED)
    assert _max_rel(fast_logits, oracle_all) < 5e-3

    assert lib.odana_model_load_ex(str(ink.path).encode(), 1, 0, 0) == 0, _err(
        lib, lib.odana_model_error
    )
    vk_logits = _run_logits(lib, prompt, tiny_inkling.VOCAB_UNPADDED)
    assert np.all(np.isfinite(vk_logits))
    assert _max_rel(fast_logits, vk_logits) < 5e-3
