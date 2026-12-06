"""Layer T2 of the large-model test strategy for Qwen3.5 (ARCHITECTURE 8.0.1).

What it checks:
  - `override-kv` (ARCHITECTURE 4.1): `qwen35.block_count=int:L` makes the
    engine run only the first L blocks of a file. On the tiny model (fast, in
    the default suite) the engine with block_count=2 matches the numpy oracle
    limited to 2 layers; malformed lines, keys the qwen35 table does not read
    and type mismatches are load errors, never silently ignored.
  - real_models: the real Qwen3.5-4B-Q4_K_M with only its first 4 blocks
    (3 Gated DeltaNet + 1 gated attention) plus output norm and head, on the
    CPU engine, gives the same logits as the float64 oracle (same 4 layers,
    weights dequantized by gguf-py) for a short prompt and a few greedy
    decode steps.

How it runs: the native shared library (tools/build.py build_native) through
ctypes, CPU only. The oracle dequantizes the 248k x 2560 embedding to float64:
the real-model test takes ~32 s and peaks at ~12 GB RAM (measured), almost all
of it the oracle; the engine slice runs in seconds.

Extending: the same slice on the Vulkan backend (odana_model_load_override
with use_vulkan=1) once it supports qwen35; other architectures get a slice
test when their config table takes overrides.
"""

import ctypes
from pathlib import Path

import numpy as np
import pytest

from tests import tiny_qwen35
from tests.qwen35_reference import Qwen35Reference

REAL_MODEL = Path.home() / "models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf"
SLICE_LAYERS = 4  # 3 DeltaNet + 1 gated attention: every mixer type once
TINY_SLICE_LAYERS = 2  # tiny model has 4; 2 keeps only DeltaNet blocks
PROMPT_TEXT = b"The quick brown fox jumps over the lazy dog"
DECODE_STEPS = 3
TINY_PROMPT = [3, 17, 99, 4, 250, 8, 61, 200]
# max |engine - oracle| / max |oracle|. Tiny model: same bound as
# tests/test_qwen35.py (measured ~1e-6, 10x margin).
TINY_TOLERANCE = 1e-5
# Real 4-block slice, measured 2026-12-06 (CPU engine float32 vs float64
# oracle, 10-token prompt + 3 decode steps): 2.3e-6, 3.1e-6, 2.8e-6, 3.4e-6.
# About 3x the tiny model's error (2560-wide sums, real activation outliers);
# 10x margin over the worst step. A real bug moves it by >= 1e-3 (a wrong head
# mapping on the tiny model gave 1.2e-3, ARCHITECTURE 8.0.1).
REAL_TOLERANCE = 3e-5


def load_library(tmp_path_factory):
    """A fresh native library (its own engine) with the C API typed."""
    from tools import build

    try:
        paths = build.build_native(tmp_path_factory.mktemp("native35slice"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    lib = ctypes.CDLL(str(paths["lib"]))
    lib.odana_model_load_override.restype = ctypes.c_int32
    lib.odana_model_load_override.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
    ]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_forward.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_step.restype = ctypes.c_int32
    lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_tokenize.restype = ctypes.c_double
    lib.odana_tokenize.argtypes = [
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    return lib


def load(lib, model: Path, overrides: str) -> str:
    """Loads model on the CPU with overrides; "" on success, else the error."""
    if lib.odana_model_load_override(str(model).encode(), overrides.encode(), 0) == 0:
        return ""
    message = ctypes.create_string_buffer(512)
    n = int(lib.odana_model_error(message, 512))
    return message.raw[:n].decode()


def logits(lib) -> np.ndarray:
    size = int(lib.odana_model_logits(None, 0))
    out = np.zeros(size, dtype=np.float32)
    assert lib.odana_model_logits(out.ctypes.data, out.size) == out.size
    return out


def relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


def run_engine(lib, prompt: list[int], steps: int) -> np.ndarray:
    """Engine logits after the prompt and after each greedy decode step."""
    ids = (ctypes.c_int32 * len(prompt))(*prompt)
    next_token = lib.odana_model_forward(ids, len(prompt), 0)
    assert next_token >= 0
    out = [logits(lib)]
    for step in range(steps):
        next_token = lib.odana_model_step(next_token, len(prompt) + step)
        assert next_token >= 0
        out.append(logits(lib))
    return np.stack(out)


def run_oracle(model: Path, layers: int, prompt: list[int], steps: int) -> np.ndarray:
    """Oracle logits at the same points as run_engine, following its own
    greedy choices."""
    oracle = Qwen35Reference(model, layers=layers)
    out = [oracle.run(prompt)[-1]]
    for _ in range(steps):
        out.append(oracle.step(int(np.argmax(out[-1]))))
    return np.stack(out)


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    return load_library(tmp_path_factory)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> Path:
    return tiny_qwen35.write(tmp_path_factory.mktemp("tiny35s") / "tiny-qwen35.gguf")


def test_block_count_override_matches_oracle_slice(lib, tiny_model):
    assert load(lib, tiny_model, f"qwen35.block_count=int:{TINY_SLICE_LAYERS}") == ""
    engine = run_engine(lib, TINY_PROMPT, DECODE_STEPS)
    oracle = run_oracle(tiny_model, TINY_SLICE_LAYERS, TINY_PROMPT, DECODE_STEPS)

    for position in range(DECODE_STEPS + 1):
        assert int(np.argmax(engine[position])) == int(np.argmax(oracle[position]))
        error = relative_error(engine[position], oracle[position])
        assert error <= TINY_TOLERANCE, f"step {position}: {error:.2e}"


def test_override_changes_the_model(lib, tiny_model):
    """The slice differs from the full model by far more than float error, so
    the override took effect (measured: 1.8e-3; the tiny model's small random
    weights make its last two blocks a small correction)."""
    assert load(lib, tiny_model, "") == ""
    full = run_engine(lib, TINY_PROMPT, 0)[0]
    assert load(lib, tiny_model, f"qwen35.block_count=int:{TINY_SLICE_LAYERS}") == ""
    sliced = run_engine(lib, TINY_PROMPT, 0)[0]

    assert relative_error(sliced, full) > 10 * TINY_TOLERANCE


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ("qwen35.block_count", "KEY=TYPE:VALUE"),  # no '='
        ("qwen35.block_count=int4", "KEY=TYPE:VALUE"),  # no ':'
        ("qwen35.block_count=long:4", "type"),  # unknown type
        ("qwen35.block_count=int:four", "value"),  # not a number
        ("qwen35.no_such_key=int:4", "qwen35.no_such_key"),  # not in the table
        ("qwen35.block_count=float:4.0", "qwen35.block_count"),  # type mismatch
        ("qwen35.block_count=int:2,qwen35.rope.freq_base=str:x", "freq_base"),
    ],
)
def test_bad_override_is_a_load_error(lib, tiny_model, overrides, message):
    error = load(lib, tiny_model, overrides)

    assert error.startswith("override-kv"), error
    assert message in error, error


def test_inconsistent_override_is_rejected(lib, tiny_model):
    """An override that breaks a size invariant fails like a bad file would."""
    assert load(lib, tiny_model, "qwen35.ssm.inner_size=int:3") != ""


@pytest.mark.real_models
@pytest.mark.skipif(not REAL_MODEL.exists(), reason=f"no {REAL_MODEL}")
def test_real_weight_slice_matches_oracle(lib):
    assert load(lib, REAL_MODEL, f"qwen35.block_count=int:{SLICE_LAYERS}") == ""
    ids = (ctypes.c_int32 * 64)()
    prompt = list(
        ids[: int(lib.odana_tokenize(PROMPT_TEXT, len(PROMPT_TEXT), ids, 64))]
    )
    assert 6 <= len(prompt) <= 12, prompt

    engine = run_engine(lib, prompt, DECODE_STEPS)
    oracle = run_oracle(REAL_MODEL, SLICE_LAYERS, prompt, DECODE_STEPS)

    errors = [relative_error(e, o) for e, o in zip(engine, oracle)]
    print(f"4-block slice relative errors: {[f'{e:.2e}' for e in errors]}")
    for position in range(DECODE_STEPS + 1):
        assert int(np.argmax(engine[position])) == int(np.argmax(oracle[position]))
    assert max(errors) <= REAL_TOLERANCE, errors
