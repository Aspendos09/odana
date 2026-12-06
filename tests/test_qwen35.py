"""Tests for the Qwen3.5 graph (core/models/qwen35) on the CPU reference backend.

What it checks (ARCHITECTURE 4.6, 8.0.1 layer T1):
  - Q5_K rows dequantize like gguf-py (Qwen3.5 stores attn_qkv and ssm_out as Q5_K).
  - On the tiny random qwen35 model (tests/tiny_qwen35.py), the engine's logits
    equal the independent numpy oracle (tests/qwen35_reference.py): after a
    prompt that spans two CPU chunks (so conv and recurrent state cross a chunk
    boundary) and after each greedy decode step.
  - A prompt in one call equals the same tokens one step at a time.
  - Position 0 restarts the sequence (states reset); a gap in positions is
    rejected, since recurrent state cannot be rewound.
  - real_models: Qwen3.5-4B on the CPU answers "The capital of France is" with
    "Paris" (smoke test only; large-model correctness is layers T2/T3).

How it runs: the native shared library (tools/build.py build_native) through
ctypes, CPU only.

Extending: the same tests against a GPU backend compare it with the CPU (or the
oracle) once that backend supports the recurrent operations.
"""

import ctypes
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFReader
from gguf.quants import dequantize

from tests import tiny_qwen35
from tests.qwen35_reference import Qwen35Reference

CPU_CHUNK = 64  # native/engine kMaxBatchCpu: prompt tokens per CPU chunk
PROMPT = [
    int(t)
    for t in np.random.default_rng(7).integers(1, tiny_qwen35.VOCAB, CPU_CHUNK + 6)
]
DECODE_STEPS = 3
# max |engine - oracle| relative to max |oracle|. Measured float32-vs-float64
# error on the tiny model is ~1e-6 (scratch/qwen35_baseline_error.py); 10x
# margin. 1e-3 was too loose: a wrong value-to-key head mapping gave 1.2e-3.
TOLERANCE = 1e-5
REAL_MODEL = Path.home() / "models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf"
GENERATED_TOKENS = 6


def load(tmp_path_factory, model: Path):
    """A fresh native library (its own engine) with model loaded on the CPU."""
    from tools import build

    try:
        paths = build.build_native(tmp_path_factory.mktemp("native35"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    lib = ctypes.CDLL(str(paths["lib"]))
    lib.odana_model_load.restype = ctypes.c_int32
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_dequantize.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_void_p,
    ]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_forward.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_step.restype = ctypes.c_int32
    lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
    if lib.odana_model_load(str(model).encode()) != 0:
        message = ctypes.create_string_buffer(256)
        n = int(lib.odana_model_error(message, 256))
        pytest.fail(f"load failed: {message.raw[:n].decode()}")
    return lib


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> Path:
    return tiny_qwen35.write(tmp_path_factory.mktemp("tiny35") / "tiny-qwen35.gguf")


@pytest.fixture(scope="module")
def engine(tmp_path_factory, tiny_model):
    return load(tmp_path_factory, tiny_model)


@pytest.fixture(scope="module")
def oracle_logits(tiny_model) -> np.ndarray:
    """Oracle logits after each prompt token and each greedy decode step."""
    oracle = Qwen35Reference(tiny_model)
    logits = list(oracle.run(PROMPT))
    for _ in range(DECODE_STEPS):
        logits.append(oracle.step(int(np.argmax(logits[-1]))))
    return np.stack(logits)


def forward(lib, tokens: list[int], first_position: int) -> int:
    ids = (ctypes.c_int32 * len(tokens))(*tokens)
    return lib.odana_model_forward(ids, len(tokens), first_position)


def logits(lib) -> np.ndarray:
    out = np.zeros(tiny_qwen35.VOCAB, dtype=np.float32)
    assert lib.odana_model_logits(out.ctypes.data, out.size) == out.size
    return out


def assert_close(actual: np.ndarray, expected: np.ndarray) -> None:
    error = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
    assert error <= TOLERANCE, f"relative error {error:.2e}"


def test_q5k_dequantize_matches_gguf_py(engine, tiny_model):
    tensor = next(
        t for t in GGUFReader(tiny_model).tensors if t.name == "blk.0.attn_qkv.weight"
    )
    raw = np.ascontiguousarray(np.asarray(tensor.data)[:3])
    expected = dequantize(raw, tensor.tensor_type).reshape(-1)
    out = np.zeros(expected.size, dtype=np.float32)

    engine.odana_dequantize(
        int(tensor.tensor_type), raw.ctypes.data, expected.size, out.ctypes.data
    )

    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-7)


def test_prompt_and_decode_match_oracle(engine, oracle_logits):
    next_token = forward(engine, PROMPT, 0)
    assert_close(logits(engine), oracle_logits[len(PROMPT) - 1])
    for step in range(DECODE_STEPS):
        assert next_token == int(np.argmax(oracle_logits[len(PROMPT) - 1 + step]))
        next_token = engine.odana_model_step(next_token, len(PROMPT) + step)
        assert_close(logits(engine), oracle_logits[len(PROMPT) + step])


def test_prompt_in_one_call_equals_steps(engine):
    forward(engine, PROMPT, 0)
    batched = logits(engine)
    for position, token in enumerate(PROMPT):
        engine.odana_model_step(token, position)

    np.testing.assert_allclose(
        logits(engine), batched, rtol=1e-5, atol=1e-5 * np.abs(batched).max()
    )


def test_position_zero_restarts_sequence(engine):
    forward(engine, PROMPT[:10], 0)
    first = logits(engine)
    forward(engine, PROMPT[:10], 0)

    np.testing.assert_array_equal(logits(engine), first)


def test_position_gap_is_rejected(engine):
    forward(engine, PROMPT[:10], 0)

    assert forward(engine, PROMPT[10:12], 15) == -1


@pytest.mark.real_models
@pytest.mark.skipif(not REAL_MODEL.exists(), reason=f"no {REAL_MODEL}")
def test_real_model_knows_paris(tmp_path_factory):
    lib = load(tmp_path_factory, REAL_MODEL)
    lib.odana_tokenize.restype = ctypes.c_double
    lib.odana_tokenize.argtypes = [
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_token_text.restype = ctypes.c_double
    lib.odana_token_text.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_double]
    raw = b"The capital of France is"
    ids = (ctypes.c_int32 * 64)()
    prompt = list(ids[: int(lib.odana_tokenize(raw, len(raw), ids, 64))])

    next_token = forward(lib, prompt, 0)
    generated = []
    for step in range(GENERATED_TOKENS):
        generated.append(next_token)
        next_token = lib.odana_model_step(next_token, len(prompt) + step)

    buffer = ctypes.create_string_buffer(256)
    parts = []
    for token in generated:  # fill the buffer first, then read it
        size = int(lib.odana_token_text(token, buffer, 256))
        parts.append(buffer.raw[:size])
    text = b"".join(parts)
    assert b"Paris" in text, text
