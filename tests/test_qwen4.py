"""Tests for the Qwen4 graph (core/models/qwen4exp) on the CPU reference backend.

What it checks (ARCHITECTURE 4.10.1 steps a-c, layer T1 of 8.0.1):
  - On the tiny random qwen4exp model (tests/tiny_qwen4.py) the engine's
    logits equal the independent numpy oracle (tests/qwen4_reference.py) after
    a 16-token prompt and after each greedy decode step. The prompt runs in
    chunks of 5 (ODANA_MAX_BATCH), so DeltaNet, PLE conv and indexer state
    cross chunk boundaries; it holds EOS tokens (the PLE n-gram cut) and is
    longer than the indexer budget, so the QSA block selection is exercised.
  - A prompt in one call equals the same tokens one step at a time.
  - Position 0 restarts the sequence; a gap in positions is rejected.
  - A split model (two "-0000k-of-00002" parts, the PLE table in the second)
    loads from its first part and gives the same logits.

How it runs: the native shared library (tools/build.py build_native) through
ctypes, CPU only.

Extending: the Vulkan backend runs the same comparison through odana_eval
(tests/test_vk_qwen4.py).
"""

import ctypes
import os
from pathlib import Path

import numpy as np
import pytest

from tests import tiny_qwen4
from tests.qwen4_reference import Qwen4Reference

CHUNK = "5"  # ODANA_MAX_BATCH: prompt tokens per chunk
PROMPT = [3, 50, 7, 120, 9, 9, 200, 7, 7, 15, 260, 31, 44, 5, 99, 18]
DECODE_STEPS = 3
# max |engine - oracle| relative to max |oracle|. FP32 against float64:
# measured 3.4e-6 .. 9.2e-6 over the prompt and decode rows (2026-12-16,
# scratch/qwen4_cpu_error.py); the gate is ~5x that. A wrong stream, head or
# block mapping moves the logits by > 1e-1 (scratch/qwen4_oracle_probe.py:
# one layer fewer changes them by > 100%; dense instead of selected
# attention by 15-88% on the rows past the budget).
TOLERANCE = 5e-5


def load(tmp_path_factory, model: Path):
    """A fresh native library (its own engine) with model loaded on the CPU."""
    from tools import build

    try:
        paths = build.build_native(tmp_path_factory.mktemp("native4"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    lib = ctypes.CDLL(str(paths["lib"]))
    lib.odana_model_load.restype = ctypes.c_int32
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_forward.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_step.restype = ctypes.c_int32
    lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
    os.environ["ODANA_MAX_BATCH"] = CHUNK
    try:
        status = lib.odana_model_load(str(model).encode())
    finally:
        del os.environ["ODANA_MAX_BATCH"]
    if status != 0:
        message = ctypes.create_string_buffer(256)
        n = int(lib.odana_model_error(message, 256))
        pytest.fail(f"load failed: {message.raw[:n].decode()}")
    return lib


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> tiny_qwen4.TinyQwen4:
    return tiny_qwen4.write(tmp_path_factory.mktemp("tiny4") / "tiny-qwen4.gguf")


@pytest.fixture(scope="module")
def engine(tmp_path_factory, tiny):
    return load(tmp_path_factory, tiny.path)


@pytest.fixture(scope="module")
def oracle_logits(tiny) -> np.ndarray:
    """Oracle logits after each prompt token and each greedy decode step."""
    oracle = Qwen4Reference(tiny.path)
    rows = list(oracle.run(PROMPT))
    for _ in range(DECODE_STEPS):
        rows.append(oracle.step(int(np.argmax(rows[-1]))))
    return np.stack(rows)


def forward(lib, tokens: list[int], first_position: int) -> int:
    ids = (ctypes.c_int32 * len(tokens))(*tokens)
    return lib.odana_model_forward(ids, len(tokens), first_position)


def logits(lib) -> np.ndarray:
    out = np.zeros(tiny_qwen4.VOCAB, dtype=np.float32)
    assert lib.odana_model_logits(out.ctypes.data, out.size) == out.size
    return out


def assert_close(actual: np.ndarray, expected: np.ndarray) -> None:
    error = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
    assert error <= TOLERANCE, f"relative error {error:.2e}"


def run_and_compare(lib, oracle: np.ndarray) -> None:
    next_token = forward(lib, PROMPT, 0)
    assert_close(logits(lib), oracle[len(PROMPT) - 1])
    for step in range(DECODE_STEPS):
        assert next_token == int(np.argmax(oracle[len(PROMPT) - 1 + step]))
        next_token = lib.odana_model_step(next_token, len(PROMPT) + step)
        assert_close(logits(lib), oracle[len(PROMPT) + step])


IQ1_M = 29
IQ3_S = 21
DEQUANT_BLOCKS = 6  # super-blocks per type checked against gguf-py
IQ1M_BYTES = 56


def iq1m_blocks(rng, n: int) -> np.ndarray:
    """Random IQ1_M blocks whose fp16 super-block scale (spread over the top
    nibbles of the 4 scale words) is a finite value in 0.001 .. 0.004."""
    blocks = rng.integers(0, 256, size=(n, IQ1M_BYTES), dtype=np.uint8)
    d = rng.uniform(0.001, 0.004, size=n).astype(np.float16).view(np.uint16)
    scales = blocks[:, 48:56].copy().view("<u2")  # 4 uint16 words
    for k in range(4):
        nibble = (d >> (4 * k)) & 0xF
        scales[:, k] = (scales[:, k] & 0x0FFF) | (nibble << 12)
    blocks[:, 48:56] = scales.view(np.uint8).reshape(n, 8)
    return blocks


@pytest.mark.parametrize(
    "qtype", [tiny_qwen4.IQ2_XXS, tiny_qwen4.IQ2_XS, tiny_qwen4.IQ2_S, tiny_qwen4.IQ1_S, IQ1_M,
              tiny_qwen4.IQ3_XXS, IQ3_S, tiny_qwen4.IQ4_NL],
    ids=["iq2_xxs", "iq2_xs", "iq2_s", "iq1_s", "iq1_m", "iq3_xxs", "iq3_s", "iq4_nl"],
)
def test_iquant_dequantize_matches_gguf_py(tmp_path_factory, qtype):
    from gguf.quants import dequantize

    from tests.test_vk_quant_types import BLOCKS
    from tools import build

    try:
        engine = ctypes.CDLL(str(build.build_native(tmp_path_factory.mktemp("deq"))["lib"]))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    rng = np.random.default_rng(qtype)
    if qtype == IQ1_M:
        values, raw = 256, iq1m_blocks(rng, DEQUANT_BLOCKS)
    else:
        values, _, make = BLOCKS[qtype]
        raw = make(rng, DEQUANT_BLOCKS)
    raw = np.ascontiguousarray(raw.reshape(DEQUANT_BLOCKS, -1))
    expected = dequantize(raw, qtype).reshape(-1)
    out = np.zeros(expected.size, dtype=np.float32)
    engine.odana_dequantize.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p]

    engine.odana_dequantize(qtype, raw.ctypes.data, expected.size, out.ctypes.data)

    assert expected.size == DEQUANT_BLOCKS * values
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-7)


def test_prompt_and_decode_match_oracle(engine, oracle_logits):
    run_and_compare(engine, oracle_logits)


def test_prompt_in_one_call_equals_steps(engine):
    forward(engine, PROMPT, 0)
    batched = logits(engine)
    for position, token in enumerate(PROMPT):
        engine.odana_model_step(token, position)

    np.testing.assert_allclose(logits(engine), batched, rtol=1e-5, atol=1e-5 * np.abs(batched).max())


def test_position_zero_restarts_sequence(engine):
    forward(engine, PROMPT[:10], 0)
    first = logits(engine)
    forward(engine, PROMPT[:10], 0)

    np.testing.assert_array_equal(logits(engine), first)


def test_position_gap_is_rejected(engine):
    forward(engine, PROMPT[:10], 0)

    assert forward(engine, PROMPT[10:12], 15) == -1


def test_split_model_matches_oracle(tmp_path_factory, oracle_logits):
    split = tiny_qwen4.write(tmp_path_factory.mktemp("split4") / "tiny-qwen4.gguf", split=True)
    run_and_compare(load(tmp_path_factory, split.path), oracle_logits)
