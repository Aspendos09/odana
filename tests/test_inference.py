"""Tests for the minimal native inference path (native/engine, ARCHITECTURE 4.3).

What it checks, on Qwen3-1.7B in ~/models (skipped when the file is absent):
  - Row dequantization (Q4_K, Q6_K, F32) equals gguf-py's dequantize on real
    tensors of the model.
  - Tokenizer: special tokens are single ids; text survives encode/decode.
  - Greedy generation answers "The capital of France is" with "Paris".

How it runs: the native shared library from tools/build.py (build_native),
through ctypes. CPU only; the model file is memory-mapped, never copied.

Extending: a new architecture gets its own generation test; a new quant type a
dequantize case.
"""

import ctypes
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFReader
from gguf.quants import dequantize

MODEL = Path.home() / "models/qwen3-1.7b/Qwen3-1.7B-Q4_K_M.gguf"
ROWS_CHECKED = 3  # rows per tensor compared with gguf-py
CHAT_TEXTS = ["Hello world", "Merhaba dünya, nasılsın?", "x = 3.14;\n  y(x)\n"]
GENERATED_TOKENS = 6

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason=f"no {MODEL}")


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    """The native engine with Qwen3-1.7B loaded."""
    from tools import build

    try:
        paths = build.build_native(tmp_path_factory.mktemp("native"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    lib = ctypes.CDLL(str(paths["lib"]))
    lib.odana_model_load.restype = ctypes.c_int32
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_dequantize.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_void_p,
    ]
    lib.odana_tokenize.restype = ctypes.c_double
    lib.odana_tokenize.argtypes = [
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_token_text.restype = ctypes.c_double
    lib.odana_token_text.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_step.restype = ctypes.c_int32
    lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
    assert lib.odana_model_load(str(MODEL).encode()) == 0
    return lib


def tokenize(lib, text: str) -> list[int]:
    raw = text.encode()
    out = (ctypes.c_int32 * 4096)()
    n = int(lib.odana_tokenize(raw, len(raw), out, 4096))
    return list(out[:n])


def detokenize(lib, ids: list[int]) -> str:
    buffer = ctypes.create_string_buffer(256)
    parts = []
    for token in ids:
        n = int(lib.odana_token_text(token, buffer, 256))
        parts.append(buffer.raw[:n])
    return b"".join(parts).decode("utf-8", errors="replace")


@pytest.mark.parametrize(
    "name", ["blk.0.attn_q.weight", "blk.0.attn_v.weight", "output_norm.weight"]
)
def test_dequantize_matches_gguf_py(engine, name):
    tensor = next(t for t in GGUFReader(MODEL).tensors if t.name == name)
    row_values = int(tensor.shape[0])
    rows = np.asarray(tensor.data).reshape(-1, np.asarray(tensor.data).shape[-1])
    raw = np.ascontiguousarray(rows[: min(ROWS_CHECKED, rows.shape[0])])
    expected = dequantize(raw, tensor.tensor_type).reshape(-1)
    out = np.zeros(expected.size, dtype=np.float32)

    engine.odana_dequantize(
        int(tensor.tensor_type), raw.ctypes.data, expected.size, out.ctypes.data
    )

    assert expected.size % row_values == 0
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-7)


def test_special_tokens_are_single_ids(engine):
    ids = tokenize(engine, "<|im_start|>user\nhi<|im_end|>")

    assert ids[0] == 151644 and ids[-1] == 151645  # Qwen ChatML ids
    assert len(ids) <= 6


@pytest.mark.parametrize("text", CHAT_TEXTS)
def test_tokenize_round_trip(engine, text):
    ids = tokenize(engine, text)

    assert 0 < len(ids) < len(text.encode())
    assert detokenize(engine, ids) == text


def test_greedy_generation_knows_paris(engine):
    prompt = tokenize(engine, "The capital of France is")
    next_token = 0
    for position, token in enumerate(prompt):
        next_token = engine.odana_model_step(token, position)
    generated = []
    for step in range(GENERATED_TOKENS):
        generated.append(next_token)
        next_token = engine.odana_model_step(next_token, len(prompt) + step)

    assert "Paris" in detokenize(engine, generated)
