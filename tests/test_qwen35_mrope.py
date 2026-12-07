"""Image tokens in the Qwen3.5 language model: Qwen35::ForwardEmbeddings with
interleaved M-RoPE positions (ARCHITECTURE 4.8), on the CPU reference
backend, against the numpy oracle (tests/qwen35_reference.py image()).

What it checks, on the tiny random qwen35 model (tests/tiny_qwen35.py):
  - text, then an "image" of 2 x 3 embedding rows, then text and greedy
    decode steps: the logits after each call equal the oracle's. The image
    rows use (t, y, x) positions and the text after it resumes at start +
    max(grid_h, grid_w), so wrong sections or a wrong text offset show up.
  - Embedding rows equal to token embeddings at text positions give the same
    logits as Forward on those tokens (the input path itself adds nothing).
  - Bad calls are refused: a position gap, n = 0.
  - A state snapshot taken after an image keeps the text RoPE offset: restored
    after an unrelated sequence (offset 0), the text after the image gives
    the same logits (the server's prefix cache relies on this).

Backends: the CPU reference and Vulkan exact on Lavapipe (ODANA_VK_DEVICE=cpu,
never the real GPU), whose KV RoPE kernel reads the table row separately
from the cache row (push constant table_first).

Extending: --fast on Vulkan (FP16 KV, Q8_1 inputs) needs the oracle's
q8_activations / fp16_kv modes, as tests/test_vulkan_qwen35.py.
"""

import os

import ctypes

import numpy as np
import pytest
from gguf import GGUFReader
from gguf.quants import dequantize

from tests import tiny_qwen35
from tests.qwen35_reference import Qwen35Reference

TOLERANCE = 1e-5  # as tests/test_qwen35.py: float32 vs float64
I32 = ctypes.c_int32
I32P = ctypes.POINTER(ctypes.c_int32)
F32P = ctypes.POINTER(ctypes.c_float)
PROMPT = [3, 17, 42, 99, 7]
AFTER = [11, 250, 64]
GRID_H, GRID_W = 2, 3


@pytest.fixture(scope="module", params=["cpu", "vulkan"])
def lib_and_model(tmp_path_factory, request):
    from tools import build

    try:
        if request.param == "cpu":
            paths = build.build_native(tmp_path_factory.mktemp("mrope"))
        else:
            paths = build.build_vulkan(tmp_path_factory.mktemp("mrope_vk"))
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")
    lib = ctypes.CDLL(str(paths["lib"]))
    load = lib.odana_model_load if request.param == "cpu" else lib.odana_model_load_vulkan
    load.restype = I32
    load.argtypes = [ctypes.c_char_p]
    lib.odana_model_forward.restype = I32
    lib.odana_model_forward.argtypes = [I32P, I32, I32]
    lib.odana_model_forward_embeddings.restype = I32
    lib.odana_model_forward_embeddings.argtypes = [F32P, I32, I32P, I32, I32]
    lib.odana_model_state_bytes.restype = ctypes.c_double
    lib.odana_model_state_save.restype = I32
    lib.odana_model_state_save.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_state_restore.restype = I32
    lib.odana_model_state_restore.argtypes = [ctypes.c_void_p, ctypes.c_double, I32]
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_model_logits.argtypes = [F32P, ctypes.c_double]
    model = tiny_qwen35.write(tmp_path_factory.mktemp("tiny35") / "tiny.gguf")
    saved = os.environ.get("ODANA_VK_DEVICE")
    os.environ["ODANA_VK_DEVICE"] = "cpu"  # Lavapipe, never the real GPU
    try:
        assert load(str(model).encode()) == 0
    finally:
        if saved is None:
            del os.environ["ODANA_VK_DEVICE"]
        else:
            os.environ["ODANA_VK_DEVICE"] = saved
    return lib, model


def forward(lib, tokens, first):
    ids = np.array(tokens, np.int32)
    return lib.odana_model_forward(ids.ctypes.data_as(I32P), len(tokens), first)


def forward_embeddings(lib, rows, positions, advance, first):
    rows = np.ascontiguousarray(rows, np.float32)
    pos = np.ascontiguousarray(positions, np.int32)
    return lib.odana_model_forward_embeddings(
        rows.ctypes.data_as(F32P), len(rows), pos.ctypes.data_as(I32P), advance, first
    )


def logits(lib):
    out = np.zeros(tiny_qwen35.VOCAB, np.float32)
    assert lib.odana_model_logits(out.ctypes.data_as(F32P), out.size) == out.size
    return out


def close(actual, expected):
    err = np.abs(actual - expected).max() / np.abs(expected).max()
    assert err < TOLERANCE, f"relative error {err:.3g}"


def grid_positions(gh, gw):
    """(n, 3) int32 (t, h, w) offsets, row-major over the merged grid."""
    return np.array([(0, y, x) for y in range(gh) for x in range(gw)], np.int32)


def test_image_between_text(lib_and_model):
    lib, model = lib_and_model
    oracle = Qwen35Reference(model)
    rows = np.random.default_rng(4).standard_normal((GRID_H * GRID_W, tiny_qwen35.HIDDEN)) * 0.5
    rows = rows.astype(np.float32)

    forward(lib, PROMPT, 0)
    close(logits(lib), oracle.run(PROMPT)[-1])

    token = forward_embeddings(lib, rows, grid_positions(GRID_H, GRID_W), max(GRID_H, GRID_W), len(PROMPT))
    expected = oracle.image(rows, GRID_H, GRID_W)
    close(logits(lib), expected)
    assert token == int(np.argmax(expected))

    position = len(PROMPT) + len(rows)
    token = forward(lib, AFTER, position)
    expected = oracle.run(AFTER)[-1]
    close(logits(lib), expected)
    position += len(AFTER)
    for _ in range(2):  # greedy decode after the image
        assert token == int(np.argmax(expected))
        expected = oracle.run([token])[-1]
        token = forward(lib, [token], position)
        position += 1
        close(logits(lib), expected)


def test_embeddings_equal_tokens(lib_and_model):
    lib, model = lib_and_model
    reader = GGUFReader(model)
    embd = next(t for t in reader.tensors if t.name == "token_embd.weight")
    table = dequantize(embd.data, embd.tensor_type).reshape(tiny_qwen35.VOCAB, -1)
    forward(lib, PROMPT, 0)
    via_tokens = logits(lib)
    sequential = np.array([(i, i, i) for i in range(len(PROMPT))], np.int32)
    forward_embeddings(lib, table[PROMPT], sequential, len(PROMPT), 0)
    np.testing.assert_allclose(logits(lib), via_tokens, rtol=0, atol=1e-6)


def test_refuses_bad_calls(lib_and_model):
    lib, _ = lib_and_model
    rows = np.zeros((2, tiny_qwen35.HIDDEN), np.float32)
    pos = grid_positions(1, 2)
    forward(lib, PROMPT, 0)
    assert forward_embeddings(lib, rows, pos, 2, len(PROMPT) + 3) == -1  # gap
    assert forward_embeddings(lib, rows[:0], pos[:0], 0, len(PROMPT)) == -1  # empty


def test_snapshot_keeps_rope_offset(lib_and_model):
    lib, _ = lib_and_model
    rows = np.random.default_rng(8).standard_normal((GRID_H * GRID_W, tiny_qwen35.HIDDEN))
    rows = (rows * 0.5).astype(np.float32)
    forward(lib, PROMPT, 0)
    forward_embeddings(lib, rows, grid_positions(GRID_H, GRID_W), max(GRID_H, GRID_W), len(PROMPT))
    position = len(PROMPT) + len(rows)
    size = int(lib.odana_model_state_bytes())
    state = np.zeros(size, np.uint8)
    assert lib.odana_model_state_save(state.ctypes.data, size) == 0
    forward(lib, AFTER, position)
    expected = logits(lib)
    forward(lib, PROMPT, 0)  # another sequence: offset back to 0
    assert lib.odana_model_state_restore(state.ctypes.data, size, position) == 0
    forward(lib, AFTER, position)
    np.testing.assert_array_equal(logits(lib), expected)
