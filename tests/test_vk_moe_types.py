"""Tests for Vulkan ternary/1-bit linear_iq and Q5_K/Q6_K/Q8_0/MXFP4 MoE types
(Step 3.1, Milestone D):

  - Verifies Q5_K, Q6_K, Q8_0, and MXFP4 split-expert MoE (Qwen4-style) on
    Vulkan Lavapipe against the CPU reference backend.
  - Verifies all four ternary/1-bit/INT8 extended codecs (PTQ1_0=1001,
    Q1_0_G128=1002, PUP_TERNARY=1003, PUP_INT8=1004) on Vulkan Lavapipe via
    odana_kernel_check against odana_dequantize (< 1e-4).
"""

import ctypes
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from gguf import GGMLQuantizationType as Q

from tests import gguf_builder as gb
from tests import tiny_qwen4
from tests.test_vk_quant_types import MXFP4, _mxfp4

ROOT = Path(__file__).resolve().parent.parent
VK_LIB_PATH = ROOT / "dist" / "libodana_vk.so"
KCHECK_PATH = ROOT / "dist" / "odana_kernel_check"

I32 = ctypes.c_int32
CODEC_PTQ1_0 = 1001
CODEC_Q1_0_G128 = 1002
CODEC_PUP_TERNARY = 1003
CODEC_PUP_INT8 = 1004


def _load_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_load.restype = I32
    lib.odana_model_load_ex.argtypes = [ctypes.c_char_p, I32, I32, I32]
    lib.odana_model_load_ex.restype = I32
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_forward.argtypes = [ctypes.c_void_p, I32, I32]
    lib.odana_model_forward.restype = I32
    lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_dequantize.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.odana_dequantize.restype = None
    return lib


def _err(lib: ctypes.CDLL) -> str:
    n = int(lib.odana_model_error(None, 0))
    if n <= 0:
        return ""
    buf = ctypes.create_string_buffer(n)
    lib.odana_model_error(buf, n)
    return buf.raw[:n].decode("utf-8", errors="replace")


def _run_logits(lib: ctypes.CDLL, ids: list[int], vocab: int) -> np.ndarray:
    arr = (I32 * len(ids))(*ids)
    assert int(lib.odana_model_forward(arr, len(ids), 0)) >= 0
    out = np.zeros(vocab, dtype=np.float32)
    assert int(lib.odana_model_logits(out.ctypes.data, out.size)) == vocab
    return out


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(1e-6, float(np.max(np.abs(b)))))


def _make_ternary_bytes(codec: int, rows: int, cols: int, seed: int = 42) -> bytes:
    rng = np.random.default_rng(seed)
    total = rows * cols
    if codec == CODEC_PTQ1_0:
        blocks = total // 128
        out = bytearray()
        for _ in range(blocks):
            out += rng.integers(0, 243, size=26, dtype=np.uint8).tobytes()
            out += struct.pack("<e", float(rng.uniform(0.05, 0.25)))
        return bytes(out)
    if codec == CODEC_Q1_0_G128:
        blocks = total // 128
        out = bytearray()
        for _ in range(blocks):
            out += rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
            out += struct.pack("<e", float(rng.uniform(0.05, 0.25)))
        return bytes(out)
    if codec == CODEC_PUP_TERNARY:
        blocks = total // 256
        out = bytearray()
        for _ in range(blocks):
            out += rng.integers(0, 243, size=52, dtype=np.uint8).tobytes()
            out += struct.pack("<e", float(rng.uniform(0.05, 0.25)))
            out += rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        return bytes(out)
    if codec == CODEC_PUP_INT8:
        blocks = total // 128
        out = bytearray()
        for _ in range(blocks):
            out += rng.integers(0, 255, size=128, dtype=np.uint8).tobytes()
            out += struct.pack("<e", float(rng.uniform(0.005, 0.02)))
        return bytes(out)
    raise ValueError(codec)


def test_vk_qwen4_split_moe_q5k_q6k_q8_0_mxfp4(tmp_path, monkeypatch):
    if not VK_LIB_PATH.exists():
        pytest.skip(f"{VK_LIB_PATH} not built")
    orig_g = list(tiny_qwen4.GATE_TYPES)
    orig_u = list(tiny_qwen4.UP_TYPES)
    orig_d = list(tiny_qwen4.DOWN_TYPES)
    orig_matrix = tiny_qwen4._matrix

    def _patched_matrix(w, name, qtype, rows, cols, extra=()):
        if qtype == MXFP4:
            count = rows * int(np.prod(extra)) if extra else rows
            w.raw(name, [cols, rows, *extra], MXFP4, _mxfp4(w.rng, count * cols // 32))
            return
        orig_matrix(w, name, qtype, rows, cols, extra)

    try:
        tiny_qwen4.GATE_TYPES[:] = [int(Q.Q5_K), int(Q.Q6_K), int(Q.Q8_0), MXFP4]
        tiny_qwen4.UP_TYPES[:] = [int(Q.Q6_K), int(Q.Q8_0), MXFP4, int(Q.Q5_K)]
        tiny_qwen4.DOWN_TYPES[:] = [int(Q.Q8_0), MXFP4, int(Q.Q5_K), int(Q.Q6_K)]
        tiny_qwen4._matrix = _patched_matrix
        # tiny_qwen4._moe calls w.matrix directly for ffn_down_exps; write MXFP4
        # via _patched_matrix by temporarily wrapping _Writer.matrix too.
        orig_writer_matrix = tiny_qwen4._Writer.matrix

        def _patched_writer_matrix(self, name, qtype, rows, cols, extra=(), **kwargs):
            if qtype == MXFP4:
                count = rows * int(np.prod(extra)) if extra else rows
                self.raw(
                    name,
                    [cols, rows, *extra],
                    MXFP4,
                    _mxfp4(self.rng, count * cols // 32),
                )
                return
            orig_writer_matrix(self, name, qtype, rows, cols, extra, **kwargs)

        tiny_qwen4._Writer.matrix = _patched_writer_matrix
        try:
            q4 = tiny_qwen4.write(tmp_path / "q4_moe_types.gguf")
        finally:
            tiny_qwen4._Writer.matrix = orig_writer_matrix
            tiny_qwen4._matrix = orig_matrix
    finally:
        tiny_qwen4.GATE_TYPES[:] = orig_g
        tiny_qwen4.UP_TYPES[:] = orig_u
        tiny_qwen4.DOWN_TYPES[:] = orig_d

    prompt = [3, 50, 7, 120, 9, 15]
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    lib = _load_lib(VK_LIB_PATH)
    assert lib.odana_model_load(str(q4.path).encode()) == 0, _err(lib)
    cpu_ref = _run_logits(lib, prompt, tiny_qwen4.VOCAB)

    assert lib.odana_model_load_ex(str(q4.path).encode(), 1, 0, 0) == 0, _err(lib)
    vk_got = _run_logits(lib, prompt, tiny_qwen4.VOCAB)
    assert np.all(np.isfinite(vk_got))
    assert _max_rel(vk_got, cpu_ref) < 1e-4


@pytest.mark.parametrize(
    "codec",
    [CODEC_PTQ1_0, CODEC_Q1_0_G128, CODEC_PUP_TERNARY, CODEC_PUP_INT8],
    ids=["ptq1_0", "q1_0_g128", "pup_ternary", "pup_int8"],
)
def test_vk_linear_ternary_codecs_match_cpu_dequant(tmp_path, codec):
    if not VK_LIB_PATH.exists() or not KCHECK_PATH.exists():
        pytest.skip("dist/libodana_vk.so or dist/odana_kernel_check not built")
    rows, cols, n_tokens = 16, 256, 3
    raw = _make_ternary_bytes(codec, rows, cols, seed=100 + codec)

    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.tensor(b"w", [cols, rows], codec, 0)
    w_path = tmp_path / f"w_{codec}.gguf"
    w_path.write_bytes(g.build(data=raw))

    rng = np.random.default_rng(77)
    x = rng.standard_normal((n_tokens, cols)).astype("<f4")
    x_path = tmp_path / "x.bin"
    y_path = tmp_path / "y.bin"
    x_path.write_bytes(x.tobytes())

    env = {**os.environ, "ODANA_VK_DEVICE": "cpu"}
    res = subprocess.run(
        [str(KCHECK_PATH), str(w_path), str(x_path), str(n_tokens), str(y_path), "--vulkan"],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    vk_y = np.fromfile(y_path, dtype="<f4").reshape(n_tokens, rows)

    lib = _load_lib(VK_LIB_PATH)
    w_f32 = np.zeros(rows * cols, dtype=np.float32)
    raw_buf = ctypes.create_string_buffer(raw, len(raw))
    lib.odana_dequantize(
        codec,
        raw_buf,
        float(rows * cols),
        w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    ref_y = (x.astype(np.float64) @ w_f32.reshape(rows, cols).astype(np.float64).T).astype(
        np.float32
    )
    assert _max_rel(vk_y, ref_y) < 1e-4
