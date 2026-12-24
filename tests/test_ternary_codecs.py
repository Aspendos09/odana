"""Tests for Od Ana custom ternary / 1-bit codecs and FWHT / Hadamard transforms.

Independent Python/NumPy references (no C++ logic reused) compared against
`odana_dequantize` and `odana_hadamard_rows` in dist/libodana_engine.so:
  - FWHT-128 (Bonsai)
  - Hadamard-512 + sign (Pack of Pups: Hadamard FIRST, then sign!)
  - PTQ1_0 (codec 1001)
  - Q1_0_g128 (codec 1002)
  - PUP_TERNARY (codec 1003, base-3 + 2-bit step codes)
  - PUP_INT8 (codec 1004)
  - PUP_ENGRAM (codec 1005)
"""

from __future__ import annotations

import ctypes
import math
import struct
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = ROOT / "dist" / "libodana.so"

CODEC_PTQ1_0 = 1001
CODEC_Q1_0_G128 = 1002
CODEC_PUP_TERNARY = 1003
CODEC_PUP_INT8 = 1004
CODEC_PUP_ENGRAM = 1005

DEFAULT_STEP_LEVELS = [-0.5, -0.15, 0.15, 0.5]


def _load_lib():
    if not LIB_PATH.exists():
        pytest.skip(f"{LIB_PATH} not built")
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.odana_dequantize.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.odana_dequantize.restype = None
    lib.odana_hadamard_rows.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.odana_hadamard_rows.restype = ctypes.c_int32
    return lib


def _pack_base3(trits: list[int]) -> bytes:
    """Packs trits in {-1, 0, +1}, 5 per byte LSB-first (0->-1, 1->0, 2->+1)."""
    out = bytearray()
    for i in range(0, len(trits), 5):
        v = 0
        mul = 1
        for t in trits[i : i + 5]:
            v += (t + 1) * mul
            mul *= 3
        out.append(v)
    return bytes(out)


def _hadamard_matrix(n: int) -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)


def test_hadamard_128_and_512_sign_order() -> None:
    lib = _load_lib()
    rng = np.random.default_rng(7)

    # FWHT-128 without signs.
    x128 = rng.standard_normal((3, 256)).astype(np.float32)
    out128 = np.zeros_like(x128)
    rc = lib.odana_hadamard_rows(
        x128.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        3,
        256,
        128,
        None,
        out128.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert rc == 0
    H128 = _hadamard_matrix(128)
    ref128 = np.zeros_like(x128)
    for r in range(3):
        for off in (0, 128):
            ref128[r, off : off + 128] = (
                H128 @ x128[r, off : off + 128].astype(np.float64)
            ).astype(np.float32)
    assert np.allclose(out128, ref128, atol=1e-5, rtol=1e-5)

    # Hadamard-512 WITH signs: Hadamard FIRST, then sign multiply!
    x512 = rng.standard_normal((2, 512)).astype(np.float32)
    signs = rng.choice([-1.0, 1.0], size=512).astype(np.float32)
    out512 = np.zeros_like(x512)
    rc = lib.odana_hadamard_rows(
        x512.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        2,
        512,
        512,
        signs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out512.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert rc == 0
    H512 = _hadamard_matrix(512)
    ref512 = np.stack(
        [
            ((H512 @ x512[r].astype(np.float64)) * signs.astype(np.float64)).astype(
                np.float32
            )
            for r in range(2)
        ]
    )
    wrong_order = np.stack(
        [
            (H512 @ (x512[r].astype(np.float64) * signs.astype(np.float64))).astype(
                np.float32
            )
            for r in range(2)
        ]
    )
    assert np.allclose(out512, ref512, atol=1e-5, rtol=1e-5)
    assert not np.allclose(out512, wrong_order, atol=1e-3)


def test_ptq1_0_and_pup_engram() -> None:
    lib = _load_lib()
    rng = np.random.default_rng(11)
    for codec in (CODEC_PTQ1_0, CODEC_PUP_ENGRAM):
        trits = rng.choice([-1, 0, 1], size=128).tolist()
        scale = np.float16(0.25)
        raw = _pack_base3(trits) + struct.pack("<H", int(scale.view(np.uint16)))
        assert len(raw) == 28
        out = np.zeros(128, dtype=np.float32)
        lib.odana_dequantize(
            codec,
            raw,
            128.0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        ref = np.array(trits, dtype=np.float32) * float(scale)
        assert np.allclose(out, ref, atol=1e-6)


def test_q1_0_g128() -> None:
    lib = _load_lib()
    rng = np.random.default_rng(13)
    bits = rng.integers(0, 2, size=128).tolist()
    packed = bytearray(16)
    for i, b in enumerate(bits):
        if b:
            packed[i >> 3] |= 1 << (i & 7)
    scale = np.float16(0.5)
    raw = bytes(packed) + struct.pack("<H", int(scale.view(np.uint16)))
    assert len(raw) == 18
    out = np.zeros(128, dtype=np.float32)
    lib.odana_dequantize(
        CODEC_Q1_0_G128,
        raw,
        128.0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    ref = np.array([float(scale) if b else -float(scale) for b in bits], dtype=np.float32)
    assert np.allclose(out, ref, atol=1e-6)


def test_pup_int8() -> None:
    lib = _load_lib()
    rng = np.random.default_rng(17)
    codes = rng.integers(0, 256, size=128, dtype=np.uint8)
    scale = np.float16(0.125)
    raw = codes.tobytes() + struct.pack("<H", int(scale.view(np.uint16)))
    assert len(raw) == 130
    out = np.zeros(128, dtype=np.float32)
    lib.odana_dequantize(
        CODEC_PUP_INT8,
        raw,
        128.0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    ref = (codes.astype(np.float32) - 127.0) * float(scale)
    assert np.allclose(out, ref, atol=1e-6)


def test_pup_ternary_base3_and_step_codes() -> None:
    lib = _load_lib()
    rng = np.random.default_rng(19)
    trits = rng.choice([-1, 0, 1], size=256).tolist()
    step_codes = rng.integers(0, 4, size=64).tolist()
    scale = np.float16(0.375)
    step_bytes = bytearray(16)
    for g, code in enumerate(step_codes):
        step_bytes[g >> 2] |= int(code) << (2 * (g & 3))
    raw = (
        _pack_base3(trits)
        + struct.pack("<H", int(scale.view(np.uint16)))
        + bytes(step_bytes)
    )
    assert len(raw) == 70
    out = np.zeros(256, dtype=np.float32)
    lib.odana_dequantize(
        CODEC_PUP_TERNARY,
        raw,
        256.0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    ref = np.zeros(256, dtype=np.float32)
    for g in range(64):
        grp = trits[g * 4 : g * 4 + 4]
        nnz = sum(1 for t in grp if t != 0)
        inv_sqrt = 1.0 / math.sqrt(max(1, nnz))
        step = min(2.0, max(0.125, 1.0 + DEFAULT_STEP_LEVELS[step_codes[g]] * inv_sqrt))
        for i, t in enumerate(grp):
            ref[g * 4 + i] = float(t) * float(scale) * step
    assert np.allclose(out, ref, atol=1e-5, rtol=1e-5)
