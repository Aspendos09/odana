"""Vulkan Q8_0 Linear on prompt-sized inputs in --fast equals a numpy model of
the int8 path (ARCHITECTURE 5.3.2; Inkling's attention projections are Q8_0).

What it checks: `odana_kernel_check --fast` with n >= 4 tokens runs the Q8_0
GEMM. With DP4A the input is first quantized to Q8_1 (per 32 values:
d = max|x| / 127, q = round(x / d)), so the reference quantizes X the same
way and multiplies by the dequantized Q8_0 weights in float64; only rounding
ties and FP32 sums can differ. Without --fast (exact) the reference is the
plain float64 product. Shapes: 3072 x 2304 like Inkling's attn_q / attn_gate,
and 300 x 2304 (rows not a multiple of the 128-row tile); 70 tokens (a
partial 32-token tile).

Where it runs: like tests/test_vk_quant_types.py.

Extending: another MMQ weight type gets a case here with its block layout.
"""

import os
import subprocess

import numpy as np
import pytest

from tests import gguf_builder as gb
from tests.test_vk_quant_types import (  # noqa: F401 (checker is a fixture)
    SOFTWARE_DEVICES,
    _device,
    checker,
)
from tests.tiny_qwen35 import q8_0

Q8_0 = 8
COLS = 2304
TOKENS = 70
Q8_BLOCK = 32
# max |vulkan - reference| / max |reference|: FP32 sums over 2304 products
# (and int32 block sums in --fast). Measured on the RX 6700 XT: ~3e-7-4.4e-7
# against RTZ FP16 scales (SPIR-V PackHalf2x16 permits RTZ, used by AMD RDNA
# v_cvt_pkrtz_f16_f32, or RTE used by Lavapipe/NVIDIA).
TOLERANCE = 2e-5
SEED = 9


def _fp32_to_fp16_rtz(d: np.ndarray) -> np.ndarray:
    """Truncate non-negative float32 scales to float16 (round-toward-zero)."""
    u = d.astype(np.float32).view(np.uint32)
    # Only normal/zero values: zero out lower 13 mantissa bits before casting.
    trunc = np.where((u & np.uint32(0x7FFFFFFF)) < np.uint32(0x38800000), np.float32(0.0), (u & np.uint32(0xFFFFE000)).view(np.float32))
    return trunc.astype(np.float16).astype(np.float64)


def dequantize_q8_0(raw: np.ndarray, rows: int) -> np.ndarray:
    blocks = raw.reshape(-1, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float64)
    q = blocks[:, 2:].view(np.int8).astype(np.float64)
    return (q * d).reshape(rows, COLS)


def quantize_q8_1(x: np.ndarray, *, rtz: bool = False) -> np.ndarray:
    """x rounded the way quantize_q8_1.comp does (d, q per 32 values)."""
    blocks = x.reshape(x.shape[0], -1, Q8_BLOCK).astype(np.float32)
    amax = np.abs(blocks).max(axis=-1, keepdims=True)
    d = (amax / np.float32(127.0)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.maximum(amax, 1e-30), 0).astype(np.float32)
    q = np.clip(np.round(blocks * inv), -127, 127)
    d16 = _fp32_to_fp16_rtz(d) if rtz else d.astype(np.float16).astype(np.float64)
    return (q * d16).reshape(x.shape)


@pytest.mark.parametrize("mode", ["fast", "exact"])
@pytest.mark.parametrize("rows", [3072, 300])
def test_vulkan_q8_0_prompt_matches_reference(checker, tmp_path, rows, mode):
    rng = np.random.default_rng(SEED + rows)
    raw = q8_0(rng, rows, COLS)
    x = rng.standard_normal((TOKENS, COLS)).astype(np.float32)
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.tensor(b"w", [COLS, rows], Q8_0, 0)
    w_path, x_path, y_path = tmp_path / "w.gguf", tmp_path / "x.bin", tmp_path / "y.bin"
    w_path.write_bytes(g.build(data=raw.tobytes()))
    x_path.write_bytes(x.astype("<f4").tobytes())

    command, convert, env = checker
    flags = ["--vulkan"] + (["--fast"] if mode == "fast" else [])
    result = subprocess.run(
        [*command, convert(w_path), convert(x_path), str(TOKENS), convert(y_path), *flags],
        capture_output=True, text=True, timeout=120, env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    y = np.fromfile(y_path, dtype="<f4").reshape(TOKENS, rows)
    w = dequantize_q8_0(raw, rows).T
    if mode == "fast":
        # SPIR-V PackHalf2x16 allows RTZ (AMD RDNA) or RTE (Lavapipe/NVIDIA).
        errs = []
        for rtz in (False, True):
            expected = quantize_q8_1(x, rtz=rtz) @ w
            errs.append(np.abs(y - expected).max() / np.abs(expected).max())
        error = min(errs)
    else:
        expected = x.astype(np.float64) @ w
        error = np.abs(y - expected).max() / np.abs(expected).max()
    assert error < TOLERANCE, f"relative error {error:.3g}"


# MMQ tile values (Tuning::mmq_threads / mmq_tm / mmq_tn, specialization
# constants, ARCHITECTURE 5.3.11). The default (128 threads = rows, 4 x 8 per
# thread, 32 tokens) runs above; these change the row and token tiles so a
# host grid that ignored them would skip rows or tokens: 64 rows x 16 tokens
# and 128 rows x 64 tokens with 8 rows per thread (256 rows would exceed
# Lavapipe's 32 KB of shared memory and is rejected, MmqSharedBytes). 300 rows
# and 70 tokens leave partial tiles.
MMQ_TUNES = [
    "mmq_threads=64,mmq_tm=4,mmq_tn=4",
    "mmq_threads=128,mmq_tm=8,mmq_tn=8",
]


@pytest.mark.parametrize("tune", MMQ_TUNES, ids=["small", "wide"])
def test_vulkan_q8_0_mmq_tile_values(checker, tmp_path, tune):
    rows = 300
    rng = np.random.default_rng(SEED + rows)
    raw = q8_0(rng, rows, COLS)
    x = rng.standard_normal((TOKENS, COLS)).astype(np.float32)
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.tensor(b"w", [COLS, rows], Q8_0, 0)
    w_path, x_path, y_path = tmp_path / "w.gguf", tmp_path / "x.bin", tmp_path / "y.bin"
    w_path.write_bytes(g.build(data=raw.tobytes()))
    x_path.write_bytes(x.astype("<f4").tobytes())

    command, convert, env = checker
    extra = {"ODANA_VK_TUNE": tune}
    # WSL passes ODANA_* to Windows programs only through WSLENV.
    wslenv = ":".join(v for v in (os.environ.get("WSLENV", ""), *extra) if v)
    result = subprocess.run(
        [*command, convert(w_path), convert(x_path), str(TOKENS), convert(y_path),
         "--vulkan", "--fast"],
        capture_output=True, text=True, timeout=120,
        env={**os.environ, **env, **extra, "WSLENV": wslenv},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    y = np.fromfile(y_path, dtype="<f4").reshape(TOKENS, rows)
    w = dequantize_q8_0(raw, rows).T
    errs = []
    for rtz in (False, True):
        expected = quantize_q8_1(x, rtz=rtz) @ w
        errs.append(np.abs(y - expected).max() / np.abs(expected).max())
    assert min(errs) < TOLERANCE, f"relative error {min(errs):.3g}"
