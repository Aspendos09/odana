"""Scalar numpy reference for the probe kernels in kernels/q4.cpp.

What it computes: the same results as the WASM kernels, written the obvious way
so a reader can check them by eye.
  - pack_q4: signed 4-bit weights (rows x cols, values -8..7) -> packed bytes in
    the kernel's block layout (16 bytes per 32 values; byte i holds value i in its
    low nibble and value i + 16 in its high nibble, both stored as q + 8).
  - quantize_q8: float32 activations (n,) -> int8 values (n,) and float32 block
    scales (n / 32,), with the kernel's exact float32 operations and rounding
    (half away from zero via v + 0.5 / v - 0.5, then truncation).
  - matvec: one token, out[r] = sum_b wd[r, b] * xd[b] * dot(w[r, b], x[b]),
    computed in float64, plus the sum of absolute terms used as the error scale.

What it leaves to others: loading and calling the WASM (tests/wasm_harness.py)
and choosing test data (tests/test_kernels_q4.py).

Extending: a new quant format gets its own pack_<format> next to pack_q4 and
reuses quantize_q8 and matvec, which work on unpacked integer weights.
"""

import numpy as np

BLOCK = 32  # values per quant block (same as kBlock in kernels/q4.cpp)
BLOCK_BYTES = 16  # packed bytes per 4-bit block (kBlockBytes)
NIBBLE_OFFSET = 8  # stored nibble = signed weight + 8, so -8..7 -> 0..15
INT8_MAX = np.float32(127.0)  # largest quantized activation magnitude
HALF = np.float32(0.5)  # rounding offset, applied away from zero


def pack_q4(weights: np.ndarray) -> np.ndarray:
    """Packs signed 4-bit weights into the kernel's block layout.

    weights: integer array (rows, cols), values in -8..7, cols a multiple of 32.
    Returns uint8 array of rows * cols / 2 bytes, row-major, blocks in order.
    """
    rows, cols = weights.shape
    stored = (weights + NIBBLE_OFFSET).astype(np.uint8)
    stored = stored.reshape(rows, cols // BLOCK, BLOCK)
    half = BLOCK // 2
    packed = stored[:, :, :half] | (stored[:, :, half:] << 4)
    return packed.reshape(-1)


def quantize_q8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantizes float32 activations to int8 blocks, bit-exact with the kernel.

    x: float32 array (n,), n a multiple of 32.
    Returns (xq int8 (n,), xd float32 (n / 32,)) where x ~= xq * xd per block.
    Every step is a float32 operation, matching the C++ (no float64 detours),
    so the result must equal the kernel's output exactly.
    """
    blocks = x.astype(np.float32).reshape(-1, BLOCK)
    amax = np.abs(blocks).max(axis=1)
    scale = (amax / INT8_MAX).astype(np.float32)
    inverse = np.zeros_like(scale)
    np.divide(np.float32(1.0), scale, out=inverse, where=scale > 0)
    scaled = blocks * inverse[:, None]
    rounded = np.where(scaled >= 0, scaled + HALF, scaled - HALF).astype(np.float32)
    return np.trunc(rounded).astype(np.int8).reshape(-1), scale


def matvec(
    weights: np.ndarray, wd: np.ndarray, xq: np.ndarray, xd: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One token through a Q4 matrix, in float64.

    weights: integer (rows, cols), values -8..7.
    wd: float32 (rows, cols / 32) weight block scales.
    xq: int8 (cols,) quantized activations; xd: float32 (cols / 32,) scales.
    Returns (out float64 (rows,), magnitude float64 (rows,)): magnitude is the
    sum of |term| over blocks, the scale against which float32 rounding error in
    the kernel is measured (out itself can be ~0 through cancellation).
    """
    rows, cols = weights.shape
    blocks = cols // BLOCK
    w = weights.astype(np.int64).reshape(rows, blocks, BLOCK)
    x = xq.astype(np.int64).reshape(blocks, BLOCK)
    dots = (w * x[None, :, :]).sum(axis=2)
    terms = wd.astype(np.float64) * xd.astype(np.float64)[None, :] * dots
    return terms.sum(axis=1), np.abs(terms).sum(axis=1)
