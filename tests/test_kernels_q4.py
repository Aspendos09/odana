"""Tests for the probe kernels in kernels/q4.cpp (both WASM builds).

What it checks, against the numpy reference in tests/q4_reference.py:
  - quantize_q8 is bit-exact (int8 values and float32 scales), including ties
    (rounded away from zero) and an all-zero block.
  - matvec_q4 matches the reference within float32 summation error, for the
    SIMD128 build and the relaxed-SIMD build.
  - Extreme weights (-8, +7) and activations (+-127, -128) give exact integer
    results: no saturation or overflow in either build (x86 pmaddubsw saturates
    pair sums at 16 bits; 2 * 15 * 128 = 3840 stays far below it).
  - matmul_q4 equals matvec_q4 token by token, bit for bit.
  - A block with scale 0 contributes nothing.
  - alloc is 16-byte aligned, grows memory, returns 0 past 4 GiB, and
    reset_heap starts over at the same address.

How it runs: each test gets a fresh module instance in a GPU-free Chromium page
(tests/conftest.py, tests/wasm_harness.py). The relaxed build is skipped when the
browser does not validate it.

Extending: a new kernel gets a reference in q4_reference.py and a test here that
runs on every variant through the `kernel` fixture.
"""

import numpy as np
import pytest

from tests import q4_reference as ref
from tests.wasm_harness import WasmModule, validates

SEED = 20261204  # fixed so failures reproduce
RELATIVE_TOLERANCE = 1e-5  # float32 summation error, relative to sum of |terms|
WEIGHT_SCALE_RANGE = (1e-3, 1e-1)  # typical Q4 block scales of trained weights
ACTIVATION_SCALE_RANGE = (1e-3, 1.0)
INT8_LIMIT = 127  # largest |activation| quantize_q8 produces
GIB4 = 1 << 32  # wasm32 address space, bytes
ALIGNMENT = 16  # alloc() alignment, bytes (one v128)
GROWTH_BYTES = 1 << 20  # request that must grow memory past its current size


@pytest.fixture(params=["simd", "relaxed"])
def kernel(request, page, kernel_wasm):
    """A fresh instance of one kernel build (own memory, empty heap)."""
    wasm = kernel_wasm[request.param]
    if not validates(page, wasm):
        pytest.skip(f"{request.param} build not supported by this browser")
    module = WasmModule(page, wasm)
    yield module
    module.close()


def random_matrix(rng, rows: int, blocks: int):
    """Random Q4 weights (rows, blocks * 32) in -8..7 and their block scales."""
    weights = rng.integers(-8, 8, size=(rows, blocks * ref.BLOCK))
    wd = rng.uniform(*WEIGHT_SCALE_RANGE, size=(rows, blocks)).astype(np.float32)
    return weights, wd


def random_activations(rng, blocks: int, tokens: int = 1):
    """Random quantized activations: int8 (tokens * blocks * 32,), scales (tokens * blocks,)."""
    xq = rng.integers(-INT8_LIMIT, INT8_LIMIT + 1, size=tokens * blocks * ref.BLOCK)
    xd = rng.uniform(*ACTIVATION_SCALE_RANGE, size=tokens * blocks)
    return xq.astype(np.int8), xd.astype(np.float32)


def run_matvec(kernel, weights, wd, xq, xd) -> np.ndarray:
    """Calls matvec_q4 on one token; returns float32 (rows,)."""
    rows, cols = weights.shape
    out = kernel.alloc(rows * 4)
    kernel.call(
        "matvec_q4",
        kernel.put(ref.pack_q4(weights)),
        kernel.put(wd),
        kernel.put(xq),
        kernel.put(xd),
        out,
        rows,
        cols // ref.BLOCK,
    )
    return kernel.read(out, np.float32, rows)


def run_matmul(kernel, weights, wd, xq, xd, tokens: int) -> np.ndarray:
    """Calls matmul_q4 on several tokens; returns float32 (tokens, rows)."""
    rows, cols = weights.shape
    out = kernel.alloc(tokens * rows * 4)
    kernel.call(
        "matmul_q4",
        kernel.put(ref.pack_q4(weights)),
        kernel.put(wd),
        kernel.put(xq),
        kernel.put(xd),
        out,
        rows,
        cols // ref.BLOCK,
        tokens,
    )
    return kernel.read(out, np.float32, tokens * rows).reshape(tokens, rows)


def assert_close_to_reference(out, weights, wd, xq, xd) -> None:
    """out must match the float64 reference within RELATIVE_TOLERANCE * sum|terms|."""
    expected, magnitude = ref.matvec(weights, wd, xq, xd)
    error = np.abs(out.astype(np.float64) - expected)
    assert np.all(error <= RELATIVE_TOLERANCE * magnitude), (
        f"max error / magnitude = {np.max(error / np.maximum(magnitude, 1e-30)):.3g}"
    )


# quantize_q8 ---------------------------------------------------------------


def test_quantize_q8_matches_reference_bit_exact(kernel):
    rng = np.random.default_rng(SEED)
    x = (rng.standard_normal(64 * ref.BLOCK) * 3.0).astype(np.float32)
    x[: ref.BLOCK] = 0.0  # an all-zero block: scale 0, values 0
    blocks = x.size // ref.BLOCK
    xq_addr, xd_addr = kernel.alloc(x.size), kernel.alloc(blocks * 4)

    kernel.call("quantize_q8", kernel.put(x), xq_addr, xd_addr, x.size)

    expected_q, expected_d = ref.quantize_q8(x)
    np.testing.assert_array_equal(kernel.read(xq_addr, np.int8, x.size), expected_q)
    np.testing.assert_array_equal(kernel.read(xd_addr, np.float32, blocks), expected_d)


def test_quantize_q8_rounds_ties_away_from_zero(kernel):
    # amax 127 gives scale exactly 1, so values are rounded as written.
    x = np.zeros(ref.BLOCK, dtype=np.float32)
    x[:6] = [127.0, 0.5, -0.5, 1.5, -2.5, -127.0]
    xq_addr, xd_addr = kernel.alloc(ref.BLOCK), kernel.alloc(4)

    kernel.call("quantize_q8", kernel.put(x), xq_addr, xd_addr, ref.BLOCK)

    assert kernel.read(xd_addr, np.float32, 1)[0] == 1.0
    np.testing.assert_array_equal(
        kernel.read(xq_addr, np.int8, 6), [127, 1, -1, 2, -3, -127]
    )


# matvec_q4 -----------------------------------------------------------------


@pytest.mark.parametrize("rows,blocks", [(64, 16), (7, 3), (1, 1)])
def test_matvec_q4_matches_reference(kernel, rows, blocks):
    rng = np.random.default_rng(SEED)
    weights, wd = random_matrix(rng, rows, blocks)
    xq, xd = random_activations(rng, blocks)

    out = run_matvec(kernel, weights, wd, xq, xd)

    assert_close_to_reference(out, weights, wd, xq, xd)


@pytest.mark.parametrize("activation", [127, -127, -128, "alternating"])
def test_matvec_q4_extreme_values_are_exact(kernel, activation):
    # Scales of 1 keep every result an integer below 2**24, so float32 holds it
    # exactly and any saturation or overflow shows as a wrong number.
    blocks = 4
    cols = blocks * ref.BLOCK
    weights = np.stack(
        [
            np.full(cols, -8),  # every nibble 0
            np.full(cols, 7),  # every nibble 15
            np.where(np.arange(cols) % 2 == 0, -8, 7),
            np.where(np.arange(cols) % 2 == 0, 7, -8),
        ]
    )
    if activation == "alternating":
        xq = np.where(np.arange(cols) % 2 == 0, INT8_LIMIT, -INT8_LIMIT)
    else:
        xq = np.full(cols, activation)
    xq = xq.astype(np.int8)
    wd = np.ones((weights.shape[0], blocks), dtype=np.float32)
    xd = np.ones(blocks, dtype=np.float32)

    out = run_matvec(kernel, weights, wd, xq, xd)

    expected = (weights.astype(np.int64) * xq.astype(np.int64)).sum(axis=1)
    np.testing.assert_array_equal(out, expected.astype(np.float32))


def test_zero_scale_block_contributes_nothing(kernel):
    rng = np.random.default_rng(SEED)
    rows, blocks = 8, 6
    weights, _ = random_matrix(rng, rows, blocks)
    xq, _ = random_activations(rng, blocks)
    wd = np.ones((rows, blocks), dtype=np.float32)
    wd[:, 1] = 0.0  # weight scale 0 in block 1
    xd = np.ones(blocks, dtype=np.float32)
    xd[4] = 0.0  # activation scale 0 in block 4

    out = run_matvec(kernel, weights, wd, xq, xd)

    kept = [b for b in range(blocks) if b not in (1, 4)]
    w = weights.reshape(rows, blocks, ref.BLOCK)[:, kept].astype(np.int64)
    x = xq.reshape(blocks, ref.BLOCK)[kept].astype(np.int64)
    expected = (w * x[None]).sum(axis=(1, 2))
    np.testing.assert_array_equal(out, expected.astype(np.float32))


# matmul_q4 -----------------------------------------------------------------


@pytest.mark.parametrize("tokens", [4, 8])
def test_matmul_q4_equals_matvec_per_token(kernel, tokens):
    rng = np.random.default_rng(SEED)
    rows, blocks = 16, 8
    cols = blocks * ref.BLOCK
    weights, wd = random_matrix(rng, rows, blocks)
    xq, xd = random_activations(rng, blocks, tokens)

    out = run_matmul(kernel, weights, wd, xq, xd, tokens)

    for t in range(tokens):
        x_t = xq[t * cols : (t + 1) * cols]
        d_t = xd[t * blocks : (t + 1) * blocks]
        np.testing.assert_array_equal(out[t], run_matvec(kernel, weights, wd, x_t, d_t))
        assert_close_to_reference(out[t], weights, wd, x_t, d_t)


# alloc / reset_heap --------------------------------------------------------


def test_alloc_is_aligned_and_does_not_overlap(kernel):
    sizes = [1, 3, 17, 100, 16]
    addresses = [kernel.alloc(n) for n in sizes]

    assert all(a != 0 and a % ALIGNMENT == 0 for a in addresses)
    for (a, n), b in zip(zip(addresses, sizes), addresses[1:]):
        assert b >= a + n


def test_alloc_grows_memory(kernel):
    nbytes = kernel.memory_bytes() + GROWTH_BYTES

    addr = kernel.alloc(nbytes)

    assert addr != 0
    assert kernel.memory_bytes() >= addr + nbytes
    kernel.write(addr + nbytes - 1, np.array([0xAB], dtype=np.uint8))
    assert kernel.read(addr + nbytes - 1, np.uint8, 1)[0] == 0xAB


def test_alloc_past_4gib_returns_zero_and_heap_stays_usable(kernel):
    assert kernel.alloc(GIB4 - 1) == 0
    assert kernel.alloc(64) != 0


def test_reset_heap_starts_over(kernel):
    kernel.call("reset_heap")
    first = kernel.alloc(100)
    kernel.alloc(1000)

    kernel.call("reset_heap")

    assert kernel.alloc(100) == first
