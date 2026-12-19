"""Checks the Pack of Pups rotation identity (RESEARCH 38) on random data.

The publisher's unpack.py builds W = (T' * signs) @ H per 512-value block.
Asserts W @ x == T' @ (signs * (H @ x)), i.e. the rotation can move from the
weights to the input: Hadamard first, then signs. No inputs; prints both
orders' relative errors. Extending: add the trit / step decode once real
slices are available.
"""

import numpy as np

BLOCK = 512  # Hadamard size
ROWS, COLS = 8, 2 * BLOCK

rng = np.random.default_rng(1)
h = np.ones((1, 1))
while h.shape[0] < BLOCK:
    h = np.block([[h, h], [h, -h]])
h /= BLOCK**0.5
t = rng.integers(-1, 2, (ROWS, COLS)) * rng.random((ROWS, COLS))
signs = rng.choice([-1.0, 1.0], COLS)
x = rng.standard_normal(COLS)


def rotate(v):
    """H applied to each BLOCK-value block of the last axis (H is symmetric)."""
    return (v.reshape(-1, BLOCK) @ h).reshape(v.shape)


want = rotate(t * signs) @ x
right = t @ (signs * rotate(x))
wrong = t @ rotate(signs * x)
scale = np.abs(want).max()
print("hadamard then signs:", np.abs(right - want).max() / scale)
print("signs then hadamard:", np.abs(wrong - want).max() / scale)
assert np.allclose(right, want)
