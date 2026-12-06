"""Token sampling for the local server (ARCHITECTURE 4.7).

What it checks: odana_sample_many(logits, params, seed, count) against a
NumPy reference of llama-server's default chain (top_k -> top_p -> min_p ->
temperature -> draw): temperature 0 and top_k 1 are argmax; the same seed
gives the same tokens; filtered tokens are never drawn; frequencies follow
the reference distribution (chi-square style bound over many draws).

What it leaves to others: logits themselves (model tests), the HTTP request
fields (later server tests).

Extending: repetition / presence penalties are another stage in the chain
and another reference function here.
"""

import ctypes

import numpy as np
import pytest

from tests.test_server_chat import lib as _chat_lib  # noqa: F401

# Draws per distribution test; with 8 tokens the per-token frequency error
# is below ~0.01 (3 sigma at p = 0.5 is 3 * sqrt(0.25 / 40000) = 0.0075).
DRAWS = 40000
FREQUENCY_TOLERANCE = 0.012


@pytest.fixture(scope="module")
def lib(_chat_lib):  # noqa: F811
    f = _chat_lib.odana_sample_many
    f.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
                  ctypes.c_float, ctypes.c_float, ctypes.c_uint64, ctypes.c_int32,
                  ctypes.POINTER(ctypes.c_int32)]
    f.restype = None
    return _chat_lib


def sample(lib, logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, seed=1, count=1):
    """count tokens drawn by one sampler seeded with seed."""
    logits = np.asarray(logits, dtype=np.float32)
    out = (ctypes.c_int32 * count)()
    lib.odana_sample_many(logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(logits),
                          temperature, top_k, top_p, min_p, seed, count, out)
    return np.array(out[:])


def reference_probs(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    """llama-server's default chain as probabilities over the vocabulary."""
    logits = np.asarray(logits, dtype=np.float64)
    order = np.argsort(-logits, kind="stable")
    keep = order if top_k <= 0 else order[:top_k]
    p = np.exp(logits[keep] - logits[keep].max())
    p /= p.sum()
    if top_p < 1.0:  # smallest prefix whose mass reaches top_p
        n = int(np.searchsorted(np.cumsum(p), top_p) + 1)
        keep, p = keep[:n], p[:n] / p[:n].sum()
    if min_p > 0.0:
        mask = p >= min_p * p.max()
        keep, p = keep[mask], p[mask] / p[mask].sum()
    z = logits[keep] / temperature
    q = np.exp(z - z.max())
    full = np.zeros(len(logits))
    full[keep] = q / q.sum()
    return full


LOGITS = [1.0, 3.0, 2.5, -1.0, 0.0, 2.9, 0.5, -3.0]


def test_greedy_is_argmax(lib):
    assert (sample(lib, LOGITS, temperature=0.0, count=5) == 1).all()
    assert (sample(lib, LOGITS, top_k=1, count=5) == 1).all()


def test_same_seed_same_tokens(lib):
    a = sample(lib, LOGITS, seed=7, count=50)
    assert (a == sample(lib, LOGITS, seed=7, count=50)).all()
    assert (a != sample(lib, LOGITS, seed=8, count=50)).any()


@pytest.mark.parametrize("params", [
    {},
    {"temperature": 0.6},
    {"temperature": 0.6, "top_k": 20, "top_p": 0.95},  # owner's qwen3.5-9b profile
    {"temperature": 1.3, "top_k": 3},
    {"top_p": 0.7},
    {"min_p": 0.3},
    {"temperature": 0.5, "min_p": 0.05},  # owner's inkling profile
])
def test_frequencies_follow_reference(lib, params):
    drawn = sample(lib, LOGITS, seed=3, count=DRAWS, **params)
    freq = np.bincount(drawn, minlength=len(LOGITS)) / DRAWS
    expected = reference_probs(LOGITS, **params)
    assert (freq[expected == 0] == 0).all(), "a filtered token was drawn"
    assert np.abs(freq - expected).max() < FREQUENCY_TOLERANCE, (freq, expected)
