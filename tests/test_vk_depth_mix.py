"""Vulkan DepthMix (Inkling 2 Mini attention over depth) equals a float64 numpy
reference (ARCHITECTURE 5.3.8 step 3).

What it checks: `odana_kernel_check --depth-mix` mixes, per token t, the
`blocks` stacked block states and the current state, each RMS-normed without
weight: out_j[t] = sum_s softmax_s(S_s . q_j / sqrt(dim)) S_s for every query
row j (RESEARCH 13.1). DIM = 1100 is not a multiple of the kernel's 256-value
slices, so the two-pass kernel (partial sums per slice, then softmax and mix)
runs over five slices with a partial last one; the tiny model of
tests/test_vk_inkling.py has a single slice only. Cases: no stacked block
(cur alone), some, and the maximum of 7; one and four queries; tokens one per
call (decode) and five per call (prefill).

Where it runs: like tests/test_vk_quant_types.py.

Extending: a --fast case once DepthMix has a reduced-precision path.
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

DIM = 1100
TOKENS = 7
EPS = 1e-6  # the tool's constant (native/kernel_check.cpp kDepthEps)
F32 = 0
SEED = 11
# max |vulkan - reference| / max |reference|: FP32 sums over 1100 values.
TOLERANCE = 1e-5


def reference(states: np.ndarray, query: np.ndarray) -> np.ndarray:
    """[TOKENS, queries, DIM] float64 mixes of states [TOKENS, s, DIM]."""
    normed = states / np.sqrt(np.mean(states * states, axis=-1, keepdims=True) + EPS)
    logits = np.einsum("tsd,jd->tjs", normed, query) / np.sqrt(DIM)
    w = np.exp(logits - logits.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    return np.einsum("tjs,tsd->tjd", w, normed)


@pytest.mark.parametrize("batch", [1, 5], ids=["decode", "prefill"])
@pytest.mark.parametrize("queries", [1, 4])
@pytest.mark.parametrize("blocks", [0, 3, 7])
def test_vulkan_depth_mix_matches_reference(checker, tmp_path, blocks, queries, batch):
    rng = np.random.default_rng(SEED + blocks * 10 + queries)
    # Different scales per state, so the RMS norm matters; the query scale
    # gives softmaxes neither flat nor one-hot.
    scales = rng.uniform(0.3, 3.0, (1, blocks + 1, 1))
    states = (rng.standard_normal((TOKENS, blocks + 1, DIM)) * scales).astype(np.float32)
    query = (rng.standard_normal((queries, DIM)) * 1.5).astype(np.float32)

    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.kv("depth.blocks", gb.U32, blocks)
    g.tensor(b"query", [DIM, queries], F32, 0)
    w_path, x_path, y_path = tmp_path / "w.gguf", tmp_path / "x.bin", tmp_path / "y.bin"
    w_path.write_bytes(g.build(data=query.astype("<f4").tobytes()))
    x_path.write_bytes(states.reshape(TOKENS, -1).astype("<f4").tobytes())

    command, convert, env = checker
    result = subprocess.run(
        [*command, convert(w_path), convert(x_path), str(TOKENS), convert(y_path),
         "--vulkan", "--depth-mix", "--batch", str(batch)],
        capture_output=True, text=True, timeout=300, env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    got = np.fromfile(y_path, dtype="<f4").reshape(TOKENS, queries, DIM)
    expected = reference(states.astype(np.float64), query.astype(np.float64))
    error = np.abs(got - expected).max() / np.abs(expected).max()
    assert error < TOLERANCE, f"relative error {error:.3g}"
