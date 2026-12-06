"""Vulkan ClipQKV + RelAttention (Inkling 2 Mini decode) equal a float64 numpy
reference (ARCHITECTURE 5.3.8).

What it checks: `odana_kernel_check --rel-attention` runs one token at each
position 0 .. POSITIONS - 1, as decode does: clip Q (times q_clip), R (times
r_clip) and K to their thresholds, RMS-normalize V, multiply Q and R by
tau = 1 + alpha ln(max(1, (pos + 1) / floor)) on full-attention layers, store
K and V in the ring cache, then attend: logit q.k / sqrt(128) + B[h, d] - t_h
with B[h, d] = rel_bias[d] . r_h for d < extent (0 beyond), plus a zero-logit
sink (RESEARCH 13.1). Cases:
  - sliding: window 100 in a ring of 104 rows, so the ring wraps;
  - full: no window, extent 128 < positions (distances past the extent get no
    bias), tau > 1 from position 64, keys spread over several slices of the
    split decode kernel.
Exact (FP32 caches, rel_attention) and --fast (FP16 caches, rel_attention_dec
+ attention_reduce_sink) are both checked; the shape is the real model's (24
query heads, 8 KV heads).

Where it runs: like tests/test_vk_quant_types.py.

Extending: a prefill case (several tokens per call) needs a token-count
argument in the tool.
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

HEADS, KV_HEADS, HEAD_DIM, N_REL = 24, 8, 128, 16
POSITIONS = 300
# The tool's constants (native/kernel_check.cpp kRel*).
QK_CLIP, R_CLIP, EPS = 22.627417, 8.0, 1e-6
LOG_ALPHA, LOG_FLOOR = 0.1, 64.0
F32 = 0
# max |vulkan - reference| / max |reference|. Exact: FP32 sums over <= 300
# keys; fast: FP16 K, V and Q (11-bit mantissa, ~5e-4 relative each).
# Measured on the RX 6700 XT (2026-12-06): exact 8.2e-7 (sliding), 1.1e-6
# (full); fast 2.2e-3, 2.5e-3; kv_q8 DP4A decode 2.85e-2, 3.06e-2. A flipped
# bias sign fails fast and kv_q8 cases.
TOLERANCE = {"exact": 1e-5, "fast": 4e-3, "kv_q8": 3.5e-2}
SEED = 3

CASES = {
    "sliding": dict(window=100, ring=164, extent=100),
    "full": dict(window=0, ring=POSITIONS, extent=128),
}


def clip(x: np.ndarray, threshold: float) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return threshold * x / np.maximum(n, threshold)


def reference(q, r, k, v, sinks, q_clip, r_clip, rel_bias, window) -> np.ndarray:
    """[POSITIONS, HEADS, HEAD_DIM] float64 attention outputs."""
    q = clip(q * q_clip, QK_CLIP)
    r = clip(r * r_clip, R_CLIP)
    k = clip(k, QK_CLIP)
    v = v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + EPS)
    if window == 0:
        tau = 1 + LOG_ALPHA * np.log(np.maximum(1.0, (np.arange(POSITIONS) + 1) / LOG_FLOOR))
        q, r = q * tau[:, None, None], r * tau[:, None, None]
    extent = rel_bias.shape[0]
    group = HEADS // KV_HEADS
    out = np.zeros((POSITIONS, HEADS, HEAD_DIM))
    for t in range(POSITIONS):
        first = max(0, t + 1 - window) if window else 0
        d = t - np.arange(first, t + 1)
        bias_rows = np.where(d[:, None] < extent, rel_bias[np.minimum(d, extent - 1)], 0.0)
        for h in range(HEADS):
            kv = h // group
            logits = k[first : t + 1, kv] @ q[t, h] / np.sqrt(HEAD_DIM)
            logits += bias_rows @ r[t, h] - sinks[t, h]
            top = max(logits.max(), 0.0)
            e = np.exp(logits - top)
            out[t, h] = e @ v[first : t + 1, kv] / (e.sum() + np.exp(-top))
    return out


@pytest.mark.parametrize("batch", [1, 64], ids=["decode", "prefill"])
@pytest.mark.parametrize("mode", ["exact", "fast", "kv_q8"])
@pytest.mark.parametrize("case", list(CASES))
def test_vulkan_rel_attention_decode_matches_reference(checker, tmp_path, case, mode, batch):
    window, ring, extent = CASES[case]["window"], CASES[case]["ring"], CASES[case]["extent"]
    if batch == 1 and case == "sliding":
        ring = 104  # preserve wrap testing with tight sliding ring on decode
    rng = np.random.default_rng(SEED)
    # Norms around the clip thresholds, so some rows are clipped and some not.
    q = rng.standard_normal((POSITIONS, HEADS, HEAD_DIM)) * 2.0
    r = rng.standard_normal((POSITIONS, HEADS, N_REL)) * 2.0
    k = rng.standard_normal((POSITIONS, KV_HEADS, HEAD_DIM)) * 2.0
    v = rng.standard_normal((POSITIONS, KV_HEADS, HEAD_DIM)) + 0.3
    sinks = rng.standard_normal((POSITIONS, HEADS))
    q_clip = rng.uniform(0.5, 1.5, (HEADS, HEAD_DIM))
    r_clip = rng.uniform(0.5, 1.5, (HEADS, N_REL))
    rel_bias = rng.standard_normal((extent, N_REL)) * 0.3
    arrays = [a.astype(np.float32) for a in (q, r, k, v, sinks, q_clip, r_clip, rel_bias)]
    q, r, k, v, sinks, q_clip, r_clip, rel_bias = arrays

    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.kv("rel.kv_heads", gb.U32, KV_HEADS)
    g.kv("rel.window", gb.U32, window)
    g.kv("rel.ring", gb.U32, ring)
    data = b""
    for name, values in [("q_clip", q_clip), ("r_clip", r_clip), ("rel_bias", rel_bias)]:
        data += b"\0" * (gb.align(len(data), gb.DEFAULT_ALIGNMENT) - len(data))
        g.tensor(name.encode(), list(reversed(values.shape)), F32, len(data))
        data += values.astype("<f4").tobytes()
    w_path, x_path, y_path = tmp_path / "w.gguf", tmp_path / "x.bin", tmp_path / "y.bin"
    w_path.write_bytes(g.build(data=data))
    x = np.concatenate(
        [a.reshape(POSITIONS, -1) for a in (q, r, k, v, sinks)], axis=1
    ).astype("<f4")
    x_path.write_bytes(x.tobytes())

    command, convert, env = checker
    flags = ["--vulkan", "--rel-attention", "--batch", str(batch)]
    if mode in ("fast", "kv_q8"):
        flags.append("--fast")
    if mode == "kv_q8":
        flags.append("--kv-q8")
    result = subprocess.run(
        [*command, convert(w_path), convert(x_path), str(POSITIONS), convert(y_path), *flags],
        capture_output=True, text=True, timeout=300, env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    got = np.fromfile(y_path, dtype="<f4").reshape(POSITIONS, HEADS, HEAD_DIM)
    expected = reference(
        *(a.astype(np.float64) for a in (q, r, k, v, sinks, q_clip, r_clip, rel_bias)), window
    )
    error = np.abs(got - expected).max() / np.abs(expected).max()
    assert error < TOLERANCE[mode], f"relative error {error:.3g}"
