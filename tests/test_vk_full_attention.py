"""Vulkan FullAttention (vision encoders' non-causal attention) equals a float64
numpy reference (ARCHITECTURE 4.9 B).

What it checks: `odana_kernel_check --full-attention` runs Backend::
FullAttention on n token rows laid out as q (heads x head_dim) | k (kv_heads x
head_dim) | v (kv_heads x head_dim), so q, k and v are strided heads of one
tensor at nonzero offsets, as Qwen3.5's fused QKV is. Every query row attends
to all n rows: out[r, h] = softmax_j(q[r, h] . k[j, h / group] * scale) v[j].
Cases cover one token, both sides of the 32- and 64-row query tiles, grouped
heads (kv_heads < heads), head sizes other than the d64 specialization (40,
72, 128, the generic FP16 kernel), and Inkling 2 Mini's real 1024x768 shape
(1977 tokens, 16 heads of 64). Both the exact (FP32) and the --fast (FP16
dot2) kernels run.

Where it runs: like tests/test_vk_quant_types.py (real GPU through the
Windows build when WSL interop exists, else Lavapipe).

Extending: a new head size or tile boundary is one more entry in CASES.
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

RUN_TIMEOUT_S = 300
SEED = 23
# Scale of q and k: logits of std ~2 give softmaxes neither flat nor one-hot.
QK_STD = 1.5
# max |vulkan - reference| / max |reference|. Exact: the precision policy's
# FP32 gate (ARCHITECTURE 8). Fast: FP16 q, k, v and probabilities with FP32
# sums (same bound as tests/test_qwen35_vision.py FAST_TOLERANCE).
TOLERANCE = {"exact": 1e-3, "fast": 5e-3}

# (n tokens, heads, kv_heads, head_dim)
CASES = [
    (1, 2, 2, 64),
    (33, 4, 4, 64),
    (65, 2, 2, 64),
    (97, 4, 2, 64),
    (128, 2, 2, 64),
    (300, 16, 16, 64),
    (45, 2, 1, 40),
    (70, 2, 2, 72),
    (130, 2, 2, 128),
    (1977, 16, 16, 64),
]


def reference(x: np.ndarray, heads: int, kv_heads: int, d: int) -> np.ndarray:
    """[n, heads * d] float64 attention of rows x = q | k | v."""
    n = x.shape[0]
    q = x[:, : heads * d].reshape(n, heads, d)
    k = x[:, heads * d : (heads + kv_heads) * d].reshape(n, kv_heads, d)
    v = x[:, (heads + kv_heads) * d :].reshape(n, kv_heads, d)
    group = heads // kv_heads
    k = np.repeat(k, group, axis=1)
    v = np.repeat(v, group, axis=1)
    s = np.einsum("rhd,jhd->hrj", q, k) / np.sqrt(d)
    p = np.exp(s - s.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    return np.einsum("hrj,jhd->rhd", p, v).reshape(n, heads * d)


@pytest.mark.parametrize("mode", ["exact", "fast"])
@pytest.mark.parametrize(
    "n,heads,kv_heads,d", CASES, ids=[f"n{c[0]}_h{c[1]}_kv{c[2]}_d{c[3]}" for c in CASES]
)
def test_vulkan_full_attention_matches_reference(
    checker, tmp_path, n, heads, kv_heads, d, mode
):
    rng = np.random.default_rng(SEED + n + d)
    cols = (heads + 2 * kv_heads) * d
    x = rng.standard_normal((n, cols)).astype(np.float32)
    x[:, : (heads + kv_heads) * d] *= QK_STD

    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.kv("attn.heads", gb.U32, heads)
    g.kv("attn.kv_heads", gb.U32, kv_heads)
    g.kv("attn.head_dim", gb.U32, d)
    w_path, x_path, y_path = tmp_path / "w.gguf", tmp_path / "x.bin", tmp_path / "y.bin"
    w_path.write_bytes(g.build(data=b""))
    x_path.write_bytes(x.astype("<f4").tobytes())

    command, convert, env = checker
    flags = ["--fast"] if mode == "fast" else []
    result = subprocess.run(
        [*command, convert(w_path), convert(x_path), str(n), convert(y_path),
         "--vulkan", "--full-attention", *flags],
        capture_output=True, text=True, timeout=RUN_TIMEOUT_S,
        env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    got = np.fromfile(y_path, dtype="<f4").reshape(n, heads * d)
    expected = reference(x.astype(np.float64), heads, kv_heads, d)
    assert np.all(np.isfinite(got)), log
    error = np.abs(got - expected).max() / np.abs(expected).max()
    assert error < TOLERANCE[mode], f"{mode}: relative error {error:.3g}\n{log}"
