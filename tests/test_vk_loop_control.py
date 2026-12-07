"""Vulkan LoopControl (Inkling 2 Mini loop controller) equals a float64 numpy
reference and runs in two dispatches per call (ARCHITECTURE 5.3.8,
"LoopControl iki dispatch").

What it checks: `odana_kernel_check --loop-control` computes, per token t,
g = down [rms(x); rms(m)] (RMS norm without weight, eps 1e-6), then
out = x - tanh(forget g) x + tanh(gain g) m (RESEARCH 13.1). DIM = 1100 is
not a multiple of the apply kernel's 16 rows per workgroup nor of 256;
RANK 64 is the model's, 40 is not a multiple of 16. x, m and out sit at
nonzero row offsets, and one case writes out over x (the model does this for
the FFN controller). With --profile the tool prints per-kernel calls: one
LoopControl call must be two dispatches (it was five: norm_pair, three
Linear, control_mix; RESEARCH 23.2).

Where it runs: like tests/test_vk_quant_types.py.

With --fast the weights are BF16 (round to nearest even, converted once on
the GPU); the reference rounds them the same way, so the tolerance stays
the FP32 one.

Extending: other weight formats need their own rounding in bf16().
"""

import os
import re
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
EPS = 1e-6  # native/kernel_check.cpp kCtrlEps
F32 = 0
SEED = 23
DISPATCHES_PER_CALL = 2
CONVERT_KERNEL = "f32_to_bf16"  # --fast weight conversion
# max |vulkan - reference| / max |reference|: FP32 sums over 2200 values.
TOLERANCE = 1e-5
# A profile row: kernel kind rows cols n calls us/step share TFLOPS GB/s.
PROFILE_ROW = re.compile(r"^(\S+)\s+\S+\s+\d+\s+\d+\s+\d+\s+([\d.]+)\s", re.M)


def bf16(a: np.ndarray) -> np.ndarray:
    """float32 values rounded to BF16 (nearest, ties to even), as float32."""
    u = a.astype(np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16
    return u.astype(np.uint32).view(np.float32)


def reference(x, m, down, gain, forget):
    """[TOKENS, DIM] float64 controller outputs."""

    def rms(a):
        return a / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + EPS)

    g = np.concatenate([rms(x), rms(m)], axis=-1) @ down.T
    return x - np.tanh(g @ forget.T) * x + np.tanh(g @ gain.T) * m


def run_tool(checker, tmp_path, rank, batch, in_place, *flags):
    """(x, m, down, gain, forget, y, log) for one tool run."""
    rng = np.random.default_rng(SEED + rank + batch)
    # Different scales for x and m, so each RMS norm matters; weight scales
    # keep the tanh gates away from both saturation and zero (as in
    # tests/tiny_inkling.py).
    x = (rng.standard_normal((TOKENS, DIM)) * 2.5).astype(np.float32)
    m = (rng.standard_normal((TOKENS, DIM)) * 0.4).astype(np.float32)
    down = (rng.standard_normal((rank, 2 * DIM)) * 0.05).astype(np.float32)
    gain = (rng.standard_normal((DIM, rank)) * 0.2).astype(np.float32)
    forget = (rng.standard_normal((DIM, rank)) * 0.2).astype(np.float32)

    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.kv("ctrl.in_place", gb.U32, 1 if in_place else 0)
    data = b""
    for name, w in ((b"down", down), (b"gain", gain), (b"forget", forget)):
        g.tensor(name, [w.shape[1], w.shape[0]], F32, len(data))
        data += w.astype("<f4").tobytes()  # sizes are multiples of 32 bytes
    w_path, x_path, y_path = tmp_path / "w.gguf", tmp_path / "x.bin", tmp_path / "y.bin"
    w_path.write_bytes(g.build(data=data))
    x_path.write_bytes(np.concatenate([x, m], axis=1).astype("<f4").tobytes())

    command, convert, env = checker
    result = subprocess.run(
        [*command, convert(w_path), convert(x_path), str(TOKENS), convert(y_path),
         "--vulkan", "--loop-control", "--batch", str(batch), *flags],
        capture_output=True, text=True, timeout=300, env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    y = np.fromfile(y_path, dtype="<f4").reshape(TOKENS, DIM)
    return x, m, down, gain, forget, y, log


@pytest.mark.parametrize("fast", [False, True], ids=["exact", "fast"])
@pytest.mark.parametrize("in_place", [False, True], ids=["out", "in_place"])
@pytest.mark.parametrize("batch", [1, 5], ids=["decode", "prefill"])
@pytest.mark.parametrize("rank", [64, 40])
def test_vulkan_loop_control_matches_reference(checker, tmp_path, rank, batch, in_place, fast):
    flags = ["--fast"] if fast else []
    x, m, down, gain, forget, got, _ = run_tool(checker, tmp_path, rank, batch, in_place, *flags)
    if fast:
        down, gain, forget = bf16(down), bf16(gain), bf16(forget)
    f64 = [a.astype(np.float64) for a in (x, m, down, gain, forget)]
    expected = reference(*f64)
    error = np.abs(got - expected).max() / np.abs(expected).max()
    assert error < TOLERANCE, f"relative error {error:.3g}"


@pytest.mark.parametrize("fast", [False, True], ids=["exact", "fast"])
def test_vulkan_loop_control_is_two_dispatches(checker, tmp_path, fast):
    batch = TOKENS  # one LoopControl call
    flags = ["--profile"] + (["--fast"] if fast else [])
    *_, log = run_tool(checker, tmp_path, 64, batch, False, *flags)
    # One row per (kernel, shape): a kernel may appear more than once.
    calls = [(name, float(n)) for name, n in PROFILE_ROW.findall(log)]
    assert calls, log
    # --fast converts each weight once on first use (CONVERT_KERNEL); that
    # is setup, not part of a call.
    work = [(name, n) for name, n in calls if name != CONVERT_KERNEL]
    assert sum(n for _, n in work) == DISPATCHES_PER_CALL, calls
    if fast:
        assert all(name.endswith("_bf16") for name, _ in work), calls
        assert sum(n for name, n in calls if name == CONVERT_KERNEL) == 3, calls
