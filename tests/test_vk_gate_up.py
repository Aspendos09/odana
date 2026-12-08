"""Vulkan GateUp for any weight type, and zero-filled Allocate (ARCHITECTURE 5.3.8).

What it checks:
  - `GateUp` (out = silu(Wg x) * (Wu x)) through `odana_kernel_check
    --gate-up` equals the float64 reference for weight types other than
    Q4_K, both on the decode form (n < 4, where the fused kernel only reads
    Q4_K) and the prefill form (n >= 4). A model with Q8_0 / BF16 / IQ FFN
    weights must not be routed into the Q4_K-only kernel;
  - a fresh `Allocate` reads back as zeros (backend.h: "A zero-filled rows x
    cols tensor"), so model code may rely on it.

Where it runs: as tests/test_vk_quant_types.py (real GPU through the Windows
build when WSL interop exists, else Lavapipe; ODANA_TEST_DEVICE overrides).

Extending: a new type is one entry in TYPES, if test_vk_quant_types.py knows
how to make and dequantize it.
"""

import os
import subprocess

import numpy as np
import pytest

from tests import gguf_builder as gb
from tests.test_vk_quant_types import (  # noqa: F401 (checker is a fixture)
    BF16,
    COLS,
    F32,
    IQ4_XS,
    ROWS,
    TOLERANCE,
    TYPE_NAMES,
    checker,
    reference_weight,
    weight_bytes,
)

RUN_TIMEOUT_S = 120
# Linear's gate (TOLERANCE) widened 10x: two FP32 sums multiplied, and the
# prefill GEMM path may round its input to FP16 / Q8_1.
GATE_UP_TOLERANCE = TOLERANCE * 10
SEED = 11
TYPES = (F32, BF16, IQ4_XS)
DECODE_TOKENS = 3  # n < 4: the fused matvec path
PREFILL_TOKENS = 5  # n >= 4: the GEMM path
ZERO_ROWS = 64


def _silu(v: np.ndarray) -> np.ndarray:
    return v / (1.0 + np.exp(-v))


def _write_gate_up(path, qtype: int, gate: bytes, up: bytes) -> None:
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.tensor(b"gate", [COLS, ROWS], qtype, 0)
    g.tensor(b"up", [COLS, ROWS], qtype, len(gate))
    path.write_bytes(g.build(data=gate + up))


def _run(checker, tmp_path, n: int, *flags: str):
    """Runs odana_kernel_check on tmp_path/w.gguf; returns (Y or None, log)."""
    command, convert, env = checker
    w_path, x_path, y_path = tmp_path / "w.gguf", tmp_path / "x.bin", tmp_path / "y.bin"
    result = subprocess.run(
        [*command, convert(w_path), convert(x_path), str(n), convert(y_path),
         "--vulkan", *flags],
        capture_output=True, text=True, timeout=RUN_TIMEOUT_S,
        env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    if result.returncode != 0:
        return None, log
    return np.fromfile(y_path, dtype="<f4").reshape(n, -1), log


@pytest.mark.parametrize("n", [DECODE_TOKENS, PREFILL_TOKENS])
@pytest.mark.parametrize("qtype", TYPES, ids=[TYPE_NAMES[t] for t in TYPES])
def test_gate_up_matches_reference(checker, tmp_path, qtype, n):
    rng = np.random.default_rng(SEED)
    gate, up = weight_bytes(rng, qtype), weight_bytes(rng, qtype)
    x = rng.standard_normal((n, COLS)).astype(np.float32)
    _write_gate_up(tmp_path / "w.gguf", qtype, gate, up)
    (tmp_path / "x.bin").write_bytes(x.astype("<f4").tobytes())
    y, log = _run(checker, tmp_path, n, "--gate-up")
    assert y is not None, log
    xs = x.astype(np.float64)
    want = _silu(xs @ reference_weight(qtype, gate).T) * (
        xs @ reference_weight(qtype, up).T)
    err = np.max(np.abs(y - want)) / np.max(np.abs(want))
    assert err < GATE_UP_TOLERANCE,f"{TYPE_NAMES[qtype]} n={n}: {err:.3g}\n{log}"


def test_allocate_is_zero_filled(checker, tmp_path):
    rng = np.random.default_rng(SEED)
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.tensor(b"w", [COLS, ROWS], F32, 0)
    (tmp_path / "w.gguf").write_bytes(g.build(data=weight_bytes(rng, F32)))
    (tmp_path / "x.bin").write_bytes(b"")
    y, log = _run(checker, tmp_path, ZERO_ROWS, "--zeros")
    assert y is not None, log
    assert not np.any(y), f"{np.count_nonzero(y)} nonzero values\n{log}"
