"""Vulkan K-quant prompt GEMM (mul_mm_q4k/q5k/q6k and the FP16 mul_mm_q4k_f16 /
mul_mm_q6k_f16) with a non-default tile (Tuning::mulmm_tile, specialization
constants, ARCHITECTURE 5.3.11).

What it checks: odana_kernel_check on a prompt-sized batch (70 tokens >=
kGemmMinTokens, so the tiled GEMM runs, not the matvec) with
ODANA_VK_TUNE=mulmm_tile=16. 100 rows and 70 tokens are not multiples of 16
or 64, so full and partial tiles run, and a host grid that still assumed 64
would leave rows and tokens unwritten. Exact mode (FP32 kernels) is compared
with the float64 product of the gguf-py dequantized weights; fast mode with
DP4A off and FP16 forced (the FP16 kernels) with a looser bound.

Where it runs: like tests/test_vk_quant_types.py (Lavapipe with
ODANA_TEST_DEVICE=lavapipe).

Extending: another tile value is one more entry in TUNES (check its shared
memory against the device: MulMmSharedBytes).
"""

import os
import subprocess

import numpy as np
import pytest
from gguf import GGMLQuantizationType
from gguf.quants import dequantize

from tests import gguf_builder as gb
from tests.test_vk_quant_types import checker  # noqa: F401 (fixture)
from tests.tiny_qwen3 import q4k, q6k
from tests.tiny_qwen35 import q5k

ROWS = 100
COLS = 512  # two 256-value super-blocks per row
TOKENS = 70
SEED = 13
RUN_TIMEOUT_S = 120
# Exact: FP32 sums of 512 products against float64 (~1e-7 measured on the
# RX 6700 XT for the matvecs); the gate is far above that, far below a tile
# bug (missing rows give errors of order 1).
EXACT_TOLERANCE = 2e-5
# FP16: weights and inputs rounded to FP16, FP16 partial sums per 32 values.
FP16_TOLERANCE = 1e-2
TUNE = "mulmm_tile=16"

Q4_K, Q5_K, Q6_K = 12, 13, 14
MAKERS = {Q4_K: q4k, Q5_K: q5k, Q6_K: q6k}
GGUF_TYPES = {
    Q4_K: GGMLQuantizationType.Q4_K,
    Q5_K: GGMLQuantizationType.Q5_K,
    Q6_K: GGMLQuantizationType.Q6_K,
}
CASES = [
    (Q4_K, "exact"),
    (Q5_K, "exact"),
    (Q6_K, "exact"),
    (Q4_K, "fp16"),
    (Q6_K, "fp16"),
]
IDS = ["q4k-exact", "q5k-exact", "q6k-exact", "q4k-fp16", "q6k-fp16"]


@pytest.mark.parametrize(("qtype", "mode"), CASES, ids=IDS)
def test_vulkan_mul_mm_small_tile(checker, tmp_path, qtype, mode):
    rng = np.random.default_rng(SEED + qtype)
    raw = MAKERS[qtype](rng, ROWS, COLS)
    w = dequantize(raw, GGUF_TYPES[qtype]).reshape(ROWS, COLS).astype(np.float64)
    x = rng.standard_normal((TOKENS, COLS)).astype(np.float32)
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.tensor(b"w", [COLS, ROWS], qtype, 0)
    w_path, x_path, y_path = tmp_path / "w.gguf", tmp_path / "x.bin", tmp_path / "y.bin"
    w_path.write_bytes(g.build(data=raw.tobytes()))
    x_path.write_bytes(x.astype("<f4").tobytes())

    command, convert, env = checker
    extra = {"ODANA_VK_TUNE": TUNE}
    flags = ["--vulkan"]
    if mode == "fp16":
        flags.append("--fast")
        extra.update({"ODANA_VK_FORCE_FP16": "1", "ODANA_VK_NO_INT_DOT": "1"})
    # WSL passes ODANA_* to Windows programs only through WSLENV.
    wslenv = ":".join(v for v in (os.environ.get("WSLENV", ""), *extra) if v)
    result = subprocess.run(
        [*command, convert(w_path), convert(x_path), str(TOKENS), convert(y_path), *flags],
        capture_output=True, text=True, timeout=RUN_TIMEOUT_S,
        env={**os.environ, **env, **extra, "WSLENV": wslenv},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    y = np.fromfile(y_path, dtype="<f4").reshape(TOKENS, ROWS)
    expected = x.astype(np.float64) @ w.T
    error = np.abs(y - expected).max() / np.abs(expected).max()
    bound = EXACT_TOLERANCE if mode == "exact" else FP16_TOLERANCE
    assert error < bound, f"{IDS[CASES.index((qtype, mode))]}: {error:.3g}\n{log}"
