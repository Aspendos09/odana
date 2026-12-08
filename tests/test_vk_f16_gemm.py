"""--fast FP16 GEMM (mul_mm_bf16_f16 / mul_mm_f32_f16) does not overflow (ARCHITECTURE 4.9 B).

What it checks: BF16 and F32 weights through odana_kernel_check --fast at a
prompt-sized batch (n >= kBf16GemmMinRows, the FP16 tiled GEMM), with
positive weights and inputs whose products are exact in FP16 (<= 5120) but
whose sum over one 32-column step (up to 163840) is past the FP16 maximum
65504. FP16 partial sums give Inf; FP32 accumulation gives the exact float64
product. Vision encoders with outlier activations hit the same case.

Where it runs: as tests/test_vk_quant_types.py (real GPU through the Windows
build when WSL interop exists, else Lavapipe; ODANA_TEST_DEVICE overrides).

Extending: another FP16 GEMM variant is one more entry in TYPES.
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
    ROWS,
    TYPE_NAMES,
    checker,
)

RUN_TIMEOUT_S = 120
SEED = 5
TOKENS = 16  # >= kBf16GemmMinRows (vk_backend.cpp): the tiled FP16 GEMM
# Values exact in BF16 and FP16; every product (<= 20 * 256 = 5120) is exact
# in FP16, and 32 of them reach 163840 > 65504 (the FP16 maximum).
WEIGHT_VALUES = np.array([16.0, 20.0], dtype=np.float32)
INPUT_VALUES = np.array([192.0, 256.0], dtype=np.float32)
# FP32 sums of exact products: only the final rounding to FP32 differs.
TOLERANCE = 1e-6
TYPES = (BF16, F32)


def _weight_bytes(qtype: int, w: np.ndarray) -> bytes:
    if qtype == F32:
        return w.astype("<f4").tobytes()
    return (w.astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()


@pytest.mark.parametrize("qtype", TYPES, ids=[TYPE_NAMES[t] for t in TYPES])
def test_fast_gemm_sums_past_fp16_max(checker, tmp_path, qtype):
    rng = np.random.default_rng(SEED)
    w = rng.choice(WEIGHT_VALUES, size=(ROWS, COLS))
    x = rng.choice(INPUT_VALUES, size=(TOKENS, COLS))
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.tensor(b"w", [COLS, ROWS], qtype, 0)
    (tmp_path / "w.gguf").write_bytes(g.build(data=_weight_bytes(qtype, w)))
    (tmp_path / "x.bin").write_bytes(x.astype("<f4").tobytes())
    command, convert, env = checker
    result = subprocess.run(
        [*command, convert(tmp_path / "w.gguf"), convert(tmp_path / "x.bin"),
         str(TOKENS), convert(tmp_path / "y.bin"), "--vulkan", "--fast"],
        capture_output=True, text=True, timeout=RUN_TIMEOUT_S,
        env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    y = np.fromfile(tmp_path / "y.bin", dtype="<f4").reshape(TOKENS, ROWS)
    want = x.astype(np.float64) @ w.astype(np.float64).T
    assert np.all(np.isfinite(y)), f"{np.count_nonzero(~np.isfinite(y))} non-finite\n{log}"
    err = np.max(np.abs(y - want)) / np.max(np.abs(want))
    assert err < TOLERANCE, f"{TYPE_NAMES[qtype]}: {err:.3g}\n{log}"


# Tile values (Tuning::gemm_tile, specialization constants, ARCHITECTURE
# 5.3.11): "" is the default 64 tile, 16 the smallest and 128 the largest
# valid one (any power of two between runs the same SPIR-V). TILED_TOKENS is
# past every tile and not a multiple of any, so full and partial tiles run.
TILES = ["", "gemm_tile=16", "gemm_tile=128"]
TILED_TOKENS = 150
# FP16 inputs (11-bit mantissa) with FP32 sums of random-sign products.
TILED_TOLERANCE = 5e-3


@pytest.mark.parametrize("tune", TILES, ids=["tile64", "tile16", "tile128"])
@pytest.mark.parametrize("qtype", TYPES, ids=[TYPE_NAMES[t] for t in TYPES])
def test_fast_gemm_tile_variants(checker, tmp_path, qtype, tune):
    rng = np.random.default_rng(SEED + 1)
    # BF16-exact weights (top 16 bits of FP32), so only the GEMM rounds.
    w = rng.standard_normal((ROWS, COLS)).astype(np.float32)
    w = (w.view(np.uint32) & 0xFFFF0000).view(np.float32)
    x = rng.standard_normal((TILED_TOKENS, COLS)).astype(np.float32)
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.tensor(b"w", [COLS, ROWS], qtype, 0)
    (tmp_path / "w.gguf").write_bytes(g.build(data=_weight_bytes(qtype, w)))
    (tmp_path / "x.bin").write_bytes(x.astype("<f4").tobytes())
    command, convert, env = checker
    extra = {"ODANA_VK_TUNE": tune} if tune else {}
    # WSL passes ODANA_* to Windows programs only through WSLENV.
    wslenv = ":".join(v for v in (os.environ.get("WSLENV", ""), *extra) if v)
    result = subprocess.run(
        [*command, convert(tmp_path / "w.gguf"), convert(tmp_path / "x.bin"),
         str(TILED_TOKENS), convert(tmp_path / "y.bin"), "--vulkan", "--fast"],
        capture_output=True, text=True, timeout=RUN_TIMEOUT_S,
        env={**os.environ, **env, **extra, "WSLENV": wslenv},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    y = np.fromfile(tmp_path / "y.bin", dtype="<f4").reshape(TILED_TOKENS, ROWS)
    want = x.astype(np.float64) @ w.astype(np.float64).T
    err = np.max(np.abs(y - want)) / np.max(np.abs(want))
    assert err < TILED_TOLERANCE, f"{tune or 'default'}: {err:.3g}\n{log}"
