"""Vulkan matvec for Inkling 2 Mini's weight types equals W . X (ARCHITECTURE 5.3.8).

What it checks: for each ggml type the Inkling file uses beyond the Qwen set
(IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ3_XXS, IQ4_XS, NVFP4, Q2_0, BF16; IQ3_S
too, which Bonsai-style mixes use; MXFP4, in unsloth's UD-Q2_K_XL; Q8_0), a GGUF holding one
random but valid weight `w` (ROWS x COLS) and a random input X (TOKENS rows)
go through `odana_kernel_check`, which runs the backend's Linear. The result
must equal float64 W . X, where W is dequantized by gguf-py (Q2_0, which
gguf-py does not know, by a numpy copy of ggml-quants.c dequantize_row_q2_0).

Where it runs: on the real GPU through the Windows build and WSL interop
(ODANA_TEST_DEVICE=gpu, the default when cmd.exe exists; the owner's choice
of 2026-12-06: kernel checks should not load the CPU), else on Lavapipe
(ODANA_TEST_DEVICE=lavapipe).

Extending: a new type is one entry in BLOCKS (block bytes generator) and, if
gguf-py lacks it, a dequantizer next to dequantize_q2_0.
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from gguf.quants import dequantize

from tests import gguf_builder as gb

ROWS = 64
COLS = 512  # two 256-value super-blocks per row
TOKENS = 3  # matvec path (n < 4), one token per workgroup z
# max |vulkan - reference| / max |reference|: FP32 sums of 512 products in a
# different order than float64. Measured on the RX 6700 XT (2026-12-06):
# 1.1e-7 .. 2.1e-7 over the eight types; the gate is ~10x that.
TOLERANCE = 2e-6
SOFTWARE_DEVICES = ("llvmpipe", "lavapipe", "swiftshader")
RUN_TIMEOUT_S = 120
SEED = 7

# ggml type ids (ggml.h; gguf-py 0.19 lacks Q2_0).
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS = 16, 17, 18, 19, 21, 22, 23
F32, Q8_0, MXFP4, BF16, NVFP4, Q2_0 = 0, 8, 39, 30, 40, 42
TYPE_NAMES = {
    IQ2_XXS: "iq2_xxs",
    IQ2_XS: "iq2_xs",
    IQ2_S: "iq2_s",
    IQ4_XS: "iq4_xs",
    IQ1_S: "iq1_s",
    IQ3_XXS: "iq3_xxs",
    IQ3_S: "iq3_s",
    NVFP4: "nvfp4",
    Q2_0: "q2_0",
    BF16: "bf16",
    F32: "f32",
    Q8_0: "q8_0",
    MXFP4: "mxfp4",
}
# Super-block scale d: small positive fp16 so values stay O(1).
SCALE_LOW, SCALE_HIGH = 0.002, 0.02
# NVFP4 UE4M3 scale bytes around 2^-4 .. 2^0 (exponent field 3..7), avoiding
# 0x7F (decoded as 0) and huge values.
UE4M3_LOW, UE4M3_HIGH = 0x18, 0x3F


def _half(rng, n: int) -> np.ndarray:
    """n fp16 scales as bytes (n x 2)."""
    d = rng.uniform(SCALE_LOW, SCALE_HIGH, size=n).astype(np.float16)
    return d.view(np.uint8).reshape(n, 2)


def _blocks_with_d(block_bytes: int):
    """Generator: fp16 d followed by random bytes (every bit pattern is valid)."""

    def make(rng, n_blocks: int) -> np.ndarray:
        rest = rng.integers(0, 256, size=(n_blocks, block_bytes - 2), dtype=np.uint8)
        return np.concatenate([_half(rng, n_blocks), rest], axis=1)

    return make


def _nvfp4(rng, n_blocks: int) -> np.ndarray:
    scales = rng.integers(UE4M3_LOW, UE4M3_HIGH + 1, size=(n_blocks, 4), dtype=np.uint8)
    qs = rng.integers(0, 256, size=(n_blocks, 32), dtype=np.uint8)
    return np.concatenate([scales, qs], axis=1)


# MXFP4 E8M0 scale bytes: value 2^(e - 128) (the FP4 table is doubled), so
# 120..134 keeps weights around 2^-8 .. 2^6 times the FP4 levels.
E8M0_LOW, E8M0_HIGH = 120, 134


def _mxfp4(rng, n_blocks: int) -> np.ndarray:
    scales = rng.integers(E8M0_LOW, E8M0_HIGH + 1, size=(n_blocks, 1), dtype=np.uint8)
    qs = rng.integers(0, 256, size=(n_blocks, 16), dtype=np.uint8)
    return np.concatenate([scales, qs], axis=1)


def _bf16(rng, n_values: int) -> np.ndarray:
    values = rng.standard_normal(n_values).astype(np.float32)
    return (values.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)


# type -> (values per block, bytes per block, generator)
BLOCKS = {
    IQ2_XXS: (256, 66, _blocks_with_d(66)),
    IQ2_XS: (256, 74, _blocks_with_d(74)),
    IQ2_S: (256, 82, _blocks_with_d(82)),
    IQ4_XS: (256, 136, _blocks_with_d(136)),
    IQ1_S: (256, 50, _blocks_with_d(50)),
    IQ3_XXS: (256, 98, _blocks_with_d(98)),
    IQ3_S: (256, 110, _blocks_with_d(110)),
    NVFP4: (64, 36, _nvfp4),
    Q2_0: (64, 18, _blocks_with_d(18)),
    Q8_0: (32, 34, _blocks_with_d(34)),  # fp16 d + 32 int8
    MXFP4: (32, 17, _mxfp4),  # E8M0 scale + 16 bytes of FP4 pairs
}


def dequantize_q2_0(raw: np.ndarray) -> np.ndarray:
    """ggml-quants.c dequantize_row_q2_0: value j = ((qs[j/4] >> 2(j%4)) & 3) - 1, times d."""
    blocks = raw.reshape(-1, 18)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:]
    codes = (qs[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
    return ((codes.reshape(-1, 64).astype(np.float32) - 1) * d).reshape(-1)


def weight_bytes(rng, qtype: int) -> bytes:
    if qtype == BF16:
        return _bf16(rng, ROWS * COLS).tobytes()
    if qtype == F32:
        return rng.standard_normal(ROWS * COLS).astype("<f4").tobytes()
    per_block, _, make = BLOCKS[qtype]
    return make(rng, ROWS * COLS // per_block).tobytes()


def reference_weight(qtype: int, raw: bytes) -> np.ndarray:
    data = np.frombuffer(raw, dtype=np.uint8)
    if qtype == Q2_0:
        values = dequantize_q2_0(data)
    elif qtype == F32:
        values = data.view("<f4")
    else:
        row_bytes = data.size // ROWS
        values = dequantize(data.reshape(ROWS, row_bytes), qtype)
    return np.asarray(values, dtype=np.float64).reshape(ROWS, COLS)


def write_weight_gguf(path: Path, qtype: int, raw: bytes) -> None:
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    g.tensor(b"w", [COLS, ROWS], qtype, 0)
    path.write_bytes(g.build(data=raw))


def _has_interop() -> bool:
    return shutil.which("cmd.exe") is not None and shutil.which("wslpath") is not None


def _device() -> str:
    return os.environ.get("ODANA_TEST_DEVICE", "gpu" if _has_interop() else "lavapipe")


def _windows_path(path: Path) -> str:
    return subprocess.run(
        ["wslpath", "-w", str(path)], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture(scope="module")
def checker(tmp_path_factory):
    """(command prefix, path converter, extra env) for odana_kernel_check."""
    from tools import build

    out = tmp_path_factory.mktemp("kcheck")
    try:
        if _device() == "gpu":
            exe = build.build_vulkan_win(out)["kernel_check"]
            return [str(exe)], _windows_path, {}
        exe = build.build_vulkan(out)["kernel_check"]
        return [str(exe)], str, {"ODANA_VK_DEVICE": "cpu"}
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")


def run_check(
    checker, tmp_path: Path, qtype: int, raw: bytes, x: np.ndarray, *flags: str
):
    """Runs the tool; returns (y or None, stdout + stderr)."""
    command, convert, env = checker
    w_path, x_path, y_path = tmp_path / "w.gguf", tmp_path / "x.bin", tmp_path / "y.bin"
    write_weight_gguf(w_path, qtype, raw)
    x_path.write_bytes(x.astype("<f4").tobytes())
    result = subprocess.run(
        [
            *command,
            convert(w_path),
            convert(x_path),
            str(TOKENS),
            convert(y_path),
            "--vulkan",
            *flags,
        ],
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    if result.returncode != 0:
        return None, log
    return np.fromfile(y_path, dtype="<f4").reshape(TOKENS, -1), log


@pytest.mark.parametrize("qtype", list(TYPE_NAMES), ids=list(TYPE_NAMES.values()))
def test_vulkan_linear_matches_dequantized_product(checker, tmp_path, qtype):
    rng = np.random.default_rng(SEED + qtype)
    raw = weight_bytes(rng, qtype)
    x = rng.standard_normal((TOKENS, COLS)).astype(np.float32)
    expected = x.astype(np.float64) @ reference_weight(qtype, raw).T

    y, log = run_check(checker, tmp_path, qtype, raw, x)

    assert y is not None, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    error = np.abs(y - expected).max() / np.abs(expected).max()
    assert error < TOLERANCE, f"{TYPE_NAMES[qtype]}: relative error {error:.3g}"


# --fast IQ4_XS matvec (linear_iq4_xs_dp4a, Inkling's lm_head): the input is
# Q8_1-rounded first, then the int8 dot products are exact; what is left is
# FP32 summation. Measured on the RX 6700 XT (2026-12-07): 1.2e-7 (fp16 scale
# rounded toward zero); the gate is ~15x that.
FAST_DP4A_TOLERANCE = 2e-6
# Distance to the exact product that shows the Q8_1 input was used (int8
# rounding moves results by ~1e-3 relative; FP32 alone by ~1e-7).
Q8_INPUT_MIN_ERROR = 1e-5


def test_vulkan_iq4_xs_fast_matvec_uses_q8_1_input(checker, tmp_path):
    """--fast IQ4_XS matvec equals W . q8_1(X): the DP4A kernel, not FP32."""
    from tests.test_vk_moe import q8_1_round  # lazy: test_vk_moe imports this module

    rng = np.random.default_rng(SEED + 200)
    raw = weight_bytes(rng, IQ4_XS)
    x = rng.standard_normal((TOKENS, COLS)).astype(np.float32)
    w = reference_weight(IQ4_XS, raw)

    y, log = run_check(checker, tmp_path, IQ4_XS, raw, x, "--fast")

    assert y is not None, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    errors = []
    for toward_zero in (False, True):  # fp16 scale rounding: nearest or RTZ
        expected = q8_1_round(x, toward_zero) @ w.T
        errors.append(np.abs(y - expected).max() / np.abs(expected).max())
    exact = x.astype(np.float64) @ w.T
    exact_error = np.abs(y - exact).max() / np.abs(exact).max()
    assert min(errors) < FAST_DP4A_TOLERANCE, f"relative errors {errors}"
    assert exact_error > Q8_INPUT_MIN_ERROR, f"FP32 path ran: {exact_error:.3g}"


def test_vulkan_q8_0_fast_matvec_uses_q8_1_input(checker, tmp_path):
    """--fast Q8_0 matvec (linear_q8_0_dp4a, Inkling's attention and dense
    projections) equals W . q8_1(X): the DP4A kernel, not FP32."""
    from tests.test_vk_moe import q8_1_round  # lazy: test_vk_moe imports this module

    rng = np.random.default_rng(SEED + 201)
    raw = weight_bytes(rng, Q8_0)
    x = rng.standard_normal((TOKENS, COLS)).astype(np.float32)
    w = reference_weight(Q8_0, raw)

    y, log = run_check(checker, tmp_path, Q8_0, raw, x, "--fast")

    assert y is not None, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    errors = []
    for toward_zero in (False, True):  # fp16 scale rounding: nearest or RTZ
        expected = q8_1_round(x, toward_zero) @ w.T
        errors.append(np.abs(y - expected).max() / np.abs(expected).max())
    exact = x.astype(np.float64) @ w.T
    exact_error = np.abs(y - exact).max() / np.abs(exact).max()
    assert min(errors) < FAST_DP4A_TOLERANCE, f"relative errors {errors}"
    assert exact_error > Q8_INPUT_MIN_ERROR, f"FP32 path ran: {exact_error:.3g}"


# Types the Inkling file stores its embedding in (token_embd is IQ4_XS); Embed
# dequantizes rows on the CPU (quants::Dequantize) and uploads them.
EMBED_TYPES = [IQ4_XS, BF16]


@pytest.mark.parametrize("qtype", EMBED_TYPES, ids=[TYPE_NAMES[t] for t in EMBED_TYPES])
def test_vulkan_embed_rows_match_dequantized_rows(checker, tmp_path, qtype):
    rng = np.random.default_rng(SEED + 100 + qtype)
    raw = weight_bytes(rng, qtype)
    expected = reference_weight(qtype, raw)[:TOKENS]

    y, log = run_check(
        checker, tmp_path, qtype, raw, np.zeros((TOKENS, COLS)), "--embed"
    )

    assert y is not None, log
    np.testing.assert_allclose(y, expected, rtol=1e-6, atol=1e-7)


# Matvec rows per workgroup (Tuning::matvec_rows, specialization constant 0 of
# linear_* / gate_up / qkv / moe_iq, ARCHITECTURE 5.3.11; default 4). With 1
# a host grid that still assumed 4 would leave 3/4 of the rows unwritten; 8
# runs 256-thread workgroups.
MATVEC_TUNES = ["matvec_rows=1", "matvec_rows=8"]


@pytest.mark.parametrize("tune", MATVEC_TUNES, ids=["rows1", "rows8"])
def test_vulkan_matvec_rows_per_workgroup(checker, tmp_path, monkeypatch, tune):
    monkeypatch.setenv("ODANA_VK_TUNE", tune)
    # WSL passes ODANA_* to Windows programs only through WSLENV.
    monkeypatch.setenv(
        "WSLENV",
        ":".join(v for v in (os.environ.get("WSLENV", ""), "ODANA_VK_TUNE") if v),
    )
    rng = np.random.default_rng(SEED + IQ4_XS)
    raw = weight_bytes(rng, IQ4_XS)
    x = rng.standard_normal((TOKENS, COLS)).astype(np.float32)
    expected = x.astype(np.float64) @ reference_weight(IQ4_XS, raw).T

    y, log = run_check(checker, tmp_path, IQ4_XS, raw, x)

    assert y is not None, log
    error = np.abs(y - expected).max() / np.abs(expected).max()
    assert error < TOLERANCE, f"{tune}: relative error {error:.3g}"
