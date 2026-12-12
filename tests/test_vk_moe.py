"""Vulkan MoeFfn equals a float64 numpy MoE (ARCHITECTURE 5.3.8 step 2).

What it checks: a GGUF with a small MoE (EXPERTS experts, top USED, model dim
DIM, expert width FF) in Inkling 2 Mini's weight types goes through
`odana_kernel_check --moe`; the result must equal the reference below, written
from llama.cpp build_moe_ffn (RESEARCH 13.1): p = sigmoid(router x); the USED
experts with the largest p + probs_b; weights p / (sum p + 1e-20) * 8; per
expert [g | u] = gate_up x (times its scale), situ(g, u) = 4 tanh(g / 4)
sigmoid(g) * 25 tanh(u / 25); y = sum w_e * down_e situ * down scale_e.

Where it runs: like tests/test_vk_quant_types.py (real GPU through the Windows
build by default, Lavapipe with ODANA_TEST_DEVICE=lavapipe).

Token counts: TOKENS (3, the per-token matvec path) and PROMPT_TOKENS (200:
the prompt path, tokens grouped by expert into 64-entry tiles, ~100 entries
per expert so experts span several tiles).

decode-loop: the profiling harness mode (`--decode-loop R`, ARCHITECTURE
5.3.9) runs each token as its own one-token MoeFfn, R times; its output must
equal the same reference and the tool must report the calls it made.

Extending: a new path threshold gets a token count on each side of it.
"""

import numpy as np
import pytest

from tests import gguf_builder as gb
from tests.test_vk_quant_types import (  # noqa: F401 (checker is a fixture)
    BLOCKS,
    IQ1_S,
    IQ2_S,
    IQ2_XS,
    IQ2_XXS,
    IQ4_NL,
    MXFP4,
    NVFP4,
    Q2_0,
    SOFTWARE_DEVICES,
    _device,
    checker,
    dequantize_q2_0,
)
from gguf.quants import dequantize

EXPERTS = 16
USED = 8
DIM = 512
FF = 256
TOKENS = 3
PROMPT_TOKENS = 200
WEIGHTS_SCALE = 8.0
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0
NORM_EPS = 1e-20
# max |vulkan - reference| / max |reference|; FP32 sums over 512 and 256
# values and the situ nonlinearity. Measured on the RX 6700 XT (2026-12-06):
# 2.2e-7 .. 3.5e-7 over the five cases; the gate is ~10x that.
TOLERANCE = 3e-6
# --fast runs the v_dot2_f32_f16 inner loop in moe_mm.comp (packed f16vec2
# weights/activations accumulated in FP32).
FAST_TOLERANCE = 2e-3
# --fast decode (ARCHITECTURE 5.3.9): moe_dec.comp takes Q8_1 activations (X
# and H rounded to int8 per 32 values) into DP4A dots. The reference rounds
# them the same way (q8_1_round), so what is left is FP32 order, and for the
# offset types (value = q - c: IQ1_S delta, Q2_0) the fp16 d * sum q field,
# which the reference takes as d16 * sum q. Measured on the RX 6700 XT
# (2026-12-06): 1.6e-7 without offset types; 1.6e-4 with Q2_0, 1.2e-3 with
# IQ1_S + Q2_0. Without the emulation the error is 1.1e-2 .. 1.7e-2.
FAST_DECODE_TOLERANCE = 1e-5
FAST_DECODE_OFFSET_TOLERANCE = 2e-3
Q8_BLOCK = 32
SEED = 11
LOOP_REPEATS = 2  # --decode-loop repetitions in the harness case
F32 = 0

# (gate_up type, down type, with scales and selection bias)
CASES = [
    (IQ2_XXS, NVFP4, True),
    (IQ2_XS, Q2_0, True),
    (IQ1_S, Q2_0, True),
    (IQ2_S, NVFP4, True),
    (IQ2_XXS, Q2_0, False),
    (IQ2_XXS, MXFP4, True),  # unsloth UD-Q2_K_XL: one layer's ffn_down_exps
    (IQ2_XXS, IQ4_NL, True),  # unsloth UD-IQ3_XXS: four layers' ffn_down_exps
]


def quantized(rng, qtype: int, n_values: int) -> bytes:
    per_block, _, make = BLOCKS[qtype]
    return make(rng, n_values // per_block).tobytes()


def dequantized(qtype: int, raw: bytes, rows: int, cols: int) -> np.ndarray:
    data = np.frombuffer(raw, dtype=np.uint8)
    if qtype == Q2_0:
        values = dequantize_q2_0(data)
    else:
        values = dequantize(data.reshape(rows, -1), qtype)
    return np.asarray(values, dtype=np.float64).reshape(rows, cols)


def q8_1_round(v: np.ndarray, toward_zero: bool) -> np.ndarray:
    """v after quantize_q8_1.comp and back: per 32 values int8
    q = round(v * 127 / max |v|), times d = max |v| / 127 stored as fp16.
    packHalf2x16 may round to nearest or toward zero (AMD: v_cvt_pkrtz)."""
    blocks = v.reshape(-1, Q8_BLOCK).astype(np.float32)
    amax = np.abs(blocks).max(axis=1, keepdims=True)
    inv = np.where(amax > 0, 127.0 / np.maximum(amax, 1e-30), 0.0).astype(np.float32)
    q = np.clip(np.round(blocks * inv), -127, 127)
    d32 = (amax / np.float32(127.0)).astype(np.float32)
    d16 = d32.astype(np.float16)
    if toward_zero:
        over = np.abs(d16.astype(np.float32)) > np.abs(d32)
        d16 = np.where(over, np.nextafter(d16, np.float16(0)), d16)
    return (q * d16.astype(np.float64)).reshape(v.shape)


def reference(
    x, router, bias, gate_up, gu_scale, down, down_scale, q8=None
) -> np.ndarray:
    """float64 MoE of x [TOKENS, DIM]; gate_up [E, 2FF, DIM], down [E, DIM, FF].
    q8: None, or the fp16 rounding (toward_zero) with which the expert
    inputs (x, then situ) are Q8_1-rounded first."""
    act_q8 = q8 is not None
    out = np.zeros((x.shape[0], DIM))
    for t, row in enumerate(x):
        expert_in = q8_1_round(row, q8) if act_q8 else row
        p = 1.0 / (1.0 + np.exp(-(router @ row)))
        chosen = np.argsort(-(p + bias), kind="stable")[:USED]
        w = p[chosen] / (p[chosen].sum() + NORM_EPS) * WEIGHTS_SCALE
        for e, we in zip(chosen, w):
            gu = gate_up[e] @ expert_in * gu_scale[e]
            g, u = gu[:FF], gu[FF:]
            act = SITU_BETA * np.tanh(g / SITU_BETA) / (1.0 + np.exp(-g))
            act *= SITU_LINEAR_BETA * np.tanh(u / SITU_LINEAR_BETA)
            if act_q8:
                act = q8_1_round(act, q8)
            out[t] += we * down_scale[e] * (down[e] @ act)
    return out


def selection_margin(x, router, bias) -> float:
    """Smallest gap between the USED-th and next selection score (ties flip)."""
    gaps = []
    for row in x:
        p = 1.0 / (1.0 + np.exp(-(router @ row)))
        s = np.sort(p + bias)[::-1]
        gaps.append(s[USED - 1] - s[USED])
    return min(gaps)


@pytest.mark.parametrize(
    "tokens,fast,loop",
    [
        (TOKENS, False, 0),
        (TOKENS, True, 0),
        (TOKENS, True, LOOP_REPEATS),
        (PROMPT_TOKENS, False, 0),
        (PROMPT_TOKENS, True, 0),
    ],
    ids=["decode", "decode-fast", "decode-loop", "prompt", "prompt-fast"],
)
@pytest.mark.parametrize(
    "gate_type,down_type,extras",
    CASES,
    ids=[f"{g}-{d}-{'scaled' if e else 'plain'}" for g, d, e in CASES],
)
def test_vulkan_moe_matches_reference(
    checker, tmp_path, gate_type, down_type, extras, tokens, fast, loop
):
    rng = np.random.default_rng(SEED + gate_type * 64 + down_type)
    router = (rng.standard_normal((EXPERTS, DIM)) * 0.05).astype(np.float32)
    bias = (rng.standard_normal(EXPERTS) * 0.1).astype(np.float32)
    gu_scale = rng.uniform(0.5, 1.5, EXPERTS).astype(np.float32)
    down_scale = rng.uniform(0.5, 1.5, EXPERTS).astype(np.float32)
    gate_raw = quantized(rng, gate_type, EXPERTS * 2 * FF * DIM)
    down_raw = quantized(rng, down_type, EXPERTS * DIM * FF)
    x = rng.standard_normal((tokens, DIM)).astype(np.float32)

    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    data = b""

    def add(name: str, dims: list[int], qtype: int, raw: bytes) -> None:
        nonlocal data
        data += b"\0" * (gb.align(len(data), gb.DEFAULT_ALIGNMENT) - len(data))
        g.tensor(name.encode(), dims, qtype, len(data))
        data += raw

    add("router", [DIM, EXPERTS], F32, router.tobytes())
    add("gate_up", [DIM, 2 * FF, EXPERTS], gate_type, gate_raw)
    add("down", [FF, DIM, EXPERTS], down_type, down_raw)
    if extras:
        add("probs_b", [EXPERTS], F32, bias.tobytes())
        add("gate_up_s", [EXPERTS], F32, gu_scale.tobytes())
        add("down_s", [EXPERTS], F32, down_scale.tobytes())
    else:
        bias = np.zeros(EXPERTS, np.float32)
        gu_scale = np.ones(EXPERTS, np.float32)
        down_scale = np.ones(EXPERTS, np.float32)
    w_path, x_path, y_path = tmp_path / "w.gguf", tmp_path / "x.bin", tmp_path / "y.bin"
    w_path.write_bytes(g.build(data=data))
    x_path.write_bytes(x.astype("<f4").tobytes())

    gate_up = dequantized(gate_type, gate_raw, EXPERTS * 2 * FF, DIM).reshape(
        EXPERTS, 2 * FF, DIM
    )
    down = dequantized(down_type, down_raw, EXPERTS * DIM, FF).reshape(EXPERTS, DIM, FF)
    x64 = x.astype(np.float64)
    expected = reference(
        x64,
        router.astype(np.float64),
        bias.astype(np.float64),
        gate_up,
        gu_scale.astype(np.float64),
        down,
        down_scale.astype(np.float64),
    )
    assert selection_margin(x64, router.astype(np.float64), bias) > 1e-5

    command, convert, env = checker
    import os
    import subprocess

    flags = ["--vulkan", "--moe"] + (["--fast"] if fast else [])
    if loop:
        flags += ["--decode-loop", str(LOOP_REPEATS)]
    run_env = {**os.environ, **env}
    if fast and _device() != "gpu":
        run_env["ODANA_VK_FORCE_FP16"] = "1"
    result = subprocess.run(
        [
            *command,
            convert(w_path),
            convert(x_path),
            str(tokens),
            convert(y_path),
            *flags,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        env=run_env,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    if loop:
        assert f"decode-loop: {LOOP_REPEATS * tokens} calls" in log, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    y = np.fromfile(y_path, dtype="<f4").reshape(tokens, DIM)
    error = np.abs(y - expected).max() / np.abs(expected).max()
    if fast and tokens == TOKENS:
        # The Q8_1 reference, with whichever fp16 rounding the GPU used.
        error = min(
            np.abs(y - r).max() / np.abs(r).max()
            for r in (
                reference(
                    x64,
                    router.astype(np.float64),
                    bias.astype(np.float64),
                    gate_up,
                    gu_scale.astype(np.float64),
                    down,
                    down_scale.astype(np.float64),
                    q8=rtz,
                )
                for rtz in (False, True)
            )
        )
    tol = TOLERANCE
    if fast:
        offset = gate_type == IQ1_S or down_type == Q2_0
        decode_tol = FAST_DECODE_OFFSET_TOLERANCE if offset else FAST_DECODE_TOLERANCE
        tol = decode_tol if tokens == TOKENS else FAST_TOLERANCE
    assert error < tol, f"relative error {error:.3g}"
