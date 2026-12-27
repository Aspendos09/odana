"""Whole Inkling 2 Mini graph on Vulkan equals the float64 oracle (T1,
ARCHITECTURE 5.3.8 step 4).

What it checks: the tiny model of tests/tiny_inkling.py runs through
`odana_eval` (prompt, then greedy decode steps); every logit row must equal
tests/inkling_reference.py on the same tokens, and each greedy token must be
the oracle's argmax. The prompt is longer than the sliding window (6), the
relative extent (8) and the log-scale floor (4), so ring caches, the zero
bias row and tau > 1 are all exercised. With ODANA_MAX_BATCH=4 the prompt runs
as several chunks: conv states, rings and the depth-mix stack across chunk
boundaries.

Where it runs: the real GPU through the Windows build by default (WSL sees no
hardware Vulkan), Lavapipe with ODANA_TEST_DEVICE=lavapipe (see
tests/test_vk_quant_types.py).

Not checked here: the --fast path. This random model amplifies small errors
(1e-3 relative weight noise moves the logits by ~50%: top-k flips and a gain
above 1 per layer application, scratch/tiny_inkling_sensitivity.py), so FP16 /
Q8_1 rounding alone exceeds any useful gate. The fast kernels are checked one
by one (tests/test_vk_rel_attention.py) and the whole fast path on the real
model by KL against the exact path (RESEARCH 13.2).

Extending: a well-conditioned tiny model would allow a whole-model --fast case.
"""

import os
import subprocess

import numpy as np
import pytest

from tests import inkling_reference as ref
from tests import tiny_inkling as m
from tests.test_vk_quant_types import SOFTWARE_DEVICES, _device, _windows_path

PROMPT_LENGTH = 12
STEPS = 6
TOKEN_SEED = 5
# max |vulkan - oracle| / max |oracle| over all logit rows. The graph has 16
# layer applications of FP32 math with clips and top-k, and the error grows
# along the decode steps. Measured on the RX 6700 XT (2026-12-06): 3e-6 ..
# 6.6e-5 per row for chunk sizes 1, 4, 5, 6 and 512; the gate is ~3x that.
TOLERANCE = 2e-4
# Top-k and argmax ties closer than this could flip under FP32 noise.
MIN_MARGIN = 1e-5
RUN_TIMEOUT_S = 300


@pytest.fixture(scope="module")
def evaluator(tmp_path_factory):
    """(command prefix, path converter, extra env) for odana_eval."""
    from tools import build

    out = tmp_path_factory.mktemp("eval")
    try:
        if _device() == "gpu":
            return [str(build.build_vulkan_win(out)["eval"])], _windows_path, {}
        return [str(build.build_vulkan(out)["eval"])], str, {"ODANA_VK_DEVICE": "cpu"}
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return m.write(tmp_path_factory.mktemp("tiny_inkling") / "tiny.gguf")


@pytest.mark.parametrize("max_batch", [None, "4"], ids=["one-chunk", "chunks-of-4"])
def test_vulkan_inkling_matches_oracle(evaluator, model, tmp_path, max_batch):
    prompt = [int(t) for t in np.random.default_rng(TOKEN_SEED).integers(0, m.VOCAB_UNPADDED, PROMPT_LENGTH)]
    command, convert, env = evaluator
    if max_batch is not None:
        env = {**env, "ODANA_MAX_BATCH": max_batch}
        # Windows processes see WSL variables only when listed in WSLENV.
        env["WSLENV"] = os.environ.get("WSLENV", "") + ":ODANA_MAX_BATCH"
    out = tmp_path / "logits.bin"
    result = subprocess.run(
        [*command, convert(model.path), ",".join(map(str, prompt)), str(STEPS), convert(out), "--vulkan"],
        capture_output=True, text=True, timeout=RUN_TIMEOUT_S, env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    tokens = [int(t) for t in log.split("tokens:")[1].split()[0].split(",")]
    assert len(tokens) == STEPS + 1, log
    got = np.fromfile(out, dtype="<f4").reshape(STEPS + 1, m.VOCAB_UNPADDED)

    oracle = ref.Oracle(model.weights)
    expected = oracle.forward(prompt + tokens[:STEPS])[PROMPT_LENGTH - 1 :]
    assert oracle.selection_margin > MIN_MARGIN
    top2 = np.sort(expected, axis=1)[:, -2:]
    assert (top2[:, 1] - top2[:, 0]).min() > MIN_MARGIN

    rows = np.abs(got - expected).max(axis=1) / np.abs(expected).max()
    assert rows.max() < TOLERANCE, f"relative error per row {np.array2string(rows, precision=3)}"
    assert tokens == list(expected.argmax(axis=1))


# Chained decode (ARCHITECTURE 5.3.10): more steps than the device token ring
# (4 slots), so the ring wraps.
CHAIN_STEPS = 9


def test_vulkan_inkling_chained_decode_matches_oracle(evaluator, model, tmp_path):
    """odana_eval --chain: the token stays on the GPU and the host queues the
    next step before waiting. Tokens equal the oracle's greedy tokens; the
    decode waits once per step (no hidden Flush) and all but the last wait
    find a later step already submitted."""
    prompt = [int(t) for t in np.random.default_rng(TOKEN_SEED).integers(0, m.VOCAB_UNPADDED, PROMPT_LENGTH)]
    command, convert, env = evaluator
    out = tmp_path / "logits.bin"
    result = subprocess.run(
        [*command, convert(model.path), ",".join(map(str, prompt)), str(CHAIN_STEPS), convert(out),
         "--vulkan", "--chain"],
        capture_output=True, text=True, timeout=RUN_TIMEOUT_S, env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    tokens = [int(t) for t in log.split("tokens:")[1].split()[0].split(",")]
    assert len(tokens) == CHAIN_STEPS + 1, log
    waits = int(log.split("host waits:")[1].split()[0])
    overlapped = int(log.split("overlapped:")[1].split()[0])

    oracle = ref.Oracle(model.weights)
    expected = oracle.forward(prompt + tokens[:CHAIN_STEPS])[PROMPT_LENGTH - 1 :]
    top2 = np.sort(expected, axis=1)[:, -2:]
    assert (top2[:, 1] - top2[:, 0]).min() > MIN_MARGIN
    assert tokens == list(expected.argmax(axis=1))
    assert waits == CHAIN_STEPS, log
    assert overlapped >= CHAIN_STEPS - 1, log


@pytest.mark.parametrize("kv_turbo", ["all", "d4"])
def test_vulkan_inkling_kv_turbo_runs_and_executes_turbo_kernels(evaluator, model, tmp_path, kv_turbo):
    """ODANA_KV_TURBO={all,d4} under --fast runs end-to-end across sliding and
    full Inkling layers on GPU/Vulkan with finite non-zero logits."""
    prompt = [int(t) for t in np.random.default_rng(TOKEN_SEED).integers(0, m.VOCAB_UNPADDED, PROMPT_LENGTH)]
    command, convert, base_env = evaluator
    env = {
        **os.environ,
        **base_env,
        "ODANA_VK_FAST": "1",
        "ODANA_KV_TURBO": kv_turbo,
        "WSLENV": os.environ.get("WSLENV", "") + ":ODANA_VK_FAST:ODANA_KV_TURBO",
    }
    out = tmp_path / f"logits_turbo_{kv_turbo}.bin"
    result = subprocess.run(
        [*command, convert(model.path), ",".join(map(str, prompt)), str(STEPS), convert(out),
         "--vulkan", "--fast"],
        capture_output=True, text=True, timeout=RUN_TIMEOUT_S, env=env,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    tokens = [int(t) for t in log.split("tokens:")[1].split()[0].split(",")]
    assert len(tokens) == STEPS + 1, log
    got = np.fromfile(out, dtype="<f4").reshape(STEPS + 1, m.VOCAB_UNPADDED)
    assert np.all(np.isfinite(got))
    assert float(np.max(np.abs(got))) > 0.0
