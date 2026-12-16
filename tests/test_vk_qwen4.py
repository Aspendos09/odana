"""Whole Qwen4 (qwen4exp) graph on Vulkan equals the float64 oracle
(ARCHITECTURE 4.10.1 steps d-e).

What it checks: the tiny model of tests/tiny_qwen4.py runs through
`odana_eval --vulkan` (prompt, then greedy decode steps); every logit row must
equal tests/qwen4_reference.py on the same tokens and each greedy token must
be the oracle's argmax. The 16-token prompt passes the QSA selection budget
(rows past 11 attend to a selection) and holds EOS tokens (the PLE hash cut).
Cases: the prompt in one chunk and in chunks of 5 (DeltaNet, PLE conv and
indexer state across chunks); a split model (PLE table in the second part);
experts of the last layers in host memory (ODANA_MOE_GPU_LAYERS, read by the
GPU over PCIe, ARCHITECTURE 4.10.1 decision 1).

Where it runs: the real GPU through the Windows build by default, Lavapipe
with ODANA_TEST_DEVICE=lavapipe (see tests/test_vk_quant_types.py).

Not checked here: the --fast path (checked on the real model by KL against
the exact path, CLAUDE.md precision policy).

Extending: a new Qwen4 kernel path (e.g. a prompt GEMM for experts) gets a
case whose chunk size reaches it.
"""

import os
import subprocess

import numpy as np
import pytest

from tests import tiny_qwen4
from tests.qwen4_reference import Qwen4Reference
from tests.test_qwen4 import PROMPT
from tests.test_vk_quant_types import SOFTWARE_DEVICES, _device, _windows_path

STEPS = 4
# max |vulkan - oracle| / max |oracle| over all logit rows (FP32 GPU math
# against float64). Measured on the RX 6700 XT (2026-12-16,
# scratch/qwen4_vk_error.py): 1.9e-6 .. 4.6e-6 per row in every case (the
# CPU engine: 4e-6 .. 7e-6); the gate is ~5x that.
TOLERANCE = 2.5e-5
# Argmax ties closer than this could flip under FP32 noise.
MIN_MARGIN = 1e-4
RUN_TIMEOUT_S = 300
HOST_EXPERT_MESSAGE = "experts in host memory"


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
def tiny(tmp_path_factory):
    return tiny_qwen4.write(tmp_path_factory.mktemp("tiny4") / "tiny-qwen4.gguf")


@pytest.fixture(scope="module")
def tiny_split(tmp_path_factory):
    return tiny_qwen4.write(tmp_path_factory.mktemp("tiny4split") / "tiny-qwen4.gguf", split=True)


def run_eval(evaluator, model_path, out, env_extra: dict[str, str], flags=()) -> tuple[list[int], str]:
    """Runs odana_eval on PROMPT for STEPS greedy steps (extra CLI flags,
    e.g. --fast); (tokens, log)."""
    command, convert, env = evaluator
    env = {**env, **env_extra}
    if env_extra:
        # Windows processes see WSL variables only when listed in WSLENV.
        env["WSLENV"] = os.environ.get("WSLENV", "") + "".join(":" + k for k in env_extra)
    result = subprocess.run(
        [*command, convert(model_path), ",".join(map(str, PROMPT)), str(STEPS), convert(out), "--vulkan", *flags],
        capture_output=True, text=True, timeout=RUN_TIMEOUT_S, env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    tokens = [int(t) for t in log.split("tokens:")[1].split()[0].split(",")]
    assert len(tokens) == STEPS + 1, log
    return tokens, log


def check_against_oracle(model, out, tokens: list[int]) -> None:
    got = np.fromfile(out, dtype="<f4").reshape(STEPS + 1, tiny_qwen4.VOCAB)
    oracle = Qwen4Reference(model.path, model.extra)
    rows = list(oracle.run(PROMPT))[-1:]
    for token in tokens[:STEPS]:
        rows.append(oracle.step(token))
    expected = np.stack(rows)
    top2 = np.sort(expected, axis=1)[:, -2:]
    assert (top2[:, 1] - top2[:, 0]).min() > MIN_MARGIN
    error = np.abs(got - expected).max(axis=1) / np.abs(expected).max()
    assert error.max() < TOLERANCE, f"relative error per row {np.array2string(error, precision=3)}"
    assert tokens == list(expected.argmax(axis=1))


@pytest.mark.parametrize("max_batch", [None, "5"], ids=["one-chunk", "chunks-of-5"])
def test_vulkan_qwen4_matches_oracle(evaluator, tiny, tmp_path, max_batch):
    out = tmp_path / "logits.bin"
    tokens, _ = run_eval(evaluator, tiny.path, out, {} if max_batch is None else {"ODANA_MAX_BATCH": max_batch})
    check_against_oracle(tiny, out, tokens)


def test_vulkan_qwen4_split_model_matches_oracle(evaluator, tiny_split, tmp_path):
    out = tmp_path / "logits.bin"
    tokens, _ = run_eval(evaluator, tiny_split.path, out, {})
    check_against_oracle(tiny_split, out, tokens)


# --fast with the Q8 KV cache (--kv-q8) against --fast with the FP16 cache:
# the random tiny model amplifies FP16 / Q8_1 rounding (--fast vs the oracle:
# 0.09 .. 0.79 relative), so the Q8 cache's QSA reads are checked against the
# FP16 path on the same rounding. Measured 0.01 .. 0.02 on the RX 6700 XT
# (2026-12-17, scratch/qwen4_vk_error.py); a wrong Q8 layout gives garbage.
KV_Q8_VS_F16_TOLERANCE = 0.06


def test_vulkan_qwen4_kv_q8_matches_fp16_cache(evaluator, tiny, tmp_path):
    """Selection-path attention over a Q8 KV cache (the prompt passes the QSA
    budget) gives the FP16 cache's logits and tokens."""
    f16_out, q8_out = tmp_path / "f16.bin", tmp_path / "q8.bin"
    f16_tokens, _ = run_eval(evaluator, tiny.path, f16_out, {}, ["--fast"])
    q8_tokens, _ = run_eval(evaluator, tiny.path, q8_out, {"ODANA_KV_Q8": "1"}, ["--fast"])
    f16 = np.fromfile(f16_out, dtype="<f4").reshape(STEPS + 1, tiny_qwen4.VOCAB)
    q8 = np.fromfile(q8_out, dtype="<f4").reshape(STEPS + 1, tiny_qwen4.VOCAB)
    error = np.abs(q8 - f16).max(axis=1) / np.abs(f16).max()
    assert error.max() < KV_Q8_VS_F16_TOLERANCE, np.array2string(error, precision=3)
    assert q8_tokens == f16_tokens


def test_vulkan_qwen4_host_memory_experts_match_oracle(evaluator, tiny, tmp_path):
    """Experts of layers 2 and 3 live in host-visible system memory; the
    result is unchanged and the engine says where they are."""
    out = tmp_path / "logits.bin"
    tokens, log = run_eval(evaluator, tiny.path, out, {"ODANA_MOE_GPU_LAYERS": "2", "ODANA_MAX_BATCH": "5"})
    assert f"{HOST_EXPERT_MESSAGE}: 2 layers" in log, log
    check_against_oracle(tiny, out, tokens)
