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


@pytest.fixture(scope="module")
def tiny_long(tmp_path_factory):
    """The tiny model with top_k LONG_TOP_K (the real model's selection sizes
    in blocks are 512 of thousands; here 256 of up to 425)."""
    saved = tiny_qwen4.INDEX_TOP_K
    tiny_qwen4.INDEX_TOP_K = LONG_TOP_K
    try:
        return tiny_qwen4.write(tmp_path_factory.mktemp("tiny4long") / "tiny-qwen4.gguf")
    finally:
        tiny_qwen4.INDEX_TOP_K = saved


@pytest.fixture(scope="module")
def tiny_256_experts(tmp_path_factory):
    """The tiny model with the real model's 256 experts (the prompt GEMM's
    expert sort once held 128, 2026-12-17)."""
    saved = tiny_qwen4.EXPERTS
    tiny_qwen4.EXPERTS = REAL_EXPERTS
    try:
        return tiny_qwen4.write(tmp_path_factory.mktemp("tiny4e256") / "tiny-qwen4.gguf")
    finally:
        tiny_qwen4.EXPERTS = saved


REAL_EXPERTS = 256


@pytest.fixture(scope="module")
def tiny_group8(tmp_path_factory):
    """The tiny model with eight query heads per KV head, the real model's
    group (16 / 2): --fast decode attention runs it as two slices of four."""
    saved = tiny_qwen4.HEADS, tiny_qwen4.KV_HEADS
    tiny_qwen4.HEADS, tiny_qwen4.KV_HEADS = REAL_GROUP, 1
    try:
        return tiny_qwen4.write(tmp_path_factory.mktemp("tiny4g8") / "tiny-qwen4.gguf")
    finally:
        tiny_qwen4.HEADS, tiny_qwen4.KV_HEADS = saved


REAL_GROUP = 8
# Decode attention against the serial kernel on the same cache, relative to
# the largest logit: the decode kernel's FP16 / int8 query rounding, which the
# random tiny model amplifies (group 2, unsliced: 0.004 FP16 / 0.010 Q8;
# group 8 sliced: 0.007 / 0.013). Wrong heads in a slice give errors near 1.
DECODE_VS_SERIAL_TOLERANCE = 3e-2


# Long-context case: top_k 1024 (256 blocks, more than one workgroup's 256
# threads see) and a 1700-token prompt, so the chunk 1024 .. 1535 is a full
# 512-row selection chunk (the real model hung on its first full one,
# 2026-12-17) and each row attends to more than 1024 positions (many tiles).
LONG_TOP_K = 1024
LONG_PROMPT_LEN = 1700
LONG_PROMPT_SEED = 5


def long_prompt() -> list[int]:
    """LONG_PROMPT_LEN random tokens (EOS included now and then)."""
    rng = np.random.default_rng(LONG_PROMPT_SEED)
    return [int(t) for t in rng.integers(0, tiny_qwen4.VOCAB, LONG_PROMPT_LEN)]


def run_eval(evaluator, model_path, out, env_extra: dict[str, str], flags=(), prompt=PROMPT) -> tuple[list[int], str]:
    """Runs odana_eval on `prompt` for STEPS greedy steps (extra CLI flags,
    e.g. --fast); (tokens, log)."""
    command, convert, env = evaluator
    env = {**env, **env_extra}
    if env_extra:
        # Windows processes see WSL variables only when listed in WSLENV.
        env["WSLENV"] = os.environ.get("WSLENV", "") + "".join(":" + k for k in env_extra)
    result = subprocess.run(
        [*command, convert(model_path), ",".join(map(str, prompt)), str(STEPS), convert(out), "--vulkan", *flags],
        capture_output=True, text=True, timeout=RUN_TIMEOUT_S, env={**os.environ, **env},
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    if _device() == "gpu":
        assert not any(name in log.lower() for name in SOFTWARE_DEVICES), log
    tokens = [int(t) for t in log.split("tokens:")[1].split()[0].split(",")]
    assert len(tokens) == STEPS + 1, log
    return tokens, log


def check_against_oracle(model, out, tokens: list[int], prompt=PROMPT) -> None:
    got = np.fromfile(out, dtype="<f4").reshape(STEPS + 1, tiny_qwen4.VOCAB)
    oracle = Qwen4Reference(model.path, model.extra)
    rows = list(oracle.run(prompt))[-1:]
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


def test_vulkan_qwen4_long_context_selection_matches_oracle(evaluator, tiny_long, tmp_path):
    """Full 512-row selection chunks and decode rows over many attention
    tiles (selection kernels past one workgroup's width) equal the oracle."""
    out = tmp_path / "logits.bin"
    prompt = long_prompt()
    tokens, _ = run_eval(evaluator, tiny_long.path, out, {}, prompt=prompt)
    check_against_oracle(tiny_long, out, tokens, prompt)


def test_vulkan_qwen4_256_experts_prompt_gemm_matches_oracle(evaluator, tiny_256_experts, tmp_path):
    """The 16-token prompt in one chunk takes the expert prompt GEMMs
    (moe_sort + moe_mm) with 256 experts, the real model's count."""
    out = tmp_path / "logits.bin"
    tokens, _ = run_eval(evaluator, tiny_256_experts.path, out, {})
    check_against_oracle(tiny_256_experts, out, tokens)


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
    f16_tokens, _ = run_eval(evaluator, tiny.path, f16_out, {"ODANA_KV_Q8": "0"}, ["--fast"])
    q8_tokens, _ = run_eval(evaluator, tiny.path, q8_out, {"ODANA_KV_Q8": "1"}, ["--fast"])
    f16 = np.fromfile(f16_out, dtype="<f4").reshape(STEPS + 1, tiny_qwen4.VOCAB)
    q8 = np.fromfile(q8_out, dtype="<f4").reshape(STEPS + 1, tiny_qwen4.VOCAB)
    error = np.abs(q8 - f16).max(axis=1) / np.abs(f16).max()
    assert error.max() < KV_Q8_VS_F16_TOLERANCE, np.array2string(error, precision=3)
    assert q8_tokens == f16_tokens


def test_vulkan_qwen4_group8_matches_oracle(evaluator, tiny_group8, tmp_path):
    """Eight query heads per KV head on the exact path equal the oracle."""
    out = tmp_path / "logits.bin"
    tokens, _ = run_eval(evaluator, tiny_group8.path, out, {})
    check_against_oracle(tiny_group8, out, tokens)


@pytest.mark.parametrize("kv_q8", ["0", "1"], ids=["kv-f16", "kv-q8"])
def test_vulkan_qwen4_group8_decode_attention_matches_serial(evaluator, tiny_group8, tmp_path, kv_q8):
    """--fast decode rows with eight query heads per KV head: the sliced
    decode attention (AttentionDecPC::kv_split) gives the serial attention's
    logits (ODANA_VK_ATTN=serial; same cache, everything else unchanged).
    Against the exact path the random tiny model's --fast rounding is too
    large to see an attention bug."""
    sliced_out, serial_out = tmp_path / "sliced.bin", tmp_path / "serial.bin"
    env = {"ODANA_KV_Q8": kv_q8}
    sliced_tokens, _ = run_eval(evaluator, tiny_group8.path, sliced_out, env, ["--fast"])
    serial_tokens, _ = run_eval(
        evaluator, tiny_group8.path, serial_out, {**env, "ODANA_VK_ATTN": "serial"}, ["--fast"]
    )
    serial = np.fromfile(serial_out, dtype="<f4").reshape(STEPS + 1, tiny_qwen4.VOCAB)
    sliced = np.fromfile(sliced_out, dtype="<f4").reshape(STEPS + 1, tiny_qwen4.VOCAB)
    error = np.abs(sliced - serial).max(axis=1) / np.abs(serial).max()
    assert error.max() < DECODE_VS_SERIAL_TOLERANCE, np.array2string(error, precision=3)
    assert sliced_tokens == serial_tokens


KV_Q8_MESSAGE = "KV Q8"


def test_vulkan_qwen4_fast_defaults_to_q8_kv(evaluator, tiny, tmp_path):
    """--fast enables Q8 KV only when docs/quality.md (or ODANA_QUALITY_FILE)
    records KL < 0.01 for the model, unless overridden by ODANA_KV_Q8=0."""
    _, convert, _ = evaluator
    # Without a quality entry for tiny-qwen4, --fast keeps F16 KV.
    _, log = run_eval(evaluator, tiny.path, tmp_path / "none.bin", {}, ["--fast"])
    assert KV_Q8_MESSAGE not in log, log
    # With a passing quality entry, --fast enables Q8 KV automatically.
    qfile = tmp_path / "quality.md"
    qfile.write_text(
        "| Model | Format | Prompt | KL |\n"
        "|---|---|---|---|\n"
        "| tiny-qwen4 | `--fast`, Q8 KV | test | 0,0033 |\n"
    )
    env_q = {"ODANA_QUALITY_FILE": convert(qfile)}
    _, log = run_eval(evaluator, tiny.path, tmp_path / "a.bin", env_q, ["--fast"])
    assert KV_Q8_MESSAGE in log, log
    # Explicit ODANA_KV_Q8=0 still disables it even with a passing entry.
    _, log = run_eval(
        evaluator, tiny.path, tmp_path / "b.bin", {**env_q, "ODANA_KV_Q8": "0"}, ["--fast"]
    )
    assert KV_Q8_MESSAGE not in log, log


def test_vulkan_qwen4_host_memory_experts_match_oracle(evaluator, tiny, tmp_path):
    """Experts of layers 2 and 3 live in host-visible system memory; the
    result is unchanged and the engine says where they are."""
    out = tmp_path / "logits.bin"
    tokens, log = run_eval(evaluator, tiny.path, out, {"ODANA_MOE_GPU_LAYERS": "2", "ODANA_MAX_BATCH": "5"})
    assert f"{HOST_EXPERT_MESSAGE}: 2 layers" in log, log
    check_against_oracle(tiny, out, tokens)
