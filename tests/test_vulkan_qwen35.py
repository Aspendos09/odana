"""The Qwen3.5 graph on the native Vulkan backend (exact FP32) equals the numpy oracle.

What it checks (docs/ARCHITECTURE.md section 5.3.6): the tiny random qwen35 model
(tests/tiny_qwen35.py: Q4_K, Q5_K, Q6_K, Q8_0, 3 Gated DeltaNet + 1 gated
attention layer) runs on Vulkan through Lavapipe (ODANA_VK_DEVICE=cpu), so
pytest stays GPU-free:
  - a prompt longer than one CPU chunk (70 tokens) in one call, then greedy
    decode steps: logits equal the independent float64 oracle
    (tests/qwen35_reference.py) within VK_TOLERANCE and greedy tokens agree;
  - --fast runs the Q4_K/Q5_K/Q6_K prompt matrices through int8 MMQ, writes the
    KV cache as FP16 (head_norm_rope_kv16) and, with the serial attention
    kernels, equals the oracle in its q8_activations + fp16_kv mode (the same
    Q8_1 rounding, fp16 block sums included) within VK_TOLERANCE over a short
    horizon (12 prompt tokens + decode steps);
  - FlashAttention on that FP16 cache equals the serial kernel within
    FA_TOLERANCE (head sizes 128 and 256).

Extending: real-model --fast quality is the KL rule of ARCHITECTURE 8.0.
"""

import ctypes
from pathlib import Path

import numpy as np
import pytest

from tests import tiny_qwen35
from tests.qwen35_reference import Qwen35Reference
from tests.test_qwen35 import PROMPT

DECODE_STEPS = 3
# max |vulkan - oracle| relative to max |oracle|. Policy ceiling for exact vs a
# reference is 1e-3 (ARCHITECTURE 8.0); the CPU reference measures ~1e-6 on this
# model, and a 1e-3 gate missed a wrong head mapping (1.2e-3), so the gate is
# set from the measured Vulkan error with margin.
VK_TOLERANCE = 1e-4
# --fast vs the plain oracle differs by 2-4% on this model: Q8_1 rounding, and
# mostly the fp16 block sum s of the Q4_K min term (large, cancelling mins in
# the zero-mean blocks; llama.cpp's Q8_1 rounds s the same way). The oracle's
# q8_activations mode reproduces that arithmetic (measured ~2e-7), so --fast
# gets the exact gate, on a short horizon: Q8_1 rounding is discontinuous, so
# over many tokens a 1e-7 float difference flips one rounded value and the
# logits jump by ~1e-2 (scratch/q8_chaos.py shows the oracle doing this to
# itself). 12 prompt tokens (MMQ) + DECODE_STEPS steps (DP4A) stay ~2e-7.
FAST_PROMPT = PROMPT[:8]


@pytest.fixture(scope="module")
def vk_build(tmp_path_factory) -> dict:
    from tools import build

    try:
        return build.build_vulkan(tmp_path_factory.mktemp("vk35"))
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")


# Attention head sizes: 128 (tiny default) and 256 (the real Qwen3.5 models),
# which needs every attention kernel to cover more than 128 dims per head.
HEAD_DIMS = [128, 256]


@pytest.fixture(scope="module", params=HEAD_DIMS, ids=lambda d: f"d{d}")
def head_dim(request) -> int:
    return request.param


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory, head_dim) -> Path:
    return tiny_qwen35.write(
        tmp_path_factory.mktemp("tiny35vk") / f"tiny-qwen35-d{head_dim}.gguf",
        head_dim=head_dim,
    )


@pytest.fixture(scope="module")
def oracle_logits(tiny_model) -> np.ndarray:
    return oracle_run(Qwen35Reference(tiny_model))


@pytest.fixture(scope="module")
def oracle_logits_q8(tiny_model) -> np.ndarray:
    return oracle_run(
        Qwen35Reference(tiny_model, q8_activations=True, fp16_kv=True), FAST_PROMPT
    )


def oracle_run(oracle: Qwen35Reference, prompt: list[int] = PROMPT) -> np.ndarray:
    """Logits after the prompt and after each of DECODE_STEPS greedy tokens."""
    logits = list(oracle.run(prompt))
    for _ in range(DECODE_STEPS):
        logits.append(oracle.step(int(np.argmax(logits[-1]))))
    return np.stack(logits)


def load(lib_path: Path, model: Path):
    """The library with model loaded on Vulkan; (lib, 0) or (lib, error text)."""
    lib = ctypes.CDLL(str(lib_path))
    lib.odana_model_load_vulkan.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_vulkan.restype = ctypes.c_int32
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_forward.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_step.restype = ctypes.c_int32
    lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_logits.restype = ctypes.c_double
    if lib.odana_model_load_vulkan(str(model).encode()) == 0:
        return lib, ""
    buf = ctypes.create_string_buffer(512)
    n = int(lib.odana_model_error(buf, len(buf)))
    return lib, buf.raw[: min(n, len(buf))].decode()


def logits(lib) -> np.ndarray:
    out = np.zeros(tiny_qwen35.VOCAB, dtype=np.float32)
    assert lib.odana_model_logits(out.ctypes.data, out.size) == out.size
    return out


def relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


def test_vulkan_exact_matches_oracle(vk_build, tiny_model, oracle_logits, monkeypatch):
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.delenv("ODANA_VK_FAST", raising=False)
    lib, error = load(vk_build["lib"], tiny_model)
    assert not error, error

    ids = (ctypes.c_int32 * len(PROMPT))(*PROMPT)
    next_token = lib.odana_model_forward(ids, len(PROMPT), 0)
    errors = [relative_error(logits(lib), oracle_logits[len(PROMPT) - 1])]
    for step in range(DECODE_STEPS):
        assert next_token == int(np.argmax(oracle_logits[len(PROMPT) - 1 + step]))
        next_token = lib.odana_model_step(next_token, len(PROMPT) + step)
        errors.append(relative_error(logits(lib), oracle_logits[len(PROMPT) + step]))

    assert max(errors) <= VK_TOLERANCE, f"relative errors {errors}"


def profiled_kernels(lib) -> set[str]:
    """Kernel names in the profile report (CSV with a header line)."""
    lib.odana_profile_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_profile_report.restype = ctypes.c_double
    need = int(lib.odana_profile_report(None, 0))
    report = ctypes.create_string_buffer(need)
    lib.odana_profile_report(report, need)
    lines = report.raw[:need].decode().strip().splitlines()
    return {line.split(",")[0] for line in lines[1:]}


def profiled_rows(lib) -> list[tuple[str, int]]:
    """(kernel, cols) of every profile report row."""
    lib.odana_profile_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_profile_report.restype = ctypes.c_double
    need = int(lib.odana_profile_report(None, 0))
    report = ctypes.create_string_buffer(need)
    lib.odana_profile_report(report, need)
    lines = report.raw[:need].decode().strip().splitlines()
    return [(f[0], int(f[3])) for f in (line.split(",") for line in lines[1:])]


def test_vulkan_fast_decode_writes_q8_inside_producers(
    vk_build, tiny_model, head_dim, monkeypatch
):
    """A --fast decode step quantizes matvec inputs inside the kernels that produce them
    (gate_up for down, gated_rms_norm for ssm_out, sigmoid_gate for the attention output): no separate quantize_q8_1 pass (and
    barrier, ~5 us on the RX 6700 XT) runs over the FFN or DeltaNet value width."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.delenv("ODANA_VK_NO_INT_DOT", raising=False)
    lib, error = load(vk_build["lib"], tiny_model)
    assert not error, error
    ids = (ctypes.c_int32 * len(FAST_PROMPT))(*FAST_PROMPT)
    lib.odana_model_forward(ids, len(FAST_PROMPT), 0)
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_enable(1)
    lib.odana_model_step(FAST_PROMPT[0], len(FAST_PROMPT))
    rows = profiled_rows(lib)
    assert ("gate_up_q4k_dp4a", tiny_qwen35.HIDDEN) in rows, rows
    assert ("quantize_q8_1", tiny_qwen35.FFN) not in rows, rows
    assert ("quantize_q8_1", tiny_qwen35.HEADS * head_dim) not in rows, rows


def test_vulkan_fast_runs_mmq_and_matches_q8_oracle(
    vk_build, tiny_model, oracle_logits_q8, monkeypatch
):
    """--fast runs the Q4_K/Q5_K/Q6_K prompt matrices through int8 MMQ, writes an FP16 KV
    cache, and with the serial attention kernels (FlashAttention also rounds Q and P)
    stays within VK_TOLERANCE of the Q8_1 + FP16-KV oracle. Decode steps are fed the oracle's greedy tokens,
    so a near-tie that --fast breaks differently cannot shift the comparison."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.setenv("ODANA_VK_ATTN", "serial")
    monkeypatch.delenv("ODANA_VK_NO_INT_DOT", raising=False)
    lib, error = load(vk_build["lib"], tiny_model)
    assert not error, error
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]

    lib.odana_profile_enable(1)
    ids = (ctypes.c_int32 * len(FAST_PROMPT))(*FAST_PROMPT)
    lib.odana_model_forward(ids, len(FAST_PROMPT), 0)
    errors = [relative_error(logits(lib), oracle_logits_q8[len(FAST_PROMPT) - 1])]
    for step in range(DECODE_STEPS):
        token = int(np.argmax(oracle_logits_q8[len(FAST_PROMPT) - 1 + step]))
        lib.odana_model_step(token, len(FAST_PROMPT) + step)
        errors.append(
            relative_error(logits(lib), oracle_logits_q8[len(FAST_PROMPT) + step])
        )

    kernels = profiled_kernels(lib)
    assert {
        "mul_mmq_q4k",
        "mul_mmq_q5k",
        "mul_mmq_q6k",
        "linear_q5k_dp4a",
        "head_norm_rope_kv16",
        "attention_f16",
    } <= kernels, kernels
    assert max(errors) <= VK_TOLERANCE, f"relative errors {errors}"


# FlashAttention vs the serial FP16 kernel on Qwen3.5's FP16 cache, DP4A off so no
# Q8_1 rounding amplifies the FP16 Q/P differences (the Qwen3 gate of
# tests/test_vulkan_inference.py). Two calls: the second starts at position > 0.
FA_TOLERANCE = 5e-3
FA_SPLIT = 40  # PROMPT[:FA_SPLIT], then the rest (70 tokens in all)


def _fa_logits(lib) -> np.ndarray:
    first = (ctypes.c_int32 * FA_SPLIT)(*PROMPT[:FA_SPLIT])
    rest = PROMPT[FA_SPLIT:]
    second = (ctypes.c_int32 * len(rest))(*rest)
    assert lib.odana_model_forward(first, FA_SPLIT, 0) >= 0
    assert lib.odana_model_forward(second, len(rest), FA_SPLIT) >= 0
    return logits(lib)


def test_vulkan_fast_flash_attention_matches_serial(vk_build, tiny_model, monkeypatch):
    """--fast prompt attention on the FP16 KV cache runs as attention_fa_f16 and its logits
    equal the serial kernel's within FA_TOLERANCE of their largest magnitude."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.setenv("ODANA_VK_FORCE_FP16", "1")
    monkeypatch.setenv("ODANA_VK_NO_INT_DOT", "1")
    monkeypatch.setenv("ODANA_VK_ATTN", "serial")
    lib, error = load(vk_build["lib"], tiny_model)
    assert not error, error
    want = _fa_logits(lib)

    monkeypatch.delenv("ODANA_VK_ATTN")
    lib, error = load(vk_build["lib"], tiny_model)
    assert not error, error
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_enable(1)
    got = _fa_logits(lib)

    assert "attention_fa_f16" in profiled_kernels(lib)
    assert relative_error(got, want) <= FA_TOLERANCE


def test_vulkan_kv_q8_matches_serial_fp16(vk_build, tiny_model, monkeypatch):
    """--fast --kv-q8 routes through head_norm_rope_kv8, attention_fa_kv8, and
    attention_dec_kv8 and stays close to serial FP16 KV on both d128 and d256."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.setenv("ODANA_VK_FORCE_FP16", "1")
    monkeypatch.delenv("ODANA_VK_NO_INT_DOT", raising=False)

    def run_all(attn_mode: str, kv_q8: str) -> tuple[np.ndarray, set[str]]:
        if attn_mode:
            monkeypatch.setenv("ODANA_VK_ATTN", attn_mode)
        else:
            monkeypatch.delenv("ODANA_VK_ATTN", raising=False)
        monkeypatch.setenv("ODANA_KV_Q8", kv_q8)
        lib, error = load(vk_build["lib"], tiny_model)
        assert not error, error
        lib.odana_profile_enable.argtypes = [ctypes.c_int32]
        lib.odana_profile_enable(1)
        first = (ctypes.c_int32 * FA_SPLIT)(*PROMPT[:FA_SPLIT])
        rest = PROMPT[FA_SPLIT:]
        second = (ctypes.c_int32 * len(rest))(*rest)
        tok = lib.odana_model_forward(first, FA_SPLIT, 0)
        tok = lib.odana_model_forward(second, len(rest), FA_SPLIT)
        rows = [logits(lib)]
        for step in range(DECODE_STEPS):
            tok = lib.odana_model_step(tok, len(PROMPT) + step)
            rows.append(logits(lib))
        return np.stack(rows), profiled_kernels(lib)

    want, _ = run_all("serial", "0")
    got, kernels = run_all("", "1")
    assert {"head_norm_rope_kv8", "attention_fa_kv8", "attention_dec_kv8"} <= kernels, kernels
    assert relative_error(got, want) <= 3e-2


@pytest.mark.parametrize("kv_turbo,suffix", [("all", "turbo"), ("d4", "turbo_d4")])
def test_vulkan_kv_turbo_matches_serial_fp16(vk_build, tiny_model, monkeypatch, kv_turbo, suffix):
    """ODANA_KV_TURBO={all,d4} routes through head_norm_rope_{suffix},
    attention_fa_{suffix} (prompt), attention_dec_{suffix} (decode), and
    turbo_unrotate (68 B / 128 dims = 4.25 bits/elem), matching serial
    attention_{suffix} tightly and preserving high logit cosine similarity
    against serial FP16 KV on both d128 and d256."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.setenv("ODANA_VK_FORCE_FP16", "1")
    monkeypatch.delenv("ODANA_VK_NO_INT_DOT", raising=False)

    def run_all(attn_mode: str, mode_val: str) -> tuple[np.ndarray, set[str]]:
        if attn_mode:
            monkeypatch.setenv("ODANA_VK_ATTN", attn_mode)
        else:
            monkeypatch.delenv("ODANA_VK_ATTN", raising=False)
        monkeypatch.setenv("ODANA_KV_Q8", "0")
        monkeypatch.setenv("ODANA_KV_TURBO", mode_val)
        lib, error = load(vk_build["lib"], tiny_model)
        assert not error, error
        lib.odana_profile_enable.argtypes = [ctypes.c_int32]
        lib.odana_profile_enable(1)
        first = (ctypes.c_int32 * FA_SPLIT)(*PROMPT[:FA_SPLIT])
        rest = PROMPT[FA_SPLIT:]
        second = (ctypes.c_int32 * len(rest))(*rest)
        tok = lib.odana_model_forward(first, FA_SPLIT, 0)
        tok = lib.odana_model_forward(second, len(rest), FA_SPLIT)
        rows = [logits(lib)]
        for step in range(DECODE_STEPS):
            tok = lib.odana_model_step(tok, len(PROMPT) + step)
            rows.append(logits(lib))
        return np.stack(rows), profiled_kernels(lib)

    want_fp16, _ = run_all("serial", "0")
    want_serial_turbo, serial_kernels = run_all("serial", kv_turbo)
    assert {f"head_norm_rope_{suffix}", f"attention_{suffix}"} <= serial_kernels, serial_kernels
    got, kernels = run_all("", kv_turbo)
    assert {
        f"head_norm_rope_{suffix}",
        f"attention_fa_{suffix}",
        f"attention_dec_{suffix}",
        "turbo_unrotate",
    } <= kernels, kernels
    assert np.all(np.isfinite(got))
    # Prompt FlashAttention rounds unpacked KV into FP16 LDS (~5e-3..7e-3 vs
    # FP32 serial); decode stays FP32 end-to-end and matches serial tightly.
    assert relative_error(got, want_serial_turbo) <= 1e-2
    assert relative_error(got[1:], want_serial_turbo[1:]) <= 1e-4
    for i, (g, w) in enumerate(zip(got, want_fp16)):
        cos = float(np.dot(g, w) / (np.linalg.norm(g) * np.linalg.norm(w)))
        assert cos >= 0.99, f"step {i}: cosine={cos}"
    assert relative_error(got, want_fp16) <= 0.15


@pytest.mark.parametrize("fast", [False, True], ids=["exact", "fast"])
def test_vulkan_early_submit_keeps_logits_bit_identical(
    vk_build, tiny_model, monkeypatch, fast
):
    """Splitting a step into several queue submissions (ODANA_VK_SUBMIT_EVERY=n:
    submit after every n barriers, so the GPU starts while the rest is recorded)
    changes no result: submitting at every barrier gives the same logits, bit for
    bit, as one submission per step (0 = off). Barriers order work across
    submissions on one queue (ARCHITECTURE 5.3.7)."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    if fast:
        monkeypatch.setenv("ODANA_VK_FAST", "1")
    else:
        monkeypatch.delenv("ODANA_VK_FAST", raising=False)

    def run(every: str) -> np.ndarray:
        monkeypatch.setenv("ODANA_VK_SUBMIT_EVERY", every)
        lib, error = load(vk_build["lib"], tiny_model)
        assert not error, error
        ids = (ctypes.c_int32 * len(FAST_PROMPT))(*FAST_PROMPT)
        token = lib.odana_model_forward(ids, len(FAST_PROMPT), 0)
        rows = [logits(lib)]
        for step in range(DECODE_STEPS):
            token = lib.odana_model_step(token, len(FAST_PROMPT) + step)
            rows.append(logits(lib))
        return np.stack(rows)

    np.testing.assert_array_equal(run("1"), run("0"))


@pytest.mark.parametrize("fast", [False, True], ids=["exact", "fast"])
@pytest.mark.parametrize("first", ["1", "3"])
def test_vulkan_first_early_submit_keeps_logits_bit_identical(
    vk_build, tiny_model, monkeypatch, fast, first
):
    """ODANA_VK_SUBMIT_FIRST=k (submit once per step, after its first k
    barriers, so the GPU starts while the rest of the step is recorded; one
    extra submission instead of one every n) gives the same logits, bit for
    bit, as one submission per step (ARCHITECTURE 5.3.7)."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.delenv("ODANA_VK_SUBMIT_EVERY", raising=False)
    if fast:
        monkeypatch.setenv("ODANA_VK_FAST", "1")
    else:
        monkeypatch.delenv("ODANA_VK_FAST", raising=False)

    def run(k: str) -> np.ndarray:
        monkeypatch.setenv("ODANA_VK_SUBMIT_FIRST", k)
        lib, error = load(vk_build["lib"], tiny_model)
        assert not error, error
        ids = (ctypes.c_int32 * len(FAST_PROMPT))(*FAST_PROMPT)
        token = lib.odana_model_forward(ids, len(FAST_PROMPT), 0)
        rows = [logits(lib)]
        for step in range(DECODE_STEPS):
            token = lib.odana_model_step(token, len(FAST_PROMPT) + step)
            rows.append(logits(lib))
        return np.stack(rows)

    np.testing.assert_array_equal(run(first), run("0"))


# Context lengths for the KV sizing test: the tensor bytes grow by exactly the
# KV cache and RoPE table of the extra positions.
KV_SMALL_CONTEXT, KV_LARGE_CONTEXT = 256, 1280
FP32_BYTES, FP16_BYTES = 4, 2


@pytest.mark.parametrize("kv_mode", ["exact", "fast", "kv_q8", "kv_turbo", "kv_turbo_d4"])
def test_vulkan_kv_cache_is_sized_in_its_format(
    vk_build, tiny_model, head_dim, monkeypatch, kv_mode
):
    """The KV cache is allocated in the backend's cache format (Backend::AllocateKv,
    ARCHITECTURE 5.3.6): per position and attention layer, K and V take kv_cols
    FP16 values in --fast, 144/128 B in --kv-q8, 68/128 B in --kv-turbo / d4, and
    FP32 in exact; RoPE table stays FP32."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    if kv_mode in ("fast", "kv_q8", "kv_turbo", "kv_turbo_d4"):
        monkeypatch.setenv("ODANA_VK_FAST", "1")
    else:
        monkeypatch.delenv("ODANA_VK_FAST", raising=False)
    monkeypatch.setenv("ODANA_KV_Q8", "1" if kv_mode == "kv_q8" else "0")
    monkeypatch.setenv(
        "ODANA_KV_TURBO",
        "d4" if kv_mode == "kv_turbo_d4" else ("all" if kv_mode == "kv_turbo" else "0"),
    )

    def tensor_bytes(context: int) -> int:
        monkeypatch.setenv("ODANA_MAX_CONTEXT", str(context))
        lib, error = load(vk_build["lib"], tiny_model)
        assert not error, error
        lib.odana_tensor_bytes.restype = ctypes.c_double
        return int(lib.odana_tensor_bytes())

    grown = tensor_bytes(KV_LARGE_CONTEXT) - tensor_bytes(KV_SMALL_CONTEXT)
    positions = KV_LARGE_CONTEXT - KV_SMALL_CONTEXT
    attention_layers = sum(
        tiny_qwen35.is_full_attention(i) for i in range(tiny_qwen35.LAYERS)
    )
    kv_cols = tiny_qwen35.KV_HEADS * head_dim
    kv_value_bytes = (
        0.53125
        if kv_mode in ("kv_turbo", "kv_turbo_d4")
        else (1.125 if kv_mode == "kv_q8" else (FP16_BYTES if kv_mode == "fast" else FP32_BYTES))
    )
    want = int(round(positions * (
        attention_layers * 2 * kv_cols * kv_value_bytes
        + tiny_qwen35.ROPE_DIMS * FP32_BYTES
    )))
    assert grown == want


def test_vulkan_fast_tuned_tiles(vk_build, tiny_model, oracle_logits_q8, monkeypatch):
    """The Q4_K/Q5_K/Q6_K MMQ kernels with a non-default tile (Tuning::mmq_*)
    and the DP4A matvecs (linear_*, gate_up_q4k_dp4a with its per-Q8_1-block
    workgroup counter, qkv_q4k_dp4a) with one row per workgroup
    (Tuning::matvec_rows), all specialization constants (ARCHITECTURE 5.3.11),
    still match the Q8_1 oracle; the grids themselves are checked on larger
    shapes in tests/test_vk_q8_0_mmq.py and tests/test_vk_quant_types.py."""
    monkeypatch.setenv(
        "ODANA_VK_TUNE", "mmq_threads=128,mmq_tm=8,mmq_tn=8,matvec_rows=1"
    )
    test_vulkan_fast_runs_mmq_and_matches_q8_oracle(
        vk_build, tiny_model, oracle_logits_q8, monkeypatch
    )
