"""The qwen3 graph on the native Vulkan Compute backend equals the CPU reference.

What it checks (docs/ARCHITECTURE.md section 5.3): a tiny random qwen3 model
(tests/tiny_qwen3.py) is run
  - on the CPU reference backend (odana_model_load), and
  - on the Vulkan Compute backend (odana_model_load_vulkan) using Lavapipe
    (ODANA_VK_DEVICE=cpu) so pytest stays GPU-free and reproducible.
Default exact FP32 mode (T2 determinism) must agree with CPU logits within
GPU_TOLERANCE (1e-3) of their largest magnitude with identical greedy tokens
across:
  - step-by-step decoding,
  - non-tile-multiple prompt (67 tokens, 67 % 64 == 3),
  - long-context multi-split Flash-Decoding (320 positions, 27 KV splits),
  - multi-chunk prompt exceeding kMaxBatchVulkan = 512 (520 tokens).
Opt-in fast mode (ODANA_VK_FAST=1: FP16 KV + DP4A Q8_1) is verified separately.
"""

import ctypes
from pathlib import Path

import numpy as np
import pytest

from tests import tiny_qwen3

PROMPT = [1, 2, 3, 4, 5]
GENERATED = 3
GPU_TOLERANCE = 1e-3


@pytest.fixture(scope="module")
def model_path(tmp_path_factory) -> Path:
    return tiny_qwen3.write(tmp_path_factory.mktemp("tiny_vk") / "tiny-qwen3.gguf")


@pytest.fixture(scope="module")
def fp16_model_path(tmp_path_factory) -> Path:
    """Tiny model whose activations fit FP16 (tiny_qwen3.FP16_SAFE_SCALE_RANGE)."""
    return tiny_qwen3.write(
        tmp_path_factory.mktemp("tiny_vk16") / "tiny-qwen3-fp16.gguf",
        scale_range=tiny_qwen3.FP16_SAFE_SCALE_RANGE,
    )


@pytest.fixture(scope="module")
def vk_build(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("vk")
    try:
        return build.build_vulkan(out)
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")


def _load_lib(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_load.restype = ctypes.c_int32
    lib.odana_model_load_vulkan.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_vulkan.restype = ctypes.c_int32
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_step.restype = ctypes.c_int32
    lib.odana_model_forward.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_logits.restype = ctypes.c_double
    return lib


def _error_text(lib) -> str:
    buf = ctypes.create_string_buffer(512)
    n = int(lib.odana_model_error(buf, len(buf)))
    return buf.raw[: min(n, len(buf))].decode("utf-8", errors="replace")


def _run_steps(
    lib_path: Path, model: Path, vulkan: bool
) -> tuple[list[int], list[np.ndarray]]:
    lib = _load_lib(lib_path)
    load_fn = lib.odana_model_load_vulkan if vulkan else lib.odana_model_load
    rc = load_fn(str(model).encode())
    assert rc == 0, f"load failed (vulkan={vulkan}): {_error_text(lib)}"
    tokens, logits = [], []
    for step in range(len(PROMPT) + GENERATED):
        token = PROMPT[step] if step < len(PROMPT) else tokens[-1]
        tokens.append(lib.odana_model_step(token, step))
        out = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
        assert lib.odana_model_logits(out.ctypes.data, out.size) == out.size
        logits.append(out)
    return tokens, logits


def _run_forward(
    lib_path: Path, model: Path, tokens: list[int], vulkan: bool
) -> tuple[int, np.ndarray]:
    lib = _load_lib(lib_path)
    load_fn = lib.odana_model_load_vulkan if vulkan else lib.odana_model_load
    rc = load_fn(str(model).encode())
    assert rc == 0, f"load failed (vulkan={vulkan}): {_error_text(lib)}"
    ids = (ctypes.c_int32 * len(tokens))(*tokens)
    tok = lib.odana_model_forward(ids, len(tokens), 0)
    out = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
    assert lib.odana_model_logits(out.ctypes.data, out.size) == out.size
    return tok, out


def test_vulkan_step_matches_native_cpu(vk_build, model_path, monkeypatch):
    """Exact FP32 step-by-step decoding on Vulkan matches CPU within 1e-3."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.delenv("ODANA_VK_FAST", raising=False)
    want_tokens, want_logits = _run_steps(vk_build["lib"], model_path, vulkan=False)
    got_tokens, got_logits = _run_steps(vk_build["lib"], model_path, vulkan=True)
    for step, (gpu, cpu) in enumerate(zip(got_logits, want_logits)):
        scale = float(np.max(np.abs(cpu)))
        error = float(np.max(np.abs(gpu - cpu)))
        assert error <= GPU_TOLERANCE * scale, f"step {step}: {error} vs {scale}"
    assert got_tokens == want_tokens


def test_vulkan_non_tile_multiple_prompt_matches_native_cpu(
    vk_build, model_path, monkeypatch
):
    """67-token prompt (67 % 64 == 3) exercises partial GEMM tiles within 1e-3."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.delenv("ODANA_VK_FAST", raising=False)
    prompt = [(i * 11 + 5) % tiny_qwen3.VOCAB for i in range(67)]
    want_tok, want_logits = _run_forward(
        vk_build["lib"], model_path, prompt, vulkan=False
    )
    got_tok, got_logits = _run_forward(vk_build["lib"], model_path, prompt, vulkan=True)
    scale = float(np.max(np.abs(want_logits)))
    error = float(np.max(np.abs(got_logits - want_logits)))
    assert error <= GPU_TOLERANCE * scale, f"67-tok forward: {error} vs {scale}"
    assert got_tok == want_tok


def test_vulkan_flash_decoding_320_context_matches_native_cpu(
    vk_build, model_path, monkeypatch
):
    """Decode at 320+ positions exercises 27-split Flash-Decoding within 1e-3."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.delenv("ODANA_VK_FAST", raising=False)
    long_prompt = [(i * 7 + 3) % tiny_qwen3.VOCAB for i in range(320)]

    def run_long(vulkan: bool) -> tuple[list[int], list[np.ndarray]]:
        lib = _load_lib(vk_build["lib"])
        load_fn = lib.odana_model_load_vulkan if vulkan else lib.odana_model_load
        assert load_fn(str(model_path).encode()) == 0, _error_text(lib)
        ids = (ctypes.c_int32 * len(long_prompt))(*long_prompt)
        tok = lib.odana_model_forward(ids, len(long_prompt), 0)
        tokens, logits = [tok], []
        for s in range(3):
            tok = lib.odana_model_step(tokens[-1], len(long_prompt) + s)
            out = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
            assert lib.odana_model_logits(out.ctypes.data, out.size) == out.size
            tokens.append(tok)
            logits.append(out)
        return tokens, logits

    want_tokens, want_logits = run_long(vulkan=False)
    got_tokens, got_logits = run_long(vulkan=True)
    for step, (gpu, cpu) in enumerate(zip(got_logits, want_logits)):
        scale = float(np.max(np.abs(cpu)))
        error = float(np.max(np.abs(gpu - cpu)))
        assert error <= GPU_TOLERANCE * scale, (
            f"split-KV step {step}: {error} vs {scale}"
        )
    assert got_tokens == want_tokens


def test_vulkan_prompt_exceeding_max_batch_matches_native_cpu(
    vk_build, model_path, monkeypatch
):
    """520-token prompt exceeds kMaxBatchVulkan (512), testing multi-chunk prefill."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.delenv("ODANA_VK_FAST", raising=False)
    prompt = [(i * 13 + 1) % tiny_qwen3.VOCAB for i in range(520)]
    want_tok, want_logits = _run_forward(
        vk_build["lib"], model_path, prompt, vulkan=False
    )
    got_tok, got_logits = _run_forward(vk_build["lib"], model_path, prompt, vulkan=True)
    scale = float(np.max(np.abs(want_logits)))
    error = float(np.max(np.abs(got_logits - want_logits)))
    assert error <= GPU_TOLERANCE * scale, f"520-tok forward: {error} vs {scale}"
    assert got_tok == want_tok


def test_vulkan_fast_mode_dp4a_fp16kv_stays_close_to_cpu(
    vk_build, model_path, monkeypatch
):
    """Opt-in fast mode (ODANA_VK_FAST=1: FP16 KV + DP4A Q8_1) correlates with CPU."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    _, want_logits = _run_forward(vk_build["lib"], model_path, PROMPT, vulkan=False)
    _, got_logits = _run_forward(vk_build["lib"], model_path, PROMPT, vulkan=True)
    assert np.all(np.isfinite(got_logits))
    corr = float(np.corrcoef(got_logits, want_logits)[0, 1])
    assert corr > 0.99, f"fast mode forward correlation too low: {corr}"
    _, want_steps = _run_steps(vk_build["lib"], model_path, vulkan=False)
    _, got_steps = _run_steps(vk_build["lib"], model_path, vulkan=True)
    assert np.all(np.isfinite(got_steps[0]))
    step_corr = float(np.corrcoef(got_steps[0], want_steps[0])[0, 1])
    assert step_corr > 0.95, f"fast mode step 0 correlation too low: {step_corr}"


PROFILE_PROMPT = list(range(1, 68))  # 67 tokens: one chunk, not a tile multiple
PROFILE_COLUMNS = [
    "kernel",
    "kind",
    "rows",
    "cols",
    "n",
    "calls",
    "us",
    "flops",
    "bytes",
]


def _expected_matmul_flops(n: int) -> int:
    """2 * n * sum(rows * cols) of every layer matrix, plus the output layer
    (tied token_embd) for the last token only (ARCHITECTURE 5.3.1)."""
    h, f = tiny_qwen3.HIDDEN, tiny_qwen3.FFN
    q = tiny_qwen3.HEADS * tiny_qwen3.HEAD_DIM
    kv = tiny_qwen3.KV_HEADS * tiny_qwen3.HEAD_DIM
    per_layer = q * h + 2 * kv * h + h * q + 2 * f * h + h * f
    return 2 * n * per_layer * tiny_qwen3.LAYERS + 2 * tiny_qwen3.VOCAB * h


def _profile_rows(lib) -> list[dict]:
    """The profile report as dicts (odana_profile_report: CSV with a header)."""
    need = int(lib.odana_profile_report(None, 0))
    buf = ctypes.create_string_buffer(need)
    assert int(lib.odana_profile_report(buf, need)) == need
    lines = buf.raw[:need].decode().strip().splitlines()
    assert lines[0].split(",") == PROFILE_COLUMNS
    rows = [dict(zip(PROFILE_COLUMNS, line.split(","))) for line in lines[1:]]
    for row in rows:
        for key in PROFILE_COLUMNS[2:]:
            row[key] = float(row[key])
    return rows


def test_vulkan_profile_reports_every_kernel_with_its_work(
    vk_build, model_path, monkeypatch
):
    """With profiling on, one Forward(67 tokens) is reported per kernel and
    shape: calls, GPU microseconds, FLOPs and bytes. The matrix-product FLOPs
    add up exactly to the model's shapes, so TFLOPS and GB/s computed from the
    report are trustworthy."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    lib = _load_lib(vk_build["lib"])
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_profile_report.restype = ctypes.c_double
    assert lib.odana_model_load_vulkan(str(model_path).encode()) == 0, _error_text(lib)
    lib.odana_profile_enable(1)
    ids = (ctypes.c_int32 * len(PROFILE_PROMPT))(*PROFILE_PROMPT)
    assert lib.odana_model_forward(ids, len(PROFILE_PROMPT), 0) >= 0
    rows = _profile_rows(lib)

    kinds = {row["kind"] for row in rows}
    assert {"matmul", "attention", "norm"} <= kinds
    assert all(row["calls"] >= 1 and row["us"] >= 0 for row in rows)
    matmul = [row for row in rows if row["kind"] == "matmul"]
    assert sum(row["flops"] for row in matmul) == _expected_matmul_flops(
        len(PROFILE_PROMPT)
    )
    assert all(row["bytes"] > 0 for row in matmul)


LOST_COLUMNS = PROFILE_COLUMNS + ["roof_us", "lost_us", "efficiency"]


def test_vulkan_lost_report_ranks_kernels_against_size_aware_ceiling(
    vk_build, model_path, monkeypatch
):
    """odana_lost_report (ARCHITECTURE 16.4): the profile of one Forward per
    (kernel, shape), each row with its ceiling time from the size-aware read
    curve and the compute peak (roof_us > 0), lost_us = us - roof_us,
    efficiency = roof_us / us, sorted by lost_us, largest first. The profile
    is isolated: kernel times add up to at most the GPU span of the step
    (odana_profile_wall_us), i.e. no kernel is charged its predecessor's
    time."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    lib = _load_lib(vk_build["lib"])
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_profile_report.restype = ctypes.c_double
    lib.odana_lost_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_lost_report.restype = ctypes.c_double
    lib.odana_profile_wall_us.restype = ctypes.c_double
    assert lib.odana_model_load_vulkan(str(model_path).encode()) == 0, _error_text(lib)
    lib.odana_profile_enable(1)
    ids = (ctypes.c_int32 * len(PROFILE_PROMPT))(*PROFILE_PROMPT)
    assert lib.odana_model_forward(ids, len(PROFILE_PROMPT), 0) >= 0

    need = int(lib.odana_lost_report(None, 0))
    buf = ctypes.create_string_buffer(need)
    assert int(lib.odana_lost_report(buf, need)) == need
    lines = buf.raw[:need].decode().strip().splitlines()
    assert lines[0].split(",") == LOST_COLUMNS
    rows = [dict(zip(LOST_COLUMNS, line.split(","))) for line in lines[1:]]
    assert rows
    for row in rows:
        us, roof, lost = float(row["us"]), float(row["roof_us"]), float(row["lost_us"])
        assert roof > 0, row
        assert lost == pytest.approx(us - roof, abs=2e-3), row
        assert float(row["efficiency"]) == pytest.approx(roof / us, rel=1e-3), row
    losts = [float(row["lost_us"]) for row in rows]
    assert losts == sorted(losts, reverse=True)
    # The report does not consume the profile: the plain report still has it.
    assert {row["kernel"] for row in _profile_rows(lib)} == {row["kernel"] for row in rows}
    wall = float(lib.odana_profile_wall_us())
    assert sum(float(row["us"]) for row in rows) <= wall * (1 + 1e-6) + 1e-3, wall


FP16_GEMM_TOLERANCE = 2e-2  # FP16 weights/inputs, FP32 sums per 32-value tile


def test_vulkan_fp16_gemm_prompt_stays_close_to_cpu(
    vk_build, fp16_model_path, monkeypatch
):
    """The fast mode's FP16 prompt GEMM (mul_mm_*_f16) really runs on Lavapipe
    (ODANA_VK_FORCE_FP16=1) and its 67-token prompt logits stay within
    FP16_GEMM_TOLERANCE of the CPU reference's largest magnitude, with the
    same greedy token. Guards every rewrite of the FP16 GEMM kernels. Uses the
    FP16-safe tiny model: the default one overflows FP16 partial sums."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.setenv("ODANA_VK_FORCE_FP16", "1")
    monkeypatch.setenv("ODANA_VK_NO_INT_DOT", "1")  # else int8 MMQ runs instead
    want_tok, want = _run_forward(
        vk_build["lib"], fp16_model_path, PROFILE_PROMPT, vulkan=False
    )

    lib = _load_lib(vk_build["lib"])
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_profile_report.restype = ctypes.c_double
    assert lib.odana_model_load_vulkan(str(fp16_model_path).encode()) == 0, _error_text(
        lib
    )
    lib.odana_profile_enable(1)
    ids = (ctypes.c_int32 * len(PROFILE_PROMPT))(*PROFILE_PROMPT)
    got_tok = lib.odana_model_forward(ids, len(PROFILE_PROMPT), 0)
    got = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
    assert lib.odana_model_logits(got.ctypes.data, got.size) == got.size

    kernels = {row["kernel"] for row in _profile_rows(lib)}
    assert {"mul_mm_q4k_f16", "mul_mm_q6k_f16"} <= kernels, kernels
    scale = float(np.max(np.abs(want)))
    error = float(np.max(np.abs(got - want)))
    assert error <= FP16_GEMM_TOLERANCE * scale, f"{error} vs {scale}"
    assert got_tok == want_tok


# Fast-mode prompt GEMM (MMQ) and the decode path quantize activations to Q8_1
# the same way; their logits differ by summation order and the prompt/decode
# attention kernels, whose tiny differences can flip an int8 rounding. Measured
# on Lavapipe: <= 9e-3 for 67..200 tokens, no jump at the 128-token tile edge
# (decode vs CPU: 6e-3..8e-2). A tile or index bug gives errors of order 1e-1.
MMQ_TOLERANCE = 2e-2
# 67: three token tiles, the last partial; 200: seven (MMQ tiles are 32 tokens).
MMQ_PROMPT_LENGTHS = [67, 200]


@pytest.mark.parametrize("length", MMQ_PROMPT_LENGTHS)
def test_vulkan_fast_prompt_gemm_uses_mmq_and_matches_decode(
    vk_build, model_path, monkeypatch, length
):
    """--fast on Lavapipe: a prompt of `length` tokens runs its matrices
    through the int8 MMQ kernels (mul_mmq_q4k, mul_mmq_q6k) and its last-token
    logits equal those of feeding the same tokens one by one (Q8_1 + DP4A
    matvec) within MMQ_TOLERANCE of their largest magnitude, with the same
    greedy token."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.delenv("ODANA_VK_FORCE_FP16", raising=False)
    monkeypatch.delenv("ODANA_VK_NO_INT_DOT", raising=False)
    lib = _load_lib(vk_build["lib"])
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_profile_report.restype = ctypes.c_double
    prompt = [(i * 37 + 11) % tiny_qwen3.VOCAB for i in range(length)]

    assert lib.odana_model_load_vulkan(str(model_path).encode()) == 0, _error_text(lib)
    for position, token in enumerate(prompt):
        want_tok = lib.odana_model_step(token, position)
    want = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
    assert lib.odana_model_logits(want.ctypes.data, want.size) == want.size

    assert lib.odana_model_load_vulkan(str(model_path).encode()) == 0, _error_text(lib)
    lib.odana_profile_enable(1)
    ids = (ctypes.c_int32 * length)(*prompt)
    got_tok = lib.odana_model_forward(ids, length, 0)
    got = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
    assert lib.odana_model_logits(got.ctypes.data, got.size) == got.size

    kernels = {row["kernel"] for row in _profile_rows(lib)}
    assert {"mul_mmq_q4k", "mul_mmq_q6k"} <= kernels, kernels
    scale = float(np.max(np.abs(want)))
    error = float(np.max(np.abs(got - want)))
    assert error <= MMQ_TOLERANCE * scale, f"{error} vs {scale}"
    assert got_tok == want_tok


ROOFLINE_COLUMNS = ["kernel", "unit", "work", "us", "rate", "ok"]
# roof_dispatch / roof_dispatch_free: a chain of tiny roof_read dispatches with
# and without a compute barrier between them (work = dispatches; us / work =
# GPU time per dispatch, ARCHITECTURE 5.3.3, RESEARCH 21).
# roof_read_size: the read ceiling at several sizes (work = bytes), each run on
# a region not read before (ARCHITECTURE 16.4); small reads are far below the
# large-buffer ceiling.
ROOFLINE_KERNELS = {
    "roof_read", "roof_read_size", "roof_fp32", "roof_fp16", "roof_mix", "roof_int8",
    "roof_dispatch", "roof_dispatch_free",
}
MIN_READ_SIZES = 3


def test_vulkan_roofline_reports_checked_ceilings(vk_build, model_path, monkeypatch):
    """odana_roofline_report (ARCHITECTURE 5.3.3) on Lavapipe with --fast and
    forced FP16: one row per micro-kernel (read bandwidth, FP32, FP16, int8
    DP4A), each with a matching checksum (ok = 1), positive work and time, and
    rate = work / us / 1e3."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.setenv("ODANA_VK_FORCE_FP16", "1")
    monkeypatch.delenv("ODANA_VK_NO_INT_DOT", raising=False)
    lib = _load_lib(vk_build["lib"])
    lib.odana_roofline_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_roofline_report.restype = ctypes.c_double
    assert lib.odana_model_load_vulkan(str(model_path).encode()) == 0, _error_text(lib)

    need = int(lib.odana_roofline_report(None, 0))
    buf = ctypes.create_string_buffer(need)
    assert int(lib.odana_roofline_report(buf, need)) == need
    lines = buf.raw[:need].decode().strip().splitlines()
    assert lines[0].split(",") == ROOFLINE_COLUMNS
    rows = [dict(zip(ROOFLINE_COLUMNS, line.split(","))) for line in lines[1:]]
    assert {row["kernel"] for row in rows} == ROOFLINE_KERNELS
    for row in rows:
        work, us, rate = float(row["work"]), float(row["us"]), float(row["rate"])
        assert row["ok"] == "1", row
        assert work > 0 and us > 0, row
        assert rate == pytest.approx(work / us / 1e3, rel=1e-3), row
    sizes = [float(row["work"]) for row in rows if row["kernel"] == "roof_read_size"]
    assert len(set(sizes)) == len(sizes) >= MIN_READ_SIZES, sizes


# Positions past the old kMaxContext = 2048 (ARCHITECTURE 5.3.4): a long prompt
# in chunks, then decode steps.
LONG_PROMPT_LENGTH = 2092
LONG_DECODE_STEPS = 8


def _run_long(
    lib_path: Path, model: Path, vulkan: bool
) -> tuple[list[int], np.ndarray]:
    """Forwards LONG_PROMPT_LENGTH tokens, then decodes LONG_DECODE_STEPS
    greedily; returns the tokens and the last logits."""
    lib = _load_lib(lib_path)
    load_fn = lib.odana_model_load_vulkan if vulkan else lib.odana_model_load
    assert load_fn(str(model).encode()) == 0, _error_text(lib)
    prompt = [(i * 37 + 11) % tiny_qwen3.VOCAB for i in range(LONG_PROMPT_LENGTH)]
    ids = (ctypes.c_int32 * len(prompt))(*prompt)
    tokens = [lib.odana_model_forward(ids, len(prompt), 0)]
    assert tokens[0] >= 0, _error_text(lib)
    for step in range(LONG_DECODE_STEPS):
        tokens.append(lib.odana_model_step(tokens[-1], LONG_PROMPT_LENGTH + step))
    logits = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
    assert lib.odana_model_logits(logits.ctypes.data, logits.size) == logits.size
    return tokens, logits


def test_vulkan_long_context_matches_cpu(vk_build, model_path, monkeypatch):
    """Exact mode past 2048 positions (2100 here) matches the CPU reference
    within GPU_TOLERANCE, with the same greedy tokens (ARCHITECTURE 5.3.4)."""
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.delenv("ODANA_VK_FAST", raising=False)
    want_tokens, want = _run_long(vk_build["lib"], model_path, vulkan=False)
    got_tokens, got = _run_long(vk_build["lib"], model_path, vulkan=True)
    scale = float(np.max(np.abs(want)))
    assert float(np.max(np.abs(got - want))) <= GPU_TOLERANCE * scale
    assert got_tokens == want_tokens


# Head size 256 (Qwen3.5) through the one-wave attention kernels: a prompt of
# HD256_PROMPT tokens (attention / attention_f16), then HD256_STEPS decode steps
# whose context (>= 24) takes the split path (attention_split / _f16). Each
# wave thread must cover several 4-dim groups of the head, not just one.
HD256_PROMPT = 30
HD256_STEPS = 3
# FP16 KV and FP16 GEMMs vs the FP32 CPU on the FP16-safe model, relative:
# measured 1e-4..5.5e-3 at head_dim 256 over four seeds (this model's prompt
# row is the largest), 1e-4..1.2e-3 at 128; serial and FlashAttention agree.
# A lane missing the upper 128 dims gave 0.75 (K, V) and 5.5e-3 alone is
# noise (scratch/hd_fp16_error.py).
HD256_FP16_TOLERANCE = 1e-2


def _run_prompt_then_steps(lib_path: Path, model: Path, vulkan: bool) -> np.ndarray:
    """Logits after an HD256_PROMPT-token forward and after each decode step."""
    lib = _load_lib(lib_path)
    load_fn = lib.odana_model_load_vulkan if vulkan else lib.odana_model_load
    assert load_fn(str(model).encode()) == 0, _error_text(lib)
    prompt = [(i * 29 + 7) % tiny_qwen3.VOCAB for i in range(HD256_PROMPT)]
    ids = (ctypes.c_int32 * len(prompt))(*prompt)
    token = lib.odana_model_forward(ids, len(prompt), 0)
    rows = []
    for step in range(HD256_STEPS + 1):
        out = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
        assert lib.odana_model_logits(out.ctypes.data, out.size) == out.size
        rows.append(out)
        if step < HD256_STEPS:
            # Feed a fixed token: the comparison must not depend on argmax ties.
            token = lib.odana_model_step(prompt[step], len(prompt) + step)
    assert token >= 0
    return np.stack(rows)


@pytest.mark.parametrize("mode", ["exact", "fp16_kv_serial"])
def test_vulkan_head_dim_256_attention_matches_cpu(
    vk_build, tmp_path, monkeypatch, mode
):
    """head_dim 256 on the one-wave kernels: exact FP32 KV (attention,
    attention_split) within GPU_TOLERANCE of the CPU; FP16 KV with the serial
    kernels (attention_f16, attention_split_f16; FlashAttention off) within
    HD256_FP16_TOLERANCE."""
    fp16 = mode == "fp16_kv_serial"
    model = tiny_qwen3.write(
        tmp_path / "tiny-qwen3-d256.gguf",
        head_dim=256,
        **({"scale_range": tiny_qwen3.FP16_SAFE_SCALE_RANGE} if fp16 else {}),
    )
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    if fp16:
        monkeypatch.setenv("ODANA_VK_FAST", "1")
        monkeypatch.setenv("ODANA_VK_FORCE_FP16", "1")
        monkeypatch.setenv("ODANA_VK_NO_INT_DOT", "1")
        monkeypatch.setenv("ODANA_VK_ATTN", "serial")
    else:
        monkeypatch.delenv("ODANA_VK_FAST", raising=False)
    want = _run_prompt_then_steps(vk_build["lib"], model, vulkan=False)
    got = _run_prompt_then_steps(vk_build["lib"], model, vulkan=True)
    tolerance = HD256_FP16_TOLERANCE if fp16 else GPU_TOLERANCE
    for step, (gpu, cpu) in enumerate(zip(got, want)):
        scale = float(np.max(np.abs(cpu)))
        error = float(np.max(np.abs(gpu - cpu)))
        assert error <= tolerance * scale, f"row {step}: {error} vs {scale}"


# FlashAttention vs the serial kernel with DP4A off (ODANA_VK_NO_INT_DOT=1:
# FP16 GEMMs, no Q8_1 rounding downstream that would amplify tiny attention
# differences) on the FP16-safe tiny model: the logits differ only by Q and P
# rounded to FP16 and the summation order. Measured <= 2e-3 for 2..220 tokens
# (with Q8_1 downstream: up to 3.5e-2, from flipped int8 roundings).
FA_TOLERANCE = 5e-3
FA_FIRST_CHUNK = 70  # tokens before the measured prompt (first_position > 0)
FA_SECOND_CHUNK = 150  # several 32-token query tiles, the last partial


def _run_two_chunks(lib) -> np.ndarray:
    """Forwards FA_FIRST_CHUNK then FA_SECOND_CHUNK tokens; last logits."""
    prompt = [
        (i * 37 + 11) % tiny_qwen3.VOCAB
        for i in range(FA_FIRST_CHUNK + FA_SECOND_CHUNK)
    ]
    first = (ctypes.c_int32 * FA_FIRST_CHUNK)(*prompt[:FA_FIRST_CHUNK])
    second = (ctypes.c_int32 * FA_SECOND_CHUNK)(*prompt[FA_FIRST_CHUNK:])
    assert lib.odana_model_forward(first, FA_FIRST_CHUNK, 0) >= 0
    assert lib.odana_model_forward(second, FA_SECOND_CHUNK, FA_FIRST_CHUNK) >= 0
    logits = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
    assert lib.odana_model_logits(logits.ctypes.data, logits.size) == logits.size
    return logits


@pytest.mark.parametrize("head_dim", [128, 256])
def test_vulkan_flash_attention_matches_serial_kernel(
    vk_build, tmp_path, monkeypatch, head_dim
):
    """--fast on Lavapipe: the prompt attention runs as attention_fa_f16 and its
    logits equal the serial kernel's (ODANA_VK_ATTN=serial) within
    FA_TOLERANCE of their largest magnitude (ARCHITECTURE 5.3.4); DP4A off and
    the FP16-safe model isolate the attention (see FA_TOLERANCE). Head size 256
    is Qwen3.5's (a second build of the kernel)."""
    fp16_model_path = tiny_qwen3.write(
        tmp_path / f"tiny-qwen3-fp16-d{head_dim}.gguf",
        scale_range=tiny_qwen3.FP16_SAFE_SCALE_RANGE,
        head_dim=head_dim,
    )
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.setenv("ODANA_VK_FORCE_FP16", "1")  # FP16 math on Lavapipe
    monkeypatch.setenv("ODANA_VK_NO_INT_DOT", "1")
    lib = _load_lib(vk_build["lib"])
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_profile_report.restype = ctypes.c_double

    monkeypatch.setenv("ODANA_VK_ATTN", "serial")
    assert lib.odana_model_load_vulkan(str(fp16_model_path).encode()) == 0, _error_text(
        lib
    )
    want = _run_two_chunks(lib)

    monkeypatch.delenv("ODANA_VK_ATTN")
    assert lib.odana_model_load_vulkan(str(fp16_model_path).encode()) == 0, _error_text(
        lib
    )
    lib.odana_profile_enable(1)
    got = _run_two_chunks(lib)

    kernels = {row["kernel"] for row in _profile_rows(lib)}
    assert "attention_fa_f16" in kernels, kernels
    scale = float(np.max(np.abs(want)))
    assert float(np.max(np.abs(got - want))) <= FA_TOLERANCE * scale


# Long-context decode (ARCHITECTURE 5.3.5): a 300-token prompt spans several
# key slices whose edges are not multiples of 32, then decode steps.
DEC_PROMPT_LENGTH = 300
DEC_STEPS = 5


def _run_decode_steps(lib) -> list[np.ndarray]:
    """Forwards DEC_PROMPT_LENGTH tokens, then steps DEC_STEPS fixed tokens;
    returns each step's logits."""
    prompt = [(i * 37 + 11) % tiny_qwen3.VOCAB for i in range(DEC_PROMPT_LENGTH)]
    ids = (ctypes.c_int32 * len(prompt))(*prompt)
    assert lib.odana_model_forward(ids, len(prompt), 0) >= 0
    steps = []
    for step in range(DEC_STEPS):
        assert (
            lib.odana_model_step(
                (step * 53 + 7) % tiny_qwen3.VOCAB, DEC_PROMPT_LENGTH + step
            )
            >= 0
        )
        logits = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
        assert lib.odana_model_logits(logits.ctypes.data, logits.size) == logits.size
        steps.append(logits)
    return steps


@pytest.mark.parametrize("head_dim", [128, 256])
def test_vulkan_long_decode_matches_serial_kernel(
    vk_build, tmp_path, monkeypatch, head_dim
):
    """--fast on Lavapipe: decode attention runs as attention_dec_f16 and each
    step's logits equal the serial split kernel's (ODANA_VK_ATTN=serial) within
    FA_TOLERANCE; DP4A off and the FP16-safe model isolate the attention. Head
    size 256 is Qwen3.5's (a second build of the kernel)."""
    fp16_model_path = tiny_qwen3.write(
        tmp_path / f"tiny-qwen3-fp16-d{head_dim}.gguf",
        scale_range=tiny_qwen3.FP16_SAFE_SCALE_RANGE,
        head_dim=head_dim,
    )
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.setenv("ODANA_VK_FORCE_FP16", "1")
    monkeypatch.setenv("ODANA_VK_NO_INT_DOT", "1")
    lib = _load_lib(vk_build["lib"])
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_profile_report.restype = ctypes.c_double

    monkeypatch.setenv("ODANA_VK_ATTN", "serial")
    assert lib.odana_model_load_vulkan(str(fp16_model_path).encode()) == 0, _error_text(
        lib
    )
    want = _run_decode_steps(lib)

    monkeypatch.delenv("ODANA_VK_ATTN")
    assert lib.odana_model_load_vulkan(str(fp16_model_path).encode()) == 0, _error_text(
        lib
    )
    lib.odana_profile_enable(1)
    got = _run_decode_steps(lib)

    kernels = {row["kernel"] for row in _profile_rows(lib)}
    assert "attention_dec_f16" in kernels, kernels
    for step, (g, w) in enumerate(zip(got, want)):
        scale = float(np.max(np.abs(w)))
        error = float(np.max(np.abs(g - w)))
        assert error <= FA_TOLERANCE * scale, f"step {step}: {error} vs {scale}"


def test_vulkan_flash_attention_rows16_matches_serial(vk_build, tmp_path, monkeypatch):
    """attention_fa_f16 with 16 query rows per workgroup (Tuning::fa_rows, a
    specialization constant, ARCHITECTURE 5.3.11) still equals the serial
    kernel; a host grid that kept 32 rows would skip half of the queries."""
    monkeypatch.setenv("ODANA_VK_TUNE", "fa_rows=16")
    test_vulkan_flash_attention_matches_serial_kernel(vk_build, tmp_path, monkeypatch, 128)


# Vulkan guarantees only 16 KB of shared memory per workgroup (the Raspberry
# Pi 5's V3D has exactly that). ODANA_VK_TUNE=shared_limit=N makes Lavapipe
# report N, so the fallbacks run here: the default MMQ / K-quant GEMM tiles are
# replaced by smaller ones, and FlashAttention (~30 KB) and decode attention
# (16.5 KB) are left out kernel by kernel, without turning the FP16 group off.
SMALL_SHARED = "shared_limit=16384"


def test_vulkan_small_shared_memory_falls_back_per_kernel(
    vk_build, tmp_path, monkeypatch
):
    """With 16 KB of shared memory the 300-token prompt and decode steps run
    without attention_fa_f16 / attention_dec_f16, the FP16 GEMM still runs,
    and the logits equal the serial kernels' within FA_TOLERANCE."""
    fp16_model_path = tiny_qwen3.write(
        tmp_path / "tiny-qwen3-fp16-d128.gguf",
        scale_range=tiny_qwen3.FP16_SAFE_SCALE_RANGE,
        head_dim=128,
    )
    monkeypatch.setenv("ODANA_VK_DEVICE", "cpu")
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.setenv("ODANA_VK_FORCE_FP16", "1")
    monkeypatch.setenv("ODANA_VK_NO_INT_DOT", "1")
    lib = _load_lib(vk_build["lib"])
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_profile_report.restype = ctypes.c_double

    monkeypatch.setenv("ODANA_VK_ATTN", "serial")
    assert lib.odana_model_load_vulkan(str(fp16_model_path).encode()) == 0, _error_text(
        lib
    )
    want = _run_decode_steps(lib)

    monkeypatch.delenv("ODANA_VK_ATTN")
    monkeypatch.setenv("ODANA_VK_TUNE", SMALL_SHARED)
    assert lib.odana_model_load_vulkan(str(fp16_model_path).encode()) == 0, _error_text(
        lib
    )
    lib.odana_profile_enable(1)
    got = _run_decode_steps(lib)

    kernels = {row["kernel"] for row in _profile_rows(lib)}
    assert "attention_fa_f16" not in kernels, kernels
    assert "attention_dec_f16" not in kernels, kernels
    assert "mul_mm_q4k_f16" in kernels, kernels  # FP16 group still on
    for step, (g, w) in enumerate(zip(got, want)):
        scale = float(np.max(np.abs(w)))
        error = float(np.max(np.abs(g - w)))
        assert error <= FA_TOLERANCE * scale, f"step {step}: {error} vs {scale}"
