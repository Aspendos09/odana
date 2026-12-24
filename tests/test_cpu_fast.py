"""Tests for the native fast CPU backend (native/cpu/, ARCHITECTURE 5.1.1).

Verifies on tiny synthetic qwen3 and qwen35 models (no GPU required):
  - odana_model_load_fast loads CpuFastBackend (--fast without --vulkan).
  - odana_roofline_report returns valid CSV with roof_read, >= 3 monotone
    roof_read_size rows, roof_fp32, and roof_barrier.
  - odana_profile_report and odana_lost_report match the Vulkan CSV schema
    (ARCHITECTURE 16.4): roof_us > 0, lost_us == us - roof_us,
    efficiency == roof_us / us, sorted by lost_us descending.
  - Numerical parity against the exact reference CpuBackend across prompt
    lengths n=1, 5, 17, 64 (and Q8_0 KV cache via ODANA_KV_Q8=1).
  - CLI `odana MODEL --fast --roofline` and `--fast --profile` work on CPU.
  - Quantized weights (Q8_0, Q4_K, Q6_K) match reference logits closely.
  - State save/restore works with demand-paged mmap KV caches.
"""

import ctypes
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import pytest
from gguf import GGMLQuantizationType as Q
from gguf import GGUFWriter, GGUFValueType

from tests import tiny_qwen3, tiny_qwen35

PROFILE_COLUMNS = [
    "kernel",
    "type",
    "rows",
    "cols",
    "n",
    "kind",
    "calls",
    "us",
    "flops",
    "bytes",
]
LOST_COLUMNS = PROFILE_COLUMNS + ["roof_us", "lost_us", "efficiency"]
PROMPT = [1, 2, 3, 4, 5]


@pytest.fixture(scope="module")
def native_build(tmp_path_factory) -> dict:
    # A Raspberry Pi has no Zig: ODANA_TEST_NATIVE_DIR points to a directory
    # with a cross-compiled libodana.so and odana (docs/DEV_WORKFLOW.md).
    if prebuilt := os.environ.get("ODANA_TEST_NATIVE_DIR"):
        return {
            "lib": Path(prebuilt) / "libodana.so",
            "cli": Path(prebuilt) / "odana",
        }
    from tools import build

    out = tmp_path_factory.mktemp("native_fast")
    try:
        return build.build_native(out)
    except build.ZigNotFoundError as error:
        pytest.skip(f"toolchain missing: {error}")


@pytest.fixture(scope="module")
def qwen3_model(tmp_path_factory) -> Path:
    return tiny_qwen3.write(tmp_path_factory.mktemp("tiny_cpu_q3") / "tiny-qwen3.gguf")


@pytest.fixture(scope="module")
def qwen35_model(tmp_path_factory) -> Path:
    return tiny_qwen35.write(
        tmp_path_factory.mktemp("tiny_cpu_q35") / "tiny-qwen35.gguf"
    )


def _load_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_load.restype = ctypes.c_int32
    lib.odana_model_load_fast.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_fast.restype = ctypes.c_int32
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_forward.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_step.restype = ctypes.c_int32
    lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_profile_enable.argtypes = [ctypes.c_int32]
    lib.odana_profile_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_profile_report.restype = ctypes.c_double
    lib.odana_lost_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_lost_report.restype = ctypes.c_double
    lib.odana_roofline_report.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_roofline_report.restype = ctypes.c_double
    lib.odana_profile_wall_us.restype = ctypes.c_double
    lib.odana_model_state_bytes.restype = ctypes.c_double
    lib.odana_model_state_save.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_state_save.restype = ctypes.c_int32
    lib.odana_model_state_restore.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_int32,
    ]
    lib.odana_model_state_restore.restype = ctypes.c_int32
    return lib


def _read_text(fn) -> str:
    need = int(fn(None, 0))
    if need <= 0:
        return ""
    buf = ctypes.create_string_buffer(need)
    assert int(fn(buf, need)) == need
    return buf.raw[:need].decode("utf-8")


def _error_text(lib: ctypes.CDLL) -> str:
    return _read_text(lib.odana_model_error)


def _run_logits(lib: ctypes.CDLL, ids: list[int], vocab: int) -> tuple[int, np.ndarray]:
    arr = (ctypes.c_int32 * len(ids))(*ids)
    tok = int(lib.odana_model_forward(arr, len(ids), 0))
    out = np.zeros(vocab, dtype=np.float32)
    assert int(lib.odana_model_logits(out.ctypes.data, out.size)) == vocab
    return tok, out


def test_cpu_fast_roofline_reports_monotone_size_curve(
    native_build, qwen3_model, monkeypatch
):
    monkeypatch.setenv("ODANA_THREADS", "2")
    lib = _load_lib(native_build["lib"])
    assert lib.odana_model_load_fast(str(qwen3_model).encode()) == 0, _error_text(lib)
    csv_text = _read_text(lib.odana_roofline_report)
    lines = csv_text.strip().splitlines()
    assert lines[0] == "kernel,unit,work,us,rate,ok"
    rows = [dict(zip(lines[0].split(","), ln.split(","))) for ln in lines[1:]]
    names = {r["kernel"] for r in rows}
    assert {"roof_read", "roof_read_size", "roof_fp32", "roof_barrier"} <= names
    assert all(r["ok"] == "1" for r in rows), rows
    assert all(float(r["us"]) > 0 and float(r["rate"]) > 0 for r in rows), rows
    curve = [
        (float(r["work"]), float(r["us"]))
        for r in rows
        if r["kernel"] == "roof_read_size"
    ]
    assert len(curve) >= 3
    assert [s for s, _ in curve] == sorted(s for s, _ in curve)
    assert [t for _, t in curve] == sorted(t for _, t in curve)


def test_cpu_fast_lost_report_schema_and_ordering(
    native_build, qwen3_model, monkeypatch
):
    monkeypatch.setenv("ODANA_THREADS", "2")
    lib = _load_lib(native_build["lib"])
    assert lib.odana_model_load_fast(str(qwen3_model).encode()) == 0, _error_text(lib)
    lib.odana_profile_enable(1)
    tok, _ = _run_logits(lib, PROMPT, tiny_qwen3.VOCAB)
    assert tok >= 0

    lost_lines = _read_text(lib.odana_lost_report).strip().splitlines()
    assert lost_lines[0].split(",") == LOST_COLUMNS
    rows = [dict(zip(LOST_COLUMNS, ln.split(","))) for ln in lost_lines[1:]]
    assert rows
    kinds = {r["kind"] for r in rows}
    assert {"matmul", "attention", "norm"} <= kinds
    for r in rows:
        us, roof, lost = float(r["us"]), float(r["roof_us"]), float(r["lost_us"])
        assert roof > 0, r
        assert lost == pytest.approx(us - roof, abs=2e-3), r
        if us > 0:
            assert float(r["efficiency"]) == pytest.approx(roof / us, rel=1e-3), r
    losts = [float(r["lost_us"]) for r in rows]
    assert losts == sorted(losts, reverse=True)
    # Non-destructive: plain profile report still contains all rows.
    prof_lines = _read_text(lib.odana_profile_report).strip().splitlines()
    assert prof_lines[0].split(",") == PROFILE_COLUMNS
    assert len(prof_lines) - 1 == len(rows)
    wall = float(lib.odana_profile_wall_us())
    assert sum(float(r["us"]) for r in rows) <= wall * (1 + 1e-3) + 5.0


@pytest.mark.parametrize("n_tokens", [1, 5, 17, 64])
def test_cpu_fast_qwen3_matches_reference(
    native_build, qwen3_model, n_tokens, monkeypatch
):
    monkeypatch.setenv("ODANA_THREADS", "2")
    monkeypatch.delenv("ODANA_KV_Q8", raising=False)
    ids = [(i * 7) % tiny_qwen3.VOCAB for i in range(n_tokens)]
    ref_lib = _load_lib(native_build["lib"])
    assert ref_lib.odana_model_load(str(qwen3_model).encode()) == 0, _error_text(
        ref_lib
    )
    ref_tok, ref_logits = _run_logits(ref_lib, ids, tiny_qwen3.VOCAB)

    fast_lib = _load_lib(native_build["lib"])
    assert fast_lib.odana_model_load_fast(str(qwen3_model).encode()) == 0, _error_text(
        fast_lib
    )
    fast_tok, fast_logits = _run_logits(fast_lib, ids, tiny_qwen3.VOCAB)

    assert np.all(np.isfinite(fast_logits))
    assert fast_tok == ref_tok
    corr = float(np.corrcoef(fast_logits, ref_logits)[0, 1])
    assert corr > 0.99, f"n={n_tokens} correlation too low: {corr}"
    if platform.machine() != "aarch64":
        scale = max(float(np.max(np.abs(ref_logits))), 1.0)
        assert np.max(np.abs(fast_logits - ref_logits)) <= 2e-2 * scale


def test_cpu_fast_qwen3_kv_q8_and_qwen35_state_restore(
    native_build, qwen3_model, qwen35_model, monkeypatch
):
    monkeypatch.setenv("ODANA_THREADS", "2")
    monkeypatch.setenv("ODANA_KV_Q8", "1")
    ref_lib = _load_lib(native_build["lib"])
    assert ref_lib.odana_model_load(str(qwen3_model).encode()) == 0, _error_text(
        ref_lib
    )
    ref_tok, ref_logits = _run_logits(ref_lib, PROMPT, tiny_qwen3.VOCAB)
    ref_next = int(ref_lib.odana_model_step(ref_tok, len(PROMPT)))

    fast_lib = _load_lib(native_build["lib"])
    assert fast_lib.odana_model_load_fast(str(qwen3_model).encode()) == 0, _error_text(
        fast_lib
    )
    fast_tok, fast_logits = _run_logits(fast_lib, PROMPT, tiny_qwen3.VOCAB)
    assert fast_tok == ref_tok
    scale = max(float(np.max(np.abs(ref_logits))), 1.0)
    assert np.max(np.abs(fast_logits - ref_logits)) <= 5e-2 * scale
    assert int(fast_lib.odana_model_step(fast_tok, len(PROMPT))) == ref_next

    # Verify state save/restore on qwen35 with demand-paged mmap KV cache.
    assert fast_lib.odana_model_load_fast(str(qwen35_model).encode()) == 0, _error_text(
        fast_lib
    )
    t0, _ = _run_logits(fast_lib, PROMPT, tiny_qwen35.VOCAB)
    nbytes = int(fast_lib.odana_model_state_bytes())
    assert nbytes > 0
    snap = ctypes.create_string_buffer(nbytes)
    assert fast_lib.odana_model_state_save(snap, nbytes) == 0
    first_next = int(fast_lib.odana_model_step(t0, len(PROMPT)))
    _ = int(fast_lib.odana_model_step(3, len(PROMPT)))
    assert fast_lib.odana_model_state_restore(snap, nbytes, len(PROMPT)) == 0
    assert int(fast_lib.odana_model_step(t0, len(PROMPT))) == first_next


def test_cpu_fast_qwen35_matches_reference(native_build, qwen35_model, monkeypatch):
    monkeypatch.setenv("ODANA_THREADS", "2")
    monkeypatch.delenv("ODANA_KV_Q8", raising=False)
    ref_lib = _load_lib(native_build["lib"])
    assert ref_lib.odana_model_load(str(qwen35_model).encode()) == 0, _error_text(
        ref_lib
    )
    ref_tok, ref_logits = _run_logits(ref_lib, PROMPT, tiny_qwen35.VOCAB)
    ref_next = int(ref_lib.odana_model_step(ref_tok, len(PROMPT)))

    fast_lib = _load_lib(native_build["lib"])
    assert fast_lib.odana_model_load_fast(str(qwen35_model).encode()) == 0, _error_text(
        fast_lib
    )
    fast_tok, fast_logits = _run_logits(fast_lib, PROMPT, tiny_qwen35.VOCAB)
    assert np.all(np.isfinite(fast_logits))
    assert fast_tok == ref_tok
    corr = float(np.corrcoef(fast_logits, ref_logits)[0, 1])
    assert corr > 0.99, f"qwen35 correlation too low: {corr}"
    if platform.machine() != "aarch64":
        scale = max(float(np.max(np.abs(ref_logits))), 1.0)
        assert np.max(np.abs(fast_logits - ref_logits)) <= 2e-2 * scale
    fast_next = int(fast_lib.odana_model_step(fast_tok, len(PROMPT)))
    assert fast_next == ref_next


def _write_mixed_quant_model(path: Path, ffn: int = 256, ctx: int = 64) -> int:
    """Writes a one-layer qwen3 with every matrix type; returns the vocab size."""
    rng = np.random.default_rng(7)
    vocab, hidden, layers, heads, kv_heads, head_dim = (
        64,
        256,
        1,
        2,
        1,
        128,
    )
    w = GGUFWriter(str(path), "qwen3")
    w.add_block_count(layers)
    w.add_embedding_length(hidden)
    w.add_feed_forward_length(ffn)
    w.add_head_count(heads)
    w.add_head_count_kv(kv_heads)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_context_length(ctx)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(10000.0)
    w.add_key_value("tokenizer.ggml.model", "gpt2", GGUFValueType.STRING)
    w.add_key_value(
        "tokenizer.ggml.tokens",
        [f"t{i}" for i in range(vocab)],
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.STRING,
    )
    w.add_key_value(
        "tokenizer.ggml.token_type",
        [1] * vocab,
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.INT32,
    )
    w.add_key_value(
        "tokenizer.ggml.merges",
        ["t 1"],
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.STRING,
    )
    w.add_key_value("tokenizer.ggml.eos_token_id", 0, GGUFValueType.UINT32)

    def q8_0_mat(rows, cols):
        blocks = rng.integers(0, 256, size=(rows * cols // 32, 34), dtype=np.uint8)
        blocks[:, 0:2] = tiny_qwen3.half_bytes(rng, len(blocks), (0.001, 0.01))
        return blocks.reshape(rows, -1)

    def q5_k_mat(rows, cols):
        blocks = rng.integers(0, 256, size=(rows * cols // 256, 176), dtype=np.uint8)
        blocks[:, 0:2] = tiny_qwen3.half_bytes(rng, len(blocks), (0.002, 0.02))
        blocks[:, 2:4] = tiny_qwen3.half_bytes(rng, len(blocks), (0.002, 0.02))
        return blocks.reshape(rows, -1)

    w.add_tensor(
        "token_embd.weight",
        (rng.standard_normal((vocab, hidden)) * 0.2).astype(np.float32),
    )
    w.add_tensor("output_norm.weight", tiny_qwen3.norm(rng, hidden))
    w.add_tensor(
        "output.weight",
        tiny_qwen3.q6k(rng, vocab, hidden),
        raw_dtype=Q.Q6_K,
    )
    p = "blk.0."
    w.add_tensor(p + "attn_norm.weight", tiny_qwen3.norm(rng, hidden))
    w.add_tensor(p + "attn_q_norm.weight", tiny_qwen3.norm(rng, head_dim))
    w.add_tensor(p + "attn_k_norm.weight", tiny_qwen3.norm(rng, head_dim))
    w.add_tensor(
        p + "attn_q.weight",
        tiny_qwen3.q4k(rng, heads * head_dim, hidden),
        raw_dtype=Q.Q4_K,
    )
    w.add_tensor(
        p + "attn_k.weight",
        q8_0_mat(kv_heads * head_dim, hidden),
        raw_dtype=Q.Q8_0,
    )
    w.add_tensor(
        p + "attn_v.weight",
        (rng.standard_normal((kv_heads * head_dim, hidden)) * 0.02).astype(np.float16),
    )
    w.add_tensor(
        p + "attn_output.weight",
        q5_k_mat(hidden, heads * head_dim),
        raw_dtype=Q.Q5_K,
    )
    w.add_tensor(p + "ffn_norm.weight", tiny_qwen3.norm(rng, hidden))
    w.add_tensor(
        p + "ffn_gate.weight", tiny_qwen3.q4k(rng, ffn, hidden), raw_dtype=Q.Q4_K
    )
    w.add_tensor(
        p + "ffn_up.weight", tiny_qwen3.q4k(rng, ffn, hidden), raw_dtype=Q.Q4_K
    )
    w.add_tensor(
        p + "ffn_down.weight", tiny_qwen3.q6k(rng, hidden, ffn), raw_dtype=Q.Q6_K
    )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return vocab


def test_cpu_fast_quantized_weights_q8_0_and_f16(native_build, tmp_path, monkeypatch):
    """Tiny qwen3 model with Q8_0 / F16 / Q4_K / Q6_K matrices matches reference."""
    monkeypatch.setenv("ODANA_THREADS", "2")
    path = tmp_path / "tiny-mixed-quants.gguf"
    vocab = _write_mixed_quant_model(path)

    ref_lib = _load_lib(native_build["lib"])
    assert ref_lib.odana_model_load(str(path).encode()) == 0, _error_text(ref_lib)
    fast_lib = _load_lib(native_build["lib"])
    assert fast_lib.odana_model_load_fast(str(path).encode()) == 0, _error_text(
        fast_lib
    )

    for ids in ([1, 2, 3, 4, 5, 6], [1]):
        _, ref_logits = _run_logits(ref_lib, ids, vocab)
        _, fast_logits = _run_logits(fast_lib, ids, vocab)
        scale = max(float(np.max(np.abs(ref_logits))), 1.0)
        assert np.max(np.abs(fast_logits - ref_logits)) <= 5e-2 * scale


def test_cpu_cli_fast_roofline_and_profile(native_build, qwen3_model):
    cli = str(native_build["cli"])
    r1 = subprocess.run(
        [cli, str(qwen3_model), "x", "--fast", "--roofline", "--threads", "2"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r1.returncode == 0, r1.stderr
    assert "roof_read" in r1.stdout
    assert "roof_barrier" in r1.stdout

    r2 = subprocess.run(
        [
            cli,
            str(qwen3_model),
            "a",
            "2",
            "--raw",
            "--fast",
            "--profile",
            "--threads",
            "2",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r2.returncode == 0, r2.stderr
    assert "lost" in r2.stderr.lower() or "roof" in r2.stderr.lower()


# Batch lengths around the 4-token panel, the 128-token tile and the attention
# row block, so partial panels, tiles and row blocks are all covered.
BATCH_LENGTHS = [2, 3, 4, 5, 33, 130, 200]
LONG_CTX = 1200


def _logits_step_by_step(lib, ids: list[int], vocab: int) -> np.ndarray:
    """Logits after feeding ids one token per call (the matvec path)."""
    for i, token in enumerate(ids):
        arr = (ctypes.c_int32 * 1)(token)
        lib.odana_model_forward(arr, 1, i)
    out = np.zeros(vocab, dtype=np.float32)
    assert int(lib.odana_model_logits(out.ctypes.data, out.size)) == vocab
    return out


@pytest.mark.parametrize("kv_q8", ["0", "1"])
def test_cpu_fast_batch_equals_single_steps(native_build, tmp_path, monkeypatch, kv_q8):
    """The tile GEMM and blocked attention give the single-token results.

    ffn = 2304 is 9 weight blocks, more than one cache chunk of the GEMM.
    """
    monkeypatch.setenv("ODANA_THREADS", "3")
    monkeypatch.setenv("ODANA_KV_Q8", kv_q8)
    path = tmp_path / "mixed-wide.gguf"
    vocab = _write_mixed_quant_model(path, ffn=2304, ctx=LONG_CTX)
    lib = _load_lib(native_build["lib"])
    assert lib.odana_model_load_fast(str(path).encode()) == 0, _error_text(lib)
    for n in BATCH_LENGTHS:
        ids = [(i * 11 + 3) % vocab for i in range(n)]
        _, batch = _run_logits(lib, ids, vocab)
        single = _logits_step_by_step(lib, ids, vocab)
        scale = max(float(np.max(np.abs(single))), 1.0)
        assert np.max(np.abs(batch - single)) <= 1e-3 * scale, n


@pytest.mark.parametrize("kv_q8", ["0", "1"])
def test_cpu_fast_long_decode_attention_matches_reference(
    native_build, tmp_path, monkeypatch, kv_q8
):
    """Decode past 1000 positions splits attention by position, not by head."""
    monkeypatch.setenv("ODANA_THREADS", "3")
    monkeypatch.setenv("ODANA_KV_Q8", kv_q8)
    path = tmp_path / "mixed-long.gguf"
    vocab = _write_mixed_quant_model(path, ctx=LONG_CTX)
    ids = [(i * 13 + 1) % vocab for i in range(1100)]
    results = []
    for load in ("odana_model_load", "odana_model_load_fast"):
        lib = _load_lib(native_build["lib"])
        assert getattr(lib, load)(str(path).encode()) == 0, _error_text(lib)
        _run_logits(lib, ids, vocab)
        lib.odana_model_step(5, len(ids))
        out = np.zeros(vocab, dtype=np.float32)
        lib.odana_model_logits(out.ctypes.data, out.size)
        results.append(out)
    scale = max(float(np.max(np.abs(results[0]))), 1.0)
    assert np.max(np.abs(results[1] - results[0])) <= 5e-2 * scale


def test_cpu_fast_prompt_attention_streams_kv_once_per_row_block(
    native_build, tmp_path, monkeypatch
):
    """KV bytes read from memory must not grow with every query token."""
    monkeypatch.setenv("ODANA_THREADS", "2")
    monkeypatch.setenv("ODANA_KV_Q8", "1")
    path = tmp_path / "mixed-bytes.gguf"
    vocab = _write_mixed_quant_model(path, ctx=LONG_CTX)
    lib = _load_lib(native_build["lib"])
    assert lib.odana_model_load_fast(str(path).encode()) == 0, _error_text(lib)
    n = 256
    lib.odana_profile_enable(1)
    _run_logits(lib, [i % vocab for i in range(n)], vocab)
    rows = [r.split(",") for r in _read_text(lib.odana_profile_report).splitlines()]
    lib.odana_profile_enable(0)
    column = rows[0].index("bytes")
    kv_bytes = sum(float(r[column]) for r in rows[1:] if r[0] == "attention")
    row_bytes = 2 * 128 * 34 / 32  # K and V, one 128-wide Q8_0 head
    per_token = n * (n + 1) / 2 * row_bytes  # every query re-reads its prefix
    assert 0 < kv_bytes <= per_token / 8
