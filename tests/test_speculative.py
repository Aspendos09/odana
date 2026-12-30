"""Tests for speculative decoding: SuffixDecoding (zero-RAM n-gram) and MTP head.

Covers:
  - SuffixProposer longest-match and recency tie-breaking
  - N-gram speculative decode == exact greedy baseline on Qwen3 (CPU + cpu-fast)
  - N-gram speculative decode == exact greedy baseline on Qwen3.5 (recurrent
    snapshot + ForwardNoHead rollback, CPU + cpu-fast)
  - Qwen3.5 MTP head vs independent NumPy oracle (logits within 1e-5) and
    odana_spec_decode_mtp == greedy baseline
  - odana_server --spec-ngram greedy HTTP response == baseline server
"""

from __future__ import annotations

import ctypes
import json
import math
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFReader
from gguf.quants import dequantize

from tests import tiny_qwen3, tiny_qwen35
from tests.qwen35_reference import Qwen35Reference

ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = ROOT / "dist" / "libodana.so"
SERVER_PATH = ROOT / "dist" / "odana_server"


def _load_lib():
    if not LIB_PATH.exists():
        pytest.skip(f"{LIB_PATH} not built")
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_load.restype = ctypes.c_int32
    lib.odana_model_load_fast.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_fast.restype = ctypes.c_int32
    lib.odana_model_load_ex.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.odana_model_load_ex.restype = ctypes.c_int32
    lib.odana_model_forward.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_step.restype = ctypes.c_int32
    lib.odana_model_logits.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_double]
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_model_has_mtp.argtypes = []
    lib.odana_model_has_mtp.restype = ctypes.c_int32
    lib.odana_model_mtp_draft.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_mtp_draft.restype = ctypes.c_int32
    lib.odana_model_mtp_cache_pos.argtypes = []
    lib.odana_model_mtp_cache_pos.restype = ctypes.c_int32
    lib.odana_model_mtp_reset.argtypes = [ctypes.c_int32]
    lib.odana_model_mtp_reset.restype = None
    lib.odana_spec_propose_suffix.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.odana_spec_propose_suffix.restype = ctypes.c_int32
    lib.odana_spec_decode_ngram.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.odana_spec_decode_ngram.restype = ctypes.c_int32
    lib.odana_spec_decode_mtp.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.odana_spec_decode_mtp.restype = ctypes.c_int32
    lib.odana_model_eos.argtypes = []
    lib.odana_model_eos.restype = ctypes.c_int32
    return lib


def _greedy_baseline(lib, prompt: list[int], max_new: int) -> list[int]:
    eos = int(lib.odana_model_eos())
    arr = (ctypes.c_int32 * len(prompt))(*prompt)
    nxt = int(lib.odana_model_forward(arr, len(prompt), 0))
    out: list[int] = []
    pos = len(prompt)
    while len(out) < max_new and nxt >= 0:
        out.append(nxt)
        if nxt == eos or len(out) >= max_new:
            break
        nxt = int(lib.odana_model_step(nxt, pos))
        pos += 1
    return out


def test_suffix_proposer_longest_match_and_recency() -> None:
    lib = _load_lib()
    # Two occurrences of [1, 2, 3]: older followed by [10, 11], newer by [20, 21].
    # And longer match [9, 1, 2, 3] followed by [30, 31].
    hist = [9, 1, 2, 3, 30, 31, 4, 1, 2, 3, 20, 21, 9, 1, 2, 3]
    h_arr = (ctypes.c_int32 * len(hist))(*hist)
    out = (ctypes.c_int32 * 4)()
    n = lib.odana_spec_propose_suffix(h_arr, len(hist), 2, 3, 16, out)
    assert [out[i] for i in range(n)] == [30, 31]

    # When both matches have the same length (3), the most recent wins.
    hist2 = [1, 2, 3, 10, 11, 5, 1, 2, 3, 20, 21, 8, 1, 2, 3]
    h2_arr = (ctypes.c_int32 * len(hist2))(*hist2)
    n2 = lib.odana_spec_propose_suffix(h2_arr, len(hist2), 2, 3, 16, out)
    assert [out[i] for i in range(n2)] == [20, 21]

    # No match of length >= 3 returns empty.
    hist3 = [1, 2, 9, 8, 7, 1, 2]
    h3_arr = (ctypes.c_int32 * len(hist3))(*hist3)
    n3 = lib.odana_spec_propose_suffix(h3_arr, len(hist3), 4, 3, 16, out)
    assert n3 == 0


@pytest.mark.parametrize("fast", [False, True])
def test_spec_ngram_matches_greedy_qwen3(tmp_path: Path, fast: bool) -> None:
    lib = _load_lib()
    model = tiny_qwen3.write(tmp_path / "tiny-qwen3.gguf")
    rc = (
        lib.odana_model_load_fast(str(model).encode())
        if fast
        else lib.odana_model_load(str(model).encode())
    )
    assert rc == 0

    prompt = [5, 6, 7, 8, 9, 10, 11, 12, 5, 6, 7, 8]
    max_new = 16
    base = _greedy_baseline(lib, prompt, max_new)
    # Seed a repeating suffix matching the first generated tokens so accepted > 0.
    prompt_rep = prompt + base[:6] + prompt[-4:]
    base_rep = _greedy_baseline(lib, prompt_rep, max_new)

    p_arr = (ctypes.c_int32 * len(prompt_rep))(*prompt_rep)
    out = (ctypes.c_int32 * max_new)()
    stats = (ctypes.c_int64 * 4)()
    n = int(lib.odana_spec_decode_ngram(p_arr, len(prompt_rep), max_new, 4, out, stats))
    spec_tokens = [out[i] for i in range(n)]
    assert spec_tokens == base_rep
    assert stats[1] > 0  # drafted > 0 (suffix matched)


@pytest.mark.parametrize("fast", [False, True])
def test_spec_ngram_matches_greedy_qwen35_recurrent_rollback(
    tmp_path: Path, fast: bool
) -> None:
    lib = _load_lib()
    model = tiny_qwen35.write(tmp_path / "tiny-qwen35.gguf")
    rc = (
        lib.odana_model_load_fast(str(model).encode())
        if fast
        else lib.odana_model_load(str(model).encode())
    )
    assert rc == 0

    # Prompt designed to trigger n-gram drafts AND mismatches (exercising rollback).
    prompt_seed = [2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 11, 12, 2, 3, 4, 5]
    max_new = 18
    base_seed = _greedy_baseline(lib, prompt_seed, max_new)
    prompt = prompt_seed + base_seed[:4] + prompt_seed[-4:]
    base = _greedy_baseline(lib, prompt, max_new)
    p_arr = (ctypes.c_int32 * len(prompt))(*prompt)
    out = (ctypes.c_int32 * max_new)()
    stats = (ctypes.c_int64 * 4)()
    n = int(lib.odana_spec_decode_ngram(p_arr, len(prompt), max_new, 4, out, stats))
    assert [out[i] for i in range(n)] == base
    assert stats[1] > 0  # at least one draft proposed (triggers rollback on mismatch)


def _rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    s = 1.0 / math.sqrt(float(np.mean(x * x)) + eps)
    return x * s * w


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _rope_neox(head: np.ndarray, pos: int, rope_dims: int, base: float) -> np.ndarray:
    out = head.copy()
    half = rope_dims // 2
    for i in range(half):
        angle = pos * (base ** (-2.0 * i / rope_dims))
        c, s = math.cos(angle), math.sin(angle)
        a, b = out[i], out[i + half]
        out[i] = a * c - b * s
        out[i + half] = a * s + b * c
    return out


def test_mtp_matches_numpy_oracle_and_greedy_equivalence(tmp_path: Path) -> None:
    lib = _load_lib()
    model = tiny_qwen35.write(
        tmp_path / "tiny-qwen35-mtp.gguf", layout="fused", mtp=True
    )
    model_split = tiny_qwen35.write(
        tmp_path / "tiny-qwen35-split.gguf", layout="split", mtp=False
    )
    assert lib.odana_model_load_ex(str(model).encode(), 0, 0, 1) == 0
    assert lib.odana_model_has_mtp() == 1

    prompt = [3, 7, 11, 5]
    p_arr = (ctypes.c_int32 * len(prompt))(*prompt)
    next_tok = int(lib.odana_model_forward(p_arr, len(prompt), 0))
    draft_tok = int(lib.odana_model_mtp_draft(next_tok, len(prompt)))
    c_logits = np.zeros(tiny_qwen35.VOCAB, dtype=np.float32)
    assert int(
        lib.odana_model_logits(
            c_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(tiny_qwen35.VOCAB),
        )
    ) == tiny_qwen35.VOCAB

    # Independent NumPy float64 oracle for MTP block (trunk via legacy oracle).
    reader = GGUFReader(str(model))
    tensors = {
        t.name: dequantize(t.data, t.tensor_type).astype(np.float64)
        for t in reader.tensors
    }
    eps = float(reader.fields["qwen35.attention.layer_norm_rms_epsilon"].contents())
    rope_base = float(reader.fields["qwen35.rope.freq_base"].contents())
    rope_dims = int(reader.fields["qwen35.rope.dimension_count"].contents())
    heads = int(reader.fields["qwen35.attention.head_count"].contents())
    kv_heads = int(reader.fields["qwen35.attention.head_count_kv"].contents())
    head_dim = int(reader.fields["qwen35.attention.key_length"].contents())

    trunk_layers = int(reader.fields["qwen35.block_count"].contents()) - 1
    oracle = Qwen35Reference(model_split)
    oracle.run(prompt)
    h_trunk = oracle.last_hidden

    p = f"blk.{trunk_layers}."
    e = tensors["token_embd.weight"][next_tok]
    eh = np.concatenate(
        [
            _rms_norm(e, tensors[p + "nextn.enorm.weight"], eps),
            _rms_norm(h_trunk, tensors[p + "nextn.hnorm.weight"], eps),
        ]
    )
    xm = tensors[p + "nextn.eh_proj.weight"] @ eh

    # Single-position MTP attention + FFN (1 KV row at pos = len(prompt)).
    xn = _rms_norm(xm, tensors[p + "attn_norm.weight"], eps)
    qg = (tensors[p + "attn_q.weight"] @ xn).reshape(heads, 2 * head_dim)
    v = (tensors[p + "attn_v.weight"] @ xn).reshape(kv_heads, head_dim)
    pos = len(prompt)
    attn = np.zeros((heads, head_dim), dtype=np.float64)
    for h in range(heads):
        qh = _rms_norm(qg[h, :head_dim], tensors[p + "attn_q_norm.weight"], eps)
        _ = _rope_neox(qh, pos, rope_dims, rope_base)
        g = h // (heads // kv_heads)
        # Single key position -> softmax weight is 1.0 -> attn = v[g].
        attn[h] = v[g] * _sigmoid(qg[h, head_dim:])
    xm = xm + tensors[p + "attn_output.weight"] @ attn.reshape(-1)
    fn = _rms_norm(xm, tensors[p + "post_attention_norm.weight"], eps)
    fg = _silu(tensors[p + "ffn_gate.weight"] @ fn) * (tensors[p + "ffn_up.weight"] @ fn)
    xm = xm + tensors[p + "ffn_down.weight"] @ fg
    xm_norm = _rms_norm(xm, tensors[p + "nextn.shared_head_norm.weight"], eps)
    ref_logits = tensors["token_embd.weight"] @ xm_norm

    rel_err = float(np.max(np.abs(c_logits - ref_logits)) / np.max(np.abs(ref_logits)))
    assert rel_err < 1e-5, f"MTP rel_err={rel_err}"
    assert draft_tok == int(np.argmax(ref_logits))

    # Full speculative decode with MTP must equal baseline greedy token-for-token.
    max_new = 12
    base = _greedy_baseline(lib, prompt, max_new)
    out = (ctypes.c_int32 * max_new)()
    stats = (ctypes.c_int64 * 4)()
    n = int(lib.odana_spec_decode_mtp(p_arr, len(prompt), max_new, 2, out, stats))
    assert [out[i] for i in range(n)] == base
    assert stats[1] > 0  # drafted > 0


def test_mtp_preserves_and_rewinds_kv_cache(tmp_path: Path) -> None:
    lib = _load_lib()
    model = tiny_qwen35.write(
        tmp_path / "tiny-qwen35-mtp-cache.gguf", layout="fused", mtp=True
    )
    assert lib.odana_model_load_ex(str(model).encode(), 0, 0, 1) == 0
    assert lib.odana_model_has_mtp() == 1

    prompt = [3, 7, 11, 5]
    p_arr = (ctypes.c_int32 * len(prompt))(*prompt)
    next_tok = int(lib.odana_model_forward(p_arr, len(prompt), 0))
    assert int(lib.odana_model_mtp_cache_pos()) == 0

    # Draft 2 tokens: cache advances 0 -> 1 -> 2.
    d0 = int(lib.odana_model_mtp_draft(next_tok, len(prompt)))
    assert int(lib.odana_model_mtp_cache_pos()) == 1
    _ = int(lib.odana_model_mtp_draft(d0, len(prompt) + 1))
    assert int(lib.odana_model_mtp_cache_pos()) == 2

    # Partial rewind to 1 must keep row 0 (not wipe to 0) and clamping must not
    # advance past the written prefix.
    lib.odana_model_mtp_reset(1)
    assert int(lib.odana_model_mtp_cache_pos()) == 1
    lib.odana_model_mtp_reset(99)
    assert int(lib.odana_model_mtp_cache_pos()) == 1

    # Re-drafting at row 1 after rewind must match a clean 2-step draft without
    # the discarded row.
    alt_tok = (d0 + 1) % tiny_qwen35.VOCAB
    _ = int(lib.odana_model_step(next_tok, len(prompt)))
    _ = int(lib.odana_model_mtp_draft(alt_tok, len(prompt) + 1))
    rewound_logits = np.zeros(tiny_qwen35.VOCAB, dtype=np.float32)
    assert int(
        lib.odana_model_logits(
            rewound_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(tiny_qwen35.VOCAB),
        )
    ) == tiny_qwen35.VOCAB

    # Fresh run: forward(prompt) -> mtp_draft(next_tok) -> step(next_tok) -> mtp_draft(alt_tok).
    _ = int(lib.odana_model_forward(p_arr, len(prompt), 0))
    _ = int(lib.odana_model_mtp_draft(next_tok, len(prompt)))
    _ = int(lib.odana_model_step(next_tok, len(prompt)))
    _ = int(lib.odana_model_mtp_draft(alt_tok, len(prompt) + 1))
    clean_logits = np.zeros(tiny_qwen35.VOCAB, dtype=np.float32)
    assert int(
        lib.odana_model_logits(
            clean_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(tiny_qwen35.VOCAB),
        )
    ) == tiny_qwen35.VOCAB
    np.testing.assert_allclose(rewound_logits, clean_logits, rtol=0.0, atol=1e-6)

    # Full multi-step odana_spec_decode_mtp must retain MTP KV history across
    # steps (cache pos > max_draft) while staying token-for-token greedy exact.
    max_new = 10
    base = _greedy_baseline(lib, prompt, max_new)
    out = (ctypes.c_int32 * max_new)()
    stats = (ctypes.c_int64 * 4)()
    n = int(lib.odana_spec_decode_mtp(p_arr, len(prompt), max_new, 2, out, stats))
    assert [out[i] for i in range(n)] == base
    assert int(lib.odana_model_mtp_cache_pos()) >= 3


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _query_server_msg(
    model: Path,
    extra_args: list[str],
    prompt: str = "t1t2t3t1t2t3",
    max_tokens: int = 12,
    no_thinking: bool = True,
) -> dict:
    port = _free_port()
    cmd = [
        str(SERVER_PATH),
        str(model),
        "--port",
        str(port),
        "--alias",
        "tiny",
        *extra_args,
    ]
    if no_thinking:
        cmd.append("--no-thinking")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            if "listening on http://" in line:
                break
        else:
            pytest.fail("server did not start in time")
        body = json.dumps(
            {
                "model": "tiny",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _query_server(model: Path, extra_args: list[str]) -> str:
    return _query_server_msg(model, extra_args)["content"]


def test_server_spec_ngram_greedy_matches_baseline(tmp_path: Path) -> None:
    if not SERVER_PATH.exists():
        pytest.skip(f"{SERVER_PATH} not built")
    model = tiny_qwen35.write(tmp_path / "tiny-qwen35-srv.gguf", byte_vocab=True)
    base = _query_server(model, [])
    spec = _query_server(model, ["--spec-ngram", "--spec-draft", "4"])
    assert spec == base


def test_server_reasoning_budget_with_spec_matches_baseline(tmp_path: Path) -> None:
    if not SERVER_PATH.exists():
        pytest.skip(f"{SERVER_PATH} not built")
    model = tiny_qwen35.write(
        tmp_path / "tiny-qwen35-spec-budget.gguf",
        byte_vocab=True,
        layout="fused",
        mtp=True,
    )
    prompt = "t1t2t3t1t2t3"
    # budget=11 lands while MTP has unconsumed lookahead in spec_queue on this
    # tiny model; dropping lookahead must rewind state cleanly without wiping
    # consumed_ (the prompt).
    base = _query_server_msg(
        model,
        ["--reasoning-budget", "11"],
        prompt=prompt,
        max_tokens=25,
        no_thinking=False,
    )
    assert base.get("reasoning_content"), base
    assert base.get("content"), base
    spec_mtp = _query_server_msg(
        model,
        ["--reasoning-budget", "11", "--spec-mtp", "--spec-draft", "4"],
        prompt=prompt,
        max_tokens=25,
        no_thinking=False,
    )
    assert spec_mtp == base, f"mtp mismatch: {spec_mtp!r} != {base!r}"
    spec_ngram = _query_server_msg(
        model,
        ["--reasoning-budget", "11", "--spec-ngram", "--spec-draft", "4"],
        prompt=prompt,
        max_tokens=25,
        no_thinking=False,
    )
    assert spec_ngram == base, f"ngram mismatch: {spec_ngram!r} != {base!r}"
