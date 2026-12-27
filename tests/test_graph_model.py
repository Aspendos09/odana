"""TDD tests for ModelRecipe header extraction and GraphModel auto-execution.

Checks (docs/ARCHITECTURE.md 18.1):
  - odana_recipe_report (C API) and `odana MODEL --recipe --json` inspect GGUF
    headers without loading weights for known (qwen3), unseen standard (llama),
    unseen hybrid (custom_arch_2027), and unsupported (alien_arch) models.
  - ODANA_FORCE_GRAPH_MODEL=1 matches Qwen3 on CPU exact, FastCPU, and Vulkan
    (exact + fast) within tight tolerances.
  - An unseen "llama" GGUF (no key_length, no QK-norm, untied output.weight)
    runs automatically via GraphModel, matches an independent NumPy oracle,
    and achieves zero fallbacks / zero unsupported ops in --plan (rdna2).
  - An unseen "custom_arch_2027" GGUF combining NoPE, sliding window, shared
    K=V, post-attention norm, ReLU^2 FFN (layer 0), GeGLU + post-FFN norm +
    attention softcap (layer 1), and final logit softcap matches NumPy oracle.
  - An unseen "alien_arch" GGUF with an unrecognized weight tensor fails cleanly
    with a diagnostic error naming that tensor (never silently ignores it).
"""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
from pathlib import Path

import gguf
import numpy as np
import pytest
from gguf import GGMLQuantizationType as Q
from gguf import GGUFValueType

from tests import tiny_qwen3


def _add_dummy_vocab(w: gguf.GGUFWriter, vocab: int) -> None:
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


def _rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    ss = np.mean(x64 * x64, axis=-1, keepdims=True)
    return (x64 / np.sqrt(ss + float(eps))) * w.astype(np.float64)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    k = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(k * (x + 0.044715 * x * x * x)))


def _rope_neox(
    x: np.ndarray, positions: np.ndarray, dims: int, base: float
) -> np.ndarray:
    y = x.astype(np.float64).copy()
    half = dims // 2
    freqs = base ** (-np.arange(half, dtype=np.float64) * 2.0 / float(dims))
    ang = positions.astype(np.float64)[:, None] * freqs[None, :]
    c = np.cos(ang)[:, None, :]
    s = np.sin(ang)[:, None, :]
    a = y[..., :half].copy()
    b = y[..., half:dims].copy()
    y[..., :half] = a * c - b * s
    y[..., half:dims] = a * s + b * c
    return y


def _attention_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    heads: int,
    kv_heads: int,
    head_dim: int,
    window: int = 0,
    softcap: float = 0.0,
) -> np.ndarray:
    t = q.shape[0]
    group = heads // kv_heads
    scale = 1.0 / math.sqrt(float(head_dim))
    out = np.zeros((t, heads, head_dim), dtype=np.float64)
    for r in range(t):
        t_start = max(0, r - window + 1) if window > 0 else 0
        for h in range(heads):
            kh = h // group
            scores = (k[t_start : r + 1, kh, :] @ q[r, h, :]) * scale
            if softcap > 0.0:
                scores = softcap * np.tanh(scores / softcap)
            m = np.max(scores)
            e = np.exp(scores - m)
            p = e / np.sum(e)
            out[r, h, :] = p @ v[t_start : r + 1, kh, :]
    return out.reshape(t, heads * head_dim)


def _dequant_q4k(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    return gguf.dequantize(raw, Q.Q4_K).astype(np.float64).reshape(rows, cols)


def _write_unseen_llama(
    path: Path, seed: int = 1234
) -> tuple[Path, dict[str, np.ndarray]]:
    """Tiny unseen 'llama' GGUF: Q4_K weights, no key_length, no QK-norm, untied head."""
    rng = np.random.default_rng(seed)
    arch = "llama"
    dim, ffn, heads, kv_heads, hd, layers, vocab = 256, 512, 2, 1, 128, 2, 64
    eps = 1e-5
    rope_base = 500000.0
    sr = tiny_qwen3.SCALE_RANGE

    w = gguf.GGUFWriter(path, arch)
    w.add_key_value(f"{arch}.block_count", layers, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.context_length", 2048, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.embedding_length", dim, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.feed_forward_length", ffn, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count", heads, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count_kv", kv_heads, GGUFValueType.UINT32)
    # Intentionally omit llama.attention.key_length -> inferred as dim / heads = 128.
    w.add_key_value(f"{arch}.rope.freq_base", rope_base, GGUFValueType.FLOAT32)
    w.add_key_value(
        f"{arch}.attention.layer_norm_rms_epsilon", eps, GGUFValueType.FLOAT32
    )
    _add_dummy_vocab(w, vocab)

    fp: dict[str, np.ndarray] = {}

    def add_q4k(name: str, rows: int, cols: int) -> None:
        raw = tiny_qwen3.q4k(rng, rows, cols, sr)
        w.add_tensor(name, raw, raw_dtype=Q.Q4_K)
        fp[name] = _dequant_q4k(raw, rows, cols)

    def add_f32_1d(name: str, n: int) -> None:
        arr = tiny_qwen3.norm(rng, n)
        w.add_tensor(name, arr)
        fp[name] = arr.astype(np.float64)

    add_q4k("token_embd.weight", vocab, dim)
    add_f32_1d("output_norm.weight", dim)
    add_q4k("output.weight", vocab, dim)  # untied
    for i in range(layers):
        p = f"blk.{i}."
        add_f32_1d(p + "attn_norm.weight", dim)
        add_q4k(p + "attn_q.weight", heads * hd, dim)
        add_q4k(p + "attn_k.weight", kv_heads * hd, dim)
        add_q4k(p + "attn_v.weight", kv_heads * hd, dim)
        add_q4k(p + "attn_output.weight", dim, heads * hd)
        add_f32_1d(p + "ffn_norm.weight", dim)
        add_q4k(p + "ffn_gate.weight", ffn, dim)
        add_q4k(p + "ffn_up.weight", ffn, dim)
        add_q4k(p + "ffn_down.weight", dim, ffn)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    meta = {
        "dim": dim,
        "ffn": ffn,
        "heads": heads,
        "kv_heads": kv_heads,
        "hd": hd,
        "layers": layers,
        "eps": eps,
        "rope_base": rope_base,
    }
    return path, {"weights": fp, "meta": meta}


def _oracle_llama(data: dict, tokens: list[int]) -> np.ndarray:
    wt = data["weights"]
    m = data["meta"]
    pos = np.arange(len(tokens), dtype=np.int64)
    x = wt["token_embd.weight"][tokens].copy()
    for i in range(m["layers"]):
        p = f"blk.{i}."
        h = _rms_norm(x, wt[p + "attn_norm.weight"], m["eps"])
        q = (h @ wt[p + "attn_q.weight"].T).reshape(len(tokens), m["heads"], m["hd"])
        k = (h @ wt[p + "attn_k.weight"].T).reshape(len(tokens), m["kv_heads"], m["hd"])
        v = (h @ wt[p + "attn_v.weight"].T).reshape(len(tokens), m["kv_heads"], m["hd"])
        q = _rope_neox(q, pos, m["hd"], m["rope_base"])
        k = _rope_neox(k, pos, m["hd"], m["rope_base"])
        attn = _attention_np(q, k, v, m["heads"], m["kv_heads"], m["hd"])
        x = x + attn @ wt[p + "attn_output.weight"].T
        hf = _rms_norm(x, wt[p + "ffn_norm.weight"], m["eps"])
        g = hf @ wt[p + "ffn_gate.weight"].T
        u = hf @ wt[p + "ffn_up.weight"].T
        x = x + (_silu(g) * u) @ wt[p + "ffn_down.weight"].T
    x_last = _rms_norm(x[-1:], wt["output_norm.weight"], m["eps"])
    return (x_last @ wt["output.weight"].T).reshape(-1)


def _write_unseen_hybrid_custom(
    path: Path, seed: int = 5678
) -> tuple[Path, dict]:
    """Unseen hybrid 'custom_arch_2027':
    - Layer 0: NoPE, sliding window=3, shared K=V (no attn_v), post_attn_norm,
      ReLU^2 FFN (no ffn_gate).
    - Layer 1: NoPE, full causal, attn_logit_softcapping=12.0, GeGLU FFN
      (ffn.activation="geglu"), post_ffn_norm.
    - Model: final_logit_softcapping=15.0, tied embeddings.
    """
    rng = np.random.default_rng(seed)
    arch = "custom_arch_2027"
    dim, ffn, heads, kv_heads, hd, layers, vocab = 64, 128, 4, 2, 16, 2, 48
    eps = 1e-6
    attn_softcap = 12.0
    final_softcap = 15.0
    window_l0 = 3

    w = gguf.GGUFWriter(path, arch)
    w.add_key_value(f"{arch}.block_count", layers, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.context_length", 128, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.embedding_length", dim, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.feed_forward_length", ffn, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count", heads, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count_kv", kv_heads, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.key_length", hd, GGUFValueType.UINT32)
    w.add_key_value(
        f"{arch}.attention.layer_norm_rms_epsilon", eps, GGUFValueType.FLOAT32
    )
    w.add_key_value(
        f"{arch}.attention.sliding_window",
        [window_l0, 0],
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.UINT32,
    )
    w.add_key_value(f"{arch}.attn_logit_softcapping", attn_softcap, GGUFValueType.FLOAT32)
    w.add_key_value(
        f"{arch}.final_logit_softcapping", final_softcap, GGUFValueType.FLOAT32
    )
    w.add_key_value(f"{arch}.ffn.activation", "geglu", GGUFValueType.STRING)
    # Intentionally omit rope.freq_base -> NoPE.
    _add_dummy_vocab(w, vocab)

    fp: dict[str, np.ndarray] = {}

    def add_f32(name: str, shape: tuple[int, ...], scale: float = 0.08) -> None:
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        w.add_tensor(name, arr)
        fp[name] = arr.astype(np.float64)

    def add_norm(name: str, n: int) -> None:
        arr = tiny_qwen3.norm(rng, n)
        w.add_tensor(name, arr)
        fp[name] = arr.astype(np.float64)

    add_f32("token_embd.weight", (vocab, dim), 0.15)
    add_norm("output_norm.weight", dim)

    # Layer 0: shared K=V, post_attn_norm, ReLU^2 FFN (no ffn_gate).
    p0 = "blk.0."
    add_norm(p0 + "attn_norm.weight", dim)
    add_f32(p0 + "attn_q.weight", (heads * hd, dim))
    add_f32(p0 + "attn_k.weight", (kv_heads * hd, dim))
    add_f32(p0 + "attn_output.weight", (dim, heads * hd))
    add_norm(p0 + "post_attention_norm.weight", dim)
    add_norm(p0 + "ffn_norm.weight", dim)
    add_f32(p0 + "ffn_up.weight", (ffn, dim))
    add_f32(p0 + "ffn_down.weight", (dim, ffn))

    # Layer 1: full attn + softcap, GeGLU FFN, post_ffn_norm.
    p1 = "blk.1."
    add_norm(p1 + "attn_norm.weight", dim)
    add_f32(p1 + "attn_q.weight", (heads * hd, dim))
    add_f32(p1 + "attn_k.weight", (kv_heads * hd, dim))
    add_f32(p1 + "attn_v.weight", (kv_heads * hd, dim))
    add_f32(p1 + "attn_output.weight", (dim, heads * hd))
    add_norm(p1 + "ffn_norm.weight", dim)
    add_f32(p1 + "ffn_gate.weight", (ffn, dim))
    add_f32(p1 + "ffn_up.weight", (ffn, dim))
    add_f32(p1 + "ffn_down.weight", (dim, ffn))
    add_norm(p1 + "post_ffw_norm.weight", dim)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    meta = {
        "dim": dim,
        "ffn": ffn,
        "heads": heads,
        "kv_heads": kv_heads,
        "hd": hd,
        "eps": eps,
        "attn_softcap": attn_softcap,
        "final_softcap": final_softcap,
        "window_l0": window_l0,
    }
    return path, {"weights": fp, "meta": meta}


def _oracle_hybrid_custom(data: dict, tokens: list[int]) -> np.ndarray:
    wt = data["weights"]
    m = data["meta"]
    t = len(tokens)
    x = wt["token_embd.weight"][tokens].copy()

    # Layer 0
    p0 = "blk.0."
    h = _rms_norm(x, wt[p0 + "attn_norm.weight"], m["eps"])
    q = (h @ wt[p0 + "attn_q.weight"].T).reshape(t, m["heads"], m["hd"])
    k = (h @ wt[p0 + "attn_k.weight"].T).reshape(t, m["kv_heads"], m["hd"])
    attn = _attention_np(
        q, k, k, m["heads"], m["kv_heads"], m["hd"],
        window=m["window_l0"], softcap=m["attn_softcap"],
    )
    proj = attn @ wt[p0 + "attn_output.weight"].T
    x = x + _rms_norm(proj, wt[p0 + "post_attention_norm.weight"], m["eps"])
    hf = _rms_norm(x, wt[p0 + "ffn_norm.weight"], m["eps"])
    u = np.maximum(hf @ wt[p0 + "ffn_up.weight"].T, 0.0)
    x = x + (u * u) @ wt[p0 + "ffn_down.weight"].T

    # Layer 1
    p1 = "blk.1."
    h = _rms_norm(x, wt[p1 + "attn_norm.weight"], m["eps"])
    q = (h @ wt[p1 + "attn_q.weight"].T).reshape(t, m["heads"], m["hd"])
    k = (h @ wt[p1 + "attn_k.weight"].T).reshape(t, m["kv_heads"], m["hd"])
    v = (h @ wt[p1 + "attn_v.weight"].T).reshape(t, m["kv_heads"], m["hd"])
    attn = _attention_np(
        q, k, v, m["heads"], m["kv_heads"], m["hd"],
        window=0, softcap=m["attn_softcap"],
    )
    x = x + attn @ wt[p1 + "attn_output.weight"].T
    hf = _rms_norm(x, wt[p1 + "ffn_norm.weight"], m["eps"])
    g = _gelu_tanh(hf @ wt[p1 + "ffn_gate.weight"].T)
    u = hf @ wt[p1 + "ffn_up.weight"].T
    ffn_proj = (g * u) @ wt[p1 + "ffn_down.weight"].T
    x = x + _rms_norm(ffn_proj, wt[p1 + "post_ffw_norm.weight"], m["eps"])

    x_last = _rms_norm(x[-1:], wt["output_norm.weight"], m["eps"])
    logits = (x_last @ wt["token_embd.weight"].T).reshape(-1)
    cap = m["final_softcap"]
    return cap * np.tanh(logits / cap)


def _write_alien_arch(path: Path) -> Path:
    rng = np.random.default_rng(99)
    arch = "alien_arch"
    dim, ffn, heads, kv_heads, hd, vocab = 64, 128, 4, 2, 16, 32
    w = gguf.GGUFWriter(path, arch)
    w.add_key_value(f"{arch}.block_count", 1, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.context_length", 128, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.embedding_length", dim, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.feed_forward_length", ffn, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count", heads, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count_kv", kv_heads, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6, GGUFValueType.FLOAT32)
    _add_dummy_vocab(w, vocab)
    w.add_tensor("token_embd.weight", (rng.standard_normal((vocab, dim)) * 0.1).astype(np.float32))
    w.add_tensor("output_norm.weight", tiny_qwen3.norm(rng, dim))
    w.add_tensor("blk.0.attn_norm.weight", tiny_qwen3.norm(rng, dim))
    w.add_tensor("blk.0.attn_q.weight", (rng.standard_normal((heads * hd, dim)) * 0.1).astype(np.float32))
    w.add_tensor("blk.0.attn_k.weight", (rng.standard_normal((kv_heads * hd, dim)) * 0.1).astype(np.float32))
    w.add_tensor("blk.0.attn_v.weight", (rng.standard_normal((kv_heads * hd, dim)) * 0.1).astype(np.float32))
    w.add_tensor("blk.0.attn_output.weight", (rng.standard_normal((dim, heads * hd)) * 0.1).astype(np.float32))
    w.add_tensor("blk.0.hyper_warp.weight", (rng.standard_normal((dim, dim)) * 0.1).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


@pytest.fixture(scope="module")
def native_build(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("native_graph")
    try:
        return build.build_native(out)
    except build.ZigNotFoundError as error:
        pytest.skip(f"toolchain missing: {error}")


@pytest.fixture(scope="module")
def vk_build(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("vk_graph")
    try:
        return build.build_vulkan(out)
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")


def _load_lib(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.odana_recipe_report.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_recipe_report.restype = ctypes.c_double
    lib.odana_plan_report.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_double,
    ]
    lib.odana_plan_report.restype = ctypes.c_double
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_load.restype = ctypes.c_int32
    lib.odana_model_load_fast.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_fast.restype = ctypes.c_int32
    lib.odana_model_load_vulkan.argtypes = [ctypes.c_char_p]
    lib.odana_model_load_vulkan.restype = ctypes.c_int32
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_forward.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_logits.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_double]
    lib.odana_model_logits.restype = ctypes.c_double
    return lib


def _recipe_json(lib, model: Path) -> dict:
    need = int(lib.odana_recipe_report(str(model).encode(), 1, None, 0))
    assert need > 0
    buf = ctypes.create_string_buffer(need)
    got = int(lib.odana_recipe_report(str(model).encode(), 1, buf, need))
    assert got == need
    return json.loads(buf.raw[:need].decode("utf-8"))


def _plan_text(lib, model: Path, fast: int, ctx: int, profile: str) -> str:
    need = int(lib.odana_plan_report(str(model).encode(), fast, ctx, profile.encode(), None, 0))
    assert need > 0
    buf = ctypes.create_string_buffer(need)
    got = int(lib.odana_plan_report(str(model).encode(), fast, ctx, profile.encode(), buf, need))
    assert got == need
    return buf.raw[:need].decode("utf-8")


def _model_error(lib) -> str:
    need = int(lib.odana_model_error(None, 0))
    if need <= 0:
        return ""
    buf = ctypes.create_string_buffer(need)
    lib.odana_model_error(buf, need)
    return buf.raw[:need].decode("utf-8", errors="replace")


def _run_forward_logits(lib, tokens: list[int], first_pos: int = 0) -> tuple[int, np.ndarray]:
    arr = (ctypes.c_int32 * len(tokens))(*tokens)
    tok = int(lib.odana_model_forward(arr, len(tokens), first_pos))
    assert tok >= 0, f"forward failed: {_model_error(lib)}"
    vocab = int(lib.odana_model_logits(None, 0))
    out = np.zeros(vocab, dtype=np.float32)
    lib.odana_model_logits(out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), float(vocab))
    return tok, out


def test_recipe_report_known_and_unseen_arches(native_build, tmp_path):
    lib = _load_lib(native_build["lib"])
    q3 = tiny_qwen3.write(tmp_path / "q3.gguf")
    llama_path, _ = _write_unseen_llama(tmp_path / "llama.gguf")
    hybrid_path, _ = _write_unseen_hybrid_custom(tmp_path / "hybrid.gguf")
    alien_path = _write_alien_arch(tmp_path / "alien.gguf")

    r_q3 = _recipe_json(lib, q3)
    assert r_q3["arch"] == "qwen3"
    assert r_q3["supported"] is True
    assert r_q3["dispatch"] == "graph_model"
    assert r_q3["unrecognized_tensors"] == []
    assert r_q3["layer_specs"][0]["mixer"] == "attention"
    assert r_q3["layer_specs"][0]["qk_norm"] is True
    assert r_q3["layer_specs"][0]["ffn"] == "swiglu"
    assert r_q3["layer_specs"][0]["rope"] is True

    r_llama = _recipe_json(lib, llama_path)
    assert r_llama["arch"] == "llama"
    assert r_llama["supported"] is True
    assert r_llama["dispatch"] == "graph_model"
    assert r_llama["tied_output"] is False
    assert r_llama["layer_specs"][0]["qk_norm"] is False
    assert r_llama["unrecognized_tensors"] == []

    r_hyb = _recipe_json(lib, hybrid_path)
    assert r_hyb["arch"] == "custom_arch_2027"
    assert r_hyb["supported"] is True
    assert r_hyb["dispatch"] == "graph_model"
    assert r_hyb["layer_specs"][0]["rope"] is False
    assert r_hyb["layer_specs"][0]["has_v"] is False
    assert r_hyb["layer_specs"][0]["sliding_window"] == 3
    assert r_hyb["layer_specs"][0]["post_attn_norm"] is True
    assert r_hyb["layer_specs"][0]["ffn"] == "relu2"
    assert r_hyb["layer_specs"][1]["has_v"] is True
    assert r_hyb["layer_specs"][1]["sliding_window"] == 0
    assert r_hyb["layer_specs"][1]["ffn"] == "geglu"
    assert r_hyb["layer_specs"][1]["post_ffn_norm"] is True

    r_alien = _recipe_json(lib, alien_path)
    assert r_alien["arch"] == "alien_arch"
    assert r_alien["supported"] is False
    assert any("hyper_warp.weight" in t for t in r_alien["unrecognized_tensors"])

    proc = subprocess.run(
        [str(native_build["cli"]), str(llama_path), "--recipe", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["arch"] == "llama"


def test_graph_model_matches_qwen3_exactly(native_build, vk_build, tmp_path):
    q3 = tiny_qwen3.write(tmp_path / "q3_parity.gguf")
    tokens = [1, 5, 9, 13, 21]

    # Independent check across CPU exact, FastCPU (DP4A Q8_1), and Vulkan exact.
    lib_cpu = _load_lib(native_build["lib"])
    assert lib_cpu.odana_model_load(str(q3).encode()) == 0, _model_error(lib_cpu)
    tok_c, logits_c = _run_forward_logits(lib_cpu, tokens, 0)
    tok_c2, logits_c2 = _run_forward_logits(lib_cpu, [tok_c], len(tokens))

    assert lib_cpu.odana_model_load_fast(str(q3).encode()) == 0, _model_error(lib_cpu)
    tok_f, logits_f = _run_forward_logits(lib_cpu, tokens, 0)
    tok_f2, logits_f2 = _run_forward_logits(lib_cpu, [tok_f], len(tokens))
    assert tok_f == tok_c and tok_f2 == tok_c2
    assert float(np.max(np.abs(logits_f - logits_c))) < 1e-3 * (1.0 + float(np.max(np.abs(logits_c))))
    assert float(np.max(np.abs(logits_f2 - logits_c2))) < 1e-3 * (1.0 + float(np.max(np.abs(logits_c2))))

    lib_vk = _load_lib(vk_build["lib"])
    assert lib_vk.odana_model_load_vulkan(str(q3).encode()) == 0, _model_error(lib_vk)
    tok_v, logits_v = _run_forward_logits(lib_vk, tokens, 0)
    tok_v2, logits_v2 = _run_forward_logits(lib_vk, [tok_v], len(tokens))
    assert tok_v == tok_c and tok_v2 == tok_c2
    assert float(np.max(np.abs(logits_v - logits_c))) < 1e-5 * (1.0 + float(np.max(np.abs(logits_c))))
    assert float(np.max(np.abs(logits_v2 - logits_c2))) < 1e-5 * (1.0 + float(np.max(np.abs(logits_c2))))


def test_unseen_llama_matches_numpy_oracle_and_zero_plan_fallbacks(
    native_build, vk_build, tmp_path
):
    llama_path, data = _write_unseen_llama(tmp_path / "llama_oracle.gguf")
    tokens = [2, 7, 11, 3, 19]
    oracle = _oracle_llama(data, tokens)

    # CPU exact + FastCPU
    lib_cpu = _load_lib(native_build["lib"])
    assert lib_cpu.odana_model_load(str(llama_path).encode()) == 0, _model_error(lib_cpu)
    tok_c, logits_c = _run_forward_logits(lib_cpu, tokens, 0)
    assert tok_c == int(np.argmax(oracle))
    assert float(np.max(np.abs(logits_c - oracle))) < 1e-3

    assert lib_cpu.odana_model_load_fast(str(llama_path).encode()) == 0, _model_error(lib_cpu)
    tok_f, logits_f = _run_forward_logits(lib_cpu, tokens, 0)
    assert tok_f == int(np.argmax(oracle))
    assert float(np.max(np.abs(logits_f - oracle))) < 1e-3

    # Vulkan exact
    lib_vk = _load_lib(vk_build["lib"])
    assert lib_vk.odana_model_load_vulkan(str(llama_path).encode()) == 0, _model_error(lib_vk)
    tok_v, logits_v = _run_forward_logits(lib_vk, tokens, 0)
    assert tok_v == int(np.argmax(oracle))
    assert float(np.max(np.abs(logits_v - oracle))) < 1e-3

    # Dry-run --plan on rdna2 must show zero fallbacks and zero unsupported ops
    plan = _plan_text(lib_cpu, llama_path, 1, 2048, "rdna2")
    assert "arch=llama" in plan, plan
    assert "fallbacks=0 unsupported=0" in plan, plan


def test_unseen_hybrid_custom_arch_matches_numpy_oracle(native_build, vk_build, tmp_path):
    hybrid_path, data = _write_unseen_hybrid_custom(tmp_path / "hybrid_oracle.gguf")
    tokens = [1, 4, 8, 12, 16, 20]
    oracle = _oracle_hybrid_custom(data, tokens)

    lib_cpu = _load_lib(native_build["lib"])
    assert lib_cpu.odana_model_load(str(hybrid_path).encode()) == 0, _model_error(lib_cpu)
    tok_c, logits_c = _run_forward_logits(lib_cpu, tokens, 0)
    assert tok_c == int(np.argmax(oracle))
    assert float(np.max(np.abs(logits_c - oracle))) < 1e-3

    lib_vk = _load_lib(vk_build["lib"])
    assert lib_vk.odana_model_load_vulkan(str(hybrid_path).encode()) == 0, _model_error(lib_vk)
    tok_v, logits_v = _run_forward_logits(lib_vk, tokens, 0)
    assert tok_v == int(np.argmax(oracle))
    assert float(np.max(np.abs(logits_v - oracle))) < 1e-3


def test_unseen_alien_arch_returns_diagnostic_error(native_build, tmp_path):
    alien_path = _write_alien_arch(tmp_path / "alien_err.gguf")
    lib = _load_lib(native_build["lib"])
    assert lib.odana_model_load(str(alien_path).encode()) != 0
    err = _model_error(lib)
    assert "hyper_warp.weight" in err, err


def _write_q4_0_llama(
    path: Path, seed: int = 2027
) -> tuple[Path, dict[str, np.ndarray]]:
    """Tiny unseen 'llama' GGUF with Q4_0 linear weights (block size 32)."""
    rng = np.random.default_rng(seed)
    arch = "llama"
    dim, ffn, heads, kv_heads, hd, layers, vocab = 256, 512, 2, 1, 128, 2, 64
    eps = 1e-5
    rope_base = 500000.0

    w = gguf.GGUFWriter(path, arch)
    w.add_key_value(f"{arch}.block_count", layers, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.context_length", 2048, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.embedding_length", dim, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.feed_forward_length", ffn, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count", heads, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count_kv", kv_heads, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.rope.freq_base", rope_base, GGUFValueType.FLOAT32)
    w.add_key_value(
        f"{arch}.attention.layer_norm_rms_epsilon", eps, GGUFValueType.FLOAT32
    )
    _add_dummy_vocab(w, vocab)

    fp: dict[str, np.ndarray] = {}

    def add_q4_0(name: str, rows: int, cols: int) -> None:
        arr = (rng.standard_normal((rows, cols)) * 0.08).astype(np.float32)
        qbytes = gguf.quantize(arr, Q.Q4_0)
        w.add_tensor(name, qbytes, raw_dtype=Q.Q4_0)
        fp[name] = gguf.dequantize(qbytes, Q.Q4_0).astype(np.float64).reshape(rows, cols)

    def add_f32_1d(name: str, n: int) -> None:
        arr = tiny_qwen3.norm(rng, n)
        w.add_tensor(name, arr)
        fp[name] = arr.astype(np.float64)

    add_q4_0("token_embd.weight", vocab, dim)
    add_f32_1d("output_norm.weight", dim)
    add_q4_0("output.weight", vocab, dim)
    for i in range(layers):
        p = f"blk.{i}."
        add_f32_1d(p + "attn_norm.weight", dim)
        add_q4_0(p + "attn_q.weight", heads * hd, dim)
        add_q4_0(p + "attn_k.weight", kv_heads * hd, dim)
        add_q4_0(p + "attn_v.weight", kv_heads * hd, dim)
        add_q4_0(p + "attn_output.weight", dim, heads * hd)
        add_f32_1d(p + "ffn_norm.weight", dim)
        add_q4_0(p + "ffn_gate.weight", ffn, dim)
        add_q4_0(p + "ffn_up.weight", ffn, dim)
        add_q4_0(p + "ffn_down.weight", dim, ffn)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    meta = {
        "dim": dim,
        "ffn": ffn,
        "heads": heads,
        "kv_heads": kv_heads,
        "hd": hd,
        "layers": layers,
        "vocab": vocab,
        "eps": eps,
        "rope_base": rope_base,
    }
    return path, {"meta": meta, "weights": fp}


def test_graph_model_q4_0_matches_fp32_reference(
    native_build, vk_build, tmp_path, monkeypatch
):
    model_path, data = _write_q4_0_llama(tmp_path / "llama_q4_0.gguf")
    tokens = [2, 7, 11, 3, 19]
    oracle = _oracle_llama(data, tokens)

    # CPU exact + FastCPU
    lib_cpu = _load_lib(native_build["lib"])
    assert lib_cpu.odana_model_load(str(model_path).encode()) == 0, _model_error(lib_cpu)
    tok_c, logits_c = _run_forward_logits(lib_cpu, tokens, 0)
    assert tok_c == int(np.argmax(oracle))
    assert float(np.max(np.abs(logits_c - oracle))) < 1e-3 * (
        1.0 + float(np.max(np.abs(oracle)))
    )

    assert lib_cpu.odana_model_load_fast(str(model_path).encode()) == 0, _model_error(lib_cpu)
    tok_f, logits_f = _run_forward_logits(lib_cpu, tokens, 0)
    assert tok_f == int(np.argmax(oracle))
    assert float(np.max(np.abs(logits_f - oracle))) < 1e-3 * (
        1.0 + float(np.max(np.abs(oracle)))
    )

    # Vulkan exact + fast (Lavapipe)
    lib_vk = _load_lib(vk_build["lib"])
    monkeypatch.setenv("ODANA_VK_FAST", "0")
    assert lib_vk.odana_model_load_vulkan(str(model_path).encode()) == 0, _model_error(lib_vk)
    tok_v, logits_v = _run_forward_logits(lib_vk, tokens, 0)
    assert tok_v == int(np.argmax(oracle))
    assert float(np.max(np.abs(logits_v - oracle))) < 1e-3 * (
        1.0 + float(np.max(np.abs(oracle)))
    )

    monkeypatch.setenv("ODANA_VK_FAST", "1")
    assert lib_vk.odana_model_load_vulkan(str(model_path).encode()) == 0, _model_error(lib_vk)
    tok_vf, logits_vf = _run_forward_logits(lib_vk, tokens, 0)
    assert tok_vf == int(np.argmax(oracle))
    assert float(np.max(np.abs(logits_vf - oracle))) < 5e-2 * (
        1.0 + float(np.max(np.abs(oracle)))
    )

    # Dry-run --plan on rdna2 must show zero fallbacks and zero unsupported ops
    plan = _plan_text(lib_vk, model_path, 1, 2048, "rdna2")
    assert "fallbacks=0 unsupported=0" in plan, plan


def _write_gqa_llama(
    path: Path, heads: int, kv_heads: int, seed: int = 3030
) -> Path:
    """Synthetic GQA llama GGUF with configurable heads/kv_heads (head_dim=128)."""
    rng = np.random.default_rng(seed)
    arch = "llama"
    hd = 128
    dim = heads * hd
    ffn = 256
    layers, vocab = 1, 32
    eps = 1e-5
    rope_base = 10000.0

    w = gguf.GGUFWriter(path, arch)
    w.add_key_value(f"{arch}.block_count", layers, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.context_length", 2048, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.embedding_length", dim, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.feed_forward_length", ffn, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count", heads, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.head_count_kv", kv_heads, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.key_length", hd, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.attention.value_length", hd, GGUFValueType.UINT32)
    w.add_key_value(f"{arch}.rope.freq_base", rope_base, GGUFValueType.FLOAT32)
    w.add_key_value(
        f"{arch}.attention.layer_norm_rms_epsilon", eps, GGUFValueType.FLOAT32
    )
    _add_dummy_vocab(w, vocab)

    def add_w(name: str, rows: int, cols: int) -> None:
        arr = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
        qbytes = gguf.quantize(arr, Q.Q8_0)
        w.add_tensor(name, qbytes, raw_dtype=Q.Q8_0)

    def add_f32_1d(name: str, n: int) -> None:
        w.add_tensor(name, tiny_qwen3.norm(rng, n))

    add_w("token_embd.weight", vocab, dim)
    add_f32_1d("output_norm.weight", dim)
    add_w("output.weight", vocab, dim)
    p = "blk.0."
    add_f32_1d(p + "attn_norm.weight", dim)
    add_w(p + "attn_q.weight", heads * hd, dim)
    add_w(p + "attn_k.weight", kv_heads * hd, dim)
    add_w(p + "attn_v.weight", kv_heads * hd, dim)
    add_w(p + "attn_output.weight", dim, heads * hd)
    add_f32_1d(p + "ffn_norm.weight", dim)
    add_w(p + "ffn_gate.weight", ffn, dim)
    add_w(p + "ffn_up.weight", ffn, dim)
    add_w(p + "ffn_down.weight", dim, ffn)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


@pytest.mark.parametrize("heads,kv_heads", [(6, 2), (6, 1)], ids=["g3", "g6"])
def test_vulkan_attention_non_divisor_groups_zero_fallback(
    native_build, vk_build, tmp_path, monkeypatch, heads, kv_heads
):
    """Non-power-of-two GQA groups (3=Dory2, 6=Bonsai 27B) hit FA/dec with 0 fallbacks."""
    from tools import onboard

    model_path = _write_gqa_llama(
        tmp_path / f"gqa_h{heads}_kv{kv_heads}.gguf", heads, kv_heads
    )
    lib_cpu = _load_lib(native_build["lib"])
    plan = _plan_text(lib_cpu, model_path, 1, 2048, "rdna2")
    assert "fallbacks=0 unsupported=0" in plan, plan
    assert "attention_fa" in plan, plan
    assert "attention_dec" in plan, plan

    # Reference CPU exact
    tokens = [1, 5, 9, 13, 21]
    assert lib_cpu.odana_model_load(str(model_path).encode()) == 0, _model_error(lib_cpu)
    tok_c1, logits_c1 = _run_forward_logits(lib_cpu, tokens, 0)
    tok_c2, logits_c2 = _run_forward_logits(lib_cpu, [tok_c1], len(tokens))

    # Vulkan --fast (prompt hits attention_fa_f16, decode hits attention_dec_f16)
    lib_vk = _load_lib(vk_build["lib"])
    monkeypatch.setenv("ODANA_VK_FAST", "1")
    monkeypatch.setenv("ODANA_VK_FORCE_FP16", "1")
    assert lib_vk.odana_model_load_vulkan(str(model_path).encode()) == 0, _model_error(lib_vk)
    tok_v1, logits_v1 = _run_forward_logits(lib_vk, tokens, 0)
    tok_v2, logits_v2 = _run_forward_logits(lib_vk, [tok_v1], len(tokens))

    ref1_scale = 1.0 + float(np.max(np.abs(logits_c1)))
    ref2_scale = 1.0 + float(np.max(np.abs(logits_c2)))
    assert float(np.max(np.abs(logits_v1 - logits_c1))) < 5e-2 * ref1_scale
    assert onboard.compute_kl_from_logits(logits_c1, logits_v1) < 0.01
    assert tok_v1 == tok_c1
    assert float(np.max(np.abs(logits_v2 - logits_c2))) < 5e-2 * ref2_scale
    assert onboard.compute_kl_from_logits(logits_c2, logits_v2) < 0.01
    assert tok_v2 == tok_c2
