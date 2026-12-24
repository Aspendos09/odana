"""Tiny synthetic Gemma 4 GGUF writers and independent float64 NumPy oracles.

Covers:
  - gemma4 LLM (hybrid SWA + global attention, dual RoPE, Q/K/unweighted-V
    RMSNorm, optional K=V, shared_kv_layers, attention & final logit softcapping,
    GeGLU FFN, optional PLE, optional layer_output_scale, bidirectional
    ForwardEmbeddings).
  - gemma4v Vision (patch linear + EmbedBlend + ClampLinear + Q/K/unweighted-V
    RMSNorm + 2D NEOX RoPE + FullAttention + GeGLU + merge x merge average pool
    + soft_emb_norm + input_projection).
  - gemma4a Audio Conformer (2-layer 3x3 stride-2 pad-1 Conv2D subsampling +
    Conformer blocks with 0.5x GeGLU FFN1, MHSA, causal depthwise Conv1D, 0.5x
    GeGLU FFN2, block RMSNorm + audio projector).
"""

from __future__ import annotations

import io
import math
import wave
from pathlib import Path

import numpy as np
from gguf import GGUFValueType, GGUFWriter


def _add_dummy_vocab(w: GGUFWriter, vocab: int) -> None:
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


def _rms_norm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    ss = np.mean(x64 * x64, axis=-1, keepdims=True)
    y = x64 / np.sqrt(ss + float(eps))
    if w is not None:
        y = y * w.astype(np.float64)
    return y


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    k = math.sqrt(2.0 / math.pi)
    return 0.5 * x64 * (1.0 + np.tanh(k * (x64 + 0.044715 * x64 * x64 * x64)))


def _silu(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return x64 / (1.0 + np.exp(-x64))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return 1.0 / (1.0 + np.exp(-x64))


def _rope_1d(x: np.ndarray, positions: np.ndarray, rope_dims: int, base: float) -> np.ndarray:
    # x: [T, H, D]
    y = x.astype(np.float64).copy()
    half = rope_dims // 2
    freqs = base ** (-np.arange(half, dtype=np.float64) * 2.0 / float(rope_dims))
    ang = positions.astype(np.float64)[:, None] * freqs[None, :]
    c = np.cos(ang)[:, None, :]
    s = np.sin(ang)[:, None, :]
    a = y[..., :half].copy()
    b = y[..., half:rope_dims].copy()
    y[..., :half] = a * c - b * s
    y[..., half:rope_dims] = a * s + b * c
    return y


def _softmax(scores: np.ndarray) -> np.ndarray:
    m = np.max(scores, axis=-1, keepdims=True)
    e = np.exp(scores - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _rand_mat(rng: np.random.Generator, rows: int, cols: int, scale: float = 0.08) -> np.ndarray:
    return (rng.standard_normal((rows, cols)) * scale).astype(np.float32)


def _rand_norm(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.uniform(0.85, 1.15, size=n).astype(np.float32)


# ---------------------------------------------------------------------------
# Gemma 4 LLM
# ---------------------------------------------------------------------------


def make_gemma4_llm(
    path: Path,
    seed: int = 1234,
    *,
    dim: int = 64,
    ffn: int = 128,
    heads: int = 2,
    kv_heads: int = 1,
    head_dim_swa: int = 32,
    head_dim_global: int = 64,
    sliding_window: int = 3,
    layers: int = 4,
    shared_kv_layers: int = 2,
    ple_dim: int = 32,
    vocab: int = 64,
    ctx: int = 64,
    attn_softcap: float = 5.0,
    final_softcap: float = 10.0,
    use_kv_eq_v: bool = False,
    output_scale: float = 0.9,
) -> dict:
    rng = np.random.default_rng(seed)
    eps = 1e-6
    swa_pattern = [True, False, True, False][:layers]
    if layers > len(swa_pattern):
        swa_pattern = [((i + 1) % 2 == 1) for i in range(layers)]
    rope_base_g = 1000000.0
    rope_base_s = 10000.0
    first_shared = layers - shared_kv_layers if 0 < shared_kv_layers < layers else layers

    t: dict[str, np.ndarray] = {}
    t["token_embd.weight"] = _rand_mat(rng, vocab, dim, 0.15)
    t["output_norm.weight"] = _rand_norm(rng, dim)
    t["output.weight"] = _rand_mat(rng, vocab, dim, 0.15)

    if ple_dim > 0:
        t["per_layer_token_embd.weight"] = _rand_mat(rng, vocab, layers * ple_dim, 0.1)
        t["per_layer_model_proj.weight"] = _rand_mat(rng, layers * ple_dim, dim, 0.1)
        t["per_layer_proj_norm.weight"] = _rand_norm(rng, ple_dim)

    last_swa, last_glob = -1, -1
    kv_sources: list[int] = []
    for i in range(layers):
        is_swa = swa_pattern[i]
        shared = i >= first_shared
        if shared:
            src = last_swa if is_swa else last_glob
            if src < 0:
                shared = False
        if not shared:
            src = i
            if is_swa:
                last_swa = i
            else:
                last_glob = i
        kv_sources.append(src)
        d = head_dim_swa if is_swa else head_dim_global
        p = f"blk.{i}."
        t[p + "attn_norm.weight"] = _rand_norm(rng, dim)
        t[p + "attn_q.weight"] = _rand_mat(rng, heads * d, dim, 0.08)
        t[p + "attn_q_norm.weight"] = _rand_norm(rng, d)
        if not shared:
            t[p + "attn_k.weight"] = _rand_mat(rng, kv_heads * d, dim, 0.08)
            if not use_kv_eq_v:
                t[p + "attn_v.weight"] = _rand_mat(rng, kv_heads * d, dim, 0.08)
            t[p + "attn_k_norm.weight"] = _rand_norm(rng, d)
        t[p + "attn_output.weight"] = _rand_mat(rng, dim, heads * d, 0.08)
        t[p + "post_attention_norm.weight"] = _rand_norm(rng, dim)
        t[p + "ffn_norm.weight"] = _rand_norm(rng, dim)
        t[p + "ffn_gate.weight"] = _rand_mat(rng, ffn, dim, 0.08)
        t[p + "ffn_up.weight"] = _rand_mat(rng, ffn, dim, 0.08)
        t[p + "ffn_down.weight"] = _rand_mat(rng, dim, ffn, 0.08)
        t[p + "post_ffw_norm.weight"] = _rand_norm(rng, dim)
        if ple_dim > 0:
            t[p + "inp_gate.weight"] = _rand_mat(rng, ple_dim, dim, 0.08)
            t[p + "proj.weight"] = _rand_mat(rng, dim, ple_dim, 0.08)
            t[p + "post_norm.weight"] = _rand_norm(rng, dim)
        t[p + "layer_output_scale.weight"] = np.array([output_scale], dtype=np.float32)

    w = GGUFWriter(path, "gemma4")
    w.add_key_value("gemma4.block_count", layers, GGUFValueType.UINT32)
    w.add_key_value("gemma4.context_length", ctx, GGUFValueType.UINT32)
    w.add_key_value("gemma4.embedding_length", dim, GGUFValueType.UINT32)
    w.add_key_value("gemma4.feed_forward_length", ffn, GGUFValueType.UINT32)
    w.add_key_value("gemma4.attention.head_count", heads, GGUFValueType.UINT32)
    w.add_key_value("gemma4.attention.head_count_kv", kv_heads, GGUFValueType.UINT32)
    w.add_key_value("gemma4.attention.key_length", head_dim_global, GGUFValueType.UINT32)
    w.add_key_value("gemma4.attention.key_length_swa", head_dim_swa, GGUFValueType.UINT32)
    w.add_key_value("gemma4.attention.sliding_window", sliding_window, GGUFValueType.UINT32)
    w.add_array("gemma4.attention.sliding_window_pattern", swa_pattern)
    w.add_key_value("gemma4.attention.shared_kv_layers", shared_kv_layers, GGUFValueType.UINT32)
    w.add_key_value("gemma4.attention.layer_norm_rms_epsilon", eps, GGUFValueType.FLOAT32)
    w.add_key_value("gemma4.attention.scale", 1.0, GGUFValueType.FLOAT32)
    w.add_key_value("gemma4.rope.freq_base", rope_base_g, GGUFValueType.FLOAT32)
    w.add_key_value("gemma4.rope.freq_base_swa", rope_base_s, GGUFValueType.FLOAT32)
    w.add_key_value("gemma4.rope.dimension_count", head_dim_global, GGUFValueType.UINT32)
    w.add_key_value("gemma4.rope.dimension_count_swa", head_dim_swa, GGUFValueType.UINT32)
    w.add_key_value("gemma4.attn_logit_softcapping", attn_softcap, GGUFValueType.FLOAT32)
    w.add_key_value("gemma4.final_logit_softcapping", final_softcap, GGUFValueType.FLOAT32)
    w.add_key_value("gemma4.embedding_length_per_layer_input", ple_dim, GGUFValueType.UINT32)
    _add_dummy_vocab(w, vocab)
    for name, arr in t.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    return {
        "tensors": t,
        "dim": dim,
        "ffn": ffn,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim_swa": head_dim_swa,
        "head_dim_global": head_dim_global,
        "sliding_window": sliding_window,
        "swa_pattern": swa_pattern,
        "kv_sources": kv_sources,
        "ple_dim": ple_dim,
        "vocab": vocab,
        "eps": eps,
        "rope_base_g": rope_base_g,
        "rope_base_s": rope_base_s,
        "attn_softcap": attn_softcap,
        "final_softcap": final_softcap,
        "use_kv_eq_v": use_kv_eq_v,
        "output_scale": output_scale,
    }


def oracle_gemma4_llm(
    spec: dict,
    tokens: list[int] | None = None,
    embeddings: np.ndarray | None = None,
    bidirectional: bool = False,
) -> np.ndarray:
    t = spec["tensors"]
    dim = spec["dim"]
    heads = spec["heads"]
    kv_heads = spec["kv_heads"]
    group = heads // kv_heads
    eps = spec["eps"]
    ple_dim = spec["ple_dim"]
    layers = len(spec["swa_pattern"])
    emb_scale = math.sqrt(float(dim))

    if tokens is not None:
        x = t["token_embd.weight"][tokens].astype(np.float64) * emb_scale
        has_tok = True
    else:
        assert embeddings is not None
        x = embeddings.astype(np.float64).copy()
        has_tok = False
    n = x.shape[0]
    pos = np.arange(n, dtype=np.int64)

    ple_all = None
    if ple_dim > 0:
        proj = (x @ t["per_layer_model_proj.weight"].astype(np.float64).T) / emb_scale
        proj = proj.reshape(n * layers, ple_dim)
        proj = _rms_norm(proj, t["per_layer_proj_norm.weight"], eps).reshape(n, layers * ple_dim)
        if has_tok:
            tok_p = t["per_layer_token_embd.weight"][tokens].astype(np.float64) * math.sqrt(float(ple_dim))
            ple_all = (tok_p + proj) / math.sqrt(2.0)
        else:
            ple_all = proj / math.sqrt(2.0)

    kv_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(layers):
        p = f"blk.{i}."
        is_swa = spec["swa_pattern"][i]
        d = spec["head_dim_swa"] if is_swa else spec["head_dim_global"]
        base = spec["rope_base_s"] if is_swa else spec["rope_base_g"]
        src = spec["kv_sources"][i]

        h = _rms_norm(x, t[p + "attn_norm.weight"], eps)
        q = (h @ t[p + "attn_q.weight"].astype(np.float64).T).reshape(n, heads, d)
        q = _rope_1d(_rms_norm(q, t[p + "attn_q_norm.weight"], eps), pos, d, base)
        if src == i:
            k_raw = h @ t[p + "attn_k.weight"].astype(np.float64).T
            v_raw = (
                k_raw
                if spec["use_kv_eq_v"]
                else h @ t[p + "attn_v.weight"].astype(np.float64).T
            )
            k = _rope_1d(
                _rms_norm(k_raw.reshape(n, kv_heads, d), t[p + "attn_k_norm.weight"], eps),
                pos,
                d,
                base,
            )
            v = _rms_norm(v_raw.reshape(n, kv_heads, d), None, eps)
            kv_cache[i] = (k, v)
        else:
            k, v = kv_cache[src]

        attn = np.zeros((n, heads, d), dtype=np.float64)
        win = spec["sliding_window"] if is_swa else 0
        sc = spec["attn_softcap"]
        for r in range(n):
            t0 = max(0, r - win + 1) if win > 0 else 0
            t1 = r
            if bidirectional:
                t0 = 0
                t1 = n - 1
            for h_idx in range(heads):
                g = h_idx // group
                scores = q[r, h_idx] @ k[t0 : t1 + 1, g].T
                if sc > 0.0:
                    scores = sc * np.tanh(scores / sc)
                probs = _softmax(scores)
                attn[r, h_idx] = probs @ v[t0 : t1 + 1, g]
        attn_proj = attn.reshape(n, heads * d) @ t[p + "attn_output.weight"].astype(np.float64).T
        x = x + _rms_norm(attn_proj, t[p + "post_attention_norm.weight"], eps)

        h = _rms_norm(x, t[p + "ffn_norm.weight"], eps)
        g = _gelu_tanh(h @ t[p + "ffn_gate.weight"].astype(np.float64).T)
        u = h @ t[p + "ffn_up.weight"].astype(np.float64).T
        ffn_out = (g * u) @ t[p + "ffn_down.weight"].astype(np.float64).T
        x = x + _rms_norm(ffn_out, t[p + "post_ffw_norm.weight"], eps)

        if ple_all is not None:
            pg = _gelu_tanh(x @ t[p + "inp_gate.weight"].astype(np.float64).T)
            pg = pg * ple_all[:, i * ple_dim : (i + 1) * ple_dim]
            pp = _rms_norm(pg @ t[p + "proj.weight"].astype(np.float64).T, t[p + "post_norm.weight"], eps)
            x = x + pp

        x = x * float(t[p + "layer_output_scale.weight"][0])

    last = _rms_norm(x[-1], t["output_norm.weight"], eps)
    logits = last @ t["output.weight"].astype(np.float64).T
    if spec["final_softcap"] > 0.0:
        fc = spec["final_softcap"]
        logits = fc * np.tanh(logits / fc)
    return logits


# ---------------------------------------------------------------------------
# Gemma 4 Vision
# ---------------------------------------------------------------------------


def make_gemma4_vision(
    path: Path,
    seed: int = 4321,
    *,
    hidden: int = 64,
    ffn: int = 128,
    heads: int = 2,
    blocks: int = 2,
    patch: int = 4,
    merge: int = 2,
    side: int = 4,
    projection: int = 64,
) -> dict:
    rng = np.random.default_rng(seed)
    eps = 1e-6
    rope_base = 100.0
    patch_vals = 3 * patch * patch
    t: dict[str, np.ndarray] = {}
    t["v.patch_embd.weight"] = _rand_mat(rng, hidden, patch_vals, 0.08)
    t["v.patch_embd.bias"] = (rng.standard_normal(hidden) * 0.02).astype(np.float32)
    t["v.position_embd.weight"] = _rand_mat(rng, side * side, hidden, 0.05)
    t["mm.soft_emb_norm.weight"] = _rand_norm(rng, hidden)
    t["mm.input_projection.weight"] = _rand_mat(rng, projection, hidden, 0.08)

    d = hidden // heads
    for i in range(blocks):
        p = f"v.blk.{i}."
        t[p + "attn_norm.weight"] = _rand_norm(rng, hidden)
        t[p + "attn_q.weight"] = _rand_mat(rng, hidden, hidden, 0.08)
        t[p + "attn_k.weight"] = _rand_mat(rng, hidden, hidden, 0.08)
        t[p + "attn_v.weight"] = _rand_mat(rng, hidden, hidden, 0.08)
        t[p + "attn_q_norm.weight"] = _rand_norm(rng, d)
        t[p + "attn_k_norm.weight"] = _rand_norm(rng, d)
        t[p + "attn_out.weight"] = _rand_mat(rng, hidden, hidden, 0.08)
        t[p + "post_attention_norm.weight"] = _rand_norm(rng, hidden)
        t[p + "ffn_norm.weight"] = _rand_norm(rng, hidden)
        t[p + "ffn_gate.weight"] = _rand_mat(rng, ffn, hidden, 0.08)
        t[p + "ffn_up.weight"] = _rand_mat(rng, ffn, hidden, 0.08)
        t[p + "ffn_down.weight"] = _rand_mat(rng, hidden, ffn, 0.08)
        t[p + "post_ffw_norm.weight"] = _rand_norm(rng, hidden)
        # Exercise ClampLinear input/output clamping.
        t[p + "attn_q.input_min"] = np.array([-0.6], dtype=np.float32)
        t[p + "attn_q.input_max"] = np.array([0.6], dtype=np.float32)
        t[p + "attn_q.output_min"] = np.array([-0.8], dtype=np.float32)
        t[p + "attn_q.output_max"] = np.array([0.8], dtype=np.float32)

    w = GGUFWriter(path, "clip")
    w.add_key_value("clip.projector_type", "gemma4v", GGUFValueType.STRING)
    w.add_key_value("clip.vision.embedding_length", hidden, GGUFValueType.UINT32)
    w.add_key_value("clip.vision.feed_forward_length", ffn, GGUFValueType.UINT32)
    w.add_key_value("clip.vision.block_count", blocks, GGUFValueType.UINT32)
    w.add_key_value("clip.vision.attention.head_count", heads, GGUFValueType.UINT32)
    w.add_key_value("clip.vision.patch_size", patch, GGUFValueType.UINT32)
    w.add_key_value("clip.vision.spatial_merge_size", merge, GGUFValueType.UINT32)
    w.add_key_value("clip.vision.projection_dim", projection, GGUFValueType.UINT32)
    w.add_key_value("clip.vision.attention.layer_norm_epsilon", eps, GGUFValueType.FLOAT32)
    w.add_key_value("clip.vision.rope.freq_base", rope_base, GGUFValueType.FLOAT32)
    w.add_array("clip.vision.image_mean", [0.0, 0.0, 0.0])
    w.add_array("clip.vision.image_std", [1.0, 1.0, 1.0])
    for name, arr in t.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {
        "tensors": t,
        "hidden": hidden,
        "ffn": ffn,
        "heads": heads,
        "blocks": blocks,
        "patch": patch,
        "merge": merge,
        "side": side,
        "projection": projection,
        "eps": eps,
        "rope_base": rope_base,
    }


def oracle_gemma4_vision(spec: dict, patches: np.ndarray, gh: int, gw: int) -> np.ndarray:
    t = spec["tensors"]
    hidden, heads, m, side = spec["hidden"], spec["heads"], spec["merge"], spec["side"]
    eps = spec["eps"]
    d = hidden // heads
    half, qtr = d // 2, d // 4
    n = gh * gw

    rows, cols, pos_idx = [], [], []
    for by in range(gh // m):
        for bx in range(gw // m):
            for dy in range(m):
                for dx in range(m):
                    py, px = by * m + dy, bx * m + dx
                    rows.append(py)
                    cols.append(px)
                    sy = py * (side - 1) // (gh - 1) if gh > 1 else 0
                    sx = px * (side - 1) // (gw - 1) if gw > 1 else 0
                    pos_idx.append(sy * side + sx)
    rows_a = np.array(rows, dtype=np.float64)
    cols_a = np.array(cols, dtype=np.float64)
    freqs = spec["rope_base"] ** (-np.arange(qtr, dtype=np.float64) * 2.0 / float(half))
    ay = rows_a[:, None] * freqs[None, :]
    ax = cols_a[:, None] * freqs[None, :]
    cos = np.concatenate([np.cos(ay), np.cos(ax)], axis=-1)[:, None, :]
    sin = np.concatenate([np.sin(ay), np.sin(ax)], axis=-1)[:, None, :]

    def apply_2d_rope(v: np.ndarray) -> np.ndarray:
        out = v.copy()
        a, b = out[..., :half].copy(), out[..., half:].copy()
        out[..., :half] = a * cos - b * sin
        out[..., half:] = a * sin + b * cos
        return out

    x = (
        patches.astype(np.float64) @ t["v.patch_embd.weight"].astype(np.float64).T
        + t["v.patch_embd.bias"].astype(np.float64)
        + t["v.position_embd.weight"][pos_idx].astype(np.float64)
    )

    for i in range(spec["blocks"]):
        p = f"v.blk.{i}."
        h = _rms_norm(x, t[p + "attn_norm.weight"], eps)
        hq = np.clip(h, float(t[p + "attn_q.input_min"][0]), float(t[p + "attn_q.input_max"][0]))
        q = hq @ t[p + "attn_q.weight"].astype(np.float64).T
        q = np.clip(q, float(t[p + "attn_q.output_min"][0]), float(t[p + "attn_q.output_max"][0]))
        k = h @ t[p + "attn_k.weight"].astype(np.float64).T
        v = h @ t[p + "attn_v.weight"].astype(np.float64).T
        q = apply_2d_rope(_rms_norm(q.reshape(n, heads, d), t[p + "attn_q_norm.weight"], eps))
        k = apply_2d_rope(_rms_norm(k.reshape(n, heads, d), t[p + "attn_k_norm.weight"], eps))
        v = _rms_norm(v.reshape(n, heads, d), None, eps)
        attn = np.zeros((n, heads, d), dtype=np.float64)
        for h_idx in range(heads):
            scores = q[:, h_idx] @ k[:, h_idx].T
            attn[:, h_idx] = _softmax(scores) @ v[:, h_idx]
        ao = attn.reshape(n, hidden) @ t[p + "attn_out.weight"].astype(np.float64).T
        x = x + _rms_norm(ao, t[p + "post_attention_norm.weight"], eps)

        h = _rms_norm(x, t[p + "ffn_norm.weight"], eps)
        g = _gelu_tanh(h @ t[p + "ffn_gate.weight"].astype(np.float64).T)
        u = h @ t[p + "ffn_up.weight"].astype(np.float64).T
        fo = (g * u) @ t[p + "ffn_down.weight"].astype(np.float64).T
        x = x + _rms_norm(fo, t[p + "post_ffw_norm.weight"], eps)

    pooled = x.reshape(n // (m * m), m * m, hidden).mean(axis=1)
    pooled = _rms_norm(pooled, t["mm.soft_emb_norm.weight"], eps)
    return pooled @ t["mm.input_projection.weight"].astype(np.float64).T


# ---------------------------------------------------------------------------
# Gemma 4 Audio Conformer
# ---------------------------------------------------------------------------


def make_gemma4_audio(
    path: Path,
    seed: int = 8765,
    *,
    hidden: int = 64,
    ffn: int = 128,
    heads: int = 2,
    blocks: int = 2,
    mel_bins: int = 128,
    sub_channels: int = 4,
    conv_kernel: int = 5,
    projection: int = 64,
) -> dict:
    rng = np.random.default_rng(seed)
    eps = 1e-6
    rope_base = 10000.0
    f_sub = ((mel_bins + 1) // 2 + 1) // 2
    sub_flat = f_sub * sub_channels
    d = hidden // heads
    t: dict[str, np.ndarray] = {}
    t["a.sub.conv0.weight"] = (rng.standard_normal((sub_channels, 1, 3, 3)) * 0.1).astype(np.float32)
    t["a.sub.conv0.bias"] = (rng.standard_normal(sub_channels) * 0.02).astype(np.float32)
    t["a.sub.norm0.weight"] = _rand_norm(rng, sub_channels)
    t["a.sub.conv1.weight"] = (rng.standard_normal((sub_channels, sub_channels, 3, 3)) * 0.1).astype(np.float32)
    t["a.sub.conv1.bias"] = (rng.standard_normal(sub_channels) * 0.02).astype(np.float32)
    t["a.sub.norm1.weight"] = _rand_norm(rng, sub_channels)
    t["a.sub.out.weight"] = _rand_mat(rng, hidden, sub_flat, 0.08)
    t["a.sub.out.bias"] = (rng.standard_normal(hidden) * 0.02).astype(np.float32)
    t["a.sub.norm.weight"] = _rand_norm(rng, hidden)
    t["a.post_norm.weight"] = _rand_norm(rng, hidden)
    t["mm.a.proj.weight"] = _rand_mat(rng, projection, hidden, 0.08)
    t["mm.a.proj.bias"] = (rng.standard_normal(projection) * 0.02).astype(np.float32)

    for i in range(blocks):
        p = f"a.blk.{i}."
        for tag in ("ffn1", "ffn2"):
            t[p + f"{tag}_norm.weight"] = _rand_norm(rng, hidden)
            t[p + f"{tag}_gate.weight"] = _rand_mat(rng, ffn, hidden, 0.08)
            t[p + f"{tag}_up.weight"] = _rand_mat(rng, ffn, hidden, 0.08)
            t[p + f"{tag}_down.weight"] = _rand_mat(rng, hidden, ffn, 0.08)
            t[p + f"{tag}_post_norm.weight"] = _rand_norm(rng, hidden)
        t[p + "attn_norm.weight"] = _rand_norm(rng, hidden)
        t[p + "attn_q.weight"] = _rand_mat(rng, hidden, hidden, 0.08)
        t[p + "attn_k.weight"] = _rand_mat(rng, hidden, hidden, 0.08)
        t[p + "attn_v.weight"] = _rand_mat(rng, hidden, hidden, 0.08)
        t[p + "attn_q_norm.weight"] = _rand_norm(rng, d)
        t[p + "attn_k_norm.weight"] = _rand_norm(rng, d)
        t[p + "attn_out.weight"] = _rand_mat(rng, hidden, hidden, 0.08)
        t[p + "attn_post_norm.weight"] = _rand_norm(rng, hidden)
        t[p + "conv_norm.weight"] = _rand_norm(rng, hidden)
        t[p + "conv_pw1.weight"] = _rand_mat(rng, hidden * 2, hidden, 0.08)
        t[p + "conv_dw.weight"] = _rand_mat(rng, hidden, conv_kernel, 0.15)
        t[p + "conv_dw_norm.weight"] = _rand_norm(rng, hidden)
        t[p + "conv_pw2.weight"] = _rand_mat(rng, hidden, hidden, 0.08)
        t[p + "conv_post_norm.weight"] = _rand_norm(rng, hidden)
        t[p + "norm.weight"] = _rand_norm(rng, hidden)

    w = GGUFWriter(path, "clip")
    w.add_key_value("clip.projector_type", "gemma4a", GGUFValueType.STRING)
    w.add_key_value("clip.audio.embedding_length", hidden, GGUFValueType.UINT32)
    w.add_key_value("clip.audio.feed_forward_length", ffn, GGUFValueType.UINT32)
    w.add_key_value("clip.audio.block_count", blocks, GGUFValueType.UINT32)
    w.add_key_value("clip.audio.attention.head_count", heads, GGUFValueType.UINT32)
    w.add_key_value("clip.audio.num_mel_bins", mel_bins, GGUFValueType.UINT32)
    w.add_key_value("clip.audio.subsampling_conv_channels", sub_channels, GGUFValueType.UINT32)
    w.add_key_value("clip.audio.conv_kernel_size", conv_kernel, GGUFValueType.UINT32)
    w.add_key_value("clip.audio.projection_dim", projection, GGUFValueType.UINT32)
    w.add_key_value("clip.audio.attention.layer_norm_epsilon", eps, GGUFValueType.FLOAT32)
    w.add_key_value("clip.audio.rope.freq_base", rope_base, GGUFValueType.FLOAT32)
    for name, arr in t.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {
        "tensors": t,
        "hidden": hidden,
        "ffn": ffn,
        "heads": heads,
        "blocks": blocks,
        "mel_bins": mel_bins,
        "sub_channels": sub_channels,
        "conv_kernel": conv_kernel,
        "projection": projection,
        "eps": eps,
        "rope_base": rope_base,
    }


def _conv2d_s2p1(x: np.ndarray, w: np.ndarray, b: np.ndarray, norm_w: np.ndarray, eps: float) -> np.ndarray:
    # x: [H, W, Cin], w: [Cout, Cin, 3, 3]
    h_in, w_in, c_in = x.shape
    c_out = w.shape[0]
    h_out, w_out = (h_in + 1) // 2, (w_in + 1) // 2
    padded = np.pad(x.astype(np.float64), ((1, 1), (1, 1), (0, 0)))
    out = np.zeros((h_out, w_out, c_out), dtype=np.float64)
    w64 = w.astype(np.float64)
    for oy in range(h_out):
        for ox in range(w_out):
            patch = padded[oy * 2 : oy * 2 + 3, ox * 2 : ox * 2 + 3, :]  # [3, 3, Cin]
            patch_chw = np.transpose(patch, (2, 0, 1))
            out[oy, ox] = np.tensordot(w64, patch_chw, axes=([1, 2, 3], [0, 1, 2])) + b.astype(np.float64)
    out = _rms_norm(out, norm_w, eps)
    return _gelu_tanh(out)


def oracle_gemma4_audio(spec: dict, mel: np.ndarray) -> np.ndarray:
    t = spec["tensors"]
    hidden, heads, eps = spec["hidden"], spec["heads"], spec["eps"]
    d = hidden // heads
    k = spec["conv_kernel"]
    c0 = _conv2d_s2p1(
        mel[:, :, None], t["a.sub.conv0.weight"], t["a.sub.conv0.bias"], t["a.sub.norm0.weight"], eps
    )
    c1 = _conv2d_s2p1(
        c0, t["a.sub.conv1.weight"], t["a.sub.conv1.bias"], t["a.sub.norm1.weight"], eps
    )
    t_sub = c1.shape[0]
    flat = c1.reshape(t_sub, -1)
    x = flat @ t["a.sub.out.weight"].astype(np.float64).T + t["a.sub.out.bias"].astype(np.float64)
    x = _rms_norm(x, t["a.sub.norm.weight"], eps)
    pos = np.arange(t_sub, dtype=np.int64)

    for i in range(spec["blocks"]):
        p = f"a.blk.{i}."
        # FFN1
        h = _rms_norm(x, t[p + "ffn1_norm.weight"], eps)
        g = _gelu_tanh(h @ t[p + "ffn1_gate.weight"].astype(np.float64).T)
        u = h @ t[p + "ffn1_up.weight"].astype(np.float64).T
        x = x + 0.5 * _rms_norm((g * u) @ t[p + "ffn1_down.weight"].astype(np.float64).T, t[p + "ffn1_post_norm.weight"], eps)
        # MHSA
        h = _rms_norm(x, t[p + "attn_norm.weight"], eps)
        q = _rope_1d(_rms_norm((h @ t[p + "attn_q.weight"].astype(np.float64).T).reshape(t_sub, heads, d), t[p + "attn_q_norm.weight"], eps), pos, d, spec["rope_base"])
        kk = _rope_1d(_rms_norm((h @ t[p + "attn_k.weight"].astype(np.float64).T).reshape(t_sub, heads, d), t[p + "attn_k_norm.weight"], eps), pos, d, spec["rope_base"])
        vv = _rms_norm((h @ t[p + "attn_v.weight"].astype(np.float64).T).reshape(t_sub, heads, d), None, eps)
        attn = np.zeros((t_sub, heads, d), dtype=np.float64)
        for h_idx in range(heads):
            attn[:, h_idx] = _softmax(q[:, h_idx] @ kk[:, h_idx].T) @ vv[:, h_idx]
        x = x + _rms_norm(attn.reshape(t_sub, hidden) @ t[p + "attn_out.weight"].astype(np.float64).T, t[p + "attn_post_norm.weight"], eps)
        # Conv1D module
        h = _rms_norm(x, t[p + "conv_norm.weight"], eps)
        pw = h @ t[p + "conv_pw1.weight"].astype(np.float64).T
        act = pw[:, :hidden] * _sigmoid(pw[:, hidden:])
        dw_w = t[p + "conv_dw.weight"].astype(np.float64)
        dw = np.zeros_like(act)
        for ti in range(t_sub):
            for j in range(k):
                src_t = ti - (k - 1 - j)
                if src_t >= 0:
                    dw[ti] += act[src_t] * dw_w[:, j]
        dw = _silu(_rms_norm(dw, t[p + "conv_dw_norm.weight"], eps))
        x = x + _rms_norm(dw @ t[p + "conv_pw2.weight"].astype(np.float64).T, t[p + "conv_post_norm.weight"], eps)
        # FFN2
        h = _rms_norm(x, t[p + "ffn2_norm.weight"], eps)
        g = _gelu_tanh(h @ t[p + "ffn2_gate.weight"].astype(np.float64).T)
        u = h @ t[p + "ffn2_up.weight"].astype(np.float64).T
        x = x + 0.5 * _rms_norm((g * u) @ t[p + "ffn2_down.weight"].astype(np.float64).T, t[p + "ffn2_post_norm.weight"], eps)
        x = _rms_norm(x, t[p + "norm.weight"], eps)

    x = _rms_norm(x, t["a.post_norm.weight"], eps)
    return x @ t["mm.a.proj.weight"].astype(np.float64).T + t["mm.a.proj.bias"].astype(np.float64)


def make_sine_wav(duration_s: float = 0.25, freq_hz: float = 440.0, sr: int = 16000) -> bytes:
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    pcm = np.clip(np.sin(2.0 * math.pi * freq_hz * t) * 0.5, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()
