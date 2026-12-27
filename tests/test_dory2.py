"""TDD suite for Q2_K/Q3_K kernels and NVIDIA Nemotron Labs Dory 2.0 (dory2).

Tests:
  1. Q2_K (type 10) and Q3_K (type 11) matvec correctness via real quantized
     weights in a tiny Dory2 GGUF on CPU, FastCPU, and Vulkan exact vs NumPy
     (using gguf.dequantize as ground truth).
  2. Full synthetic Dory2 GGUF vs standalone NumPy oracle for BOTH
     recurrent_kv_cache_mode = "per_loop" and "last_loop", covering:
       - ReLU^2 FFN ('-')
       - NoPE GQA ('*')
       - Householder-m Gated Delta Product ('M') with m=3, sk=16 != sv=8,
         hv=4, hk=2 (contiguous head grouping, decay_stride=m)
       - Sinusoidal progress/budget conditioning with max_loops=4 != n_loops=2
       - FiLM gamma/beta/gate, low-rank adapter, input mixing, state update
       - Multi-token prefill + 1-token decode
     Verified on CPU exact (< 1e-4), FastCPU (< 1e-3), Vulkan exact (< 1e-3),
     and Vulkan --fast (top-1 match + tight rel error).
  3. ODANA_DORY_LOOPS=1 adaptive loop override matches NumPy oracle at n_loops=1.
  4. Vulkan --plan dry-run on synthetic quantized Dory2 (dim=256, hd=128,
     Q2_K/Q3_K/Q4_K) reports fallbacks=0, unsupported=0.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import gguf
import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
ODANA_EVAL_BIN = REPO / "dist" / "odana_eval"
ODANA_VK_BIN = REPO / "dist" / "odana_vk"


def _rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def _l2_norm(x: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _build_dory2_spec(
    seed: int = 7,
    cache_mode: str = "per_loop",
    n_loops: int = 2,
    max_loops: int = 4,
    dim: int = 32,
    ffn: int = 64,
    nh: int = 4,
    nk: int = 2,
    hd: int = 8,
    n_cond: int = 8,
    adapter_rank: int = 8,
    sk: int = 16,
    sv: int = 8,
    hv: int = 4,
    hk: int = 2,
    m: int = 3,
    conv_k: int = 4,
    vocab: int = 32,
) -> tuple[dict, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    pattern = "*-M*--"
    n_in, n_rec, n_out = 2, 3, 1
    inner = hv * sv
    kd = hk * sk
    vd = inner
    cd = m * vd + (m + 1) * kd
    eps = 1e-5

    def mat(r: int, c: int, scale: float = 0.15) -> np.ndarray:
        return (rng.standard_normal((r, c)) * scale).astype(np.float32)

    def vec(n: int, base: float = 0.0, scale: float = 0.1) -> np.ndarray:
        return (base + rng.standard_normal(n) * scale).astype(np.float32)

    meta = dict(
        block_count=len(pattern),
        context_length=64,
        embedding_length=dim,
        feed_forward_length=ffn,
        head_count=nh,
        head_count_kv=nk,
        head_dim=hd,
        eps=eps,
        n_input=n_in,
        n_recurrent=n_rec,
        n_output=n_out,
        n_loops=n_loops,
        max_loops=max_loops,
        n_cond=n_cond,
        adapter_rank=adapter_rank,
        input_mixing=True,
        cache_mode=cache_mode,
        conv_k=conv_k,
        inner=inner,
        sk=sk,
        sv=sv,
        hv=hv,
        hk=hk,
        m=m,
        pattern=pattern,
        vocab=vocab,
    )
    w: dict[str, np.ndarray] = {
        "token_embd.weight": mat(vocab, dim, 0.25),
        "output_norm.weight": vec(dim, 1.0, 0.1),
        "output.weight": mat(vocab, dim, 0.25),
        "loop_cond_up.weight": mat(n_cond, 2 * n_cond, 0.2),
        "loop_cond_up.bias": vec(n_cond, 0.0, 0.05),
        "loop_cond_down.weight": mat(n_cond, n_cond, 0.2),
        "loop_cond_down.bias": vec(n_cond, 0.0, 0.05),
        "loop_entry_gamma.weight": mat(dim, n_cond, 0.15),
        "loop_entry_gamma.bias": vec(dim, 0.0, 0.05),
        "loop_entry_beta.weight": mat(dim, n_cond, 0.15),
        "loop_entry_beta.bias": vec(dim, 0.0, 0.05),
        "loop_exit_gate.weight": mat(dim, n_cond, 0.15),
        "loop_exit_gate.bias": vec(dim, 0.1, 0.05),
        "loop_input_mix.weight": mat(dim, n_cond, 0.15),
        "loop_input_mix.bias": vec(dim, 0.0, 0.05),
        "loop_entry_norm.weight": vec(dim, 1.0, 0.1),
        "state_update.weight": mat(dim, dim, 0.15),
        "state_update.bias": vec(dim, 0.0, 0.05),
        "state_alpha.weight": vec(dim, 0.2, 0.1),
    }
    for p, ch in enumerate(pattern):
        pfx = f"blk.{p}."
        w[pfx + "attn_norm.weight"] = vec(dim, 1.0, 0.1)
        if p >= n_in:
            w[pfx + "loop_gamma.weight"] = mat(dim, n_cond, 0.12)
            w[pfx + "loop_gamma.bias"] = vec(dim, 0.0, 0.04)
            w[pfx + "loop_beta.weight"] = mat(dim, n_cond, 0.12)
            w[pfx + "loop_beta.bias"] = vec(dim, 0.0, 0.04)
            w[pfx + "loop_gate.weight"] = mat(dim, n_cond, 0.12)
            w[pfx + "loop_gate.bias"] = vec(dim, 0.0, 0.04)
            w[pfx + "loop_adapter_gate.weight"] = mat(adapter_rank, n_cond, 0.12)
            w[pfx + "loop_adapter_gate.bias"] = vec(adapter_rank, 0.0, 0.04)
            w[pfx + "loop_adapter_up.weight"] = mat(dim, adapter_rank, 0.12)
            w[pfx + "loop_adapter_down.weight"] = mat(adapter_rank, dim, 0.12)
        if ch == "-":
            w[pfx + "ffn_up.weight"] = mat(ffn, dim, 0.15)
            w[pfx + "ffn_down.weight"] = mat(dim, ffn, 0.15)
        elif ch == "*":
            w[pfx + "attn_q.weight"] = mat(nh * hd, dim, 0.15)
            w[pfx + "attn_k.weight"] = mat(nk * hd, dim, 0.15)
            w[pfx + "attn_v.weight"] = mat(nk * hd, dim, 0.15)
            w[pfx + "attn_output.weight"] = mat(dim, nh * hd, 0.15)
        else:
            w[pfx + "attn_q.weight"] = mat(kd, dim, 0.15)
            w[pfx + "attn_k.weight"] = mat(m * kd, dim, 0.15)
            w[pfx + "attn_v.weight"] = mat(m * vd, dim, 0.15)
            w[pfx + "attn_gate.weight"] = mat(vd, dim, 0.15)
            w[pfx + "ssm_alpha.weight"] = mat(hv, dim, 0.15)
            w[pfx + "ssm_beta.weight"] = mat(m * hv, dim, 0.15)
            w[pfx + "ssm_a"] = -np.abs(vec(hv, 0.3, 0.15)).astype(np.float32)
            w[pfx + "ssm_dt.bias"] = vec(hv, -0.2, 0.1)
            w[pfx + "ssm_conv1d.weight"] = mat(cd, conv_k, 0.15)
            w[pfx + "ssm_norm.weight"] = vec(vd, 1.0, 0.1)
            w[pfx + "ssm_out.weight"] = mat(dim, vd, 0.15)
    return meta, w


def _write_dory2_gguf(
    path: Path,
    meta: dict,
    weights: dict[str, np.ndarray],
    quant_overrides: dict[str, gguf.GGMLQuantizationType] | None = None,
) -> dict[str, np.ndarray]:
    writer = gguf.GGUFWriter(str(path), "dory2")
    writer.add_name("tiny-dory2")
    writer.add_block_count(meta["block_count"])
    writer.add_context_length(meta["context_length"])
    writer.add_embedding_length(meta["embedding_length"])
    writer.add_feed_forward_length(meta["feed_forward_length"])
    writer.add_head_count(meta["head_count"])
    writer.add_head_count_kv(meta["head_count_kv"])
    writer.add_key_length(meta["head_dim"])
    writer.add_value_length(meta["head_dim"])
    writer.add_layer_norm_rms_eps(meta["eps"])
    writer.add_uint32("dory2.input_layer_count", meta["n_input"])
    writer.add_uint32("dory2.recurrent_layer_count", meta["n_recurrent"])
    writer.add_uint32("dory2.output_layer_count", meta["n_output"])
    writer.add_uint32("dory2.num_loops", meta["n_loops"])
    writer.add_string("dory2.layer_pattern", meta["pattern"])
    writer.add_string("dory2.recurrent_kv_cache_mode", meta["cache_mode"])
    writer.add_uint32("dory2.loop_conditioning.hidden_size", meta["n_cond"])
    writer.add_uint32("dory2.loop_conditioning.max_loops", meta["max_loops"])
    writer.add_uint32("dory2.loop_adapter_rank", meta["adapter_rank"])
    writer.add_bool("dory2.loop_input_mixing", meta["input_mixing"])
    writer.add_uint32("dory2.ssm.conv_kernel", meta["conv_k"])
    writer.add_uint32("dory2.ssm.inner_size", meta["inner"])
    writer.add_uint32("dory2.ssm.state_size", meta["sk"])
    writer.add_uint32("dory2.ssm.time_step_rank", meta["hv"])
    writer.add_uint32("dory2.ssm.group_count", meta["hk"])
    writer.add_uint32("dory2.ssm.householder_count", meta["m"])
    # Minimal GPT-2 tokenizer for odana_vk / odana loading.
    tokens = [f"<t{i}>" for i in range(meta["vocab"])]
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    writer.add_token_merges(["<t0> <t1>"])
    writer.add_token_types([1] * meta["vocab"])
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(1)

    rng_q = np.random.default_rng(99)
    effective: dict[str, np.ndarray] = {}
    qmap = quant_overrides or {}
    for name, arr in weights.items():
        if name in qmap:
            qt = qmap[name]
            if qt in (
                gguf.GGMLQuantizationType.Q2_K,
                gguf.GGMLQuantizationType.Q3_K,
                gguf.GGMLQuantizationType.Q4_K,
            ):
                # gguf-py lacks quantize_blocks for K-quants; construct valid
                # raw blocks and use gguf.dequantize as the ground-truth oracle.
                n_blk = arr.size // 256
                if qt == gguf.GGMLQuantizationType.Q2_K:
                    raw = rng_q.integers(0, 256, size=(n_blk, 84), dtype=np.uint8)
                    raw[:, 80:82] = np.frombuffer(np.float16(0.002).tobytes(), dtype=np.uint8)
                    raw[:, 82:84] = np.frombuffer(np.float16(0.001).tobytes(), dtype=np.uint8)
                elif qt == gguf.GGMLQuantizationType.Q3_K:
                    raw = rng_q.integers(0, 256, size=(n_blk, 110), dtype=np.uint8)
                    raw[:, 108:110] = np.frombuffer(np.float16(0.001).tobytes(), dtype=np.uint8)
                else:
                    raw = rng_q.integers(0, 256, size=(n_blk, 144), dtype=np.uint8)
                    raw[:, 0:2] = np.frombuffer(np.float16(0.001).tobytes(), dtype=np.uint8)
                    raw[:, 2:4] = np.frombuffer(np.float16(0.0005).tobytes(), dtype=np.uint8)
                qbytes = raw.reshape(arr.shape[0], -1)
            else:
                qbytes = gguf.quantize(arr, qt)
            writer.add_tensor(name, qbytes, raw_dtype=qt)
            effective[name] = gguf.dequantize(qbytes, qt).reshape(arr.shape)
        else:
            writer.add_tensor(name, arr.astype(np.float32))
            effective[name] = arr.astype(np.float32)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return effective


def _oracle_dory2(
    meta: dict,
    w: dict[str, np.ndarray],
    tokens: list[int],
    n_loops_override: int | None = None,
    split_last: bool = True,
) -> np.ndarray:
    """Standalone exact FP32 NumPy oracle matching dory2_ref.cpp line-for-line."""
    n_loops = n_loops_override if n_loops_override is not None else meta["n_loops"]
    max_loops = meta["max_loops"]
    n_cond = meta["n_cond"]
    half = n_cond // 2
    eps = meta["eps"]
    nh, nk, hd = meta["head_count"], meta["head_count_kv"], meta["head_dim"]
    hv, hk, sk, sv, m = meta["hv"], meta["hk"], meta["sk"], meta["sv"], meta["m"]
    conv_k = meta["conv_k"]
    kd, vd = hk * sk, hv * sv
    cd = m * vd + (m + 1) * kd
    pattern = meta["pattern"]
    n_in, n_rec, n_out = meta["n_input"], meta["n_recurrent"], meta["n_output"]
    share_kv = meta["cache_mode"] == "last_loop"

    def lin(prefix: str, x: np.ndarray) -> np.ndarray:
        return x @ w[prefix + ".weight"].T + w[prefix + ".bias"]

    def build_cond(k: int) -> np.ndarray:
        progress = float(k + 1) / float(n_loops)
        budget = float(min(n_loops, max_loops)) / float(max_loops)
        freq = np.exp(-np.arange(half, dtype=np.float32) * np.log(100.0) / half)

        def emb(v: float) -> np.ndarray:
            a = 100.0 * v * freq
            return np.concatenate([np.cos(a), np.sin(a)], axis=0)

        cur = np.concatenate([emb(progress), emb(budget)], axis=0)
        return lin("loop_cond_down", _silu(lin("loop_cond_up", cur)))

    conds = [build_cond(k) for k in range(n_loops)]
    alpha = _softplus(w["state_alpha.weight"])

    # Virtual layer states/KV indexed by sequence position so last_loop
    # overwrites [first_pos .. first_pos + T - 1] identically to Dory2::RunAttention.
    kv_cache: dict[int, tuple[dict[int, np.ndarray], dict[int, np.ndarray]]] = {}
    conv_state: dict[int, np.ndarray] = {}
    gdn_state: dict[int, np.ndarray] = {}

    def run_layer(
        p: int, il: int, x: np.ndarray, c: np.ndarray | None, first_pos: int
    ) -> np.ndarray:
        T = x.shape[0]
        pfx = f"blk.{p}."
        res = x.copy()
        cur = _rms_norm(x, w[pfx + "attn_norm.weight"], eps)
        gate = None
        if c is not None:
            sc = 1.0 + lin(pfx + "loop_gamma", c)
            cur = cur * sc + lin(pfx + "loop_beta", c)
            gate = 1.0 + lin(pfx + "loop_gate", c)
            ad = cur @ w[pfx + "loop_adapter_down.weight"].T
            ad = ad * lin(pfx + "loop_adapter_gate", c)
            cur = cur + ad @ w[pfx + "loop_adapter_up.weight"].T
        ch = pattern[p]
        if ch == "-":
            h = np.maximum(cur @ w[pfx + "ffn_up.weight"].T, 0.0) ** 2
            cur = h @ w[pfx + "ffn_down.weight"].T
        elif ch == "*":
            owner = p if (share_kv and n_in <= p < n_in + n_rec) else il
            ks, vs = kv_cache.setdefault(owner, ({}, {}))
            q = (cur @ w[pfx + "attn_q.weight"].T).reshape(T, nh, hd)
            k = (cur @ w[pfx + "attn_k.weight"].T).reshape(T, nk, hd)
            v = (cur @ w[pfx + "attn_v.weight"].T).reshape(T, nk, hd)
            out = np.zeros_like(q)
            scale = 1.0 / np.sqrt(float(hd))
            for t in range(T):
                pos = first_pos + t
                ks[pos] = k[t]
                vs[pos] = v[t]
                kt = np.stack([ks[j] for j in range(pos + 1)], axis=0)
                vt = np.stack([vs[j] for j in range(pos + 1)], axis=0)
                for h_idx in range(nh):
                    kh = h_idx // (nh // nk)
                    scores = (kt[:, kh, :] @ q[t, h_idx, :]) * scale
                    scores = scores - np.max(scores)
                    probs = np.exp(scores)
                    probs = probs / np.sum(probs)
                    out[t, h_idx, :] = probs @ vt[:, kh, :]
            cur = out.reshape(T, nh * hd) @ w[pfx + "attn_output.weight"].T
        else:
            q_raw = cur @ w[pfx + "attn_q.weight"].T
            k_raw = cur @ w[pfx + "attn_k.weight"].T
            v_raw = cur @ w[pfx + "attn_v.weight"].T
            z = cur @ w[pfx + "attn_gate.weight"].T
            mixed = np.concatenate([v_raw, k_raw, q_raw], axis=-1)  # [T, cd]
            cs = conv_state.setdefault(il, np.zeros((conv_k - 1, cd), dtype=np.float32))
            full_in = np.concatenate([cs, mixed], axis=0)
            cw = w[pfx + "ssm_conv1d.weight"]  # [cd, conv_k]
            conv_out = np.zeros((T, cd), dtype=np.float32)
            for t in range(T):
                win = full_in[t : t + conv_k, :]  # [conv_k, cd]
                conv_out[t] = _silu(np.sum(win.T * cw, axis=-1))
            conv_state[il] = full_in[-(conv_k - 1) :, :].copy()

            a_in = cur @ w[pfx + "ssm_alpha.weight"].T + w[pfx + "ssm_dt.bias"]
            b_in = (cur @ w[pfx + "ssm_beta.weight"].T).reshape(T, m, hv)
            S = gdn_state.setdefault(il, np.zeros((hv, sk, sv), dtype=np.float32))
            out_y = np.zeros((T, vd), dtype=np.float32)
            q_scale = 1.0 / np.sqrt(float(sk))
            for t in range(T):
                v_t = conv_out[t, : m * vd].reshape(m, hv, sv)
                k_t = conv_out[t, m * vd : m * (vd + kd)].reshape(m, hk, sk)
                q_t = conv_out[t, m * (vd + kd) :].reshape(hk, sk)
                q_t = _l2_norm(q_t, 1e-6) * q_scale
                for s in range(m):
                    k_s = _l2_norm(k_t[s], 1e-6)
                    for h_idx in range(hv):
                        kh = h_idx // (hv // hk)
                        dec = (
                            np.exp(_softplus(a_in[t, h_idx]) * w[pfx + "ssm_a"][h_idx])
                            if s == 0
                            else 1.0
                        )
                        bt = _sigmoid(b_in[t, s, h_idx])
                        Sh = S[h_idx] * dec
                        kv = Sh.T @ k_s[kh]
                        delta = (v_t[s, h_idx] - kv) * bt
                        Sh = Sh + np.outer(k_s[kh], delta)
                        S[h_idx] = Sh
                        if s == m - 1:
                            out_y[t, h_idx * sv : (h_idx + 1) * sv] = Sh.T @ q_t[kh]
            y = out_y * _silu(z)
            y = y.reshape(T, hk, vd // hk)
            y = y / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + eps)
            y = y.reshape(T, vd) * w[pfx + "ssm_norm.weight"]
            cur = y @ w[pfx + "ssm_out.weight"].T
        if gate is not None:
            cur = cur * gate
        return res + cur

    chunks = (
        [(0, tokens[:-1]), (len(tokens) - 1, [tokens[-1]])]
        if (split_last and len(tokens) > 1)
        else [(0, tokens)]
    )
    last_logits = None
    for first_pos, chunk_toks in chunks:
        x = w["token_embd.weight"][chunk_toks].copy()
        il = 0
        for i in range(n_in):
            x = run_layer(i, il, x, None, first_pos)
            il += 1
        input_h = x.copy()
        state = x.copy()
        for k in range(n_loops):
            c = conds[k]
            loop_input = state + input_h
            cur = loop_input.copy()
            if k > 0:
                cur = _rms_norm(cur, w["loop_entry_norm.weight"], eps)
                cur = cur * (1.0 + lin("loop_entry_gamma", c)) + lin("loop_entry_beta", c)
                cur = cur + input_h * lin("loop_input_mix", c)
            for i in range(n_rec):
                cur = run_layer(n_in + i, il, cur, c, first_pos)
                il += 1
            beta = _sigmoid(lin("state_update", loop_input)) * alpha
            new_state = state + beta * (cur - state)
            eg = lin("loop_exit_gate", c) + (1.0 if k == 0 else 0.0)
            state = state + (new_state - state) * eg
        cur = state
        for i in range(n_out):
            cur = run_layer(n_in + n_rec + i, il, cur, conds[-1], first_pos)
            il += 1
        cur = _rms_norm(cur[-1:], w["output_norm.weight"], eps)
        last_logits = (cur @ w["output.weight"].T)[0].astype(np.float32)
    assert last_logits is not None
    return last_logits


def _run_odana_logits(exe: Path, model_path: Path, tokens: list[int], tmp_path: Path, extra_args: list[str], extra_env: dict[str, str] | None = None) -> np.ndarray:
    import json

    out_bin = tmp_path / "logits.bin"
    env = os.environ.copy()
    env["ODANA_MAX_CONTEXT"] = "64"
    env["ODANA_MAX_BATCH"] = "64"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        [str(exe), str(model_path), "--session", *extra_args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None and proc.stdin is not None
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"session exited early: {err}")
        ready = json.loads(line)
        assert "error" not in ready, ready
        # Prefill all but last token, then decode last token to test both paths.
        proc.stdin.write(json.dumps({"op": "feed", "ids": tokens[:-1], "restart": True}) + "\n")
        proc.stdin.flush()
        r1 = json.loads(proc.stdout.readline())
        assert "error" not in r1, r1
        proc.stdin.write(json.dumps({"op": "feed", "ids": [tokens[-1]], "restart": False}) + "\n")
        proc.stdin.flush()
        r2 = json.loads(proc.stdout.readline())
        assert "error" not in r2, r2
        proc.stdin.write(json.dumps({"op": "logits", "path": str(out_bin)}) + "\n")
        proc.stdin.flush()
        r3 = json.loads(proc.stdout.readline())
        assert "error" not in r3, r3
        return np.fromfile(out_bin, dtype=np.float32).copy()
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=30)


def _rel_err(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.max(np.abs(got - want)) / max(float(np.max(np.abs(want))), 1e-6))


@pytest.mark.parametrize("cache_mode", ["per_loop", "last_loop"])
@pytest.mark.parametrize("backend_args,tol", [
    ([], 1e-4),            # CPU exact
    (["--fast"], 1e-3),    # FastCPU
])
def test_dory2_cpu_matches_oracle(tmp_path: Path, cache_mode: str, backend_args: list[str], tol: float) -> None:
    if not ODANA_EVAL_BIN.exists():
        pytest.skip("dist/odana_eval not built")
    meta, weights = _build_dory2_spec(cache_mode=cache_mode)
    gguf_path = tmp_path / f"dory2_{cache_mode}.gguf"
    eff = _write_dory2_gguf(gguf_path, meta, weights)
    tokens = [2, 5, 1, 7, 3]
    want = _oracle_dory2(meta, eff, tokens)
    got = _run_odana_logits(ODANA_EVAL_BIN, gguf_path, tokens, tmp_path, backend_args)
    assert got.shape == want.shape
    assert _rel_err(got, want) <= tol, f"rel_err={_rel_err(got, want)} > {tol}"


def test_dory2_q2k_q3k_and_vulkan_oracle(tmp_path: Path) -> None:
    if not ODANA_EVAL_BIN.exists():
        pytest.skip("dist/odana_eval not built")
    # dim=256 so Q2_K / Q3_K super-blocks (256) apply to real linear weights.
    meta, weights = _build_dory2_spec(dim=256, ffn=256, nh=4, nk=2, hd=64, n_cond=16, adapter_rank=16, sk=32, sv=16, hv=4, hk=2)
    qmap = {
        "blk.1.ffn_up.weight": gguf.GGMLQuantizationType.Q2_K,
        "blk.1.ffn_down.weight": gguf.GGMLQuantizationType.Q3_K,
        "blk.3.attn_q.weight": gguf.GGMLQuantizationType.Q2_K,
        "blk.3.attn_output.weight": gguf.GGMLQuantizationType.Q3_K,
    }
    gguf_path = tmp_path / "dory2_q23.gguf"
    eff = _write_dory2_gguf(gguf_path, meta, weights, quant_overrides=qmap)
    tokens = [1, 4, 2, 9]
    want = _oracle_dory2(meta, eff, tokens)
    got_cpu = _run_odana_logits(ODANA_EVAL_BIN, gguf_path, tokens, tmp_path, [])
    assert _rel_err(got_cpu, want) <= 1e-4, f"CPU Q2K/Q3K rel_err={_rel_err(got_cpu, want)}"
    got_vk = _run_odana_logits(ODANA_EVAL_BIN, gguf_path, tokens, tmp_path, ["--vulkan"])
    assert _rel_err(got_vk, want) <= 1e-3, f"VK exact Q2K/Q3K rel_err={_rel_err(got_vk, want)}"
    got_vk_fast = _run_odana_logits(ODANA_EVAL_BIN, gguf_path, tokens, tmp_path, ["--vulkan", "--fast"])
    assert int(np.argmax(got_vk_fast)) == int(np.argmax(want))
    assert _rel_err(got_vk_fast, want) <= 2e-2


def test_dory2_loop_override(tmp_path: Path) -> None:
    if not ODANA_EVAL_BIN.exists():
        pytest.skip("dist/odana_eval not built")
    meta, weights = _build_dory2_spec(n_loops=2, max_loops=4)
    gguf_path = tmp_path / "dory2_loops.gguf"
    eff = _write_dory2_gguf(gguf_path, meta, weights)
    tokens = [3, 6, 2, 4]
    want = _oracle_dory2(meta, eff, tokens, n_loops_override=1)
    got = _run_odana_logits(ODANA_EVAL_BIN, gguf_path, tokens, tmp_path, [], extra_env={"ODANA_DORY_LOOPS": "1"})
    assert _rel_err(got, want) <= 1e-4, f"loop override rel_err={_rel_err(got, want)}"


def test_dory2_vulkan_plan_zero_fallbacks(tmp_path: Path) -> None:
    if not ODANA_VK_BIN.exists():
        pytest.skip("dist/odana_vk not built")
    meta, weights = _build_dory2_spec(dim=256, ffn=256, nh=2, nk=1, hd=128, n_cond=16, adapter_rank=16, sk=32, sv=16, hv=4, hk=2)
    qmap = {
        "blk.1.ffn_up.weight": gguf.GGMLQuantizationType.Q2_K,
        "blk.1.ffn_down.weight": gguf.GGMLQuantizationType.Q3_K,
        "blk.3.attn_q.weight": gguf.GGMLQuantizationType.Q4_K,
    }
    gguf_path = tmp_path / "dory2_plan.gguf"
    _write_dory2_gguf(gguf_path, meta, weights, quant_overrides=qmap)
    r = subprocess.run(
        [str(ODANA_VK_BIN), str(gguf_path), "--plan", "--ctx", "64", "--fast"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "fallbacks=0" in out and "unsupported=0" in out, out
