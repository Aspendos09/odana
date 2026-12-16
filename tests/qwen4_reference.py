"""Independent numpy oracle of the Qwen4 (qwen4exp) graph (ARCHITECTURE 4.10, 4.10.1).

What it computes: logits after each token of a sequence, in float64, from a
GGUF file's weights dequantized by gguf-py (not by our C++ code). The math is
written from llama.cpp src/models/qwen4exp.cpp, llama-graph.cpp
build_moe_ffn and ggml's lightning indexer (read 2026-12-16), token by token,
with no code shared with core/models/qwen4exp:
  - Hyper-connections: the residual is hc streams of `dim` (all equal to the
    embedding at the start). A mixer: xn_s = RMSNorm(x_s) * norm[s]; v =
    down_inject . xn / hc (rows: low_rank lo values, then hc inject values);
    gate = up . silu(lo); mixed = mean_s(xn_s * sigmoid(gate_s)). A combine:
    x_s += 2 sigmoid(inject_s) * block_out.
  - PLE (layers in ple.layers, before the attention mixer): 16 table rows per
    token from an n-gram hash of the token and its predecessors (EOS cuts the
    window), key / value projections, a per-stream gate sigmoid(sgn(s)
    sqrt(max(|s|, 1e-6))) of s = key_s . query_s / sqrt(dim), a dilated causal
    depthwise conv + SiLU; x += gated + conv.
  - Gated DeltaNet layers as Qwen3.5 (tests/qwen35_reference.py) with merged
    attn_qkv_gate / ssm_beta_alpha weights and a sigmoid (not SiLU) gate in
    the output norm.
  - QSA layers: Qwen3.5 gated attention over a selection of the cache: the
    top min(visible blocks, top_k / ratio) blocks of `ratio` tokens by the
    indexer score sum_h relu(q_h . k_block) / sqrt(index_dim), plus the
    token's own incomplete block. A block key is the mean of its raw indexer
    keys, RMS-normed and rotated to its first member's position.
  - MoE FFN: softmax router over all experts, top `used`, weights divided by
    their sum (clamped to 6.1e-5), experts down(silu(gate) * up); plus the
    shared expert times sigmoid(gate_inp_shexp . h).
  - Output: a mixer without inject (output_hc_*), then output.weight.
The MTP block (the last nextn_predict_layers blocks) is not run.

Inputs: a GGUF path (the tiny model or a real one), token ids, and optionally
a second GGUF holding tensors missing from the first (split files: the PLE
table). Output: a (tokens, vocab) float64 array. Slow; meant for tiny models.

Extending: image tokens (the PLE image token id) and the MTP head are
separate steps.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

from tests.qwen35_reference import l2_norm, neox_rope, rms_norm, sigmoid, silu, softplus

ARCH = "qwen4exp"
# build_moe_ffn: the selected weights' sum is clamped to the smallest normal FP16.
MOE_SUM_MIN = 6.103515625e-5
# build_ple: |s| is clamped before the square root.
PLE_GATE_MIN = 1e-6
U64 = (1 << 64) - 1


@dataclass
class Config:
    layers: int  # trunk blocks (block_count - nextn_predict_layers)
    dim: int
    heads: int
    kv_heads: int
    head_dim: int
    rope_dims: int
    rope_base: float
    eps: float
    experts: int
    used: int
    k_heads: int
    v_heads: int
    state: int
    conv_kernel: int
    recurrent: list
    hc: int
    low_rank: int
    index_heads: int
    index_dim: int
    index_top_k: int
    ratios: list
    ple_layers: list = field(default_factory=list)
    ngram: int = 0
    heads_per_ngram: int = 0
    ple_conv: int = 0
    eos: int = 0
    multipliers: list = field(default_factory=list)
    offsets: list = field(default_factory=list)
    vocab_sizes: list = field(default_factory=list)


def _key(reader: GGUFReader, name: str, default=None):
    f = reader.fields.get(f"{ARCH}.{name}")
    if f is None:
        return default
    return f.contents()


def read_config(reader: GGUFReader) -> Config:
    blocks = _key(reader, "block_count")
    nextn = _key(reader, "nextn_predict_layers", 0)
    return Config(
        layers=blocks - nextn,
        dim=_key(reader, "embedding_length"),
        heads=_key(reader, "attention.head_count"),
        kv_heads=_key(reader, "attention.head_count_kv"),
        head_dim=_key(reader, "attention.key_length"),
        rope_dims=_key(reader, "rope.dimension_count"),
        rope_base=float(_key(reader, "rope.freq_base")),
        eps=float(_key(reader, "attention.layer_norm_rms_epsilon")),
        experts=_key(reader, "expert_count"),
        used=_key(reader, "expert_used_count"),
        k_heads=_key(reader, "ssm.group_count"),
        v_heads=_key(reader, "ssm.time_step_rank"),
        state=_key(reader, "ssm.state_size"),
        conv_kernel=_key(reader, "ssm.conv_kernel"),
        recurrent=[bool(v) for v in _key(reader, "attention.recurrent_layers")],
        hc=_key(reader, "hyper_connection.count"),
        low_rank=_key(reader, "hyper_connection.low_rank"),
        index_heads=_key(reader, "attention.indexer.head_count"),
        index_dim=_key(reader, "attention.indexer.key_length"),
        index_top_k=_key(reader, "attention.indexer.top_k"),
        ratios=[int(v) for v in _key(reader, "attention.compress_ratios")],
        ple_layers=[int(v) for v in _key(reader, "ple.layers", [])],
        ngram=_key(reader, "ple.ngram_size", 0),
        heads_per_ngram=_key(reader, "ple.heads_per_ngram", 0),
        ple_conv=_key(reader, "ple.conv_kernel", 0),
        eos=_key(reader, "ple.eos_token_id", 0),
        multipliers=[int(v) for v in _key(reader, "ple.layer_multipliers", [])],
        offsets=[int(v) for v in _key(reader, "ple.head_offsets", [])],
        vocab_sizes=[int(v) for v in _key(reader, "ple.head_vocab_sizes", [])],
    )


def ple_rows(cfg: Config, history: list[int]) -> list[int]:
    """Table rows of the last token of `history` (oldest first): llama.cpp
    llm_graph_input_qwen4exp_ple::set_input. ctx[0] is the token, ctx[s] the
    token s back; a missing predecessor or an EOS at or before it reads as EOS
    (the token's own EOS does not cut). For n = 2 .. ngram: mixed = XOR_j<n
    (u64) ctx[j] * mult[j], head (n - 2) * heads_per_ngram + g takes row
    mixed % vocab[h] + offset[h]."""
    ctx = [history[-1]]
    cut = False
    for s in range(1, cfg.ngram):
        t = history[-1 - s] if not cut and len(history) > s else -1
        cut = cut or t < 0 or t == cfg.eos
        ctx.append(cfg.eos if cut else t)
    rows = []
    for n in range(2, cfg.ngram + 1):
        mixed = (ctx[0] * cfg.multipliers[0]) & U64
        for j in range(1, n):
            mixed ^= (ctx[j] * cfg.multipliers[j]) & U64
        for g in range(cfg.heads_per_ngram):
            h = (n - 2) * cfg.heads_per_ngram + g
            rows.append(mixed % cfg.vocab_sizes[h] + cfg.offsets[h])
    return rows


class Weights:
    """Dequantized float64 tensors by name, numpy shape = reversed ggml dims
    (a matrix is (rows, cols), experts are (experts, rows, cols)). Tensors of
    `extra` fill names missing from `reader`; the PLE table is kept quantized
    and only its gathered rows are dequantized."""

    LAZY = "per_layer_token_embd.weight"

    def __init__(self, readers):
        self._tensors, self._lazy = {}, None
        for reader in readers:
            for t in reader.tensors:
                if t.name in self._tensors:
                    continue
                if t.name == self.LAZY:
                    self._lazy = t
                    continue
                shape = tuple(int(d) for d in reversed(t.shape))
                values = dequantize(np.asarray(t.data), t.tensor_type)
                self._tensors[t.name] = values.astype(np.float64).reshape(shape)

    def __getitem__(self, name: str) -> np.ndarray:
        return self._tensors[name]

    def __contains__(self, name: str) -> bool:
        return name in self._tensors

    def ple_row(self, row: int) -> np.ndarray:
        """One row of the PLE table as float64."""
        t = self._lazy
        cols = int(t.shape[0])
        data = np.asarray(t.data)
        if data.ndim == 2 and data.shape[0] == int(t.shape[1]):  # quantized bytes, one row each
            return dequantize(data[row : row + 1], t.tensor_type).astype(np.float64).reshape(cols)
        return dequantize(data.reshape(int(t.shape[1]), -1)[row : row + 1], t.tensor_type).astype(np.float64).reshape(cols)


class Qwen4Reference:
    """Runs tokens one at a time, keeping caches and recurrent states."""

    def __init__(self, path: Path, extra: Path | None = None):
        readers = [GGUFReader(path)] + ([GGUFReader(extra)] if extra else [])
        self.cfg = read_config(readers[0])
        self.w = Weights(readers)
        c = self.cfg
        channels = 2 * c.k_heads * c.state + c.v_heads * c.state
        self.conv_state, self.state, self.ple_state = {}, {}, {}
        self.keys, self.values, self.index_keys = {}, {}, {}
        for layer in range(c.layers):
            if c.recurrent[layer]:
                self.conv_state[layer] = np.zeros((c.conv_kernel - 1, channels))
                self.state[layer] = np.zeros((c.v_heads, c.state, c.state))
            else:
                self.keys[layer], self.values[layer], self.index_keys[layer] = [], [], []
            if layer in c.ple_layers:
                self.ple_state[layer] = np.zeros(((c.ple_conv - 1) * c.ngram, c.hc * c.dim))
        self.tokens: list[int] = []

    # --- hyper-connections ---

    def _streams_norm(self, x: np.ndarray, name: str) -> np.ndarray:
        """Per-stream RMSNorm times the weight (stored flat: hc * dim, stream-major)."""
        return rms_norm(x, self.w[name].reshape(self.cfg.hc, self.cfg.dim), self.cfg.eps)

    def _mix(self, x: np.ndarray, prefix: str, inject: bool):
        """(mixed (dim,), combine weights (hc,) or None) of x (hc, dim)."""
        c, w = self.cfg, self.w
        xn = self._streams_norm(x, prefix + "norm.weight")
        down = w[prefix + ("down_inject.weight" if inject else "down.weight")]
        v = down @ xn.reshape(-1) / c.hc
        lo = silu(v[: c.low_rank])
        gate = (w[prefix + "up.weight"] @ lo).reshape(c.hc, c.dim)
        mixed = np.mean(xn * sigmoid(gate), axis=0)
        weights = 2.0 * sigmoid(v[c.low_rank :]) if inject else None
        return mixed, weights

    @staticmethod
    def _combine(x: np.ndarray, block: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return x + weights[:, None] * block[None, :]

    # --- PLE ---

    def _ple(self, layer: int, x: np.ndarray) -> np.ndarray:
        c, w, p = self.cfg, self.w, f"blk.{layer}."
        emb = np.concatenate([w.ple_row(r) for r in ple_rows(c, self.tokens)])
        key = (w[p + "ple_key.weight"] @ emb).reshape(c.hc, c.dim)
        value = w[p + "ple_value.weight"] @ emb
        key = self._streams_norm(key, p + "ple_norm_key.weight")
        query = self._streams_norm(x, p + "ple_norm_query.weight")
        s = np.sum(key * query, axis=1) / np.sqrt(c.dim)
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), PLE_GATE_MIN)))
        gated = value[None, :] * gate[:, None]  # (hc, dim)
        normalized = self._streams_norm(gated, p + "ple_norm_conv.weight").reshape(-1)
        history = np.vstack([self.ple_state[layer], normalized])  # oldest first
        self.ple_state[layer] = history[1:]
        kernel = w[p + "ple_conv1d.weight"].reshape(-1, c.ple_conv)  # (channels, taps)
        last = len(history) - 1
        conv = np.zeros(c.hc * c.dim)
        for k in range(c.ple_conv):
            conv += kernel[:, k] * history[last - (c.ple_conv - 1 - k) * c.ngram]
        return x + gated + silu(conv).reshape(c.hc, c.dim)

    # --- token mixers ---

    def _delta_net(self, layer: int, h: np.ndarray) -> np.ndarray:
        c, w, p = self.cfg, self.w, f"blk.{layer}."
        channels = 2 * c.k_heads * c.state + c.v_heads * c.state
        qkvz = w[p + "attn_qkv_gate.weight"] @ h
        qkv, z = qkvz[:channels], qkvz[channels:].reshape(c.v_heads, c.state)
        ba = w[p + "ssm_beta_alpha.weight"] @ h
        beta, alpha = sigmoid(ba[: c.v_heads]), ba[c.v_heads :]
        window = np.vstack([self.conv_state[layer], qkv])
        self.conv_state[layer] = window[1:]
        mixed = silu(np.sum(window.T * w[p + "ssm_conv1d.weight"], axis=1))
        kw = c.k_heads * c.state
        q = l2_norm(mixed[:kw].reshape(c.k_heads, c.state), c.eps)
        k = l2_norm(mixed[kw : 2 * kw].reshape(c.k_heads, c.state), c.eps)
        v = mixed[2 * kw :].reshape(c.v_heads, c.state)
        g = softplus(alpha + w[p + "ssm_dt.bias"]) * w[p + "ssm_a"]
        out = np.zeros((c.v_heads, c.state))
        for head in range(c.v_heads):
            kh = head % c.k_heads
            s = self.state[layer][head] * np.exp(g[head])
            delta = (v[head] - s.T @ k[kh]) * beta[head]
            s = s + np.outer(k[kh], delta)
            self.state[layer][head] = s
            out[head] = s.T @ q[kh] / np.sqrt(c.state)
        out = rms_norm(out, w[p + "ssm_norm.weight"], c.eps) * sigmoid(z)
        return w[p + "ssm_out.weight"] @ out.reshape(-1)

    def _selection(self, layer: int, h: np.ndarray, position: int) -> list[int]:
        """Cache rows the token at `position` attends to (QSA)."""
        c, w, p = self.cfg, self.w, f"blk.{layer}."
        ratio = c.ratios[layer]
        self.index_keys[layer].append(w[p + "indexer.k_proj.weight"] @ h)
        q = (w[p + "indexer.q_proj.weight"] @ h).reshape(c.index_heads, c.index_dim)
        q = rms_norm(q, w[p + "indexer.q_norm.weight"], c.eps)
        q = neox_rope(q, position, c.rope_dims, c.rope_base)
        raw = np.stack(self.index_keys[layer])
        visible = (position + 1) // ratio  # blocks whose last member is <= position
        scores = []
        for b in range(visible):
            pooled = np.mean(raw[b * ratio : (b + 1) * ratio], axis=0)
            pooled = rms_norm(pooled, w[p + "indexer.k_norm.weight"], c.eps)
            pooled = neox_rope(pooled[None, :], b * ratio, c.rope_dims, c.rope_base)[0]
            scores.append(np.sum(np.maximum(q @ pooled, 0.0)) / np.sqrt(c.index_dim))
        top = min(visible, c.index_top_k // ratio)
        chosen = sorted(np.argsort(-np.asarray(scores), kind="stable")[:top]) if top else []
        rows = [r for b in chosen for r in range(b * ratio, (b + 1) * ratio)]
        rows += list(range(visible * ratio, position + 1))  # the incomplete tail
        return rows

    def _attention(self, layer: int, h: np.ndarray, position: int) -> np.ndarray:
        c, w, p = self.cfg, self.w, f"blk.{layer}."
        rows = self._selection(layer, h, position) if c.ratios[layer] > 0 else None
        qg = (w[p + "attn_q.weight"] @ h).reshape(c.heads, 2 * c.head_dim)
        q, gate = qg[:, : c.head_dim], qg[:, c.head_dim :]
        k = (w[p + "attn_k.weight"] @ h).reshape(c.kv_heads, c.head_dim)
        v = (w[p + "attn_v.weight"] @ h).reshape(c.kv_heads, c.head_dim)
        q = rms_norm(q, w[p + "attn_q_norm.weight"], c.eps)
        k = rms_norm(k, w[p + "attn_k_norm.weight"], c.eps)
        q = neox_rope(q, position, c.rope_dims, c.rope_base)
        k = neox_rope(k, position, c.rope_dims, c.rope_base)
        self.keys[layer].append(k)
        self.values[layer].append(v)
        keys, values = np.stack(self.keys[layer]), np.stack(self.values[layer])
        if rows is not None:
            keys, values = keys[rows], values[rows]
        group = c.heads // c.kv_heads
        out = np.zeros((c.heads, c.head_dim))
        for head in range(c.heads):
            kv = head // group
            scores = keys[:, kv] @ q[head] / np.sqrt(c.head_dim)
            weights = np.exp(scores - scores.max())
            out[head] = (weights / weights.sum()) @ values[:, kv]
        out = out * sigmoid(gate)
        return w[p + "attn_output.weight"] @ out.reshape(-1)

    def _moe(self, layer: int, h: np.ndarray) -> np.ndarray:
        c, w, p = self.cfg, self.w, f"blk.{layer}."
        logits = w[p + "ffn_gate_inp.weight"] @ h
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        chosen = np.argsort(-probs, kind="stable")[: c.used]
        weights = probs[chosen] / max(probs[chosen].sum(), MOE_SUM_MIN)
        out = np.zeros(c.dim)
        for e, we in zip(chosen, weights):
            a = silu(w[p + "ffn_gate_exps.weight"][e] @ h) * (w[p + "ffn_up_exps.weight"][e] @ h)
            out += we * (w[p + "ffn_down_exps.weight"][e] @ a)
        shared = silu(w[p + "ffn_gate_shexp.weight"] @ h) * (w[p + "ffn_up_shexp.weight"] @ h)
        shared = w[p + "ffn_down_shexp.weight"] @ shared
        return out + shared * sigmoid(w[p + "ffn_gate_inp_shexp.weight"] @ h)

    # --- whole model ---

    def step(self, token: int) -> np.ndarray:
        """Processes one token; returns its logits (vocab,)."""
        c, w = self.cfg, self.w
        position = len(self.tokens)
        self.tokens.append(token)
        x = np.tile(w["token_embd.weight"][token], (c.hc, 1))
        for layer in range(c.layers):
            p = f"blk.{layer}."
            if layer in c.ple_layers:
                x = self._ple(layer, x)
            mixed, weights = self._mix(x, p + "hc_attn_", inject=True)
            if c.recurrent[layer]:
                out = self._delta_net(layer, mixed)
            else:
                out = self._attention(layer, mixed, position)
            x = self._combine(x, out, weights)
            mixed, weights = self._mix(x, p + "hc_ffn_", inject=True)
            x = self._combine(x, self._moe(layer, mixed), weights)
        mixed, _ = self._mix(x, "output_hc_", inject=False)
        return w["output.weight"] @ mixed

    def run(self, tokens: list[int]) -> np.ndarray:
        """Logits after each token, (len(tokens), vocab)."""
        return np.stack([self.step(t) for t in tokens])
