"""Independent numpy oracle of the Qwen3.5 (qwen35) graph (ARCHITECTURE 2.1, 8.0.1).

What it computes: logits after each token of a sequence, in float64, from a
GGUF file's weights dequantized by gguf-py (not by our C++ code). The math is
written from ARCHITECTURE section 2.1 (llama.cpp qwen35.cpp / ggml kernels),
token by token, with no code shared with core/models/qwen35:
  - Gated DeltaNet layer: qkv, z, alpha, beta projections of the normed input;
    causal depthwise conv (tap 0 = oldest token) + SiLU; per-head L2 norm of q,
    k (eps inside the sqrt); beta = sigmoid, g = softplus(alpha + dt_bias) *
    ssm_a; value head h uses key head h % k_heads; S *= exp(g), delta = (v -
    S^T k) * beta, S += k delta^T, o = S^T q / sqrt(k_dim); gated RMSNorm with
    silu(z); ssm_out added to the residual.
  - Gated attention layer: attn_q gives [q | gate] per head; per-head RMSNorm of
    q and k; NEOX RoPE on the first rope_dims dims (pairs i, i + rope_dims/2);
    causal GQA softmax attention, scale 1/sqrt(head_dim); output *
    sigmoid(gate); attn_output added to the residual. Image tokens (step_vector
    with a (t, h, w) position) use interleaved M-RoPE: pair i takes h when
    i % 3 == 1 and i < 3 * sections[1], w when i % 3 == 2 and i < 3 *
    sections[2], else t (Qwen3-VL apply_interleaved_mrope; ARCHITECTURE 4.8).
    The cache index and the RoPE position are separate: after an image the
    text position continues at its start + max(grid_h, grid_w).
  - FFN: post_attention_norm, down(silu(gate) * up), added to the residual.

Inputs: a GGUF path (the tiny model or a real one) and token ids. Output: a
(tokens, vocab) float64 array. Slow; meant for tiny models or few layers.

Options: `layers` limits the number of blocks (the T2 real-weight slice of
ARCHITECTURE 8.0.1); `q8_activations` rounds Q4_K/Q5_K/Q6_K product inputs to Q8_1
like --fast, so --fast is checked against the same rounding with a tight gate;
`fp16_kv` stores attention keys and values rounded to FP16, as the --fast KV
cache does (ARCHITECTURE 5.3.6).

Extending: a chunked DeltaNet form would be a second oracle checked against
this one.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize


@dataclass
class Config:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    rope_dims: int
    rope_base: float
    eps: float
    k_heads: int
    v_heads: int
    state: int
    conv_kernel: int
    interval: int
    sections: tuple = (0, 0, 0)  # M-RoPE pairs for t, h, w


def _key(reader: GGUFReader, name: str):
    return reader.fields[f"qwen35.{name}"].contents()


def read_config(reader: GGUFReader) -> Config:
    return Config(
        hidden=_key(reader, "embedding_length"),
        layers=_key(reader, "block_count"),
        heads=_key(reader, "attention.head_count"),
        kv_heads=_key(reader, "attention.head_count_kv"),
        head_dim=_key(reader, "attention.key_length"),
        rope_dims=_key(reader, "rope.dimension_count"),
        rope_base=float(_key(reader, "rope.freq_base")),
        eps=float(_key(reader, "attention.layer_norm_rms_epsilon")),
        k_heads=_key(reader, "ssm.group_count"),
        v_heads=_key(reader, "ssm.time_step_rank"),
        state=_key(reader, "ssm.state_size"),
        conv_kernel=_key(reader, "ssm.conv_kernel"),
        interval=_key(reader, "full_attention_interval"),
        sections=tuple(int(v) for v in _key(reader, "rope.dimension_sections")[:3]),
    )


Q8_1_BLOCK = 32  # values per Q8_1 activation block
Q8_1_MAX = 127  # largest int8 magnitude used by the Q8_1 shaders


def quantize_q8_1(x: np.ndarray):
    """x as --fast's quantize_q8_1 / rms_norm_q8_1 shaders store it, per 32
    values: q = round(x * 127 / amax) clamped to +-127; d = fp16(amax / 127);
    s = fp16(amax / 127 * sum q) (the block sum, rounded from the FP32 d).
    Returns (values q * d, the error s - d * sum q per block)."""
    blocks = x.reshape(-1, Q8_1_BLOCK)
    amax = np.abs(blocks).max(axis=1, keepdims=True)
    inv_d = np.divide(Q8_1_MAX, amax, out=np.zeros_like(amax), where=amax > 0)
    q = np.clip(np.round(blocks * inv_d), -Q8_1_MAX, Q8_1_MAX)
    d32 = (amax / Q8_1_MAX).astype(np.float32)
    d = d32.astype(np.float16).astype(np.float64)
    qsum = q.sum(axis=1, keepdims=True)
    s = (d32 * qsum.astype(np.float32)).astype(np.float16).astype(np.float64)
    return (q * d).reshape(x.shape), (s - d * qsum).reshape(-1)


K_QUANT_BLOCK_BYTES = {GGMLQuantizationType.Q4_K: 144, GGMLQuantizationType.Q5_K: 176}


def k_block_mins(raw: np.ndarray, rows: int, block_bytes: int) -> np.ndarray:
    """dmin * m of every 32-value sub-block of a Q4_K or Q5_K matrix (same
    header: fp16 d, fp16 dmin, 12 scale bytes), (rows, cols / 32) (ggml
    get_scale_min_k4)."""
    blocks = raw.reshape(-1, block_bytes)
    dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float64)
    sc = blocks[:, 4:16].astype(np.int64)
    mins = np.empty((len(blocks), 8))
    for j in range(8):
        if j < 4:
            m = sc[:, j + 4] & 63
        else:
            m = (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)
        mins[:, j] = dmin[:, 0] * m
    return mins.reshape(rows, -1)


class Q8InputMatrix:
    """A weight matrix whose matrix-vector products see Q8_1 inputs, as the
    DP4A / int8 MMQ paths of --fast compute them: x rounded to Q8_1, and for
    Q4_K / Q5_K the min term uses the stored fp16 block sum s instead of the exact
    sum (w = d sc q - dmin m, so the product gains -dmin m (s - d sum q) per
    block). Row lookup is unchanged. prompt_only matches Q8_0 (MMQ >= 4 tokens,
    matvec in decode uses FP32)."""

    def __init__(self, matrix: np.ndarray, block_mins: np.ndarray | None, prompt_only: bool = False):
        self.matrix = matrix
        self.block_mins = block_mins
        self.prompt_only = prompt_only
        self.enabled = not prompt_only

    def __matmul__(self, x: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return self.matrix @ x
        rounded, sum_error = quantize_q8_1(x)
        out = self.matrix @ rounded
        if self.block_mins is not None:
            out = out - self.block_mins @ sum_error
        return out

    def __getitem__(self, index):
        return self.matrix[index]


class Weights:
    """Dequantized float64 tensors by name; matrices as (rows, cols).

    q8_types: ggml types whose matrices take Q8_1-rounded inputs (--fast)."""

    def __init__(self, reader: GGUFReader, layers: int, q8_types=frozenset()):
        self._tensors = {}
        for t in reader.tensors:
            if t.name.startswith("blk.") and int(t.name.split(".")[1]) >= layers:
                continue
            values = dequantize(np.asarray(t.data), t.tensor_type)
            cols = int(t.shape[0])
            matrix = values.astype(np.float64).reshape(-1, cols)
            if t.tensor_type in q8_types and matrix.shape[0] > 1:
                mins = None
                if t.tensor_type in K_QUANT_BLOCK_BYTES:
                    mins = k_block_mins(
                        np.asarray(t.data),
                        matrix.shape[0],
                        K_QUANT_BLOCK_BYTES[t.tensor_type],
                    )
                matrix = Q8InputMatrix(matrix, mins)
            elif (
                q8_types
                and t.tensor_type == GGMLQuantizationType.Q8_0
                and matrix.shape[0] > 1
                and matrix.shape[1] % 128 == 0
            ):
                matrix = Q8InputMatrix(matrix, None, prompt_only=True)
            self._tensors[t.name] = matrix

    def __getitem__(self, name: str) -> np.ndarray:
        return self._tensors[name]

    def vector(self, name: str) -> np.ndarray:
        return self._tensors[name].reshape(-1)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(x))


def l2_norm(x: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)


def mrope_positions(position, dims: int, sections) -> np.ndarray:
    """Per-pair positions (dims / 2,) of a (t, h, w) position (an int is
    (p, p, p)), interleaved as Qwen3-VL."""
    t, h, w = (position,) * 3 if np.isscalar(position) else position
    out = np.full(dims // 2, float(t))
    for i in range(dims // 2):
        if i % 3 == 1 and i < 3 * sections[1]:
            out[i] = h
        elif i % 3 == 2 and i < 3 * sections[2]:
            out[i] = w
    return out


def neox_rope(x: np.ndarray, position, dims: int, base: float, sections=(0, 0, 0)) -> np.ndarray:
    """x: (heads, head_dim); rotates pairs (i, i + dims/2) for i < dims/2 at
    position (an int, or (t, h, w) for M-RoPE)."""
    half = dims // 2
    angles = mrope_positions(position, dims, sections) * base ** (-2.0 * np.arange(half) / dims)
    c, s = np.cos(angles), np.sin(angles)
    out = x.copy()
    a, b = x[:, :half], x[:, half:dims]
    out[:, :half] = a * c - b * s
    out[:, half:dims] = a * s + b * c
    return out


class Qwen35Reference:
    """Runs tokens one at a time, keeping KV caches and recurrent states."""

    def __init__(
        self,
        path: Path,
        layers: int | None = None,
        q8_activations: bool = False,
        fp16_kv: bool = False,
    ):
        """q8_activations: round the inputs of Q4_K/Q5_K/Q6_K matrix products to
        Q8_1, as --fast does (Q8_0 and the recurrent operations stay FP32,
        ARCHITECTURE 5.3.6). fp16_kv: keys and values enter the cache rounded
        to FP16 (the --fast FP16 KV cache)."""
        self.fp16_kv = fp16_kv
        reader = GGUFReader(path)
        self.cfg = read_config(reader)
        if layers is not None:
            self.cfg.layers = layers
        q8 = {
            GGMLQuantizationType.Q4_K,
            GGMLQuantizationType.Q5_K,
            GGMLQuantizationType.Q6_K,
        }
        self.w = Weights(reader, self.cfg.layers, q8 if q8_activations else frozenset())
        self.output = self.w["token_embd.weight"]
        if "output.weight" in self.w._tensors:
            self.output = self.w["output.weight"]
        c = self.cfg
        channels = 2 * c.k_heads * c.state + c.v_heads * c.state
        self.conv_state = {}
        self.state = {}
        self.keys = {}
        self.values = {}
        for layer in range(c.layers):
            if self.full_attention(layer):
                self.keys[layer], self.values[layer] = [], []
            else:
                self.conv_state[layer] = np.zeros((c.conv_kernel - 1, channels))
                self.state[layer] = np.zeros((c.v_heads, c.state, c.state))
        self.position = 0  # cache rows used
        self.rope_position = 0  # RoPE position of the current token

    def full_attention(self, layer: int) -> bool:
        return (layer + 1) % self.cfg.interval == 0

    def _delta_net(self, layer: int, h: np.ndarray) -> np.ndarray:
        c, w, p = self.cfg, self.w, f"blk.{layer}."
        qkv = w[p + "attn_qkv.weight"] @ h
        z = (w[p + "attn_gate.weight"] @ h).reshape(c.v_heads, c.state)
        alpha = w[p + "ssm_alpha.weight"] @ h
        beta = sigmoid(w[p + "ssm_beta.weight"] @ h)
        window = np.vstack([self.conv_state[layer], qkv])  # oldest first
        self.conv_state[layer] = window[1:]
        conv = w[p + "ssm_conv1d.weight"]  # (channels, kernel)
        mixed = silu(np.sum(window.T * conv, axis=1))
        kw = c.k_heads * c.state
        q = l2_norm(mixed[:kw].reshape(c.k_heads, c.state), c.eps)
        k = l2_norm(mixed[kw : 2 * kw].reshape(c.k_heads, c.state), c.eps)
        v = mixed[2 * kw :].reshape(c.v_heads, c.state)
        g = softplus(alpha + w.vector(p + "ssm_dt.bias")) * w.vector(p + "ssm_a")
        out = np.zeros((c.v_heads, c.state))
        for head in range(c.v_heads):
            kh = head % c.k_heads
            s = self.state[layer][head] * np.exp(g[head])  # s[i][j]: key i, value j
            delta = (v[head] - s.T @ k[kh]) * beta[head]
            s = s + np.outer(k[kh], delta)
            self.state[layer][head] = s
            out[head] = s.T @ q[kh] / np.sqrt(c.state)
        out = rms_norm(out, w.vector(p + "ssm_norm.weight"), c.eps) * silu(z)
        return w[p + "ssm_out.weight"] @ out.reshape(-1)

    def _attention(self, layer: int, h: np.ndarray) -> np.ndarray:
        c, w, p = self.cfg, self.w, f"blk.{layer}."
        qg = (w[p + "attn_q.weight"] @ h).reshape(c.heads, 2 * c.head_dim)
        q, gate = qg[:, : c.head_dim], qg[:, c.head_dim :]
        k = (w[p + "attn_k.weight"] @ h).reshape(c.kv_heads, c.head_dim)
        v = (w[p + "attn_v.weight"] @ h).reshape(c.kv_heads, c.head_dim)
        q = rms_norm(q, w.vector(p + "attn_q_norm.weight"), c.eps)
        k = rms_norm(k, w.vector(p + "attn_k_norm.weight"), c.eps)
        q = neox_rope(q, self.rope_position, c.rope_dims, c.rope_base, c.sections)
        k = neox_rope(k, self.rope_position, c.rope_dims, c.rope_base, c.sections)
        if self.fp16_kv:
            k, v = k.astype(np.float16).astype(np.float64), v.astype(np.float16).astype(np.float64)
        self.keys[layer].append(k)
        self.values[layer].append(v)
        keys, values = np.stack(self.keys[layer]), np.stack(self.values[layer])
        group = c.heads // c.kv_heads
        out = np.zeros((c.heads, c.head_dim))
        for head in range(c.heads):
            kv = head // group
            scores = keys[:, kv] @ q[head] / np.sqrt(c.head_dim)
            weights = np.exp(scores - scores.max())
            out[head] = (weights / weights.sum()) @ values[:, kv]
        out = out * sigmoid(gate)
        return w[p + "attn_output.weight"] @ out.reshape(-1)

    def step(self, token: int) -> np.ndarray:
        """Processes one token; returns its logits (vocab,)."""
        base = self.position + self.text_offset
        self.rope_position = base
        logits = self.step_vector(self.w["token_embd.weight"][token].copy())
        return logits

    @property
    def text_offset(self) -> int:
        return getattr(self, "_text_offset", 0)

    def image(self, rows: np.ndarray, grid_h: int, grid_w: int) -> np.ndarray:
        """Processes image embedding rows (grid_h * grid_w, hidden), row-major
        over the merged grid; returns the last row's logits."""
        start = self.position + self.text_offset
        for i, x in enumerate(rows):
            y, xx = divmod(i, grid_w)
            self.rope_position = (start, start + y, start + xx)
            logits = self.step_vector(np.asarray(x, np.float64).copy())
        # Text resumes at start + max(grid_h, grid_w).
        self._text_offset = start + max(grid_h, grid_w) - self.position
        return logits

    def step_vector(self, x: np.ndarray) -> np.ndarray:
        """Processes one input embedding at self.rope_position; returns
        logits (vocab,)."""
        c, w = self.cfg, self.w
        for layer in range(c.layers):
            p = f"blk.{layer}."
            h = rms_norm(x, w.vector(p + "attn_norm.weight"), c.eps)
            if self.full_attention(layer):
                x = x + self._attention(layer, h)
            else:
                x = x + self._delta_net(layer, h)
            h = rms_norm(x, w.vector(p + "post_attention_norm.weight"), c.eps)
            ffn = silu(w[p + "ffn_gate.weight"] @ h) * (w[p + "ffn_up.weight"] @ h)
            x = x + w[p + "ffn_down.weight"] @ ffn
        self.last_hidden = x.copy()
        self.position += 1
        return self.output @ rms_norm(x, w.vector("output_norm.weight"), c.eps)

    def run(self, tokens: list[int]) -> np.ndarray:
        """Logits after each token, (len(tokens), vocab)."""
        prompt_q8 = len(tokens) >= 4
        for w in self.w._tensors.values():
            if isinstance(w, Q8InputMatrix) and w.prompt_only:
                w.enabled = prompt_q8
        try:
            return np.stack([self.step(t) for t in tokens])
        finally:
            for w in self.w._tensors.values():
                if isinstance(w, Q8InputMatrix) and w.prompt_only:
                    w.enabled = False
