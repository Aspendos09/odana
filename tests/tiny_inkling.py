"""Writes a tiny random inkling2_loop (Inkling 2 Mini) GGUF for whole-model tests
(T1, ARCHITECTURE 5.3.8 step 4).

What it computes: a valid `inkling2_loop` GGUF with the real file's tensor
names, metadata keys and weight types (RESEARCH 13.1, read from the header) but
tiny sizes:
  - model dim 256, 4 query heads and 2 KV heads of size 128, relative bias
    length 16, short convolutions of 4 taps;
  - 8 physical layers, residual blocks of 2, loop core layers [2, 6) run 3
    times (16 layer applications; the core holds two blocks, so the loop bank
    is not empty), loop controllers of rank 64;
  - sliding window 6 on layers 0, 2, 3, 4, 6, 7; full attention (relative
    extent 8, log-scaled positions from 4) on layers 1 and 5, the last layer of
    a block as in the real file;
  - 16 experts, top 8, expert width 384 (not a multiple of 256, like 1152);
  - vocabulary 300 rows, 260 real tokens; logit softcap 10.
Types follow the real file: IQ4_XS embedding and output; Q8_0 / K-quants /
IQ3_XXS attention projections; BF16 sink and conv-tap projections; expert
gate_up IQ2_XXS / IQ2_XS / IQ1_S / IQ2_S and down NVFP4 / Q2_0, with
per-expert scales on most layers; F32 norms, convolutions, queries, router and
controllers.

Inputs: output path and seed. Output: the file, and the dequantized weights
(name -> float32 array, numpy shape = reversed ggml dims) for the numpy oracle
(tests/inkling_reference.py). The weights mean nothing.

Extending: the constants below are the model's shape; a new weight type is an
entry in the type cycles and a generator in `_quantized`.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from gguf.quants import dequantize

from tests import gguf_builder as gb
from tests.test_vk_quant_types import (
    BF16,
    BLOCKS,
    F32,
    IQ1_S,
    IQ2_S,
    IQ2_XS,
    IQ2_XXS,
    IQ3_XXS,
    IQ4_XS,
    NVFP4,
    Q2_0,
    dequantize_q2_0,
)
from tests.tiny_qwen35 import _q4k, _q5k, _q6k, q8_0

ARCH = "inkling2_loop"
DIM = 256
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 128
N_REL = 16
CONV = 4
LAYERS = 8
BLOCK = 2
LOOP_START, LOOP_END, LOOP_COUNT = 2, 6, 3
GATE_RANK = 64
EXPERTS = 16
USED = 8
FF = 384
VOCAB = 300
VOCAB_UNPADDED = 260
CONTEXT = 64
WINDOW = 6
EXTENT = 8
SLIDING = [True, False, True, True, True, False, True, True]
EPS = 1e-6
# Clip thresholds: small enough that some rows of the random projections are
# clipped and some are not (the real file's 22.6 and 8 are for real weights).
QK_CLIP = 2.0
REL_CLIP = 1.0
LOG_FLOOR = 4  # positions from 4 get tau > 1 within a short test
LOG_ALPHA = 0.5
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0
WEIGHTS_SCALE = 8.0
SOFTCAP = 10.0
EOS = VOCAB_UNPADDED - 1

Q8_0, Q4_K, Q5_K, Q6_K = 8, 12, 13, 14
# Per-layer type cycles (layer i takes entry i % len).
Q_TYPES = [Q8_0, Q4_K, Q5_K, IQ3_XXS, Q6_K]
KV_TYPES = [Q8_0, Q4_K, Q6_K]
OUT_TYPES = [Q8_0, Q5_K]
REL_TYPES = [Q8_0, Q6_K]
GATE_UP_TYPES = [IQ2_XXS, IQ2_XS, IQ1_S, IQ2_S]
DOWN_TYPES = [NVFP4, Q2_0]
# Layers without per-expert scales (the real file has 4 such layers).
UNSCALED_LAYERS = {0, 7}
# fp16 block scale range of the IQ matrices: values of order 0.01 .. 0.3.
IQ_SCALE_RANGE = (0.0005, 0.004)
# The embedding (normalized right after, any scale works) and the output
# (small, so the logits stay well inside the softcap: |logit| < ~5).
EMBED_SCALE_RANGE = (0.0001, 0.0005)
OUTPUT_SCALE_RANGE = (0.00001, 0.00004)
# NVFP4 scale bytes: UE4M3 exponent field 1..4, values 2^-7 .. 2^-3 (x 0.5).
NVFP4_SCALE_BYTES = (0x08, 0x27)


@dataclass
class TinyInkling:
    path: Path
    weights: dict[str, np.ndarray] = field(default_factory=dict)


def _half(rng, n: int, scale_range) -> np.ndarray:
    d = rng.uniform(*scale_range, size=n).astype(np.float16)
    return d.view(np.uint8).reshape(n, 2)


def _quantized(rng, qtype: int, rows: int, cols: int, scale_range) -> np.ndarray:
    """Random bytes of a (rows, cols) matrix of an IQ / NVFP4 / Q2_0 type."""
    per_block, block_bytes, _ = BLOCKS[qtype]
    n_blocks = rows * cols // per_block
    if qtype == NVFP4:
        scales = rng.integers(*NVFP4_SCALE_BYTES, size=(n_blocks, 4), dtype=np.uint8)
        qs = rng.integers(0, 256, size=(n_blocks, 32), dtype=np.uint8)
        return np.concatenate([scales, qs], axis=1)
    rest = rng.integers(0, 256, size=(n_blocks, block_bytes - 2), dtype=np.uint8)
    return np.concatenate([_half(rng, n_blocks, scale_range), rest], axis=1)


def _bf16(rng, n: int, std: float) -> np.ndarray:
    values = (rng.standard_normal(n) * std).astype(np.float32)
    return (values.view(np.uint32) >> 16).astype(np.uint16)


def _dequantized(qtype: int, raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    data = raw.reshape(-1).view(np.uint8)
    if qtype == F32:
        values = data.view("<f4")
    elif qtype == BF16:
        values = (data.view("<u2").astype(np.uint32) << 16).view(np.float32)
    elif qtype == Q2_0:
        values = dequantize_q2_0(data)
    else:
        values = dequantize(data.reshape(rows, -1), qtype)
    return np.asarray(values, dtype=np.float32).reshape(rows, cols)


class _Writer:
    """Collects tensors (raw bytes) and their dequantized values."""

    def __init__(self, rng):
        self.rng = rng
        self.g = gb.GgufBytes()
        self.data = b""
        self.weights: dict[str, np.ndarray] = {}

    def raw(self, name: str, dims: list[int], qtype: int, raw: np.ndarray) -> None:
        """dims in ggml order (ne0 first); values reshaped to reversed dims."""
        self.data += b"\0" * (gb.align(len(self.data), gb.DEFAULT_ALIGNMENT) - len(self.data))
        self.g.tensor(name.encode(), dims, qtype, len(self.data))
        self.data += raw.tobytes()
        cols = dims[0]
        rows = int(np.prod(dims[1:])) if len(dims) > 1 else 1
        values = _dequantized(qtype, raw, rows, cols)
        self.weights[name] = values.reshape(list(reversed(dims)))

    def f32(self, name: str, values: np.ndarray) -> None:
        """An F32 tensor; ggml dims are the reversed numpy shape."""
        values = np.ascontiguousarray(values, dtype="<f4")
        self.raw(name, list(reversed(values.shape)), F32, values.view(np.uint8))

    def matrix(self, name: str, qtype: int, rows: int, cols: int, extra: list[int] = (), scale=None):
        """A quantized weight of `rows` outputs over `cols` inputs (times extra)."""
        count = rows * int(np.prod(extra)) if extra else rows
        rng = self.rng
        if qtype == Q8_0:
            raw = q8_0(rng, count, cols)
        elif qtype == Q4_K:
            raw = _q4k(rng, count, cols)
        elif qtype == Q5_K:
            raw = _q5k(rng, count, cols)
        elif qtype == Q6_K:
            raw = _q6k(rng, count, cols)
        elif qtype == BF16:
            raw = _bf16(rng, count * cols, 0.05)
        else:
            raw = _quantized(rng, qtype, count, cols, scale or IQ_SCALE_RANGE)
        self.raw(name, [cols, rows, *extra], qtype, raw)


def _norm(rng, n: int) -> np.ndarray:
    return rng.uniform(0.8, 1.2, size=n).astype(np.float32)


def _metadata(g: gb.GgufBytes, context: int = CONTEXT) -> None:
    g.kv("general.architecture", gb.STRING, ARCH)
    for key, value in [
        ("block_count", LAYERS),
        ("context_length", context),
        ("embedding_length", DIM),
        ("feed_forward_length", FF),
        ("expert_count", EXPERTS),
        ("expert_used_count", USED),
        ("expert_feed_forward_length", FF),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("loop.count", LOOP_COUNT),
        ("loop.start", LOOP_START),
        ("loop.end", LOOP_END),
        ("loop.gate_rank", GATE_RANK),
        ("vocab_size", VOCAB),
        ("vocab_size_unpadded", VOCAB_UNPADDED),
        ("rope.dimension_count", 0),
        ("attention.sliding_window", WINDOW),
        ("shortconv.l_cache", CONV),
        ("attn_res.block_size", BLOCK),
        ("attention.relative_length", N_REL),
        ("attention.relative_extent", EXTENT),
        ("attention.log_scale_floor", LOG_FLOOR),
    ]:
        g.kv(f"{ARCH}.{key}", gb.U32, value)
    for key, value in [
        ("attention.layer_norm_rms_epsilon", EPS),
        ("expert_weights_scale", WEIGHTS_SCALE),
        ("activation.situ_beta", SITU_BETA),
        ("activation.situ_linear_beta", SITU_LINEAR_BETA),
        ("final_logit_softcapping", SOFTCAP),
        ("attention.qk_clip", QK_CLIP),
        ("attention.relative_clip", REL_CLIP),
        ("attention.log_scale_alpha", LOG_ALPHA),
    ]:
        g.kv(f"{ARCH}.{key}", gb.F32, value)
    for key, value in [("head_count", HEADS), ("head_count_kv", KV_HEADS)]:
        g.kv_array(
            f"{ARCH}.attention.{key}", gb.I32, b"".join(gb.scalar(gb.I32, value) for _ in range(LAYERS)), LAYERS
        )
    g.kv_array(
        f"{ARCH}.attention.sliding_window_pattern",
        gb.BOOL,
        bytes(int(s) for s in SLIDING),
        LAYERS,
    )
    tokens = [f"t{i}".encode() for i in range(VOCAB_UNPADDED)]
    g.kv("tokenizer.ggml.model", gb.STRING, "gpt2")
    g.kv_array("tokenizer.ggml.tokens", gb.STRING, b"".join(gb.string(t) for t in tokens), len(tokens))
    g.kv_array(
        "tokenizer.ggml.token_type", gb.I32, b"".join(gb.scalar(gb.I32, 1) for _ in tokens), len(tokens)
    )
    g.kv_array("tokenizer.ggml.merges", gb.STRING, gb.string(b"t 1"), 1)
    g.kv("tokenizer.ggml.eos_token_id", gb.U32, EOS)


def _attention(w: _Writer, i: int) -> None:
    rng, p = w.rng, f"blk.{i}."
    q_cols, kv_cols = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    w.matrix(p + "attn_q.weight", Q_TYPES[i % len(Q_TYPES)], q_cols, DIM)
    w.matrix(p + "attn_k.weight", KV_TYPES[i % len(KV_TYPES)], kv_cols, DIM)
    w.matrix(p + "attn_v.weight", KV_TYPES[(i + 1) % len(KV_TYPES)], kv_cols, DIM)
    w.matrix(p + "attn_output.weight", OUT_TYPES[i % len(OUT_TYPES)], DIM, q_cols)
    w.matrix(p + "attn_gate.weight", KV_TYPES[(i + 2) % len(KV_TYPES)], q_cols, DIM)
    w.matrix(p + "attn_rel.weight", REL_TYPES[i % len(REL_TYPES)], HEADS * N_REL, DIM)
    w.matrix(p + "attn_sink_proj.weight", BF16, HEADS, DIM)
    w.f32(p + "attn_q_clip.weight", rng.uniform(0.5, 1.5, (HEADS, HEAD_DIM)))
    w.f32(p + "attn_rel_clip.weight", rng.uniform(0.5, 1.5, (HEADS, N_REL)))
    extent = WINDOW if SLIDING[i] else EXTENT
    w.f32(p + "attn_rel_bias.weight", rng.standard_normal((extent, N_REL)) * 0.5)
    for name, channels in [
        ("attn_k_conv", kv_cols),
        ("attn_v_conv", kv_cols),
        ("attn_post_conv", DIM),
        ("ffn_post_conv", DIM),
    ]:
        w.f32(p + name + ".weight", rng.uniform(-0.5, 0.5, (channels, CONV)))
    if SLIDING[i]:
        w.f32(p + "attn_norm.weight", _norm(rng, DIM))
    else:
        for name in ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"]:
            w.f32(p + name + ".weight", _norm(rng, DIM))
        w.matrix(p + "attn_k_conv_proj.weight", BF16, KV_HEADS * CONV, DIM)
        w.matrix(p + "attn_v_conv_proj.weight", BF16, KV_HEADS * CONV, DIM)
    if i > 0:
        queries = 1 if SLIDING[i] else 3
        w.f32(p + "attn_res_query.weight", rng.standard_normal((queries, DIM)))


def _moe(w: _Writer, i: int) -> None:
    rng, p = w.rng, f"blk.{i}."
    w.f32(p + "ffn_res_query.weight", rng.standard_normal((1, DIM)))
    w.f32(p + "ffn_norm.weight", _norm(rng, DIM))
    w.f32(p + "ffn_gate_inp.weight", rng.standard_normal((EXPERTS, DIM)) * 0.1)
    w.f32(p + "exp_probs_b.bias", rng.standard_normal(EXPERTS) * 0.1)
    gate_type = GATE_UP_TYPES[i % len(GATE_UP_TYPES)]
    down_type = DOWN_TYPES[i % len(DOWN_TYPES)]
    w.matrix(p + "ffn_gate_up_exps.weight", gate_type, 2 * FF, DIM, [EXPERTS])
    w.matrix(p + "ffn_down_exps.weight", down_type, DIM, FF, [EXPERTS])
    if i not in UNSCALED_LAYERS:
        w.f32(p + "ffn_gate_up_exps.scale", rng.uniform(0.5, 1.5, EXPERTS))
        w.f32(p + "ffn_down_exps.scale", rng.uniform(0.5, 1.5, EXPERTS))


def _loop(w: _Writer, i: int) -> None:
    rng, p = w.rng, f"blk.{i}."
    w.f32(p + "loop_msg_query.weight", rng.standard_normal((4, DIM)))
    for c in ["q", "k", "v", "ffn"]:
        w.f32(p + f"loop_{c}_ctrl_down.weight", rng.standard_normal((GATE_RANK, 2 * DIM)) * 0.05)
        w.f32(p + f"loop_{c}_ctrl_gain.weight", rng.standard_normal((DIM, GATE_RANK)) * 0.2)
        w.f32(p + f"loop_{c}_ctrl_forget.weight", rng.standard_normal((DIM, GATE_RANK)) * 0.2)


def write(path: Path, seed: int = 20261206, context: int = CONTEXT) -> TinyInkling:
    """Writes the tiny model to path; returns the path and its weights."""
    w = _Writer(np.random.default_rng(seed))
    _metadata(w.g, context=context)
    w.matrix("token_embd.weight", IQ4_XS, VOCAB, DIM, scale=EMBED_SCALE_RANGE)
    w.f32("token_embd_norm.weight", _norm(w.rng, DIM))
    w.matrix("output.weight", IQ4_XS, VOCAB, DIM, scale=OUTPUT_SCALE_RANGE)
    w.f32("output_norm.weight", _norm(w.rng, DIM))
    w.f32("output_res_query.weight", w.rng.standard_normal((1, DIM)))
    for i in range(LAYERS):
        _attention(w, i)
        _moe(w, i)
        if LOOP_START <= i < LOOP_END:
            _loop(w, i)
    path.write_bytes(w.g.build(data=w.data))
    return TinyInkling(path, w.weights)
