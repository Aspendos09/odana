"""Writes a tiny random qwen4exp (Qwen4-35B-A3B) GGUF for whole-model tests
(T1, ARCHITECTURE 4.10.1 step b).

What it computes: a valid `qwen4exp` GGUF with the real UD files' tensor names,
metadata keys and weight types (read from their headers, ARCHITECTURE 4.10.1)
but tiny sizes:
  - model dim 256, 4 hyper-connection streams of low rank 256;
  - 4 trunk blocks (3 Gated DeltaNet + 1 QSA, as the real 3:1 pattern) plus one
    MTP block the engine must ignore (block_count 5, nextn_predict_layers 1,
    no blk.4 tensors);
  - QSA: 2 query heads and 1 KV head of 256 (RoPE on 64 dims), indexer 2
    heads of 128, compress ratio 4 and top_k 8, so prompts past 11 tokens
    exercise the block selection (the real top_k 2048 never selects below 2051
    tokens);
  - DeltaNet: 2 key heads, 4 value heads (the h mod k_heads mapping), state
    128, conv 4;
  - PLE on layer 1: n-gram 3, 4 heads per n-gram (8 heads) of 32 values, conv
    4, a small table (rows: 8 head ranges of prime sizes); EOS id 7 so prompts
    can cut the n-gram window;
  - MoE: 16 experts, top 4, expert and shared width 256.
Types follow the real files: IQ4_NL embedding and PLE table; Q5_K output;
Q4_K / Q5_K / Q6_K attention; Q4_K attn_qkv_gate and ssm_out; Q8_0
ssm_beta_alpha, hc_*_down_inject and output_hc_*; Q4_K hc_*_up; BF16 indexer and
PLE projections; F16 PLE conv; expert gate/up IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S,
down IQ2_XS / IQ2_S / IQ3_XXS / Q4_K; F32 norms, router, shared gate, conv, ssm_a,
dt bias.

Inputs: output path and seed; `split=True` writes the PLE table into a second
file "<stem>-00002-of-00002.gguf" (and names the first "-00001-of-00002") with
split.* keys, as the real UD files are laid out. Output: the paths. The weights
mean nothing; tests compare the engine with tests/qwen4_reference.py.

Gate and up types differ within a layer (gate IQ2_XXS / IQ2_XS / IQ2_S /
IQ1_S, up IQ1_M / IQ2_XXS / Q4_K / IQ2_S), as the real UD files allow, so a
backend that assumed one type for both is caught.

Extending: a new expert type is an entry in a cycle (and in `_matrix` when it
needs its own block generator).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tests import gguf_builder as gb
from tests.test_vk_quant_types import BF16, F32, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_XXS, IQ4_NL
from tests.tiny_inkling import _norm, _Writer

ARCH = "qwen4exp"
DIM = 256
HC = 4
LOW_RANK = 256
LAYERS = 4  # trunk blocks
NEXTN = 1  # MTP blocks after the trunk (not written, not run)
RECURRENT = [True, True, True, False]
HEADS, KV_HEADS, HEAD_DIM, ROPE_DIMS = 2, 1, 256, 64
INDEX_HEADS, INDEX_DIM, INDEX_TOP_K, RATIO = 2, 128, 8, 4
K_HEADS, V_HEADS, STATE, CONV = 2, 4, 128, 4
EXPERTS, USED, FF = 16, 4, 256
PLE_LAYER = 1
NGRAM, HEADS_PER_NGRAM, PLE_DIM, PLE_CONV = 3, 4, 32, 4
PLE_HEADS = (NGRAM - 1) * HEADS_PER_NGRAM
PLE_VOCAB = [31, 37, 41, 43, 47, 53, 59, 61]  # rows per head (primes, like the real 10000019...)
PLE_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]  # the real file's
VOCAB = 300
EOS = 7
CONTEXT = 4096
EPS = 1e-6
ROPE_BASE = 1e7
CONV_CHANNELS = 2 * K_HEADS * STATE + V_HEADS * STATE
INNER = V_HEADS * STATE

Q8_0, Q4_K, Q5_K, Q6_K, F16 = 8, 12, 13, 14, 1
IQ1_M = 29
IQ1M_BYTES = 56  # bytes per 256-value IQ1_M block
GATE_TYPES = [IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S]
UP_TYPES = [IQ1_M, IQ2_XXS, Q4_K, IQ2_S]
DOWN_TYPES = [IQ2_XS, IQ2_S, IQ3_XXS, Q4_K]
EMBED_SCALE_RANGE = (0.001, 0.004)
OUTPUT_SCALE_RANGE = (0.00002, 0.00008)


def iq1m_blocks(rng, n: int) -> np.ndarray:
    """Random IQ1_M blocks whose fp16 super-block scale (spread over the top
    nibbles of the 4 scale words) is a finite value in 0.001 .. 0.004."""
    blocks = rng.integers(0, 256, size=(n, IQ1M_BYTES), dtype=np.uint8)
    d = rng.uniform(0.001, 0.004, size=n).astype(np.float16).view(np.uint16)
    scales = blocks[:, 48:56].copy().view("<u2")  # 4 uint16 words
    for k in range(4):
        nibble = (d >> (4 * k)) & 0xF
        scales[:, k] = (scales[:, k] & 0x0FFF) | (nibble << 12)
    blocks[:, 48:56] = scales.view(np.uint8).reshape(n, 8)
    return blocks


def _matrix(w: _Writer, name: str, qtype: int, rows: int, cols: int, extra: list[int] = ()) -> None:
    """w.matrix, plus IQ1_M (which tiny_inkling's generator does not know)."""
    if qtype != IQ1_M:
        w.matrix(name, qtype, rows, cols, extra)
        return
    count = rows * int(np.prod(extra)) if extra else rows
    w.raw(name, [cols, rows, *extra], qtype, iq1m_blocks(w.rng, count * cols // 256))


@dataclass
class TinyQwen4:
    path: Path  # the file to load (the first part when split)
    extra: Path | None = None  # the second part when split


def ple_offsets() -> list[int]:
    out, total = [], 0
    for size in PLE_VOCAB:
        out.append(total)
        total += size
    return out


def _metadata(g: gb.GgufBytes) -> None:
    g.kv("general.architecture", gb.STRING, ARCH)
    for key, value in [
        ("block_count", LAYERS + NEXTN),
        ("context_length", CONTEXT),
        ("embedding_length", DIM),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("expert_count", EXPERTS),
        ("expert_used_count", USED),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("expert_feed_forward_length", FF),
        ("expert_shared_feed_forward_length", FF),
        ("nextn_predict_layers", NEXTN),
        ("ssm.conv_kernel", CONV),
        ("ssm.state_size", STATE),
        ("ssm.group_count", K_HEADS),
        ("ssm.time_step_rank", V_HEADS),
        ("ssm.inner_size", INNER),
        ("full_attention_interval", 4),
        ("rope.dimension_count", ROPE_DIMS),
        ("hyper_connection.count", HC),
        ("hyper_connection.low_rank", LOW_RANK),
        ("attention.indexer.head_count", INDEX_HEADS),
        ("attention.indexer.key_length", INDEX_DIM),
        ("attention.indexer.top_k", INDEX_TOP_K),
        ("ple.ngram_size", NGRAM),
        ("ple.heads_per_ngram", HEADS_PER_NGRAM),
        ("ple.conv_kernel", PLE_CONV),
        ("ple.eos_token_id", EOS),
        ("embedding_length_per_layer_input", PLE_DIM),
    ]:
        g.kv(f"{ARCH}.{key}", gb.U32, value)
    g.kv(f"{ARCH}.rope.freq_base", gb.F32, ROPE_BASE)
    g.kv(f"{ARCH}.attention.layer_norm_rms_epsilon", gb.F32, EPS)

    def array(key, subtype, values):
        g.kv_array(f"{ARCH}.{key}", subtype, b"".join(gb.scalar(subtype, v) for v in values), len(values))

    array("rope.dimension_sections", gb.I32, [11, 11, 10, 0])
    # The MTP block is a QSA layer (not recurrent, ratio 4), as in the real file.
    array("attention.recurrent_layers", gb.BOOL, [int(r) for r in RECURRENT] + [0] * NEXTN)
    array("attention.compress_ratios", gb.U32, [0 if r else RATIO for r in RECURRENT] + [RATIO] * NEXTN)
    array("ple.layers", gb.U32, [PLE_LAYER])
    array("ple.layer_multipliers", gb.U64, PLE_MULTIPLIERS)
    array("ple.head_offsets", gb.U64, ple_offsets())
    array("ple.head_vocab_sizes", gb.U64, PLE_VOCAB)
    tokens = [f"t{i}".encode() for i in range(VOCAB)]
    g.kv("tokenizer.ggml.model", gb.STRING, "gpt2")
    g.kv_array("tokenizer.ggml.tokens", gb.STRING, b"".join(gb.string(t) for t in tokens), len(tokens))
    g.kv_array(
        "tokenizer.ggml.token_type", gb.I32, b"".join(gb.scalar(gb.I32, 1) for _ in tokens), len(tokens)
    )
    g.kv_array("tokenizer.ggml.merges", gb.STRING, gb.string(b"t 1"), 1)
    g.kv("tokenizer.ggml.eos_token_id", gb.U32, EOS)


def _hc(w: _Writer, prefix: str, inject: bool) -> None:
    """A hyper-connection mixer: norm (flat hc * dim), down[_inject], up."""
    w.f32(prefix + "norm.weight", _norm(w.rng, HC * DIM))
    rows = LOW_RANK + HC if inject else LOW_RANK
    w.matrix(prefix + ("down_inject.weight" if inject else "down.weight"), Q8_0, rows, HC * DIM)
    w.matrix(prefix + "up.weight", Q8_0 if not inject else Q4_K, HC * DIM, LOW_RANK)


def _delta_net(w: _Writer, p: str) -> None:
    rng = w.rng
    w.matrix(p + "attn_qkv_gate.weight", Q4_K, CONV_CHANNELS + INNER, DIM)
    w.matrix(p + "ssm_beta_alpha.weight", Q8_0, 2 * V_HEADS, DIM)
    w.f32(p + "ssm_conv1d.weight", rng.uniform(-0.5, 0.5, (CONV_CHANNELS, CONV)))
    w.f32(p + "ssm_a", -rng.uniform(0.5, 2.0, V_HEADS))
    w.f32(p + "ssm_dt.bias", rng.uniform(-1.0, 1.0, V_HEADS))
    w.f32(p + "ssm_norm.weight", _norm(rng, STATE))
    w.matrix(p + "ssm_out.weight", Q4_K, DIM, INNER)


def _attention(w: _Writer, p: str) -> None:
    rng = w.rng
    w.matrix(p + "attn_q.weight", Q4_K, HEADS * 2 * HEAD_DIM, DIM)
    w.matrix(p + "attn_k.weight", Q5_K, KV_HEADS * HEAD_DIM, DIM)
    w.matrix(p + "attn_v.weight", Q6_K, KV_HEADS * HEAD_DIM, DIM)
    w.f32(p + "attn_q_norm.weight", _norm(rng, HEAD_DIM))
    w.f32(p + "attn_k_norm.weight", _norm(rng, HEAD_DIM))
    w.matrix(p + "attn_output.weight", Q4_K, DIM, HEADS * HEAD_DIM)
    w.matrix(p + "indexer.q_proj.weight", BF16, INDEX_HEADS * INDEX_DIM, DIM)
    w.matrix(p + "indexer.k_proj.weight", BF16, INDEX_DIM, DIM)
    w.f32(p + "indexer.q_norm.weight", _norm(rng, INDEX_DIM))
    w.f32(p + "indexer.k_norm.weight", _norm(rng, INDEX_DIM))


def _ple(w: _Writer, p: str) -> None:
    rng = w.rng
    w.matrix(p + "ple_key.weight", BF16, HC * DIM, PLE_HEADS * PLE_DIM)
    w.matrix(p + "ple_value.weight", BF16, DIM, PLE_HEADS * PLE_DIM)
    for name in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"]:
        w.f32(p + name + ".weight", _norm(rng, HC * DIM))
    conv = rng.uniform(-0.5, 0.5, (HC * DIM, PLE_CONV)).astype(np.float16)
    w.raw(p + "ple_conv1d.weight", [PLE_CONV, HC * DIM], F16, conv.view(np.uint8))


def _moe(w: _Writer, p: str, i: int) -> None:
    rng = w.rng
    w.f32(p + "ffn_gate_inp.weight", rng.standard_normal((EXPERTS, DIM)) * 0.1)
    _matrix(w, p + "ffn_gate_exps.weight", GATE_TYPES[i % len(GATE_TYPES)], FF, DIM, [EXPERTS])
    _matrix(w, p + "ffn_up_exps.weight", UP_TYPES[i % len(UP_TYPES)], FF, DIM, [EXPERTS])
    w.matrix(p + "ffn_down_exps.weight", DOWN_TYPES[i % len(DOWN_TYPES)], DIM, FF, [EXPERTS])
    w.f32(p + "ffn_gate_inp_shexp.weight", rng.standard_normal(DIM) * 0.1)
    w.matrix(p + "ffn_gate_shexp.weight", Q4_K, FF, DIM)
    w.matrix(p + "ffn_up_shexp.weight", Q8_0, FF, DIM)
    w.matrix(p + "ffn_down_shexp.weight", Q4_K, DIM, FF)


def _ple_table(w: _Writer) -> None:
    w.matrix("per_layer_token_embd.weight", IQ4_NL, sum(PLE_VOCAB), PLE_DIM, scale=EMBED_SCALE_RANGE)


def _split_keys(g: gb.GgufBytes, number: int, tensors: int) -> None:
    g.kv("split.no", gb.U16, number)
    g.kv("split.count", gb.U16, 2)
    g.kv("split.tensors.count", gb.I32, tensors)


def write(path: Path, seed: int = 20261216, split: bool = False) -> TinyQwen4:
    """Writes the tiny model (one file, or two parts when split)."""
    w = _Writer(np.random.default_rng(seed))
    _metadata(w.g)
    w.matrix("token_embd.weight", IQ4_NL, VOCAB, DIM, scale=EMBED_SCALE_RANGE)
    w.matrix("output.weight", Q5_K, VOCAB, DIM)
    _hc(w, "output_hc_", inject=False)
    for i in range(LAYERS):
        p = f"blk.{i}."
        _hc(w, p + "hc_attn_", inject=True)
        _hc(w, p + "hc_ffn_", inject=True)
        if i == PLE_LAYER:
            _ple(w, p)
        if RECURRENT[i]:
            _delta_net(w, p)
        else:
            _attention(w, p)
        _moe(w, p, i)
    if not split:
        _ple_table(w)
        path.write_bytes(w.g.build(data=w.data))
        return TinyQwen4(path)
    first = path.with_name(path.stem + "-00001-of-00002.gguf")
    second = path.with_name(path.stem + "-00002-of-00002.gguf")
    total = len(w.g.tensors) + 1
    _split_keys(w.g, 0, total)
    first.write_bytes(w.g.build(data=w.data))
    t = _Writer(w.rng)
    t.g.kv("general.architecture", gb.STRING, ARCH)
    _split_keys(t.g, 1, total)
    _ple_table(t)
    second.write_bytes(t.g.build(data=t.data))
    return TinyQwen4(first, second)
