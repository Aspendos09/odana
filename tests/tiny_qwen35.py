"""Writes a tiny random qwen35 (Qwen3.5) GGUF model for graph tests (T1, ARCHITECTURE 8.0.1).

What it computes: a valid `qwen35` GGUF file with the tensor names, ggml types,
metadata keys and layer pattern of Qwen3.5-4B (read from the real file's
header) but tiny sizes: hidden 256, 4 layers (3 Gated DeltaNet + 1 gated
attention, full_attention_interval 4), FFN 512, vocabulary 256, output tied to
token_embd.
  - Gated attention: 2 query heads, 1 KV head, head size 128 (or head_dim:
    256 is the real model's), RoPE on the first 32 dimensions.
  - Gated DeltaNet: 2 key heads, 4 value heads (so the h mod k_heads mapping of
    value heads to key heads is exercised), head size 64, conv kernel 4.
Types follow the real file: Q4_K, Q5_K (attn_qkv, ssm_out), Q6_K, Q8_0
(ssm_alpha, ssm_beta), F32 (norms, conv, ssm_a, ssm_dt.bias). Quantized blocks
are random with small finite fp16 scales; ssm_a is negative (it stores
-exp(A_log)).

Inputs: output path, seed, attention head size and the vocabulary kind:
`byte_vocab=True` gives a GPT-2 byte-level vocabulary (any UTF-8 text encodes)
whose never-in-UTF-8 bytes 0xFA..0xFF are replaced by the chat specials
(SPECIALS, <|im_end|> = EOS), for the server tests; the default `t0..t255`
vocabulary keeps the older tests' token ids. Output: the file. The weights mean nothing; tests
compare the engine with the numpy oracle (tests/qwen35_reference.py).

Extending: another hybrid architecture gets its own writer; the quant helpers
(q5k, q8_0) are shared.
"""

from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf import GGUFValueType, GGUFWriter

from tests.tiny_qwen3 import SCALE_RANGE, SUPER, half_bytes, norm, q4k, q6k

ARCH = "qwen35"
HIDDEN, LAYERS, FFN, VOCAB = 256, 4, 512, 256
FULL_ATTENTION_INTERVAL = 4  # layers 3, 7, ... are full attention
HEADS, KV_HEADS, HEAD_DIM, ROPE_DIMS = 2, 1, 128, 32
K_HEADS, V_HEADS, STATE = 2, 4, 64  # DeltaNet heads; key and value head size
CONV_KERNEL = 4
INNER = V_HEADS * STATE  # value width (ssm.inner_size)
CONV_CHANNELS = 2 * K_HEADS * STATE + INNER  # q | k | v
EPS = 1e-6
ROPE_BASE = 1e7
Q5K_BYTES, Q8_0_BYTES, Q8_0_VALUES = 176, 34, 32


def q5k(rng, rows: int, cols: int, scale_range=SCALE_RANGE) -> np.ndarray:
    """Random Q5_K matrix bytes (rows, cols / 256 * 176): d, dmin, 12 scale
    bytes, 32 high-bit bytes, 128 low-nibble bytes."""
    blocks = rng.integers(
        0, 256, size=(rows * cols // SUPER, Q5K_BYTES), dtype=np.uint8
    )
    blocks[:, 0:2] = half_bytes(rng, len(blocks), scale_range)  # d
    blocks[:, 2:4] = half_bytes(rng, len(blocks), scale_range)  # dmin
    return blocks.reshape(rows, -1)


def q8_0(rng, rows: int, cols: int) -> np.ndarray:
    """Random Q8_0 matrix bytes (rows, cols / 32 * 34): fp16 d, 32 int8."""
    blocks = rng.integers(
        0, 256, size=(rows * cols // Q8_0_VALUES, Q8_0_BYTES), dtype=np.uint8
    )
    blocks[:, 0:2] = half_bytes(rng, len(blocks), (0.001, 0.004))  # d
    return blocks.reshape(rows, -1)


# fp16 block scales of every K-quant matrix. Chosen so each layer moves the
# logits by a comparable amount (scratch/qwen35_layer_influence.py): with
# tiny_qwen3's SCALE_RANGE the residual exploded after layer 0 and later layers
# changed the logits by only ~1e-5, below the test tolerance, hiding their bugs.
WEIGHT_SCALE_RANGE = (0.0002, 0.002)


def zero_mean(blocks: np.ndarray, mean_quant: float) -> np.ndarray:
    """Makes random Q4_K/Q5_K blocks zero-mean: every min equals its scale (bytes
    4-7 copy 0-3, high nibbles of 12-15 copy the low ones) and dmin = d *
    mean_quant, so a value is d * sc * (q - mean_quant). Random mins otherwise
    give weights a large positive mean, and the FFN outputs swamp every later
    layer."""
    scales = blocks[:, 4:16]
    scales[:, 4:8] = scales[:, 0:4]
    scales[:, 8:12] = (scales[:, 8:12] & 0x0F) * 0x11
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    blocks[:, 2:4] = (d * mean_quant).astype(np.float16).view(np.uint8)
    return blocks


def _q4k(rng, rows: int, cols: int) -> np.ndarray:
    blocks = q4k(rng, rows, cols, WEIGHT_SCALE_RANGE)
    return zero_mean(blocks.reshape(-1, 144), 7.5).reshape(rows, -1)


def _q5k(rng, rows: int, cols: int) -> np.ndarray:
    blocks = q5k(rng, rows, cols, WEIGHT_SCALE_RANGE)
    return zero_mean(blocks.reshape(-1, Q5K_BYTES), 15.5).reshape(rows, -1)


def _q6k(rng, rows: int, cols: int) -> np.ndarray:
    return q6k(rng, rows, cols, WEIGHT_SCALE_RANGE)


def is_full_attention(layer: int) -> bool:
    """llama.cpp qwen35: full attention when (i + 1) % interval == 0."""
    return (layer + 1) % FULL_ATTENTION_INTERVAL == 0


# Chat specials of the byte vocabulary: token id -> (text, llama token type).
# Ids 250..255 are bytes 0xFA..0xFF, which never occur in UTF-8 text.
SPECIALS = {
    250: ("</tool_call>", 4),
    251: ("<tool_call>", 4),
    252: ("</think>", 4),
    253: ("<think>", 4),
    254: ("<|im_start|>", 3),
    255: ("<|im_end|>", 3),
}
BYTE_VOCAB_EOS = 255


def _gpt2_byte_chars() -> list[str]:
    """GPT-2's bytes_to_unicode: the printable character standing for each byte."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars, extra = {}, 0
    for b in range(256):
        if b in printable:
            chars[b] = chr(b)
        else:
            chars[b] = chr(256 + extra)
            extra += 1
    return [chars[b] for b in range(256)]


def _vocabulary(byte_vocab: bool) -> tuple[list[str], list[int], list[str], int]:
    """(tokens, token types, merges, eos id) for the chosen vocabulary."""
    if not byte_vocab:
        return [f"t{i}" for i in range(VOCAB)], [1] * VOCAB, ["t 1"], 0
    tokens, types = _gpt2_byte_chars(), [1] * VOCAB
    for token_id, (text, kind) in SPECIALS.items():
        tokens[token_id], types[token_id] = text, kind
    # GGUF arrays cannot be empty: one merge of bytes 0x00 and 0x01, which never
    # meet in the tests' text, so no merge ever applies.
    return tokens, types, [f"{tokens[0]} {tokens[1]}"], BYTE_VOCAB_EOS


def _metadata(
    w: GGUFWriter, head_dim: int, byte_vocab: bool, mtp: bool = False
) -> None:
    if mtp:  # one MTP (NextN) block after the main body, as converters write it
        w.add_key_value(f"{ARCH}.nextn_predict_layers", 1, GGUFValueType.UINT32)
    for key, value in [
        ("block_count", LAYERS + (1 if mtp else 0)),
        ("context_length", 4096),
        ("embedding_length", HIDDEN),
        ("feed_forward_length", FFN),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", head_dim),
        ("attention.value_length", head_dim),
        ("rope.dimension_count", ROPE_DIMS),
        ("ssm.conv_kernel", CONV_KERNEL),
        ("ssm.state_size", STATE),
        ("ssm.group_count", K_HEADS),
        ("ssm.time_step_rank", V_HEADS),
        ("ssm.inner_size", INNER),
        ("full_attention_interval", FULL_ATTENTION_INTERVAL),
    ]:
        w.add_key_value(f"{ARCH}.{key}", value, GGUFValueType.UINT32)
    w.add_key_value(f"{ARCH}.rope.freq_base", ROPE_BASE, GGUFValueType.FLOAT32)
    w.add_key_value(
        f"{ARCH}.rope.dimension_sections",
        [11, 11, 10, 0],
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.INT32,
    )
    w.add_key_value(
        f"{ARCH}.attention.layer_norm_rms_epsilon", EPS, GGUFValueType.FLOAT32
    )
    tokens, types, merges, eos = _vocabulary(byte_vocab)
    w.add_key_value("tokenizer.ggml.model", "gpt2", GGUFValueType.STRING)
    w.add_key_value(
        "tokenizer.ggml.tokens", tokens, GGUFValueType.ARRAY, sub_type=GGUFValueType.STRING
    )
    w.add_key_value(
        "tokenizer.ggml.token_type", types, GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32
    )
    w.add_key_value(
        "tokenizer.ggml.merges", merges, GGUFValueType.ARRAY, sub_type=GGUFValueType.STRING
    )
    w.add_key_value("tokenizer.ggml.eos_token_id", eos, GGUFValueType.UINT32)


def _attention_layer(w: GGUFWriter, rng, p: str, head_dim: int) -> None:
    w.add_tensor(
        p + "attn_q.weight", _q4k(rng, HEADS * 2 * head_dim, HIDDEN), raw_dtype=Q.Q4_K
    )
    w.add_tensor(
        p + "attn_k.weight", _q4k(rng, KV_HEADS * head_dim, HIDDEN), raw_dtype=Q.Q4_K
    )
    w.add_tensor(
        p + "attn_v.weight", _q6k(rng, KV_HEADS * head_dim, HIDDEN), raw_dtype=Q.Q6_K
    )
    w.add_tensor(p + "attn_q_norm.weight", norm(rng, head_dim))
    w.add_tensor(p + "attn_k_norm.weight", norm(rng, head_dim))
    w.add_tensor(
        p + "attn_output.weight", _q4k(rng, HIDDEN, HEADS * head_dim), raw_dtype=Q.Q4_K
    )


# GGUF packing variants of the DeltaNet inputs (ARCHITECTURE 4.6.1):
#   "legacy": attn_qkv Q5_K + attn_gate Q4_K (the original tiny model)
#   "split":  attn_qkv + attn_gate, both Q5_K (same weights as "fused")
#   "fused":  attn_qkv_gate = [attn_qkv | attn_gate] and
#             ssm_beta_alpha = [ssm_beta | ssm_alpha], as newer converters
LAYOUTS = ("legacy", "split", "fused")


def _delta_net_layer(w: GGUFWriter, rng, p: str, layout: str = "legacy") -> None:
    qkv = _q5k(rng, CONV_CHANNELS, HIDDEN)
    if layout == "legacy":
        gate, gate_type = _q4k(rng, INNER, HIDDEN), Q.Q4_K
    else:
        gate, gate_type = _q5k(rng, INNER, HIDDEN), Q.Q5_K
    alpha = q8_0(rng, V_HEADS, HIDDEN)
    beta = q8_0(rng, V_HEADS, HIDDEN)
    if layout == "fused":
        w.add_tensor(
            p + "attn_qkv_gate.weight", np.concatenate([qkv, gate]), raw_dtype=Q.Q5_K
        )
        w.add_tensor(
            p + "ssm_beta_alpha.weight", np.concatenate([beta, alpha]), raw_dtype=Q.Q8_0
        )
    else:
        w.add_tensor(p + "attn_qkv.weight", qkv, raw_dtype=Q.Q5_K)
        w.add_tensor(p + "attn_gate.weight", gate, raw_dtype=gate_type)
        w.add_tensor(p + "ssm_alpha.weight", alpha, raw_dtype=Q.Q8_0)
        w.add_tensor(p + "ssm_beta.weight", beta, raw_dtype=Q.Q8_0)
    conv = rng.uniform(-0.5, 0.5, size=(CONV_CHANNELS, CONV_KERNEL)).astype(np.float32)
    w.add_tensor(p + "ssm_conv1d.weight", conv)  # ggml dims [kernel, channels]
    w.add_tensor(p + "ssm_a", -rng.uniform(0.5, 2.0, size=V_HEADS).astype(np.float32))
    w.add_tensor(
        p + "ssm_dt.bias", rng.uniform(-1.0, 1.0, size=V_HEADS).astype(np.float32)
    )
    w.add_tensor(p + "ssm_norm.weight", norm(rng, STATE))
    w.add_tensor(p + "ssm_out.weight", _q5k(rng, HIDDEN, INNER), raw_dtype=Q.Q5_K)


# Seed offset of the MTP block's weights, so adding the block leaves every
# main-body weight unchanged.
MTP_SEED_OFFSET = 1000


def _mtp_layer(w: GGUFWriter, seed: int, head_dim: int) -> None:
    """blk.LAYERS: an attention block plus the nextn.* tensors (llama.cpp
    names), like the MTP block of real Qwen3.5 GGUFs."""
    rng = np.random.default_rng(seed + MTP_SEED_OFFSET)
    p = f"blk.{LAYERS}."
    w.add_tensor(p + "attn_norm.weight", norm(rng, HIDDEN))
    _attention_layer(w, rng, p, head_dim)
    w.add_tensor(p + "post_attention_norm.weight", norm(rng, HIDDEN))
    w.add_tensor(p + "ffn_gate.weight", _q4k(rng, FFN, HIDDEN), raw_dtype=Q.Q4_K)
    w.add_tensor(p + "ffn_up.weight", _q4k(rng, FFN, HIDDEN), raw_dtype=Q.Q4_K)
    w.add_tensor(p + "ffn_down.weight", _q6k(rng, HIDDEN, FFN), raw_dtype=Q.Q6_K)
    w.add_tensor(
        p + "nextn.eh_proj.weight", _q4k(rng, HIDDEN, 2 * HIDDEN), raw_dtype=Q.Q4_K
    )
    w.add_tensor(p + "nextn.enorm.weight", norm(rng, HIDDEN))
    w.add_tensor(p + "nextn.hnorm.weight", norm(rng, HIDDEN))
    w.add_tensor(p + "nextn.shared_head_norm.weight", norm(rng, HIDDEN))


def write(
    path: Path,
    seed: int = 20261205,
    head_dim: int = HEAD_DIM,
    byte_vocab: bool = False,
    layout: str = "legacy",
    mtp: bool = False,
) -> Path:
    """Writes the tiny model to path and returns path. head_dim: attention head
    size (the kernels specialize on 128 and 256). layout: one of LAYOUTS
    (DeltaNet input packing); mtp: append one MTP block (block_count + 1,
    nextn_predict_layers = 1)."""
    assert layout in LAYOUTS, layout
    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, ARCH)
    _metadata(w, head_dim, byte_vocab, mtp)
    w.add_tensor("token_embd.weight", _q6k(rng, VOCAB, HIDDEN), raw_dtype=Q.Q6_K)
    w.add_tensor("output_norm.weight", norm(rng, HIDDEN))
    for layer in range(LAYERS):
        p = f"blk.{layer}."
        w.add_tensor(p + "attn_norm.weight", norm(rng, HIDDEN))
        if is_full_attention(layer):
            _attention_layer(w, rng, p, head_dim)
        else:
            _delta_net_layer(w, rng, p, layout)
        w.add_tensor(p + "post_attention_norm.weight", norm(rng, HIDDEN))
        w.add_tensor(p + "ffn_gate.weight", _q4k(rng, FFN, HIDDEN), raw_dtype=Q.Q4_K)
        w.add_tensor(p + "ffn_up.weight", _q4k(rng, FFN, HIDDEN), raw_dtype=Q.Q4_K)
        w.add_tensor(p + "ffn_down.weight", _q6k(rng, HIDDEN, FFN), raw_dtype=Q.Q6_K)
    if mtp:
        _mtp_layer(w, seed, head_dim)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path
