"""Writes a tiny random qwen3 GGUF model for backend comparison tests.

What it computes: a valid `qwen3` GGUF file (gguf-py writer) with the tensor
names, types and metadata keys of Qwen3-1.7B but tiny sizes: hidden 256, 2
layers, 2 query heads and 1 KV head of 128, FFN 512, vocabulary 256, output
layer tied to token_embd. Matrices are Q4_K or Q6_K with random quants and
small, finite fp16 scales (random bytes would give NaN/inf scales); norm
weights are F32 near 1. A dummy byte-level vocabulary satisfies the tokenizer.

Inputs: output path, seed, and optionally padding: that many extra metadata
strings, to make the header as large as a real model's (Qwen3's vocabulary
makes its header several MB). Output: the file. The weights mean nothing; tests
only check that two backends compute the same thing.

Extending: another architecture gets its own writer with that model's names.
"""

from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf import GGUFWriter, GGUFValueType

ARCH = "qwen3"
HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, FFN, VOCAB = 256, 2, 2, 1, 128, 512, 256
SUPER = 256  # values per K-quant super-block
Q4K_BYTES, Q6K_BYTES = 144, 210
SCALE_RANGE = (0.002, 0.02)  # fp16 block scales: small so activations stay sane
# 100x smaller block scales keep activations and FP16 partial sums (32 products
# per GEMM k-tile) inside the FP16 range (max 65504), as in real models; for
# tests of FP16 compute paths. With SCALE_RANGE the Q6_K weights reach ~80 and
# the ffn_down partial sums overflow FP16 (10x smaller still overflows).
FP16_SAFE_SCALE_RANGE = (0.00002, 0.0002)


def half_bytes(rng, count: int, scale_range: tuple[float, float]) -> np.ndarray:
    """count random positive fp16 values in scale_range, as bytes (count, 2)."""
    values = rng.uniform(*scale_range, size=count).astype(np.float16)
    return values.view(np.uint8).reshape(count, 2)


def q4k(rng, rows: int, cols: int, scale_range=SCALE_RANGE) -> np.ndarray:
    """Random Q4_K matrix bytes (rows, cols / 256 * 144)."""
    blocks = rng.integers(
        0, 256, size=(rows * cols // SUPER, Q4K_BYTES), dtype=np.uint8
    )
    blocks[:, 0:2] = half_bytes(rng, len(blocks), scale_range)  # d
    blocks[:, 2:4] = half_bytes(rng, len(blocks), scale_range)  # dmin
    return blocks.reshape(rows, -1)


def q6k(rng, rows: int, cols: int, scale_range=SCALE_RANGE) -> np.ndarray:
    """Random Q6_K matrix bytes (rows, cols / 256 * 210)."""
    blocks = rng.integers(
        0, 256, size=(rows * cols // SUPER, Q6K_BYTES), dtype=np.uint8
    )
    blocks[:, 208:210] = half_bytes(rng, len(blocks), scale_range)  # d
    return blocks.reshape(rows, -1)


def norm(rng, n: int) -> np.ndarray:
    return rng.uniform(0.8, 1.2, size=n).astype(np.float32)


def write(
    path: Path,
    seed: int = 20261205,
    padding: int = 0,
    scale_range: tuple[float, float] = SCALE_RANGE,
    head_dim: int = HEAD_DIM,
) -> Path:
    """Writes the tiny model to path and returns path.

    padding: number of extra strings in the metadata key "odana.test.padding"
    (about 20 bytes each); 0 writes no such key.
    scale_range: range of the Q4_K/Q6_K fp16 block scales (d, dmin);
    FP16_SAFE_SCALE_RANGE for tests of FP16 compute paths.
    head_dim: attention head size (Qwen3.5 uses 256; kernels specialize on it).
    """
    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, ARCH)
    for key, value in [
        ("block_count", LAYERS),
        ("context_length", 4096),
        ("embedding_length", HIDDEN),
        ("feed_forward_length", FFN),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", head_dim),
        ("attention.value_length", head_dim),
    ]:
        w.add_key_value(f"{ARCH}.{key}", value, GGUFValueType.UINT32)
    w.add_key_value(f"{ARCH}.rope.freq_base", 1e6, GGUFValueType.FLOAT32)
    w.add_key_value(
        f"{ARCH}.attention.layer_norm_rms_epsilon", 1e-6, GGUFValueType.FLOAT32
    )
    w.add_key_value("tokenizer.ggml.model", "gpt2", GGUFValueType.STRING)
    tokens = [f"t{i}" for i in range(VOCAB)]
    w.add_key_value(
        "tokenizer.ggml.tokens",
        tokens,
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.STRING,
    )
    w.add_key_value(
        "tokenizer.ggml.token_type",
        [1] * VOCAB,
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
    if padding:
        w.add_key_value(
            "odana.test.padding",
            [f"padding-{i:08d}" for i in range(padding)],
            GGUFValueType.ARRAY,
            sub_type=GGUFValueType.STRING,
        )

    w.add_tensor(
        "token_embd.weight", q6k(rng, VOCAB, HIDDEN, scale_range), raw_dtype=Q.Q6_K
    )
    w.add_tensor("output_norm.weight", norm(rng, HIDDEN))
    for layer in range(LAYERS):
        p = f"blk.{layer}."
        w.add_tensor(p + "attn_norm.weight", norm(rng, HIDDEN))
        w.add_tensor(
            p + "attn_q.weight",
            q4k(rng, HEADS * head_dim, HIDDEN, scale_range),
            raw_dtype=Q.Q4_K,
        )
        w.add_tensor(
            p + "attn_k.weight",
            q4k(rng, KV_HEADS * head_dim, HIDDEN, scale_range),
            raw_dtype=Q.Q4_K,
        )
        w.add_tensor(
            p + "attn_v.weight",
            q6k(rng, KV_HEADS * head_dim, HIDDEN, scale_range),
            raw_dtype=Q.Q6_K,
        )
        w.add_tensor(p + "attn_q_norm.weight", norm(rng, head_dim))
        w.add_tensor(p + "attn_k_norm.weight", norm(rng, head_dim))
        w.add_tensor(
            p + "attn_output.weight",
            q4k(rng, HIDDEN, HEADS * head_dim, scale_range),
            raw_dtype=Q.Q4_K,
        )
        w.add_tensor(p + "ffn_norm.weight", norm(rng, HIDDEN))
        w.add_tensor(
            p + "ffn_gate.weight", q4k(rng, FFN, HIDDEN, scale_range), raw_dtype=Q.Q4_K
        )
        w.add_tensor(
            p + "ffn_up.weight", q4k(rng, FFN, HIDDEN, scale_range), raw_dtype=Q.Q4_K
        )
        w.add_tensor(
            p + "ffn_down.weight", q6k(rng, HIDDEN, FFN, scale_range), raw_dtype=Q.Q6_K
        )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path
