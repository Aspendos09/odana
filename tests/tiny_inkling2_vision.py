"""Writes a tiny random Inkling 2 vision encoder (mmproj) GGUF for tests
(ARCHITECTURE 4.8 / 4.9 C).

What it computes: a valid `clip` GGUF with `clip.projector_type` `inkling2v`
and the tensor names, layouts and metadata keys of the real Inkling 2 Mini
mmproj, at tiny sizes: hidden 32, 4 heads of 8, FFN 64, 2 blocks, patch 4,
merge 2, projection 48, a 4 x 4 position table. Linear weights are BF16;
norms, LayerScale, biases, patch_embd, class_embd and position_embd are F32.
"""

from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf import GGUFValueType, GGUFWriter

HIDDEN, HEADS, FFN, BLOCKS = 32, 4, 64, 2
PATCH, MERGE, PROJ, SIDE = 4, 2, 48, 4
EPS = 1e-5
MEAN = STD = (0.5, 0.5, 0.5)


def _bf16(rng, rows, cols, scale):
    """[rows, cols] BF16 matrix as raw bytes (ggml ne = [cols, rows])."""
    values = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
    return (values.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)


def _vec(rng, n, scale=0.1, offset=0.0):
    return (offset + rng.standard_normal(n) * scale).astype(np.float32)


def write(path: Path, seed: int = 20261207, proj: int = PROJ) -> Path:
    """Writes the tiny inkling2v encoder to path and returns path."""
    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, "clip")
    w.add_key_value("general.type", "mmproj", GGUFValueType.STRING)
    w.add_key_value("clip.has_vision_encoder", True, GGUFValueType.BOOL)
    w.add_key_value("clip.vision.projector_type", "inkling2v", GGUFValueType.STRING)
    for key, value in [
        ("projection_dim", proj),
        ("image_size", SIDE * PATCH),
        ("patch_size", PATCH),
        ("embedding_length", HIDDEN),
        ("feed_forward_length", FFN),
        ("block_count", BLOCKS),
        ("attention.head_count", HEADS),
        ("spatial_merge_size", MERGE),
    ]:
        w.add_key_value(f"clip.vision.{key}", value, GGUFValueType.UINT32)
    w.add_key_value(
        "clip.vision.attention.layer_norm_epsilon", EPS, GGUFValueType.FLOAT32
    )
    for key, value in [("image_mean", MEAN), ("image_std", STD)]:
        w.add_key_value(
            f"clip.vision.{key}",
            list(value),
            GGUFValueType.ARRAY,
            sub_type=GGUFValueType.FLOAT32,
        )
    patch_in = 3 * PATCH * PATCH
    w.add_tensor("v.class_embd", _vec(rng, HIDDEN))
    w.add_tensor("v.class_position_embd.weight", _vec(rng, HIDDEN))
    w.add_tensor(
        "v.patch_embd.weight",
        (rng.standard_normal((HIDDEN, 3, PATCH, PATCH)) / np.sqrt(patch_in)).astype(
            np.float32
        ),
    )
    w.add_tensor(
        "v.position_embd.weight",
        (rng.standard_normal((SIDE * SIDE, HIDDEN)) * 0.5).astype(np.float32),
    )
    w.add_tensor("v.pre_ln.weight", _vec(rng, HIDDEN, 0.2, 1.0))
    w.add_tensor("v.pre_ln.bias", _vec(rng, HIDDEN))
    s_in, s_ffn = 1 / np.sqrt(HIDDEN), 1 / np.sqrt(FFN)
    for b in range(BLOCKS):
        p = f"v.blk.{b}."
        w.add_tensor(p + "ln1.weight", _vec(rng, HIDDEN, 0.2, 1.0))
        w.add_tensor(p + "ln1.bias", _vec(rng, HIDDEN))
        for qkv in ("q", "k", "v"):
            w.add_tensor(
                p + f"attn_{qkv}.weight",
                _bf16(rng, HIDDEN, HIDDEN, s_in),
                raw_dtype=Q.BF16,
            )
            w.add_tensor(p + f"attn_{qkv}.bias", _vec(rng, HIDDEN))
        w.add_tensor(
            p + "attn_out.weight",
            _bf16(rng, HIDDEN, HIDDEN, s_in),
            raw_dtype=Q.BF16,
        )
        w.add_tensor(p + "attn_out.bias", _vec(rng, HIDDEN))
        w.add_tensor(p + "ls1.weight", _vec(rng, HIDDEN, 0.1, 0.5))
        w.add_tensor(p + "ln2.weight", _vec(rng, HIDDEN, 0.2, 1.0))
        w.add_tensor(p + "ln2.bias", _vec(rng, HIDDEN))
        w.add_tensor(
            p + "ffn_up.weight", _bf16(rng, FFN, HIDDEN, s_in), raw_dtype=Q.BF16
        )
        w.add_tensor(p + "ffn_up.bias", _vec(rng, FFN))
        w.add_tensor(
            p + "ffn_down.weight", _bf16(rng, HIDDEN, FFN, s_ffn), raw_dtype=Q.BF16
        )
        w.add_tensor(p + "ffn_down.bias", _vec(rng, HIDDEN))
        w.add_tensor(p + "ls2.weight", _vec(rng, HIDDEN, 0.1, 0.5))
    merged = HIDDEN * MERGE * MERGE
    w.add_tensor(
        "mm.1.weight", _bf16(rng, merged, merged, 1 / np.sqrt(merged)), raw_dtype=Q.BF16
    )
    w.add_tensor(
        "mm.2.weight", _bf16(rng, proj, merged, 1 / np.sqrt(merged)), raw_dtype=Q.BF16
    )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path
