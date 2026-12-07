"""Writes a tiny random Qwen3.5 vision encoder (mmproj) GGUF for encoder tests
(ARCHITECTURE 4.8).

What it computes: a valid `clip` GGUF with `clip.projector_type`
`qwen3vl_merger` and the tensor names, layouts and metadata keys of the real
Qwen3.5-4B mmproj (read from its header), at tiny sizes: hidden 32, 4 heads
of 8, FFN 64, 2 blocks, patch 4 (48 values per patch), merge 2, projection
24, a 6 x 6 position table. Linear weights are BF16, norms, biases, the patch
embedding and the position table F32, as in the real file.

Inputs: output path and seed. Output: the file. The weights mean nothing;
tests compare the engine with tests/qwen35_vision_reference.py, which reads
the same file.

Extending: Gemma 4 and Inkling encoders get their own writers.
"""

from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf import GGUFValueType, GGUFWriter

HIDDEN, HEADS, FFN, BLOCKS = 32, 4, 64, 2
PATCH, MERGE, PROJ, SIDE = 4, 2, 24, 6
EPS = 1e-6
MEAN = STD = (0.5, 0.5, 0.5)


def _bf16(rng, rows, cols, scale):
    """[rows, cols] BF16 matrix as raw bytes (ggml ne = [cols, rows]),
    truncated from float32."""
    values = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
    return (values.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)


def _vec(rng, n, scale=0.1, offset=0.0):
    return (offset + rng.standard_normal(n) * scale).astype(np.float32)


def write(path: Path, seed: int = 20261207, proj: int = PROJ) -> Path:
    """Writes the tiny encoder to path and returns path. proj: projection
    width (a tiny language model's hidden size for end-to-end runs)."""
    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, "clip")
    w.add_key_value("general.type", "mmproj", GGUFValueType.STRING)
    w.add_key_value("clip.has_vision_encoder", True, GGUFValueType.BOOL)
    w.add_key_value("clip.projector_type", "qwen3vl_merger", GGUFValueType.STRING)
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
            f"clip.vision.{key}", list(value), GGUFValueType.ARRAY,
            sub_type=GGUFValueType.FLOAT32,
        )
    patch_in = 3 * PATCH * PATCH
    # Conv3d slices: ggml ne [PATCH, PATCH, 3, HIDDEN] = numpy [HIDDEN, 3, P, P].
    for name in ("v.patch_embd.weight", "v.patch_embd.weight.1"):
        w.add_tensor(
            name,
            (rng.standard_normal((HIDDEN, 3, PATCH, PATCH)) / np.sqrt(patch_in)).astype(
                np.float32
            ),
        )
    w.add_tensor("v.patch_embd.bias", _vec(rng, HIDDEN))
    w.add_tensor(
        "v.position_embd.weight",
        (rng.standard_normal((SIDE * SIDE, HIDDEN)) * 0.5).astype(np.float32),
    )
    s_in, s_ffn = 1 / np.sqrt(HIDDEN), 1 / np.sqrt(FFN)
    for b in range(BLOCKS):
        p = f"v.blk.{b}."
        w.add_tensor(p + "ln1.weight", _vec(rng, HIDDEN, 0.2, 1.0))
        w.add_tensor(p + "ln1.bias", _vec(rng, HIDDEN))
        w.add_tensor(p + "attn_qkv.weight", _bf16(rng, 3 * HIDDEN, HIDDEN, s_in), raw_dtype=Q.BF16)
        w.add_tensor(p + "attn_qkv.bias", _vec(rng, 3 * HIDDEN))
        w.add_tensor(p + "attn_out.weight", _bf16(rng, HIDDEN, HIDDEN, s_in), raw_dtype=Q.BF16)
        w.add_tensor(p + "attn_out.bias", _vec(rng, HIDDEN))
        w.add_tensor(p + "ln2.weight", _vec(rng, HIDDEN, 0.2, 1.0))
        w.add_tensor(p + "ln2.bias", _vec(rng, HIDDEN))
        w.add_tensor(p + "ffn_up.weight", _bf16(rng, FFN, HIDDEN, s_in), raw_dtype=Q.BF16)
        w.add_tensor(p + "ffn_up.bias", _vec(rng, FFN))
        w.add_tensor(p + "ffn_down.weight", _bf16(rng, HIDDEN, FFN, s_ffn), raw_dtype=Q.BF16)
        w.add_tensor(p + "ffn_down.bias", _vec(rng, HIDDEN))
    w.add_tensor("v.post_ln.weight", _vec(rng, HIDDEN, 0.2, 1.0))
    w.add_tensor("v.post_ln.bias", _vec(rng, HIDDEN))
    merged = HIDDEN * MERGE * MERGE
    w.add_tensor("mm.0.weight", _bf16(rng, merged, merged, 1 / np.sqrt(merged)), raw_dtype=Q.BF16)
    w.add_tensor("mm.0.bias", _vec(rng, merged))
    w.add_tensor("mm.2.weight", _bf16(rng, proj, merged, 1 / np.sqrt(merged)), raw_dtype=Q.BF16)
    w.add_tensor("mm.2.bias", _vec(rng, proj))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path
