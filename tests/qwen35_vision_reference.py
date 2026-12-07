"""Float64 numpy oracle of the Qwen3.5 vision encoder (ARCHITECTURE 4.8),
written from Hugging Face transformers modeling_qwen3_5.py (Qwen3-VL vision
tower), independent of core/models/qwen35_vision.

What it computes: encode(patches, gh, gw) -> [tokens, projection_dim] for
merge-ordered patch rows (tests/image_reference.merged_patches):
  x = (W0 + W1) p + b                       Conv3d over two equal frames
  x += bilinear(position table)             align_corners, torch linspace
  per block: x += out(attn(LN1(x))); x += down(gelu_tanh(up(LN2(x))))
    attn: qkv + bias, 2D RoPE on q and k (row angles for the first quarter
    of the head's pairs, column angles for the second), full (non-causal)
    softmax attention, scale 1/sqrt(head_dim)
  merger: LN(post_ln), merge * merge rows -> one, fc1 + b, GELU (erf), fc2 + b

Inputs: the mmproj GGUF path (weights read with gguf-py, so F16 / BF16
rounding is the file's own). Output: float64 arrays.

Extending: deepstack layers (Qwen3-VL) would tap block outputs here.
"""

import math

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

from tests import image_reference

ROPE_THETA = 10000.0


def _gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def _gelu_erf(x):
    erf = np.vectorize(math.erf)
    return 0.5 * x * (1 + erf(x / math.sqrt(2)))


def _layer_norm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


class Qwen35VisionReference:
    def __init__(self, path):
        r = GGUFReader(path)
        self.t = {}
        for t in r.tensors:
            a = dequantize(t.data, t.tensor_type).astype(np.float64)
            self.t[t.name] = a
        f = r.fields

        def u32(key):
            return int(f[key].parts[f[key].data[0]][0])

        self.hidden = u32("clip.vision.embedding_length")
        self.heads = u32("clip.vision.attention.head_count")
        self.blocks = u32("clip.vision.block_count")
        self.patch = u32("clip.vision.patch_size")
        self.merge = u32("clip.vision.spatial_merge_size")
        key = "clip.vision.attention.layer_norm_epsilon"
        self.eps = float(f[key].parts[f[key].data[0]][0])
        self.side = int(round(math.sqrt(self.t["v.position_embd.weight"].shape[0])))

    def _w(self, name):
        a = self.t[name]
        return a.reshape(a.shape[0], -1)

    def rope_angles(self, gh, gw):
        """[patches, head_dim / 2] angles in merge order."""
        d = self.hidden // self.heads
        quarter = d // 4
        freq = ROPE_THETA ** (-np.arange(quarter) * 4.0 / d)
        rows, cols = image_reference.merge_order(gh, gw, self.merge)
        return np.concatenate([rows[:, None] * freq, cols[:, None] * freq], axis=1)

    def _rope(self, x, angles):
        """x [n, heads, d]: NEOX rotation of pairs (i, i + d / 2)."""
        half = x.shape[-1] // 2
        c, s = np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]
        a, b = x[..., :half], x[..., half:]
        return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)

    def encode(self, patches, gh, gw):
        t = self.t
        n = gh * gw
        p = patches.astype(np.float64)
        w_patch = self._w("v.patch_embd.weight") + self._w("v.patch_embd.weight.1")
        x = p @ w_patch.T + t["v.patch_embd.bias"]
        idx, wts = image_reference.position_taps(gh, gw, self.side, self.merge)
        table = t["v.position_embd.weight"].reshape(self.side * self.side, -1)
        x = x + (table[idx] * wts[..., None].astype(np.float64)).sum(1)
        d = self.hidden // self.heads
        angles = self.rope_angles(gh, gw)
        for blk in range(self.blocks):
            pre = f"v.blk.{blk}."
            h = _layer_norm(x, t[pre + "ln1.weight"], t[pre + "ln1.bias"], self.eps)
            qkv = h @ self._w(pre + "attn_qkv.weight").T + t[pre + "attn_qkv.bias"]
            q, k, v = (qkv[:, i * self.hidden : (i + 1) * self.hidden] for i in range(3))
            q = self._rope(q.reshape(n, self.heads, d), angles)
            k = self._rope(k.reshape(n, self.heads, d), angles)
            v = v.reshape(n, self.heads, d)
            scores = np.einsum("qhd,khd->hqk", q, k) / math.sqrt(d)
            scores -= scores.max(-1, keepdims=True)
            prob = np.exp(scores)
            prob /= prob.sum(-1, keepdims=True)
            o = np.einsum("hqk,khd->qhd", prob, v).reshape(n, self.hidden)
            x = x + o @ self._w(pre + "attn_out.weight").T + t[pre + "attn_out.bias"]
            h = _layer_norm(x, t[pre + "ln2.weight"], t[pre + "ln2.bias"], self.eps)
            u = _gelu_tanh(h @ self._w(pre + "ffn_up.weight").T + t[pre + "ffn_up.bias"])
            x = x + u @ self._w(pre + "ffn_down.weight").T + t[pre + "ffn_down.bias"]
        x = _layer_norm(x, t["v.post_ln.weight"], t["v.post_ln.bias"], self.eps)
        x = x.reshape(n // (self.merge * self.merge), -1)
        x = _gelu_erf(x @ self._w("mm.0.weight").T + t["mm.0.bias"])
        return x @ self._w("mm.2.weight").T + t["mm.2.bias"]
