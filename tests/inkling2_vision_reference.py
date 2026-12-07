"""Float64 numpy oracle of the Inkling 2 vision encoder (inkling2v),
written from llama.cpp tools/mtmd/models/inkling2v.cpp, mtmd-subcontext.cpp,
and mtmd-graph.cpp (ARCHITECTURE 4.9 C).

What it computes: encode(patches, gh, gw) -> [tokens, projection_dim] for
merge-ordered patch rows (tests/image_reference.merged_patches):
  x = W_patch p + bilinear(position_embd, align_corners=False)
  append CLS = class_embd + class_position_embd (position (0, 0); patches at
  (col + 1, row + 1)), pre_ln, then 23 blocks with separate q/k/v, 2D normal-
  pair RoPE (pos_w in first half, pos_h in second), full attention, LayerScale
  ls1/ls2, GELU (erf); drop CLS, 2x2 merge, mm.1 -> GELU (erf) -> mm.2.
"""

import math

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

from tests import image_reference

ROPE_THETA = 10000.0


def _gelu_erf(x):
    erf = np.vectorize(math.erf)
    return 0.5 * x * (1 + erf(x / math.sqrt(2)))


def _layer_norm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _position_taps_bilinear(gh, gw, side, merge):
    """Non-align-corners bilinear taps of side x side table in merge order."""
    hs = np.clip((np.arange(gh) + 0.5) * side / gh - 0.5, 0.0, side - 1.0)
    ws = np.clip((np.arange(gw) + 0.5) * side / gw - 0.5, 0.0, side - 1.0)
    rows, cols = image_reference.merge_order(gh, gw, merge)
    idx, wts = [], []
    for r, c in zip(rows, cols):
        h0, w0 = int(hs[r]), int(ws[c])
        h1, w1 = min(h0 + 1, side - 1), min(w0 + 1, side - 1)
        dh, dw = float(hs[r] - h0), float(ws[c] - w0)
        idx.append([h0 * side + w0, h0 * side + w1, h1 * side + w0, h1 * side + w1])
        wts.append([(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw])
    return np.array(idx, dtype=np.int32), np.array(wts, dtype=np.float64)


class Inkling2VisionReference:
    def __init__(self, path):
        r = GGUFReader(path)
        self.t = {}
        for t in r.tensors:
            self.t[t.name] = dequantize(t.data, t.tensor_type).astype(np.float64)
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
        """[patches + 1, head_dim / 2] angles: patches (col+1, row+1), CLS (0,0)."""
        d = self.hidden // self.heads
        quarter = d // 4
        freq = ROPE_THETA ** (-np.arange(quarter) * 4.0 / d)
        rows, cols = image_reference.merge_order(gh, gw, self.merge)
        pos_w = np.append(cols + 1, 0)
        pos_h = np.append(rows + 1, 0)
        return np.concatenate([pos_w[:, None] * freq, pos_h[:, None] * freq], axis=1)

    def _rope_normal(self, x, angles):
        """x [n, heads, d]: normal-pair rotation of pairs (2j, 2j + 1)."""
        c = np.cos(angles)[:, None, :]
        s = np.sin(angles)[:, None, :]
        even = x[..., 0::2]
        odd = x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = even * c - odd * s
        out[..., 1::2] = even * s + odd * c
        return out

    def encode(self, patches, gh, gw):
        t = self.t
        n = gh * gw
        p = patches.astype(np.float64)
        x = p @ self._w("v.patch_embd.weight").T
        idx, wts = _position_taps_bilinear(gh, gw, self.side, self.merge)
        table = t["v.position_embd.weight"].reshape(self.side * self.side, -1)
        x = x + (table[idx] * wts[..., None]).sum(1)
        cls = (t["v.class_embd"] + t["v.class_position_embd.weight"])[None, :]
        x = np.concatenate([x, cls], axis=0)
        x = _layer_norm(x, t["v.pre_ln.weight"], t["v.pre_ln.bias"], self.eps)
        d = self.hidden // self.heads
        angles = self.rope_angles(gh, gw)
        m = n + 1
        for blk in range(self.blocks):
            pre = f"v.blk.{blk}."
            h = _layer_norm(x, t[pre + "ln1.weight"], t[pre + "ln1.bias"], self.eps)
            q = h @ self._w(pre + "attn_q.weight").T + t[pre + "attn_q.bias"]
            k = h @ self._w(pre + "attn_k.weight").T + t[pre + "attn_k.bias"]
            v = h @ self._w(pre + "attn_v.weight").T + t[pre + "attn_v.bias"]
            q = self._rope_normal(q.reshape(m, self.heads, d), angles)
            k = self._rope_normal(k.reshape(m, self.heads, d), angles)
            v = v.reshape(m, self.heads, d)
            scores = np.einsum("qhd,khd->hqk", q, k) / math.sqrt(d)
            scores -= scores.max(-1, keepdims=True)
            prob = np.exp(scores)
            prob /= prob.sum(-1, keepdims=True)
            o = np.einsum("hqk,khd->qhd", prob, v).reshape(m, self.hidden)
            o = o @ self._w(pre + "attn_out.weight").T + t[pre + "attn_out.bias"]
            x = x + t[pre + "ls1.weight"] * o
            h = _layer_norm(x, t[pre + "ln2.weight"], t[pre + "ln2.bias"], self.eps)
            u = _gelu_erf(h @ self._w(pre + "ffn_up.weight").T + t[pre + "ffn_up.bias"])
            d_out = u @ self._w(pre + "ffn_down.weight").T + t[pre + "ffn_down.bias"]
            x = x + t[pre + "ls2.weight"] * d_out
        x = x[:n].reshape(n // (self.merge * self.merge), -1)
        x = _gelu_erf(x @ self._w("mm.1.weight").T)
        return x @ self._w("mm.2.weight").T
