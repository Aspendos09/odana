"""Numpy reference of image preprocessing (ARCHITECTURE 4.8), written from the
Hugging Face Qwen2VLImageProcessor and Pillow's resampling, independent of
core/vision/image_prep.

What it computes:
  - smart_resize: target height and width, multiples of `factor`, area
    clamped to [min_pixels, max_pixels] (Python round: half to even).
  - resize_bicubic: Pillow-style separable bicubic (a = -0.5) with an
    antialiasing support that widens by the scale when shrinking; horizontal
    pass first, each pass rounded and clipped to uint8 as Pillow does for
    8-bit images.
  - merged_patches: normalized patch rows (c, y, x order inside a patch) in
    merge-block order: blocks row-major, the merge x merge patches inside a
    block row-major.
  - patch_positions and position_taps: each patch's (row, col) and the 4
    bilinear taps (align_corners) of a side x side learned position table, as
    Qwen3-VL fast_pos_embed_interpolate.

Extending: other processors (Gemma 4 pooling, Inkling's 40 px tokens) add
their own functions here.
"""

import math

import numpy as np

BICUBIC_A = -0.5
BICUBIC_SUPPORT = 2.0


def smart_resize(height, width, factor, min_pixels, max_pixels):
    """(height, width) after Qwen's smart_resize."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def _cubic(x):
    x = abs(x)
    a = BICUBIC_A
    if x < 1:
        return ((a + 2) * x - (a + 3)) * x * x + 1
    if x < 2:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def _resample_matrix(size_in, size_out):
    """[size_out, size_in] weights of one Pillow resampling pass."""
    scale = size_in / size_out
    filterscale = max(scale, 1.0)
    support = BICUBIC_SUPPORT * filterscale
    m = np.zeros((size_out, size_in))
    for i in range(size_out):
        center = (i + 0.5) * scale
        lo = max(int(center - support + 0.5), 0)
        hi = min(int(center + support + 0.5), size_in)
        w = np.array([_cubic((j - center + 0.5) / filterscale) for j in range(lo, hi)])
        total = w.sum()
        if total != 0:
            w = w / total
        m[i, lo:hi] = w
    return m


def _to_u8(a):
    return np.clip(np.floor(a + 0.5), 0, 255).astype(np.uint8)


def resize_bicubic(rgb, out_h, out_w):
    """uint8 [out_h, out_w, 3] from uint8 [h, w, 3]."""
    h, w, _ = rgb.shape
    mid = _to_u8(np.einsum("ox,yxc->yoc", _resample_matrix(w, out_w), rgb.astype(np.float64)))
    return _to_u8(np.einsum("oy,yxc->oxc", _resample_matrix(h, out_h), mid.astype(np.float64)))


def merged_patches(rgb, patch, merge, mean, std):
    """float32 [patches, 3 * patch * patch] rows in merge-block order."""
    h, w, _ = rgb.shape
    x = (rgb.astype(np.float64) / 255.0 - np.asarray(mean)) / np.asarray(std)
    gh, gw = h // patch, w // patch
    x = x.reshape(gh // merge, merge, patch, gw // merge, merge, patch, 3)
    # (by, dy, py, bx, dx, px, c) -> (by, bx, dy, dx, c, py, px)
    x = x.transpose(0, 3, 1, 4, 6, 2, 5)
    return x.reshape(gh * gw, 3 * patch * patch).astype(np.float32)


def merge_order(gh, gw, merge):
    """(rows, cols) int arrays of each patch in merge-block order."""
    rows, cols = [], []
    for by in range(gh // merge):
        for bx in range(gw // merge):
            for dy in range(merge):
                for dx in range(merge):
                    rows.append(by * merge + dy)
                    cols.append(bx * merge + dx)
    return np.array(rows), np.array(cols)


def torch_linspace(end, steps):
    """float32 torch.linspace(0, end, steps): start + step * i for the first
    half, end - step * (steps - 1 - i) for the rest, in float32."""
    if steps == 1:
        return np.zeros(1, np.float32)
    step = np.float32(end) / np.float32(steps - 1)
    i = np.arange(steps)
    first = np.float32(0) + step * i.astype(np.float32)
    last = np.float32(end) - step * (steps - 1 - i).astype(np.float32)
    return np.where(i < steps // 2, first, last).astype(np.float32)


def position_taps(gh, gw, side, merge):
    """(indices int [patches, 4], weights float32 [patches, 4]) in merge order."""
    hs = torch_linspace(side - 1, gh)
    ws = torch_linspace(side - 1, gw)
    rows, cols = merge_order(gh, gw, merge)
    idx, wts = [], []
    for r, c in zip(rows, cols):
        h0, w0 = int(hs[r]), int(ws[c])
        h1, w1 = min(h0 + 1, side - 1), min(w0 + 1, side - 1)
        dh, dw = float(hs[r] - h0), float(ws[c] - w0)
        idx.append([h0 * side + w0, h0 * side + w1, h1 * side + w0, h1 * side + w1])
        wts.append([(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw])
    return np.array(idx, dtype=np.int32), np.array(wts, dtype=np.float32)
