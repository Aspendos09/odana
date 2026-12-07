"""Image preprocessing (core/vision/image_prep, ARCHITECTURE 4.8) equals the
numpy reference (tests/image_reference.py).

What it checks, through the native library's C API (ctypes, CPU only):
  - smart_resize on shapes that hit each branch: plain rounding (including a
    half-to-even tie), the max_pixels clamp, the min_pixels clamp.
  - Bicubic resize, shrinking (antialiased support) and growing, within one
    uint8 level of the reference (float sums in another order may round a
    .5 the other way).
  - Merge-ordered normalized patch rows, exactly up to float32 rounding.
  - Patch positions and the 4 bilinear position-table taps.

Small images only, so the module runs in about the time of one build.

Extending: other processors (Gemma 4, Inkling) add cases with their own
factor, mean / std and pooling.
"""

import ctypes

import numpy as np
import pytest

from tests import image_reference as ref

FACTOR = 32  # Qwen3.5: patch 16 x merge 2
PATCH = 16
MERGE = 2
SIDE = 48  # Qwen3.5 position table: 48 x 48
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)
I32 = ctypes.c_int32
F32P = ctypes.POINTER(ctypes.c_float)
I32P = ctypes.POINTER(ctypes.c_int32)
U8P = ctypes.POINTER(ctypes.c_uint8)


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    from tools import build

    try:
        paths = build.build_native(tmp_path_factory.mktemp("image_prep"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    lib = ctypes.CDLL(str(paths["lib"]))
    lib.odana_image_smart_resize.restype = I32
    lib.odana_image_smart_resize.argtypes = [I32, I32, I32, ctypes.c_double, ctypes.c_double, I32P]
    lib.odana_image_resize.restype = I32
    lib.odana_image_resize.argtypes = [U8P, I32, I32, U8P, I32, I32]
    lib.odana_image_patches.restype = I32
    lib.odana_image_patches.argtypes = [U8P, I32, I32, I32, I32, F32P, F32P, F32P]
    lib.odana_image_position_taps.restype = I32
    lib.odana_image_position_taps.argtypes = [I32, I32, I32, I32, I32P, F32P, I32P, I32P]
    return lib


def ptr(a, kind):
    return a.ctypes.data_as(kind)


@pytest.mark.parametrize(
    "h, w, min_pixels, max_pixels",
    [
        (300, 400, 4096, 1 << 20),  # rounding only
        (48, 112, 1024, 1 << 20),  # 48 / 32 = 1.5 and 112 / 32 = 3.5: ties
        (2000, 3000, 4096, 1 << 20),  # max_pixels clamp
        (20, 30, 65536, 1 << 24),  # min_pixels clamp
    ],
)
def test_smart_resize(lib, h, w, min_pixels, max_pixels):
    out = np.zeros(2, np.int32)
    assert lib.odana_image_smart_resize(w, h, FACTOR, min_pixels, max_pixels, ptr(out, I32P)) == 0
    assert tuple(out) == ref.smart_resize(h, w, FACTOR, min_pixels, max_pixels)[::-1]


@pytest.mark.parametrize("h, w, oh, ow", [(53, 71, 32, 64), (19, 23, 64, 32)])
def test_resize_bicubic(lib, h, w, oh, ow):
    rgb = np.random.default_rng(h).integers(0, 256, (h, w, 3), dtype=np.uint8)
    out = np.zeros((oh, ow, 3), np.uint8)
    assert lib.odana_image_resize(ptr(rgb, U8P), w, h, ptr(out, U8P), ow, oh) == 0
    expected = ref.resize_bicubic(rgb, oh, ow)
    assert np.abs(out.astype(int) - expected.astype(int)).max() <= 1


def test_merged_patches(lib):
    h, w = 64, 96
    rgb = np.random.default_rng(3).integers(0, 256, (h, w, 3), dtype=np.uint8)
    rows = (h // PATCH) * (w // PATCH)
    out = np.zeros((rows, 3 * PATCH * PATCH), np.float32)
    mean = np.array(MEAN, np.float32)
    std = np.array(STD, np.float32)
    assert (
        lib.odana_image_patches(
            ptr(rgb, U8P), w, h, PATCH, MERGE, ptr(mean, F32P), ptr(std, F32P), ptr(out, F32P)
        )
        == 0
    )
    np.testing.assert_allclose(out, ref.merged_patches(rgb, PATCH, MERGE, MEAN, STD), atol=1e-6)


@pytest.mark.parametrize("gh, gw", [(4, 6), (10, 2)])
def test_position_taps(lib, gh, gw):
    n = gh * gw
    idx = np.zeros((n, 4), np.int32)
    wts = np.zeros((n, 4), np.float32)
    rows = np.zeros(n, np.int32)
    cols = np.zeros(n, np.int32)
    assert (
        lib.odana_image_position_taps(
            gh, gw, SIDE, MERGE, ptr(idx, I32P), ptr(wts, F32P), ptr(rows, I32P), ptr(cols, I32P)
        )
        == 0
    )
    ref_idx, ref_wts = ref.position_taps(gh, gw, SIDE, MERGE)
    ref_rows, ref_cols = ref.merge_order(gh, gw, MERGE)
    np.testing.assert_array_equal(rows, ref_rows)
    np.testing.assert_array_equal(cols, ref_cols)
    # Zero-weight taps may point at either neighbour; compare weighted tables.
    table = np.random.default_rng(5).standard_normal(SIDE * SIDE)
    np.testing.assert_allclose(
        (table[idx] * wts).sum(1), (table[ref_idx] * ref_wts).sum(1), rtol=1e-5, atol=1e-6
    )
