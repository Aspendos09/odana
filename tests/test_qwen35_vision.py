"""Qwen3.5 vision encoder (core/models/qwen35_vision, ARCHITECTURE 4.8) on the
CPU reference backend equals the float64 numpy oracle
(tests/qwen35_vision_reference.py) on a tiny random mmproj
(tests/tiny_qwen35_vision.py).

What it checks, through the native library (ctypes):
  - odana_vision_encode on merge-ordered patch rows of two grids (square-ish
    and tall, so row and column RoPE angles and position taps differ) gives
    the oracle's [tokens, projection_dim] within float32 error.
  - odana_vision_encode_image on an RGB8 image: preprocessing (smart resize
    with the encoder's factor, bicubic, normalization) and the encoder,
    against tests/image_reference + the oracle.
  - A grid that is not a multiple of the merge size is refused.
  - CLI smoke run (CPU): odana --mmproj --image on a tiny qwen35 model whose
    width the tiny encoder projects to: the image is encoded (its token grid
    is reported) and text is generated; a width mismatch is refused.

Backends: the CPU reference and Vulkan exact on Lavapipe (ODANA_VK_DEVICE=cpu,
never the real GPU), with the BF16 matvec (ODANA_VK_BF16_GEMM=0) and the
default tiled GEMM (mul_mm_bf16.comp).

Extending: Vulkan --fast vision kernels get their own rounding-aware cases.
"""

import ctypes
import os

import numpy as np
import pytest

from tests import image_reference
from tests import tiny_qwen35_vision as tiny
from tests.qwen35_vision_reference import Qwen35VisionReference

# max |engine - oracle| / max |oracle|; float32 sums over <= 128 values.
TOLERANCE = 1e-5
FAST_TOLERANCE = 5e-3  # FP16 products in mul_mm_bf16_f16 / full_attention_f16
F32P = ctypes.POINTER(ctypes.c_float)
I32 = ctypes.c_int32
U8P = ctypes.POINTER(ctypes.c_uint8)


@pytest.fixture(
    scope="module", params=["cpu", "vulkan", "vulkan_bf16_gemm", "vulkan_fast"]
)
def setup(tmp_path_factory, request):
    from tools import build

    vulkan = request.param.startswith("vulkan")
    fast = request.param == "vulkan_fast"
    gemm = request.param != "vulkan"  # mul_mm_bf16 (default) or --fast FP16
    try:
        if vulkan:
            paths = build.build_vulkan(tmp_path_factory.mktemp("vision_vk"))
        else:
            paths = build.build_native(tmp_path_factory.mktemp("vision"))
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")
    lib = ctypes.CDLL(str(paths["lib"]))
    lib.odana_vision_load.restype = I32
    lib.odana_vision_load.argtypes = [ctypes.c_char_p, I32]
    lib.odana_vision_error.restype = ctypes.c_double
    lib.odana_vision_error.argtypes = [ctypes.c_char_p, ctypes.c_double]
    lib.odana_vision_encode.restype = ctypes.c_double
    lib.odana_vision_encode.argtypes = [F32P, I32, I32, F32P, ctypes.c_double]
    lib.odana_vision_encode_image.restype = ctypes.c_double
    lib.odana_vision_encode_image.argtypes = [
        U8P, I32, I32, ctypes.c_double, ctypes.c_double, F32P, ctypes.c_double,
    ]
    lib.odana_image_resize.restype = I32
    lib.odana_image_resize.argtypes = [U8P, I32, I32, U8P, I32, I32]
    path = tiny.write(tmp_path_factory.mktemp("mmproj") / "tiny-mmproj.gguf")
    saved = os.environ.get("ODANA_VK_DEVICE")
    os.environ["ODANA_VK_DEVICE"] = "cpu"  # Lavapipe, never the real GPU
    os.environ["ODANA_VK_BF16_GEMM"] = "1" if gemm else "0"
    try:
        status = lib.odana_vision_load(
            str(path).encode(), 2 if fast else (1 if vulkan else 0)
        )
    finally:
        if saved is None:
            del os.environ["ODANA_VK_DEVICE"]
        else:
            os.environ["ODANA_VK_DEVICE"] = saved
    if status != 0:
        message = ctypes.create_string_buffer(512)
        lib.odana_vision_error(message, 512)
        pytest.fail(f"vision load failed: {message.value.decode()}")
    tol = FAST_TOLERANCE if fast else TOLERANCE
    return lib, Qwen35VisionReference(str(path)), tol


def close(actual, expected, tol):
    err = np.abs(actual - expected).max() / np.abs(expected).max()
    assert err < tol, f"relative error {err:.3g}"


@pytest.mark.parametrize("gh, gw", [(4, 6), (6, 2)])
def test_encode_patches(setup, gh, gw):
    lib, oracle, tol = setup
    rng = np.random.default_rng(gh * 10 + gw)
    rgb = rng.integers(0, 256, (gh * tiny.PATCH, gw * tiny.PATCH, 3), dtype=np.uint8)
    patches = image_reference.merged_patches(rgb, tiny.PATCH, tiny.MERGE, tiny.MEAN, tiny.STD)
    tokens = gh * gw // (tiny.MERGE * tiny.MERGE)
    out = np.zeros((tokens, tiny.PROJ), np.float32)
    got = lib.odana_vision_encode(
        patches.ctypes.data_as(F32P), gh, gw, out.ctypes.data_as(F32P), out.size
    )
    assert got == out.size
    close(out, oracle.encode(patches, gh, gw), tol)


def test_encode_image(setup):
    lib, oracle, tol = setup
    h, w, min_px, max_px = 27, 45, 256, 1024
    rgb = np.random.default_rng(9).integers(0, 256, (h, w, 3), dtype=np.uint8)
    factor = tiny.PATCH * tiny.MERGE
    oh, ow = image_reference.smart_resize(h, w, factor, min_px, max_px)
    # Resize with the native code (checked against Pillow's algorithm in
    # test_image_prep within one level), so the encoder is compared exactly.
    resized = np.zeros((oh, ow, 3), np.uint8)
    assert lib.odana_image_resize(rgb.ctypes.data_as(U8P), w, h, resized.ctypes.data_as(U8P), ow, oh) == 0
    patches = image_reference.merged_patches(resized, tiny.PATCH, tiny.MERGE, tiny.MEAN, tiny.STD)
    gh, gw = oh // tiny.PATCH, ow // tiny.PATCH
    expected = oracle.encode(patches, gh, gw)
    out = np.zeros(expected.shape, np.float32)
    got = lib.odana_vision_encode_image(
        rgb.ctypes.data_as(U8P), w, h, min_px, max_px, out.ctypes.data_as(F32P), out.size
    )
    assert got == out.size
    close(out, expected, tol)


def test_refuses_odd_grid(setup):
    lib, _, _ = setup
    patches = np.zeros((3 * 4, 3 * tiny.PATCH * tiny.PATCH), np.float32)
    out = np.zeros(64, np.float32)
    assert lib.odana_vision_encode(patches.ctypes.data_as(F32P), 3, 4, out.ctypes.data_as(F32P), 64) < 0


def test_cli_with_image(tmp_path):
    import struct
    import subprocess
    import zlib

    from tests import tiny_qwen35
    from tools import build

    try:
        paths = build.build_native(tmp_path / "cli")
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    model = tiny_qwen35.write(tmp_path / "tiny35.gguf", byte_vocab=True)
    mmproj = tiny.write(tmp_path / "mmproj.gguf", proj=tiny_qwen35.HIDDEN)
    wrong = tiny.write(tmp_path / "mmproj-wrong.gguf")
    h, w = 40, 72
    rgb = np.random.default_rng(1).integers(0, 256, (h, w, 3), dtype=np.uint8)
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(kind, payload):
        crc = struct.pack(">I", zlib.crc32(kind + payload))
        return struct.pack(">I", len(payload)) + kind + payload + crc

    image = tmp_path / "img.png"
    image.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )

    def run(proj_file, img_path=image):
        return subprocess.run(
            [str(paths["cli"]), str(model), "describe", "4", "--mmproj", str(proj_file),
             "--image", str(img_path), "--image-tokens", "64"],
            capture_output=True, text=True, errors="replace", timeout=300,
        )

    ok = run(mmproj)
    assert ok.returncode == 0, ok.stderr
    assert "[image " in ok.stderr and "tokens, encoded" in ok.stderr
    import base64
    from tests.test_server_image import _jpeg

    jpg = tmp_path / "img.jpg"
    jpg.write_bytes(base64.b64decode(_jpeg(3).split(",", 1)[1]))
    ok_jpg = run(mmproj, jpg)
    assert ok_jpg.returncode == 0, ok_jpg.stderr
    assert "[image " in ok_jpg.stderr and "tokens, encoded" in ok_jpg.stderr
    bad = run(wrong)
    assert bad.returncode == 1 and "model's width" in bad.stderr

