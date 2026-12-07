"""Inkling 2 vision encoder (inkling2v, ARCHITECTURE 4.9 C) on CPU and Vulkan
(exact + --fast on Lavapipe) equals the float64 numpy oracle on a tiny random
mmproj (tests/tiny_inkling2_vision.py), plus CLI smoke test on tiny Inkling2.
"""

import ctypes
import os
import struct
import subprocess
import zlib

import numpy as np
import pytest

from tests import image_reference
from tests import tiny_inkling
from tests import tiny_inkling2_vision as tiny
from tests.inkling2_vision_reference import Inkling2VisionReference

TOLERANCE = 1e-5
FAST_TOLERANCE = 5e-3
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
    gemm = request.param != "vulkan"
    try:
        if vulkan:
            paths = build.build_vulkan(tmp_path_factory.mktemp("ink_vis_vk"))
        else:
            paths = build.build_native(tmp_path_factory.mktemp("ink_vis"))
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
    path = tiny.write(tmp_path_factory.mktemp("ink_mmproj") / "tiny-inkling-mmproj.gguf")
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
    return lib, Inkling2VisionReference(str(path)), tol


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


def test_cli_with_inkling2_image(tmp_path):
    import os
    from tests.test_vk_quant_types import _device, _windows_path
    from tools import build

    gpu = _device() == "gpu"
    try:
        paths = build.build_vulkan_win(tmp_path / "ink_cli") if gpu else build.build_vulkan(tmp_path / "ink_cli")
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"Vulkan toolchain not found: {error}")
    model_path = tmp_path / "tiny_ink.gguf"
    tiny_inkling.write(model_path, context=128)
    mmproj = tiny.write(tmp_path / "mmproj.gguf", proj=tiny_inkling.DIM)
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
    convert = _windows_path if gpu else str
    env = os.environ.copy()
    if not gpu:
        env["ODANA_VK_DEVICE"] = "cpu"
    res = subprocess.run(
        [str(paths["cli"]), convert(model_path), "describe", "4", "--vulkan",
         "--mmproj", convert(mmproj), "--image", convert(image), "--image-tokens", "64"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
        timeout=300, env=env,
    )
    assert res.returncode == 0, res.stderr
    assert "[image " in res.stderr and "tokens, encoded" in res.stderr
