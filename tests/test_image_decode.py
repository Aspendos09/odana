"""Image file decoding (core/vision/image_decode, ARCHITECTURE 4.8): PNG and
PPM files to RGB8, through the native library's C API (ctypes, CPU only).

What it checks: PNGs written here with Python's zlib (no image library),
covering every color type (gray, RGB, palette, gray + alpha, RGBA), bit
depths 8 and 16, all five scanline filters (the encoder side is written
here, so the decoder's unfiltering is checked), and the three deflate block
kinds (stored, fixed Huffman, dynamic Huffman), with the image data split
over several IDAT chunks. Alpha is dropped and 16-bit samples keep their
high byte (Pillow's convert("RGB")). A P6 PPM. Truncated, interlaced and
non-image files are refused.

Extending: JPEG (needs a decoder; ARCHITECTURE 4.8 asks the owner about
stb_image) adds cases here.
"""

import ctypes
import struct
import zlib

import numpy as np
import pytest

I32 = ctypes.c_int32
U8P = ctypes.POINTER(ctypes.c_uint8)
I32P = ctypes.POINTER(ctypes.c_int32)


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    from tools import build

    try:
        paths = build.build_native(tmp_path_factory.mktemp("image_decode"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    lib = ctypes.CDLL(str(paths["lib"]))
    lib.odana_image_info.restype = I32
    lib.odana_image_info.argtypes = [U8P, ctypes.c_double, I32P]
    lib.odana_image_decode.restype = I32
    lib.odana_image_decode.argtypes = [U8P, ctypes.c_double, U8P, ctypes.c_double]
    return lib


def decode(lib, data: bytes):
    """(rgb [h, w, 3] uint8) or None when refused."""
    buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
    size = np.zeros(2, np.int32)
    if lib.odana_image_info(buf, len(data), size.ctypes.data_as(I32P)) != 0:
        return None
    w, h = int(size[0]), int(size[1])
    out = np.zeros((h, w, 3), np.uint8)
    if lib.odana_image_decode(buf, len(data), out.ctypes.data_as(U8P), out.size) != 0:
        return None
    return out


def chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def filter_rows(raw: np.ndarray, bpp: int, filters) -> bytes:
    """raw: [h, row_bytes] uint8 scanlines; filters: one type per row."""
    out = bytearray()
    prev = np.zeros(raw.shape[1], np.int32)
    for y, f in enumerate(filters):
        row = raw[y].astype(np.int32)
        enc = np.zeros_like(row)
        for i in range(len(row)):
            a = row[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            pred = [0, a, b, (a + b) // 2, paeth(a, b, c)][f]
            enc[i] = (row[i] - pred) & 0xFF
        out.append(f)
        out += bytes(enc.astype(np.uint8))
        prev = row
    return bytes(out)


def png(pixels: np.ndarray, color_type: int, depth: int, strategy, palette=None, interlace=0):
    """PNG bytes of pixels [h, w, channels] (uint8 or uint16 samples, or
    palette indices for color type 3)."""
    h, w = pixels.shape[:2]
    channels = pixels.shape[2]
    if depth == 16:
        raw = pixels.astype(">u2").reshape(h, w * channels).view(np.uint8).reshape(h, -1)
    else:
        raw = pixels.astype(np.uint8).reshape(h, w * channels)
    bpp = max(1, channels * depth // 8)
    filters = [y % 5 for y in range(h)]  # every filter type
    data = filter_rows(raw, bpp, filters)
    comp = zlib.compressobj(level=strategy[0], strategy=strategy[1])
    stream = comp.compress(data) + comp.flush()
    ihdr = struct.pack(">IIBBBBB", w, h, depth, color_type, 0, 0, interlace)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
    if palette is not None:
        out += chunk(b"PLTE", bytes(palette.astype(np.uint8).reshape(-1)))
    third = max(1, len(stream) // 3)
    for i in range(0, len(stream), third):  # several IDAT chunks
        out += chunk(b"IDAT", stream[i : i + third])
    return out + chunk(b"IEND", b"")


STRATEGIES = {
    "stored": (0, zlib.Z_DEFAULT_STRATEGY),
    "fixed": (6, zlib.Z_FIXED),
    "dynamic": (9, zlib.Z_DEFAULT_STRATEGY),
}


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("color_type", [0, 2, 4, 6])
def test_png_8bit(lib, strategy, color_type):
    rng = np.random.default_rng(color_type)
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    # Smooth plus noise, so the dynamic Huffman tables are non-trivial.
    h, w = 13, 21
    base = (np.arange(w)[None, :, None] * 9 + np.arange(h)[:, None, None] * 5) % 256
    pixels = (base + rng.integers(0, 4, (h, w, channels))) % 256
    out = decode(lib, png(pixels, color_type, 8, STRATEGIES[strategy]))
    color = pixels[..., :1] if color_type in (0, 4) else pixels[..., :3]
    expected = np.repeat(color, 3, axis=2) if color.shape[2] == 1 else color
    np.testing.assert_array_equal(out, expected.astype(np.uint8))


def test_png_16bit_rgb(lib):
    pixels = np.random.default_rng(1).integers(0, 65536, (5, 7, 3))
    out = decode(lib, png(pixels, 2, 16, STRATEGIES["dynamic"]))
    np.testing.assert_array_equal(out, (pixels >> 8).astype(np.uint8))


def test_png_palette(lib):
    rng = np.random.default_rng(2)
    palette = rng.integers(0, 256, (16, 3))
    index = rng.integers(0, 16, (9, 11, 1))
    out = decode(lib, png(index, 3, 8, STRATEGIES["fixed"], palette=palette))
    np.testing.assert_array_equal(out, palette[index[..., 0]].astype(np.uint8))


def test_ppm(lib):
    pixels = np.random.default_rng(3).integers(0, 256, (6, 4, 3), dtype=np.uint8)
    data = b"P6\n# comment\n4 6\n255\n" + pixels.tobytes()
    np.testing.assert_array_equal(decode(lib, data), pixels)


def test_refuses_bad_files(lib):
    good = png(np.zeros((4, 4, 3)), 2, 8, STRATEGIES["dynamic"])
    assert decode(lib, good[:-30]) is None  # truncated
    assert decode(lib, png(np.zeros((4, 4, 3)), 2, 8, STRATEGIES["stored"], interlace=1)) is None
    assert decode(lib, b"not an image at all") is None
