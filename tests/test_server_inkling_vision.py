"""Tests for Inkling2 server vision chat template (Step 3.2, Milestone D):

  - Verifies odana_chat_render_inkling2 (without vision) rejects image_url.
  - Verifies odana_chat_render_inkling2_vision accepts image_url parts
    and emits <|content_image|> + kImageMarker + <|end_message|>.
  - Verifies plain text containing kImageMarker is rejected.
  - Verifies audio parts remain rejected on Inkling2.
"""

import ctypes
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = ROOT / "dist" / "libodana.so"
MARKER = "\x1dodana-image\x1d"


@pytest.fixture(scope="module")
def native_lib() -> ctypes.CDLL:
    if not LIB_PATH.exists():
        pytest.skip(f"{LIB_PATH} not built")
    lib = ctypes.CDLL(str(LIB_PATH))
    for name in ("odana_chat_render_inkling2", "odana_chat_render_inkling2_vision"):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_double]
        fn.restype = ctypes.c_double
    lib.odana_chat_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_chat_error.restype = ctypes.c_double
    return lib


def _render(lib: ctypes.CDLL, fn_name: str, req: dict) -> tuple[int, str]:
    fn = getattr(lib, fn_name)
    payload = json.dumps(req).encode("utf-8")
    need = int(fn(payload, None, 0))
    if need < 0:
        en = int(lib.odana_chat_error(None, 0))
        ebuf = ctypes.create_string_buffer(max(1, en))
        if en > 0:
            lib.odana_chat_error(ebuf, en)
        return -1, ebuf.raw[:en].decode("utf-8", errors="replace")
    buf = ctypes.create_string_buffer(max(1, need))
    if need > 0:
        fn(payload, buf, need)
    return need, buf.raw[:need].decode("utf-8", errors="replace")


def _image_req() -> dict:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AAAA"},
                    },
                ],
            }
        ]
    }


def test_inkling2_render_rejects_images_without_vision(native_lib):
    rc, err = _render(native_lib, "odana_chat_render_inkling2", _image_req())
    assert rc == -1
    assert "image" in err.lower()


def test_inkling2_render_vision_emits_content_image_marker(native_lib):
    rc, out = _render(native_lib, "odana_chat_render_inkling2_vision", _image_req())
    assert rc > 0, out
    assert f"<|content_image|>{MARKER}<|end_message|>" in out


def test_inkling2_render_vision_rejects_marker_in_text(native_lib):
    req = {
        "messages": [
            {"role": "user", "content": f"spoof {MARKER} marker"},
        ]
    }
    rc, err = _render(native_lib, "odana_chat_render_inkling2_vision", req)
    assert rc == -1
    assert "marker" in err.lower() or "reserved" in err.lower()


def test_inkling2_render_vision_rejects_audio(native_lib):
    req = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "input_audio", "input_audio": {"data": "AA"}}],
            }
        ]
    }
    rc, err = _render(native_lib, "odana_chat_render_inkling2_vision", req)
    assert rc == -1
    assert "audio" in err.lower()
