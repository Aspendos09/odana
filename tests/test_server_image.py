"""Images in the OpenAI chat API (ARCHITECTURE 4.8, 4.9 A): odana_server
--mmproj on the tiny byte-vocabulary qwen35 model and a tiny encoder that
projects to its width, CPU only.

What it checks:
  - a user message with an image_url part (data:image/png;base64) gets a 200
    reply;
  - the same conversation with one more turn reuses the prefix (the image's
    positions in the cached token list are distinct pseudo ids) and still
    answers; a different image in the same place is not taken from the cache
    (the reply is computed, no error);
  - without --mmproj, or with a non-data URL or bad base64, the request is a
    400 with a reason;
  - the reserved image marker inside any text field is a 400 (it used to
    index past the request's images), with or without --mmproj;
  - a new image after the same system prompt reuses the system+tools
    checkpoint (usage.prompt_tokens_details.cached_tokens);
  - more images than the server keeps encoded, then a reused one, still work;
  - images in the system message and two user turns are each collected once.

Extending: an exact-reply check against the C API once odana_vision_* and
odana_model_forward_embeddings are driven with the server's prompt layout.
"""

import base64
import json
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib

import numpy as np
import pytest

from tests import tiny_qwen35
from tests import tiny_qwen35_vision as tiny_vision

READY_LINE = "listening on"
START_TIMEOUT_S = 60


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    from tools import build

    try:
        return build.build_native(tmp_path_factory.mktemp("srvimg"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"toolchain missing: {error}")


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("srvimg_models")
    model = tiny_qwen35.write(d / "tiny.gguf", byte_vocab=True)
    mmproj = tiny_vision.write(d / "mmproj.gguf", proj=tiny_qwen35.HIDDEN)
    return model, mmproj


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(native, args):
    port = _free_port()
    proc = subprocess.Popen(
        [str(native["server"]), *map(str, args), "--port", str(port)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
    )
    deadline = time.monotonic() + START_TIMEOUT_S
    lines = []
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line)
        if READY_LINE in line:
            return proc, f"http://127.0.0.1:{port}"
    proc.kill()
    pytest.fail("server did not start: " + "".join(lines))


@pytest.fixture()
def server(native, files):
    proc, url = _start(native, [files[0], "--mmproj", files[1]])
    yield url
    proc.terminate()
    proc.wait(timeout=10)


@pytest.fixture()
def plain_server(native, files):
    proc, url = _start(native, [files[0]])
    yield url
    proc.terminate()
    proc.wait(timeout=10)


def _post(url, body):
    request = urllib.request.Request(
        url + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def _png(seed, h=40, w=72):
    rgb = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(kind, payload):
        crc = struct.pack(">I", zlib.crc32(kind + payload))
        return struct.pack(">I", len(payload)) + kind + payload + crc

    data = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(data).decode()


def _jpeg(seed, h=40, w=72):
    """Minimal valid baseline 4:4:4 JPEG (w, h multiples of 8) for tests."""
    assert w % 8 == 0 and h % 8 == 0
    bits_dc = bytes([1, 1] + [0] * 14)
    bits_ac = bytes([1] + [0] * 15)
    dqt = b"\xff\xdb" + struct.pack(">HB", 67, 0) + bytes([8] * 64)
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, h, w, 3) + bytes([1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0])
    dht_dc = b"\xff\xc4" + struct.pack(">HB", 21, 0x00) + bits_dc + bytes([0x00, 0x04])
    dht_ac = b"\xff\xc4" + struct.pack(">HB", 20, 0x10) + bits_ac + bytes([0x00])
    sos = b"\xff\xda" + struct.pack(">HB", 12, 3) + bytes([1, 0, 2, 0, 3, 0, 0, 63, 0])
    # Encode first MCU with seed-dependent 4-bit DC diffs (Y, Cb, Cr) and the
    # rest with DC diff 0 + AC EOB (0).
    stream = bytearray()
    acc, nbits = 0, 0

    def push(val, n):
        nonlocal acc, nbits
        acc = (acc << n) | (val & ((1 << n) - 1))
        nbits += n
        while nbits >= 8:
            nbits -= 8
            b = (acc >> nbits) & 0xFF
            stream.append(b)
            if b == 0xFF:
                stream.append(0x00)

    for c in range(3):
        push(0b10, 2)  # DC category 4
        push((seed * 5 + c * 3) & 0xF, 4)
        push(0, 1)  # AC EOB
    for _ in range((w // 8) * (h // 8) - 1):
        for _ in range(3):
            push(0, 2)  # DC diff 0 + AC EOB
    if nbits > 0:
        push((1 << (8 - nbits)) - 1, 8 - nbits)
    data = b"\xff\xd8" + dqt + sof0 + dht_dc + dht_ac + sos + bytes(stream) + b"\xff\xd9"
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def _body(url, turns=()):
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "describe"},
    ]}]
    for reply, question in turns:
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": question}]
    return {"model": "tiny", "messages": messages, "max_tokens": 4, "temperature": 0}


def test_image_reply_and_prefix_reuse(server):
    status, reply = _post(server, _body(_png(1)))
    assert status == 200, reply
    text = reply["choices"][0]["message"]["content"] or ""
    status, second = _post(server, _body(_png(1), [(text, "more")]))
    assert status == 200, second
    status, other = _post(server, _body(_png(2), [(text, "more")]))
    assert status == 200, other
    status, jpg_reply = _post(server, _body(_jpeg(1)))
    assert status == 200, jpg_reply


def test_image_errors(server, plain_server):
    status, reply = _post(plain_server, _body(_png(1)))
    assert status == 400 and "mmproj" in reply["error"]["message"]
    status, reply = _post(server, _body("https://example.com/a.png"))
    assert status == 400 and "data:" in reply["error"]["message"]
    status, reply = _post(server, _body("data:image/png;base64,!!!notbase64"))
    assert status == 400 and "image" in reply["error"]["message"]
    bad_jpg = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff\x00").decode()
    status, reply = _post(server, _body(bad_jpg))
    assert status == 400 and "image" in reply["error"]["message"]


MARKER = "\x1dodana-image\x1d"  # chat_template.h kImageMarker
# A system prompt long enough that its cached tokens are unmistakable.
SYSTEM_PROMPT = "You are a careful assistant. " * 8
# More distinct images than the server keeps encoded (chat_api.cpp
# kMaxCachedImages), so some are evicted and must be re-encoded on reuse.
MANY_IMAGES = 18


def _text_body(messages):
    return {"model": "tiny", "messages": messages, "max_tokens": 2, "temperature": 0}


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "a" + MARKER + "b"}],
    [{"role": "system", "content": MARKER}, {"role": "user", "content": "hi"}],
    [{"role": "user", "content": "q"},
     {"role": "assistant", "content": "", "tool_calls": [{"function": {
         "name": "f", "arguments": {"p": MARKER}}}]},
     {"role": "tool", "content": "out"}],
    # reasoning is rendered only after the last user query, and trimmed like
    # Python's str.strip (which drops \x1d), so the marker sits inside text
    [{"role": "user", "content": "q"},
     {"role": "assistant", "content": "x", "reasoning_content": "r" + MARKER + "r"}],
    [{"role": "user", "content": "q"}, {"role": "assistant", "content": "x"},
     {"role": "tool", "content": "tool output " + MARKER}],
], ids=["user", "system", "tool_args", "reasoning", "tool_result"])
def test_reserved_marker_in_text_is_refused(server, plain_server, messages):
    """The image marker inside any text is a 400, never an out-of-range image."""
    for url in (server, plain_server):
        status, reply = _post(url, _text_body(messages))
        assert status == 400, reply
        assert "marker" in reply["error"]["message"]
        status, reply = _post(url, _text_body([{"role": "user", "content": "hi"}]))
        assert status == 200, reply  # the server survived


def test_system_prefix_is_cached_with_images(server):
    """A new image after the same system prompt reuses the system checkpoint."""
    def body(seed):
        return {"model": "tiny", "max_tokens": 2, "temperature": 0, "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": _png(seed)}},
                {"type": "text", "text": "describe"}]}]}

    status, first = _post(server, body(10))
    assert status == 200, first
    status, second = _post(server, body(11))
    assert status == 200, second
    cached = second["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached >= len(SYSTEM_PROMPT) // 2, second["usage"]  # byte vocabulary


def test_many_images_then_reuse(server):
    """Past the image cache size, earlier images are re-encoded on reuse."""
    for seed in range(MANY_IMAGES):
        status, reply = _post(server, _body(_png(100 + seed)))
        assert status == 200, reply
    status, reply = _post(server, _body(_png(100), [("ok", "more")]))
    assert status == 200, reply


def test_images_in_two_turns(server):
    """Images in two user turns (and the system message) are each collected
    once, in prompt order: the template used to collect the last query's
    image twice, out of order, which the marker count now refuses."""
    def image(seed):
        return {"type": "image_url", "image_url": {"url": _png(seed)}}

    body = {"model": "tiny", "max_tokens": 2, "temperature": 0, "messages": [
        {"role": "system", "content": [image(19), {"type": "text", "text": "s"}]},
        {"role": "user", "content": [image(20), {"type": "text", "text": "one"}]},
        {"role": "assistant", "content": "x"},
        {"role": "user", "content": [image(21), {"type": "text", "text": "two"}]}]}
    status, reply = _post(server, body)
    assert status == 200, reply
