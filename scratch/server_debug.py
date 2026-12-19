"""Debug the byte-vocab tiny model: token round trips and the greedy ids.

Usage: .venv/bin/python scratch/server_debug.py
"""

import ctypes
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import tiny_qwen35  # noqa: E402
from tools import build  # noqa: E402

tmp = Path(tempfile.mkdtemp())
native = build.build_native(tmp / "n")
model = tiny_qwen35.write(tmp / "m.gguf", byte_vocab=True)
lib = ctypes.CDLL(str(native["lib"]))
lib.odana_model_load.argtypes = [ctypes.c_char_p]
lib.odana_tokenize.argtypes = [ctypes.c_char_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_double]
lib.odana_tokenize.restype = ctypes.c_double
lib.odana_token_text.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_double]
lib.odana_token_text.restype = ctypes.c_double
lib.odana_chat_render.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_double]
lib.odana_chat_render.restype = ctypes.c_double
lib.odana_model_forward.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
assert lib.odana_model_load(str(model).encode()) == 0

ids = (ctypes.c_int32 * 4096)()
for text in ["é<|im_end|>", "abc"]:
    raw = text.encode()
    n = int(lib.odana_tokenize(raw, len(raw), ids, 4096))
    print(repr(text), "->", list(ids[:n]))
piece = ctypes.create_string_buffer(64)
for t in [0xC3, 0xA9, 0xEF, 255, 97]:
    k = int(lib.odana_token_text(t, piece, 64))
    print(t, piece.raw[:k])

req = {"messages": [{"role": "user", "content": "Write a sort function."}], "enable_thinking": True}
buf = ctypes.create_string_buffer(1 << 16)
n = int(lib.odana_chat_render(json.dumps(req).encode(), buf, 1 << 16))
prompt = buf.raw[:n]
count = int(lib.odana_tokenize(prompt, len(prompt), ids, 4096))
print("prompt", prompt[-40:], count, list(ids[count - 6 : count]))
print("first greedy", lib.odana_model_forward(ids, count, 0))

lib.odana_chat_parse.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_double]
lib.odana_chat_parse.restype = ctypes.c_double
out = ctypes.create_string_buffer(1 << 16)
for t in ['a�b', 'xéy']:
    k = int(lib.odana_chat_parse(t.encode(), b'', 1, out, 1 << 16))
    print('parse', repr(t), out.raw[:k])

lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
token = lib.odana_model_forward(ids, count, 0)
gen = []
while len(gen) < 24:
    if token == 255:
        break
    gen.append(token)
    token = lib.odana_model_step(token, count + len(gen) - 1)
txt = b''
for t in gen:
    txt += piece.raw[: int(lib.odana_token_text(t, piece, 64))]
print('gen', gen, txt)
s = txt.decode('utf-8', errors='replace')
k = int(lib.odana_chat_parse(s.encode(), b'', 1, out, 1 << 16))
print('parsed', out.raw[:k])
