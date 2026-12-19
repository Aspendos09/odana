"""Prints a GGUF's metadata and per-role tensor type counts without the gguf
package (which rejects ggml types newer than it knows). Reads the header only.
usage: gguf_raw_header.py model.gguf"""
import re
import struct
import sys
from collections import Counter

# GGUF metadata value types (gguf spec).
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9


def read(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def read_str(f):
    return f.read(read(f, "<Q")).decode("utf-8", "replace")


def read_value(f, t):
    if t in SCALARS:
        return read(f, SCALARS[t])
    if t == STRING:
        return read_str(f)
    if t == ARRAY:
        et, n = read(f, "<I"), read(f, "<Q")
        vals = [read_value(f, et) for _ in range(n)]
        return vals if n <= 16 else f"[{n} items] {vals[:8]}..."
    raise ValueError(f"metadata type {t}")


with open(sys.argv[1], "rb") as f:
    assert f.read(4) == b"GGUF"
    version, n_tensors, n_kv = read(f, "<I"), read(f, "<Q"), read(f, "<Q")
    for _ in range(n_kv):
        key = read_str(f)
        val = read_value(f, read(f, "<I"))
        if key.startswith("tokenizer.ggml.") and key.split(".")[-1] in ("tokens", "scores", "token_type", "merges"):
            continue
        if key == "tokenizer.chat_template":
            val = f"<{len(val)} chars>"
        print(key, "=", val)
    roles = Counter()
    shapes = {}
    for _ in range(n_tensors):
        name = read_str(f)
        dims = [read(f, "<Q") for _ in range(read(f, "<I"))]
        ttype = read(f, "<I")
        read(f, "<Q")  # offset
        role = re.sub(r"blk\.\d+\.", "", name)
        roles[(role, ttype)] += 1
        shapes.setdefault(role, dims)
    for (role, ttype), n in sorted(roles.items()):
        print(f"{role:40s} type {ttype:3d} x{n:3d} {shapes[role]}")
