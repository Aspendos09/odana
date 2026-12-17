"""Prints a GGUF file's scalar metadata whose key contains a filter (header
only; arrays print their length). Usage: gguf_keys.py FILE [filter]."""

import struct
import sys

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_string(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def skip_value(f, t: int):
    if t in SCALAR:
        fmt = SCALAR[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if t == 8:
        return read_string(f)
    if t == 9:
        (sub,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        values = [skip_value(f, sub) for _ in range(n)]
        return values if n <= 64 else f"[array of {n}]"
    raise ValueError(t)


with open(sys.argv[1], "rb") as f:
    f.read(8)
    tensors, kvs = struct.unpack("<QQ", f.read(16))
    for _ in range(kvs):
        key = read_string(f)
        (t,) = struct.unpack("<I", f.read(4))
        value = skip_value(f, t)
        if len(sys.argv) < 3 or sys.argv[2] in key:
            print(key, "=", value)
    # Tensor infos: name, dims, ggml type (printed when the name matches).
    for _ in range(tensors):
        name = read_string(f)
        (n_dims,) = struct.unpack("<I", f.read(4))
        dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
        ttype, _offset = struct.unpack("<IQ", f.read(12))
        if len(sys.argv) > 3 and sys.argv[3] in name:
            print(name, dims, "type", ttype)
