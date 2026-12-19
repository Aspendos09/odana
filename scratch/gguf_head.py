"""Prints a GGUF file's metadata and its tensor list grouped by name pattern.

Input: path to a .gguf file (only the header is read, never the weights; a partly
downloaded first shard works). Output: key = value lines (arrays shortened), then one
line per tensor-name pattern (block number replaced by N) with shape, type and count.
Extending: add type names to GGML_TYPES when a new quant appears.
"""

import re
import struct
import sys
from collections import OrderedDict

# GGUF value type ids -> struct format (scalars only; 8 = string, 9 = array).
SCALAR_FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K",
              12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
              19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
              27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}
ARRAY_PREVIEW = 8  # array elements printed before "..."


def read(f, fmt):
    """Reads one little-endian struct value of format fmt from file f."""
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(size))[0]


def read_string(f):
    """Reads a GGUF string (u64 length + UTF-8 bytes)."""
    return f.read(read(f, "Q")).decode("utf-8", "replace")


def read_value(f, vtype):
    """Reads one GGUF value of type vtype; arrays come back as (count, first items)."""
    if vtype == 8:
        return read_string(f)
    if vtype == 9:
        etype, count = read(f, "I"), read(f, "Q")
        items = [read_value(f, etype) for _ in range(count)]
        return (count, items[:ARRAY_PREVIEW])
    return read(f, SCALAR_FORMATS[vtype])


def main(path):
    """Prints metadata and grouped tensor list of the GGUF file at path."""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "not a GGUF file"
        version, n_tensors, n_kv = read(f, "I"), read(f, "Q"), read(f, "Q")
        print(f"version={version} tensors={n_tensors} kv={n_kv}")
        for _ in range(n_kv):
            key = read_string(f)
            value = read_value(f, read(f, "I"))
            if key.startswith("tokenizer.ggml.") and isinstance(value, tuple):
                value = f"array[{value[0]}]"
            print(f"{key} = {value}")
        groups = OrderedDict()
        for _ in range(n_tensors):
            name = read_string(f)
            dims = [read(f, "Q") for _ in range(read(f, "I"))]
            ttype = GGML_TYPES.get(read(f, "I"), "?")
            read(f, "Q")  # data offset, not needed
            pattern = re.sub(r"blk\.\d+\.", "blk.N.", name)
            key = (pattern, tuple(dims), ttype)
            groups[key] = groups.get(key, 0) + 1
        for (pattern, dims, ttype), count in groups.items():
            print(f"{count:3d} x {pattern:45s} {list(dims)} {ttype}")


if __name__ == "__main__":
    main(sys.argv[1])
