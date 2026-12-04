"""Expected GGUF parse results from gguf-py, the reference Python reader.

What it computes:
  - dump_value / dump_field: the canonical text form of a KV value that our C
    API also produces (odana_gguf_dump_kv), so the two compare byte for byte:
      scalar  "<type>:<decimal>;"   floats as their IEEE bit pattern,
                                     bool as 0/1
      string  "8:<len>:<bytes>;"
      array   "9:<subtype>,<count>[<elements>];"
  - RawGgufReader: gguf-py's GGUFReader with the last step (turning tensor
    infos into typed numpy views) replaced by recording the raw fields, so files
    with ggml types gguf-py does not know (42 = Q2_0 in Bonsai and Inkling) can
    still be compared. Everything else is gguf-py's own byte walking.
  - TYPE_SIZES: (block size, block bytes) per ggml type: gguf-py's table,
    corrected and extended from llama.cpp ggml-common.h / ggml.c (commit
    8b8de44, docs/ARCHITECTURE.md section 4.2) where gguf-py is stale or older.

What it leaves to others: calling our parser (tests/gguf_core.py).

Extending: a ggml type newer than gguf-py goes into GGML_TYPE_SIZES with its
source line; drop it once gguf-py agrees with ggml.
"""

import numpy as np
from gguf import GGUFReader, GGUFValueType
from gguf.constants import GGML_QUANT_SIZES

# Where ggml (authoritative, llama.cpp commit 8b8de44) differs from or is newer
# than gguf-py 0.19.0: (block size, block bytes).
GGML_TYPE_SIZES = {
    9: (32, 36),  # Q8_1: ggml_half d, ggml_half s, 32 x int8 (ggml-common.h);
    #               gguf-py still has the old float d/s layout (40 bytes)
    42: (64, 18),  # Q2_0: QK2_0 = 64, ggml_half d + 16 bytes (ggml-common.h)
    43: (1, 1),  # F8_E4M3: blck_size 1, sizeof(ggml_fp8_e4m3_t) (ggml.c)
}
TYPE_SIZES = {int(t): sizes for t, sizes in GGML_QUANT_SIZES.items()}
TYPE_SIZES.update(GGML_TYPE_SIZES)
GGML_TYPE_COUNT = 44  # enum ggml_type in llama.cpp ggml.h, commit 8b8de44
REMOVED_TYPES = [4, 5, 31, 32, 33, 36, 37, 38]  # support removed from gguf files
PSEUDO_FIELD_PREFIX = "GGUF."  # gguf-py's header pseudo-fields (version, counts)


def dump_value(vtype: int, part: np.ndarray) -> bytes:
    """Canonical dump of one scalar or string element read by gguf-py."""
    if vtype == GGUFValueType.STRING:
        raw = bytes(part)
        return b"8:%d:" % len(raw) + raw + b";"
    value = part[0]
    if vtype == GGUFValueType.FLOAT32:
        payload = int(np.array(value, dtype=np.float32).view(np.uint32))
    elif vtype == GGUFValueType.FLOAT64:
        payload = int(np.array(value, dtype=np.float64).view(np.uint64))
    elif vtype == GGUFValueType.BOOL:
        payload = int(bool(value))
    else:
        payload = int(value)
    return b"%d:%d;" % (int(vtype), payload)


def dump_field(field) -> bytes:
    """Canonical dump of a gguf-py ReaderField's value."""
    vtype = int(field.types[0])
    if vtype != GGUFValueType.ARRAY:
        return dump_value(vtype, field.parts[field.data[0]])
    # parts: key length, key, value type, element type, count, elements...
    subtype = int(field.parts[3][0])
    count = int(field.parts[4][0])
    elements = b"".join(dump_value(subtype, field.parts[i]) for i in field.data)
    return b"9:%d,%d[" % (subtype, count) + elements + b"];"


class RawGgufReader(GGUFReader):
    """GGUFReader that records raw tensor infos instead of typed tensors."""

    def _build_tensors(self, start_offs, fields):
        """Keeps (name, dims ne0-first, ggml type, offset in data) per tensor."""
        self.raw_tensors = []
        for field in fields:
            _, name, _, dims, raw_type, offset = field.parts
            self.raw_tensors.append(
                (bytes(name), [int(d) for d in dims], int(raw_type[0]), int(offset[0]))
            )


def tensor_nbytes(dims: list[int], ggml_type: int) -> int:
    """Bytes of a tensor's data: elements / block size * block bytes."""
    block, size = TYPE_SIZES[ggml_type]
    return int(np.prod(dims, dtype=object)) // block * size


def expected(path) -> dict:
    """Everything our parser must report for the file at path, per gguf-py.

    Returns {version, alignment, data_offset, kvs: [(key, dump)],
    tensors: [(name, dims, type, offset, nbytes)]}.
    """
    reader = RawGgufReader(path)
    kvs = [
        (name.encode(), dump_field(field))
        for name, field in reader.fields.items()
        if not name.startswith(PSEUDO_FIELD_PREFIX)
    ]
    tensors = [
        (name, dims, ggml_type, offset, tensor_nbytes(dims, ggml_type))
        for name, dims, ggml_type, offset in reader.raw_tensors
    ]
    return {
        "version": int(reader.fields["GGUF.version"].parts[0][0]),
        "alignment": int(reader.alignment),
        "data_offset": int(reader.data_offset),
        "kvs": kvs,
        "tensors": tensors,
    }
