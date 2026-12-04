"""Builds GGUF bytes by hand, including invalid files no real writer would produce.

What it computes: the byte layout of docs/external/gguf_spec.md (little-endian
GGUF v3): magic, version, tensor count, KV count, KV pairs, tensor infos, padding
to the alignment, data. Every field can be overridden so tests can break one
rule at a time (llama.cpp gguf.cpp rules, docs/ARCHITECTURE.md section 4.2).

Inputs: raw values (ints, bytes); outputs: bytes. It is independent of gguf-py
on purpose: gguf-py writes valid files only.

Extending: a new field kind gets an encoder function next to `string`; a new
invalid case is a few calls in tests/test_gguf.py.
"""

import struct

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32  # GGUF_DEFAULT_ALIGNMENT in llama.cpp gguf.h

# gguf_metadata_value_type
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
SCALAR_FORMATS = {
    U8: "<B",
    I8: "<b",
    U16: "<H",
    I16: "<h",
    U32: "<I",
    I32: "<i",
    F32: "<f",
    BOOL: "<B",
    U64: "<Q",
    I64: "<q",
    F64: "<d",
}


def u32(value: int) -> bytes:
    """Little-endian uint32 (masked, so negative inputs give their bit pattern)."""
    return struct.pack("<I", value & 0xFFFFFFFF)


def u64(value: int) -> bytes:
    """Little-endian uint64 (masked, so negative inputs give their bit pattern)."""
    return struct.pack("<Q", value & 0xFFFFFFFFFFFFFFFF)


def string(raw: bytes, length: int | None = None) -> bytes:
    """A GGUF string: uint64 length, then the bytes. length overrides the prefix."""
    return u64(len(raw) if length is None else length) + raw


def scalar(vtype: int, value) -> bytes:
    """The payload of one scalar value of type vtype."""
    return struct.pack(SCALAR_FORMATS[vtype], value)


def align(size: int, alignment: int) -> int:
    """size rounded up to a multiple of alignment."""
    return (size + alignment - 1) // alignment * alignment


class GgufBytes:
    """Collects KV pairs and tensor infos; build() lays them out."""

    def __init__(self, version: int = 3, magic: bytes = MAGIC):
        self.version = version
        self.magic = magic
        self.kvs: list[bytes] = []
        self.tensors: list[bytes] = []

    def kv_raw(self, key: bytes, vtype: int, payload: bytes) -> "GgufBytes":
        """A KV pair with any type code and payload bytes."""
        self.kvs.append(string(key) + u32(vtype) + payload)
        return self

    def kv(self, key: str, vtype: int, value) -> "GgufBytes":
        """A scalar or string KV pair."""
        payload = string(value.encode()) if vtype == STRING else scalar(vtype, value)
        return self.kv_raw(key.encode(), vtype, payload)

    def kv_array(
        self, key: str, subtype: int, payload: bytes, count: int
    ) -> "GgufBytes":
        """An array KV pair: element type, element count, element payload."""
        return self.kv_raw(key.encode(), ARRAY, u32(subtype) + u64(count) + payload)

    def tensor(
        self, name: bytes, dims: list[int], ggml_type: int, offset: int
    ) -> "GgufBytes":
        """A tensor info: name, dims (ne0 first), ggml type, data offset."""
        info = string(name) + u32(len(dims)) + b"".join(u64(d) for d in dims)
        self.tensors.append(info + u32(ggml_type) + u64(offset))
        return self

    def build(
        self,
        n_tensors: int | None = None,
        n_kv: int | None = None,
        alignment: int = DEFAULT_ALIGNMENT,
        data: bytes = b"",
    ) -> bytes:
        """The file bytes. Counts default to what was added; data follows the
        padding (padding only when there are tensors, as llama.cpp expects)."""
        head = self.magic + u32(self.version)
        head += u64(len(self.tensors) if n_tensors is None else n_tensors)
        head += u64(len(self.kvs) if n_kv is None else n_kv)
        body = head + b"".join(self.kvs) + b"".join(self.tensors)
        if self.tensors:
            body += b"\0" * (align(len(body), alignment) - len(body))
        return body + data
