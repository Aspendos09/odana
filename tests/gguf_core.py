"""Calls the GGUF reader's C API (core/gguf/gguf_c_api.cpp) from tests.

What it does: one interface, GgufCore, over two builds of the same C++ code:
  - NativeCore: the native shared library through ctypes (fast; large files);
  - WasmCore: the WASM build inside a GPU-free Chromium page (the browser
    product), through tests/wasm_harness.py.
64-bit sizes cross the API as doubles (exact below 2**53); offsets are relative
to the start of the parsed buffer. Status codes are turned into names
(e.g. "kNeedMore") with the API's own name table, so tests never hard-code
numbers.

What it leaves to others: expected values (tests/gguf_oracle.py) and the
assertions (tests/test_gguf.py).

Extending: a new C API function gets one SIGNATURES entry and, if tests need
it, a method on GgufCore.
"""

import ctypes

import numpy as np

from tests.wasm_harness import WasmModule

INITIAL_DUMP_CAPACITY = 1 << 16  # bytes; grown to what the API says it needs

# name -> (return kind, argument kinds); kinds: i32, u32, f64, ptr, void
SIGNATURES = {
    "odana_alloc": ("ptr", ["u32"]),
    "odana_reset": ("void", []),
    "odana_gguf_parse": ("i32", ["ptr", "f64", "f64"]),
    "odana_gguf_status_name": ("f64", ["i32", "ptr", "f64"]),
    "odana_gguf_need": ("f64", []),
    "odana_gguf_error_index": ("i32", []),
    "odana_gguf_error_offset": ("f64", []),
    "odana_gguf_version": ("u32", []),
    "odana_gguf_alignment": ("u32", []),
    "odana_gguf_kv_count": ("f64", []),
    "odana_gguf_tensor_count": ("f64", []),
    "odana_gguf_header_size": ("f64", []),
    "odana_gguf_data_offset": ("f64", []),
    "odana_gguf_data_size": ("f64", []),
    "odana_gguf_kv_key_offset": ("f64", ["i32"]),
    "odana_gguf_kv_key_size": ("f64", ["i32"]),
    "odana_gguf_kv_type": ("u32", ["i32"]),
    "odana_gguf_dump_kv": ("f64", ["i32", "ptr", "f64"]),
    "odana_gguf_dump_all": ("f64", ["ptr", "f64"]),
    "odana_gguf_tensor_name_offset": ("f64", ["i32"]),
    "odana_gguf_tensor_name_size": ("f64", ["i32"]),
    "odana_gguf_tensor_n_dims": ("u32", ["i32"]),
    "odana_gguf_tensor_dim": ("f64", ["i32", "i32"]),
    "odana_gguf_tensor_type": ("u32", ["i32"]),
    "odana_gguf_tensor_offset": ("f64", ["i32"]),
    "odana_gguf_tensor_size": ("f64", ["i32"]),
    "odana_ggml_type_count": ("u32", []),
    "odana_ggml_block_size": ("u32", ["u32"]),
    "odana_ggml_type_size": ("u32", ["u32"]),
}
CTYPES = {
    "i32": ctypes.c_int32,
    "u32": ctypes.c_uint32,
    "f64": ctypes.c_double,
    "ptr": ctypes.c_void_p,
    "void": None,
}


class GgufCore:
    """Common reader interface; subclasses move bytes and make calls."""

    def call(self, name: str, *args):
        raise NotImplementedError

    def load(self, data: bytes) -> int:
        """Copies data into the build's memory; returns its address."""
        raise NotImplementedError

    def fetch(self, name: str, *args) -> bytes:
        """Calls a `(..., out, capacity) -> needed` function; returns the bytes."""
        raise NotImplementedError

    def parse(self, data: bytes, file_size: int | None = None) -> str:
        """Parses data (a file prefix of a file_size-byte file); returns the
        status name. Keeps data for reading keys and names."""
        self.data = data
        size = len(data) if file_size is None else file_size
        code = self.call("odana_gguf_parse", self.load(data), len(data), size)
        return self.status_name(code)

    def status_name(self, code: int) -> str:
        return self.fetch("odana_gguf_status_name", code).decode()

    def number(self, name: str, *args) -> int:
        """An integer-valued getter (doubles come back as ints)."""
        return int(self.call(name, *args))

    def header(self) -> dict:
        """The parsed file's header fields."""
        n = self.number
        return {
            "version": n("odana_gguf_version"),
            "alignment": n("odana_gguf_alignment"),
            "kv_count": n("odana_gguf_kv_count"),
            "tensor_count": n("odana_gguf_tensor_count"),
            "header_size": n("odana_gguf_header_size"),
            "data_offset": n("odana_gguf_data_offset"),
            "data_size": n("odana_gguf_data_size"),
        }

    def kvs(self) -> list[tuple[bytes, bytes]]:
        """[(key, canonical value dump)] in file order."""
        out = []
        for i in range(self.number("odana_gguf_kv_count")):
            start = self.number("odana_gguf_kv_key_offset", i)
            key = self.data[start : start + self.number("odana_gguf_kv_key_size", i)]
            out.append((key, self.fetch("odana_gguf_dump_kv", i)))
        return out

    def tensors(self) -> list[tuple]:
        """[(name, dims ne0-first, ggml type, offset in data, nbytes)]."""
        out = []
        n = self.number
        for i in range(n("odana_gguf_tensor_count")):
            start = n("odana_gguf_tensor_name_offset", i)
            name = self.data[start : start + n("odana_gguf_tensor_name_size", i)]
            dims = [
                n("odana_gguf_tensor_dim", i, d)
                for d in range(n("odana_gguf_tensor_n_dims", i))
            ]
            out.append(
                (
                    name,
                    dims,
                    n("odana_gguf_tensor_type", i),
                    n("odana_gguf_tensor_offset", i),
                    n("odana_gguf_tensor_size", i),
                )
            )
        return out

    def type_sizes(self) -> dict[int, tuple[int, int]]:
        """{ggml type: (block size, block bytes)} from the reader's table."""
        return {
            t: (
                self.number("odana_ggml_block_size", t),
                self.number("odana_ggml_type_size", t),
            )
            for t in range(self.number("odana_ggml_type_count"))
        }


class NativeCore(GgufCore):
    """The native shared library, through ctypes."""

    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path))
        for name, (result, args) in SIGNATURES.items():
            function = getattr(self.lib, name)
            function.restype = CTYPES[result]
            function.argtypes = [CTYPES[a] for a in args]
        self._buffers = []

    def call(self, name, *args):
        return getattr(self.lib, name)(*args)

    def load(self, data):
        self.call("odana_reset")
        buffer = (ctypes.c_uint8 * max(len(data), 1)).from_buffer_copy(data or b"\0")
        self._buffers = [buffer]  # keep alive while the parse result is used
        return ctypes.addressof(buffer)

    def fetch(self, name, *args):
        capacity = INITIAL_DUMP_CAPACITY
        while True:
            out = ctypes.create_string_buffer(capacity)
            needed = int(self.call(name, *args, out, capacity))
            if needed <= capacity:
                return out.raw[:needed]
            capacity = needed


class WasmCore(GgufCore):
    """The WASM build in a Chromium page."""

    def __init__(self, page, wasm: bytes):
        self.module = WasmModule(page, wasm)

    def call(self, name, *args):
        return self.module.call(name, *args)

    def alloc(self, nbytes: int) -> int:
        """Reserves nbytes in the module's heap (odana_alloc)."""
        addr = int(self.call("odana_alloc", nbytes)) & 0xFFFFFFFF
        assert addr != 0, "odana_alloc failed"
        return addr

    def load(self, data):
        self.call("odana_reset")
        addr = self.alloc(max(len(data), 1))
        self.module.write(addr, np.frombuffer(data or b"\0", dtype=np.uint8))
        return addr

    def fetch(self, name, *args):
        capacity = INITIAL_DUMP_CAPACITY
        while True:
            out = self.alloc(capacity)
            needed = int(self.call(name, *args, out, capacity))
            if needed <= capacity:
                return self.module.read(out, np.uint8, needed).tobytes()
            capacity = needed

    def close(self):
        self.module.close()
