"""Runs a WebAssembly module inside a Playwright page and moves bytes in and out.

What it does: instantiates WASM bytes in the page (no imports; the module
exports its own memory), calls exported functions, and copies numpy arrays into
and out of the module's linear memory. Bytes cross the Python/browser boundary as
base64 strings, which page.evaluate carries without loss.

Inputs/outputs: numpy arrays (any dtype, copied as raw little-endian bytes);
addresses are unsigned 32-bit integers (wasm32 pointers).

What it leaves to others: building the WASM (tools/build.py), starting the
browser (tests/conftest.py) and the reference math (tests/q4_reference.py).

Extending: a module that needs imports (e.g. a JS callback) would take an
imports object in load(); every other method stays the same.
"""

import base64
import itertools

import numpy as np
from playwright.sync_api import Page

UINT32_MASK = 0xFFFFFFFF  # wasm32 returns pointers as signed i32 to JS

_LOAD_JS = """
async ({key, b64}) => {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const {instance} = await WebAssembly.instantiate(bytes, {});
  (window.__odana ??= {})[key] = instance.exports;
}
"""
_VALIDATE_JS = """
(b64) => WebAssembly.validate(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)))
"""
_CALL_JS = "({key, fn, args}) => window.__odana[key][fn](...args)"
_WRITE_JS = """
({key, addr, b64}) => {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  new Uint8Array(window.__odana[key].memory.buffer).set(bytes, addr);
}
"""
_READ_JS = """
({key, addr, n}) => {
  const bytes = new Uint8Array(window.__odana[key].memory.buffer, addr, n);
  let s = '';
  for (const b of bytes) s += String.fromCharCode(b);
  return btoa(s);
}
"""
_MEMORY_BYTES_JS = "(key) => window.__odana[key].memory.buffer.byteLength"
_UNLOAD_JS = "(key) => { delete window.__odana[key]; }"

_instance_ids = itertools.count()


def _b64(data: bytes) -> str:
    """Encodes raw bytes for page.evaluate."""
    return base64.b64encode(data).decode("ascii")


def validates(page: Page, wasm: bytes) -> bool:
    """True when the page's engine accepts the module (e.g. relaxed SIMD)."""
    return page.evaluate(_VALIDATE_JS, _b64(wasm))


class WasmModule:
    """One fresh instance of a WASM module in a page (own memory and heap)."""

    def __init__(self, page: Page, wasm: bytes):
        """Instantiates wasm in page under a unique key."""
        self.page = page
        self.key = f"m{next(_instance_ids)}"
        page.evaluate(_LOAD_JS, {"key": self.key, "b64": _b64(wasm)})

    def close(self) -> None:
        """Drops the instance so the page can free its memory."""
        self.page.evaluate(_UNLOAD_JS, self.key)

    def call(self, fn: str, *args: float) -> int | float | None:
        """Calls an exported function with numeric arguments; returns its result."""
        return self.page.evaluate(
            _CALL_JS, {"key": self.key, "fn": fn, "args": list(args)}
        )

    def alloc(self, nbytes: int) -> int:
        """Calls the module's alloc(); returns the address (0 on failure)."""
        return self.call("alloc", nbytes) & UINT32_MASK

    def memory_bytes(self) -> int:
        """Current size of the module's linear memory, in bytes."""
        return self.page.evaluate(_MEMORY_BYTES_JS, self.key)

    def write(self, addr: int, array: np.ndarray) -> None:
        """Copies an array's raw bytes to addr."""
        data = np.ascontiguousarray(array).tobytes()
        self.page.evaluate(
            _WRITE_JS, {"key": self.key, "addr": addr, "b64": _b64(data)}
        )

    def read(self, addr: int, dtype: np.dtype, count: int) -> np.ndarray:
        """Copies count values of dtype starting at addr out of memory."""
        nbytes = np.dtype(dtype).itemsize * count
        b64 = self.page.evaluate(_READ_JS, {"key": self.key, "addr": addr, "n": nbytes})
        return np.frombuffer(base64.b64decode(b64), dtype=dtype).copy()

    def put(self, array: np.ndarray) -> int:
        """Allocates space for array, copies it in and returns its address."""
        addr = self.alloc(array.nbytes)
        assert addr != 0, "alloc failed"
        self.write(addr, array)
        return addr
