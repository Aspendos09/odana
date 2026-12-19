"""IQ4_NL nibble order per gguf-py, and the gate_up types next to IQ4_NL downs.

Usage: .venv/bin/python iq4nl_facts.py FILE.gguf
"""

import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

block = np.zeros(18, np.uint8)
block[:2] = np.array([1.0], np.float16).view(np.uint8)
block[2] = 0xF0  # byte 0: low nibble 0 (-127), high nibble 15 (113)
y = dequantize(block.reshape(1, 18), 20).reshape(-1)
print("low nibble of byte 0 -> index", int(np.where(y == -127)[0][0]), "... high ->", np.where(y == 113)[0])

types = {t.name: (t.tensor_type.name, t.n_bytes) for t in GGUFReader(sys.argv[1]).tensors}
for name, (kind, size) in sorted(types.items()):
    if kind == "IQ4_NL":
        print(name, kind, f"{size / 1e6:.0f} MB, gate_up:", types.get(name.replace("ffn_down_exps", "ffn_gate_up_exps")))
total = {}
for kind, size in types.values():
    total[kind] = total.get(kind, 0) + size
print({k: f"{v / 1e9:.2f} GB" for k, v in sorted(total.items(), key=lambda kv: -kv[1])})
