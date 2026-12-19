"""How far Q8_1 activation rounding alone moves the tiny qwen35 oracle: inputs
of every Q4_K/Q6_K matmul are rounded to Q8_1 (32-value blocks, scale =
max|x| / 127), as --fast's DP4A/MMQ paths do. Compares with the exact oracle."""
import tempfile
from pathlib import Path
import numpy as np
from gguf import GGUFReader, GGMLQuantizationType as Q
from tests import tiny_qwen35
from tests.qwen35_reference import Qwen35Reference
from tests.test_qwen35 import PROMPT

def q8_1(x):
    b = x.reshape(-1, 32)
    d = np.abs(b).max(axis=1, keepdims=True) / 127.0
    d[d == 0] = 1
    return (np.round(b / d) * d).reshape(x.shape)

class Q8Mat:
    def __init__(self, m): self.m = m
    def __matmul__(self, h): return self.m @ q8_1(h)

model = tiny_qwen35.write(Path(tempfile.mkdtemp()) / "t.gguf")
types = {t.name: t.tensor_type for t in GGUFReader(model).tensors}
exact = Qwen35Reference(model).run(PROMPT[:40])
ref = Qwen35Reference(model)
for name in list(ref.w._tensors):
    if types[name] in (Q.Q4_K, Q.Q6_K) and name != "token_embd.weight":
        ref.w._tensors[name] = Q8Mat(ref.w._tensors[name])
noisy = ref.run(PROMPT[:40])
err = np.abs(noisy - exact).max(axis=1) / np.abs(exact).max(axis=1)
print("q8_1 rounding error per position (last 5):", ["%.2e" % e for e in err[-5:]])
