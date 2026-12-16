"""Measures the CPU engine's relative error against the qwen4 oracle on the
tiny model (records the number behind tests/test_qwen4.py TOLERANCE)."""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import test_qwen4 as t  # noqa: E402
from tests import tiny_qwen4  # noqa: E402
from tests.qwen4_reference import Qwen4Reference  # noqa: E402


class Factory:
    def __init__(self, root):
        self.root, self.n = Path(root), 0

    def mktemp(self, name):
        self.n += 1
        p = self.root / f"{name}{self.n}"
        p.mkdir()
        return p


with tempfile.TemporaryDirectory() as d:
    f = Factory(d)
    tiny = tiny_qwen4.write(Path(d) / "tiny.gguf")
    lib = t.load(f, tiny.path)
    oracle = Qwen4Reference(tiny.path)
    rows = list(oracle.run(t.PROMPT))
    nxt = t.forward(lib, t.PROMPT, 0)
    errs = [np.abs(t.logits(lib) - rows[-1]).max() / np.abs(rows[-1]).max()]
    for step in range(t.DECODE_STEPS):
        rows.append(oracle.step(nxt))
        nxt = lib.odana_model_step(nxt, len(t.PROMPT) + step)
        errs.append(np.abs(t.logits(lib) - rows[-1]).max() / np.abs(rows[-1]).max())
    print("relative errors:", [f"{e:.2e}" for e in errs])
