"""Probe: the tiny qwen4exp oracle runs, gives finite logits, and every layer
and the PLE / QSA selection change them (so tests can see their bugs)."""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import qwen4_reference as ref  # noqa: E402
from tests import tiny_qwen4 as m  # noqa: E402

tokens = [3, 50, 7, 120, 9, 9, 200, 7, 7, 15, 260, 31, 44, 5, 99, 18]
with tempfile.TemporaryDirectory() as d:
    tiny = m.write(Path(d) / "tiny.gguf")
    base = ref.Qwen4Reference(tiny.path).run(tokens)
    print("logits", base.shape, "finite", np.isfinite(base).all(), "absmax", np.abs(base).max())
    print("std per row", np.round(base.std(axis=1), 4))
    print("argmax", base.argmax(axis=1))
    # QSA top_k large: selection covers everything -> dense
    r = ref.Qwen4Reference(tiny.path)
    r.cfg.index_top_k = 4096
    dense = r.run(tokens)
    print("dense vs selected, max rel diff per row",
          np.round(np.abs(dense - base).max(axis=1) / np.abs(base).max(), 5))
    for layer in range(m.LAYERS):
        r = ref.Qwen4Reference(tiny.path)
        r.cfg.layers = layer
        out = r.run(tokens[:6])
        print("layers", layer, "rel change", np.abs(out - base[:6]).max() / np.abs(base).max())
    split = m.write(Path(d) / "s.gguf", split=True)
    s = ref.Qwen4Reference(split.path, split.extra).run(tokens)
    print("split equals single:", np.abs(s - base).max())
