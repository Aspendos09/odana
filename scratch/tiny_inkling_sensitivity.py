"""How much does the tiny Inkling oracle amplify small errors? Adds relative
noise of size eps to every weight and prints the relative logit change, so
the fast path's expected error (FP16 / Q8_1 activations, ~1e-3) is known.
usage: tiny_inkling_sensitivity.py"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import inkling_reference as ref  # noqa: E402
from tests import tiny_inkling as m  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    model = m.write(Path(d) / "tiny.gguf")
tokens = [int(t) for t in np.random.default_rng(5).integers(0, m.VOCAB_UNPADDED, 12)]
base = ref.Oracle(model.weights).forward(tokens)
rng = np.random.default_rng(1)
for eps in [1e-4, 1e-3, 4e-3]:
    noisy = {k: v * (1 + eps * rng.standard_normal(v.shape)).astype(np.float32) for k, v in model.weights.items()}
    out = ref.Oracle(noisy).forward(tokens)
    rows = np.abs(out - base).max(axis=1) / np.abs(base).max()
    print(f"eps {eps:g}: max rel change {rows.max():.3g}, first row {rows[0]:.3g}")
