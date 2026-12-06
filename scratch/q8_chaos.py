"""Is the Q8_1 oracle chaotic? Runs it twice on the same tokens: once in float64,
once with every Q8-input product output perturbed by a float32-sized relative
error (1e-7). A jump of ~1e-2 at some step means a rounding flip, not a bug."""
import tempfile
from pathlib import Path
import numpy as np
from tests import tiny_qwen35, qwen35_reference as R
from tests.test_qwen35 import PROMPT

model = tiny_qwen35.write(Path(tempfile.mkdtemp()) / "t.gguf")
base = R.Qwen35Reference(model, q8_activations=True).run(PROMPT[:16])
rng = np.random.default_rng(1)
orig = R.Q8InputMatrix.__matmul__
R.Q8InputMatrix.__matmul__ = lambda self, x: (lambda y: y * (1 + 1e-7 * rng.standard_normal(y.shape)))(orig(self, x))
noisy = R.Qwen35Reference(model, q8_activations=True).run(PROMPT[:16])
err = np.abs(noisy - base).max(axis=1) / np.abs(base).max(axis=1)
print(" ".join("%.0e" % e for e in err))
