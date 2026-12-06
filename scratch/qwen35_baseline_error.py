"""Prints the engine-vs-oracle relative logit error on the tiny qwen35 model
(no mutation), to choose the test tolerance."""

import ctypes, tempfile
from pathlib import Path
import numpy as np
from tools import build
from tests import tiny_qwen35
from tests.qwen35_reference import Qwen35Reference
from tests.test_qwen35 import PROMPT

d = Path(tempfile.mkdtemp())
model = tiny_qwen35.write(d / "t.gguf")
lib = ctypes.CDLL(str(build.build_native(d / "n")["lib"]))
lib.odana_model_load.argtypes = [ctypes.c_char_p]
lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
lib.odana_model_logits.restype = ctypes.c_double
lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
assert lib.odana_model_load(str(model).encode()) == 0
ref = Qwen35Reference(model)
for pos, tok in enumerate(PROMPT[:12]):
    lib.odana_model_step(tok, pos)
    out = np.zeros(tiny_qwen35.VOCAB, np.float32)
    lib.odana_model_logits(out.ctypes.data, out.size)
    r = ref.step(tok)
    print(
        pos,
        f"max|ref|={np.abs(r).max():.1f}",
        f"rel={np.abs(out - r).max() / np.abs(r).max():.2e}",
    )
