"""--fast vs Q8_1 oracle on short horizons: prompt of P tokens (MMQ) then S
decode steps (DP4A) fed the oracle's greedy tokens; max relative error."""
import ctypes, os, tempfile
from pathlib import Path
import numpy as np
from tools import build
from tests import tiny_qwen35
from tests.qwen35_reference import Qwen35Reference
from tests.test_qwen35 import PROMPT
from tests.test_vulkan_qwen35 import load, logits, relative_error

os.environ["ODANA_VK_FAST"] = "1"
os.environ["ODANA_VK_DEVICE"] = "cpu"
d = Path(tempfile.mkdtemp())
model = tiny_qwen35.write(d / "t.gguf")
lib, err = load(build.build_vulkan(d / "vk")["lib"], model)
assert not err, err
for p in (8, 12, 16):
    oracle = Qwen35Reference(model, q8_activations=True)
    want = list(oracle.run(PROMPT[:p]))
    ids = (ctypes.c_int32 * p)(*PROMPT[:p])
    lib.odana_model_forward(ids, p, 0)
    errs = [relative_error(logits(lib), want[-1])]
    for s in range(3):
        tok = int(np.argmax(want[-1]))
        want.append(oracle.step(tok))
        lib.odana_model_step(tok, p + s)
        errs.append(relative_error(logits(lib), want[-1]))
    print(p, " ".join("%.0e" % e for e in errs))
