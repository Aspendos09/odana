"""--fast stepwise determinism: the same 8 steps from position 0, three times;
then the per-step logits of each run vs the Q8_1 oracle."""
import os, tempfile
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
want = Qwen35Reference(model, q8_activations=True).run(PROMPT[:8])
for run in range(3):
    errs = []
    for p, t in enumerate(PROMPT[:8]):
        lib.odana_model_step(t, p)
        errs.append(relative_error(logits(lib), want[p]))
    print("run", run, " ".join("%.0e" % e for e in errs))
