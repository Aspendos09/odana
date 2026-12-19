"""Prints Vulkan-exact vs oracle relative logit errors on the tiny qwen35 model
(ODANA_VK_DEVICE decides Lavapipe or the real GPU), to set VK_TOLERANCE."""

import ctypes, os, sys, tempfile
from pathlib import Path
import numpy as np
from tools import build
from tests import tiny_qwen35
from tests.qwen35_reference import Qwen35Reference
from tests.test_qwen35 import PROMPT
from tests.test_vulkan_qwen35 import load, logits, relative_error

d = Path(tempfile.mkdtemp())
model = tiny_qwen35.write(d / "t.gguf")
lib, err = load(build.build_vulkan(d / "vk")["lib"], model)
assert not err, err
ref = Qwen35Reference(model, q8_activations=os.environ.get("ODANA_VK_FAST") == "1")
want = ref.run(PROMPT)
ids = (ctypes.c_int32 * len(PROMPT))(*PROMPT)
tok = lib.odana_model_forward(ids, len(PROMPT), 0)
errors = [relative_error(logits(lib), want[-1])]
for step in range(5):
    w = ref.step(tok)
    tok = lib.odana_model_step(tok, len(PROMPT) + step)
    errors.append(relative_error(logits(lib), w))
print(os.environ.get("ODANA_VK_DEVICE", "gpu"), ["%.2e" % e for e in errors])
