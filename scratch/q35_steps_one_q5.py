"""Temporary experiment: Q5_K DP4A only for the Q5_K matrix with XQ5 rows; the
oracle rounds that matrix's inputs to Q8_1 and keeps the other Q5_K FP32."""
import os, tempfile
from pathlib import Path
import numpy as np
from gguf import GGMLQuantizationType as Q
from tools import build
from tests import tiny_qwen35, qwen35_reference as R
from tests.test_qwen35 import PROMPT
from tests.test_vulkan_qwen35 import load, logits, relative_error

rows = int(os.environ["XQ5"])
os.environ["ODANA_VK_FAST"] = "1"
os.environ["ODANA_VK_DEVICE"] = "cpu"
d = Path(tempfile.mkdtemp())
model = tiny_qwen35.write(d / "t.gguf")
lib, err = load(build.build_vulkan(d / "vk")["lib"], model)
assert not err, err
for n in (5, 8):
    ref = R.Qwen35Reference(model, q8_activations=True)
    for name, m in list(ref.w._tensors.items()):
        if isinstance(m, R.Q8InputMatrix) and "attn_qkv" in name + "ssm_out" and m.matrix.shape[0] != rows and ("attn_qkv" in name or "ssm_out" in name):
            ref.w._tensors[name] = m.matrix
    want = ref.run(PROMPT[:n])[-1]
    for p, t in enumerate(PROMPT[:n]):
        lib.odana_model_step(t, p)
    print("rows", rows, "n", n, "stepwise %.2e" % relative_error(logits(lib), want))
