"""Temporary experiment: stepwise --fast with Q5_K kept FP32 in the engine,
vs the oracle with Q8_1 only on Q4_K/Q6_K."""
import ctypes, os, tempfile
from pathlib import Path
from gguf import GGMLQuantizationType as Q
from tools import build
from tests import tiny_qwen35, qwen35_reference as R
from tests.test_qwen35 import PROMPT
from tests.test_vulkan_qwen35 import load, logits, relative_error

os.environ["ODANA_VK_FAST"] = "1"
os.environ["ODANA_VK_DEVICE"] = "cpu"
orig = R.Weights.__init__
R.Weights.__init__ = lambda self, reader, layers, q8_types=frozenset(): orig(
    self, reader, layers, frozenset(q8_types) - {Q.Q5_K})
d = Path(tempfile.mkdtemp())
model = tiny_qwen35.write(d / "t.gguf")
lib, err = load(build.build_vulkan(d / "vk")["lib"], model)
assert not err, err
for n in (5, 8, 16):
    want = R.Qwen35Reference(model, q8_activations=True).run(PROMPT[:n])[-1]
    for p, t in enumerate(PROMPT[:n]):
        lib.odana_model_step(t, p)
    print(n, "stepwise %.2e" % relative_error(logits(lib), want))
