"""--fast engine vs oracle variants, to isolate a Q5_K mismatch: (a) Q5_K with
Q8_1 inputs and the fp16-sum correction, (b) Q8_1 inputs without correction,
(c) Q5_K exact (no Q8_1)."""
import ctypes, os, tempfile
from pathlib import Path
import numpy as np
from gguf import GGMLQuantizationType as Q
from tools import build
from tests import tiny_qwen35, qwen35_reference as R
from tests.test_qwen35 import PROMPT
from tests.test_vulkan_qwen35 import load, logits, relative_error

os.environ["ODANA_VK_FAST"] = "1"
os.environ["ODANA_VK_DEVICE"] = "cpu"
d = Path(tempfile.mkdtemp())
model = tiny_qwen35.write(d / "t.gguf")
lib, err = load(build.build_vulkan(d / "vk")["lib"], model)
assert not err, err
ids = (ctypes.c_int32 * len(PROMPT))(*PROMPT)
lib.odana_model_forward(ids, len(PROMPT), 0)
got_prompt = logits(lib)
lib.odana_model_step(5, len(PROMPT))
got_step = logits(lib)

def run(label):
    ref = R.Qwen35Reference(model, q8_activations=True)
    want = ref.run(PROMPT)[-1]
    step = ref.step(5)
    print(label, "%.2e %.2e" % (relative_error(got_prompt, want), relative_error(got_step, step)))

run("(a) q8 + correction :")
saved = dict(R.K_QUANT_BLOCK_BYTES)
del R.K_QUANT_BLOCK_BYTES[Q.Q5_K]
run("(b) q8, no correction:")
R.K_QUANT_BLOCK_BYTES.update(saved)
orig = R.Weights.__init__
def no_q5(self, reader, layers, q8_types=frozenset()):
    orig(self, reader, layers, frozenset(q8_types) - {Q.Q5_K})
R.Weights.__init__ = no_q5
run("(c) q5k exact       :")
