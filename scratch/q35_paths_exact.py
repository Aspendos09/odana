"""--fast batched (MMQ) and stepwise (DP4A) last-token logits vs the Q8_1
oracle, for several prompt lengths."""
import ctypes, os, tempfile
from pathlib import Path
from tools import build
from tests import tiny_qwen35
from tests.qwen35_reference import Qwen35Reference
from tests.test_qwen35 import PROMPT
from tests.test_vulkan_qwen35 import load, logits, relative_error

os.environ.pop("ODANA_VK_FAST", None)
os.environ["ODANA_VK_DEVICE"] = "cpu"
d = Path(tempfile.mkdtemp())
model = tiny_qwen35.write(d / "t.gguf")
lib, err = load(build.build_vulkan(d / "vk")["lib"], model)
assert not err, err
for n in (1, 2, 3, 4, 5, 8, 16):
    want = Qwen35Reference(model, q8_activations=False).run(PROMPT[:n])[-1]
    ids = (ctypes.c_int32 * n)(*PROMPT[:n])
    lib.odana_model_forward(ids, n, 0)
    batched = relative_error(logits(lib), want)
    for p, t in enumerate(PROMPT[:n]):
        lib.odana_model_step(t, p)
    print(n, "batched %.2e  stepwise %.2e" % (batched, relative_error(logits(lib), want)))
