"""--fast: last-token logits of a prompt run as one call (MMQ GEMMs) vs one
token at a time (DP4A matvecs). Both use the same Q8_1 rounding, so a gap
points at one of the kernels."""
import ctypes, os, tempfile
from pathlib import Path
from tools import build
from tests import tiny_qwen35
from tests.test_qwen35 import PROMPT
from tests.test_vulkan_qwen35 import load, logits, relative_error

os.environ["ODANA_VK_FAST"] = "1"
os.environ["ODANA_VK_DEVICE"] = "cpu"
d = Path(tempfile.mkdtemp())
model = tiny_qwen35.write(d / "t.gguf")
lib, err = load(build.build_vulkan(d / "vk")["lib"], model)
assert not err, err
for n in (4, 8, 70):
    ids = (ctypes.c_int32 * n)(*PROMPT[:n])
    lib.odana_model_forward(ids, n, 0)
    batched = logits(lib)
    for p, t in enumerate(PROMPT[:n]):
        lib.odana_model_step(t, p)
    print(n, "mmq vs dp4a: %.2e" % relative_error(batched, logits(lib)))
