"""Which side is wrong at head_dim 256: FA, the serial kernel, or neither?

Runs the FA test's two-chunk prompt on the CPU reference, on Vulkan serial
and on Vulkan FA (Lavapipe), and prints max |diff| of each against the CPU.
Usage: .venv/bin/python scratch/fa_d256_isolate.py [head_dim]
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import test_vulkan_inference as t  # noqa: E402
import tiny_qwen3  # noqa: E402
from tools import build  # noqa: E402

head_dim = int(sys.argv[1]) if len(sys.argv) > 1 else 256
tmp = Path(tempfile.mkdtemp())
lib_info = build.build_vulkan(tmp / "vk")
model = tiny_qwen3.write(
    tmp / "m.gguf", scale_range=tiny_qwen3.FP16_SAFE_SCALE_RANGE, head_dim=head_dim
)
lib = t._load_lib(lib_info["lib"])

assert lib.odana_model_load(str(model).encode()) == 0
cpu = t._run_two_chunks(lib)

os.environ["ODANA_VK_DEVICE"] = "cpu"
assert lib.odana_model_load_vulkan(str(model).encode()) == 0
exact = t._run_two_chunks(lib)
print(f"exact: max|diff| vs cpu = {np.max(np.abs(exact - cpu)):.4g}")
os.environ["ODANA_VK_FORCE_FP16"] = "1"
assert lib.odana_model_load_vulkan(str(model).encode()) == 0
f16 = t._run_two_chunks(lib)
print(f"exact+fp16: max|diff| vs cpu = {np.max(np.abs(f16 - cpu)):.4g}")

os.environ.update(
    ODANA_VK_DEVICE="cpu", ODANA_VK_FAST="1", ODANA_VK_FORCE_FP16="1",
    ODANA_VK_NO_INT_DOT="1", ODANA_VK_ATTN="serial",
)
assert lib.odana_model_load_vulkan(str(model).encode()) == 0
serial = t._run_two_chunks(lib)
del os.environ["ODANA_VK_ATTN"]
assert lib.odana_model_load_vulkan(str(model).encode()) == 0
fa = t._run_two_chunks(lib)

scale = float(np.max(np.abs(cpu)))
for name, x in (("serial", serial), ("fa", fa)):
    print(f"{name}: max|diff| vs cpu = {np.max(np.abs(x - cpu)):.4g} (scale {scale:.4g})")
