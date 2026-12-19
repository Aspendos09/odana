"""head_dim 256 tiny Qwen3: CPU vs Vulkan exact logits for prompts of 1..N tokens.

If one token already differs, the attention kernels are not the cause (one key
means attention returns V). Usage: .venv/bin/python scratch/d256_one_token.py [head_dim]
"""

import ctypes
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
if len(sys.argv) > 3:
    tiny_qwen3.HEADS, tiny_qwen3.KV_HEADS = int(sys.argv[2]), int(sys.argv[3])
tmp = Path(tempfile.mkdtemp())
lib = t._load_lib(build.build_vulkan(tmp / "vk")["lib"])
os.environ["ODANA_VK_DEVICE"] = "cpu"
for scale_range in (None, tiny_qwen3.FP16_SAFE_SCALE_RANGE):
    kw = {} if scale_range is None else {"scale_range": scale_range}
    model = tiny_qwen3.write(tmp / "m.gguf", head_dim=head_dim, **kw)
    for n in (1, 2, 5):
        prompt = (ctypes.c_int32 * n)(*[(i * 37 + 11) % tiny_qwen3.VOCAB for i in range(n)])
        out = []
        for load in (lib.odana_model_load, lib.odana_model_load_vulkan):
            assert load(str(model).encode()) == 0
            assert lib.odana_model_forward(prompt, n, 0) >= 0
            logits = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
            lib.odana_model_logits(logits.ctypes.data, logits.size)
            out.append(logits)
        print(f"fp16safe={scale_range is not None} n={n}: max|diff| "
              f"{np.max(np.abs(out[0] - out[1])):.4g} scale {np.max(np.abs(out[0])):.4g}")
