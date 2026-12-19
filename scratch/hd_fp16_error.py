"""FP16 KV serial path vs CPU, relative error per row, head_dim 128 vs 256.

Calibrates HD256_FP16_TOLERANCE in tests/test_vulkan_inference.py.
Usage: .venv/bin/python scratch/hd_fp16_error.py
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

tmp = Path(tempfile.mkdtemp())
lib = build.build_vulkan(tmp / "vk")["lib"]
os.environ.update(
    ODANA_VK_DEVICE="cpu", ODANA_VK_FAST="1", ODANA_VK_FORCE_FP16="1",
    ODANA_VK_NO_INT_DOT="1",
)
for attn in ("serial", "fa"):
    if attn == "serial":
        os.environ["ODANA_VK_ATTN"] = "serial"
    else:
        os.environ.pop("ODANA_VK_ATTN", None)
    for hd in (128, 256):
        for seed_model in range(3):
            model = tiny_qwen3.write(
                tmp / f"m{hd}_{seed_model}.gguf",
                head_dim=hd,
                scale_range=tiny_qwen3.FP16_SAFE_SCALE_RANGE,
                seed=20260000 + seed_model,
            ) if "seed" in tiny_qwen3.write.__code__.co_varnames else tiny_qwen3.write(
                tmp / f"m{hd}.gguf", head_dim=hd, scale_range=tiny_qwen3.FP16_SAFE_SCALE_RANGE
            )
            want = t._run_prompt_then_steps(lib, model, vulkan=False)
            got = t._run_prompt_then_steps(lib, model, vulkan=True)
            rel = [float(np.max(np.abs(g - w)) / np.max(np.abs(w))) for g, w in zip(got, want)]
            print(f"{attn} head_dim {hd} model {seed_model}: " + " ".join(f"{r:.2e}" for r in rel))
            if "seed" not in tiny_qwen3.write.__code__.co_varnames:
                break
