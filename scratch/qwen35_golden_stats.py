"""Per-position comparison of our CPU engine with the llama.cpp golden file.

Prints, for each teacher-forced position: llama.cpp's top-1 probability, ours
for the same token, max |p diff| over llama.cpp's top-20, and KL(llama || ours)
over those 20 candidates (renormalized). Used to choose PROB_TOLERANCE in
tests/test_qwen35_golden.py (ARCHITECTURE 8.0.1, T3).

Usage: .venv/bin/python scratch/qwen35_golden_stats.py en_capital 12
"""

import ctypes
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import test_qwen35_golden as t  # noqa: E402
from tools import build  # noqa: E402

name, count = sys.argv[1], int(sys.argv[2])
lib_path = build.build_native(Path("/tmp/odana_golden_stats"))["lib"]
lib = ctypes.CDLL(str(lib_path))
lib.odana_model_load_override.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_int32,
]
lib.odana_model_forward.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
lib.odana_model_logits.restype = ctypes.c_double
lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
assert lib.odana_model_load_override(str(t.REAL_MODEL).encode(), b"", 0) == 0
case = t.golden()["prompts"][name]
prompt = case["prompt_ids"]
lib.odana_model_forward((ctypes.c_int32 * len(prompt))(*prompt), len(prompt), 0)
print("pos  gold_p1  our_p1  max|dp|  KL20     flip")
for i, gold in enumerate(case["positions"][:count]):
    p = t.probabilities(lib)
    g = np.array(gold["top_probs"])
    o = p[gold["top_ids"]]
    kl = float(np.sum(g / g.sum() * np.log((g / g.sum()) / (o / o.sum()))))
    flip = int(np.argmax(p)) != gold["token"]
    print(
        f"{i:3d}  {g[0]:.4f}   {o[0]:.4f}  {np.max(np.abs(o - g)):.4f}   "
        f"{kl:.5f}  {'FLIP' if flip else ''}"
    )
    lib.odana_model_step(gold["token"], len(prompt) + i)
