"""Sanity numbers of the tiny Inkling model and its oracle: logit range,
selection margin, argmax margins, and how much each layer moves the logits
(a layer whose removal changes nothing would hide its bugs)."""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import inkling_reference as ref  # noqa: E402
from tests import tiny_inkling as m  # noqa: E402

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261206
tokens = [int(t) for t in np.random.default_rng(5).integers(0, m.VOCAB_UNPADDED, 18)]
with tempfile.TemporaryDirectory() as d:
    model = m.write(Path(d) / "tiny.gguf", seed)
    print("file bytes", model.path.stat().st_size)
t0 = time.time()
oracle = ref.Oracle(model.weights)
logits = oracle.forward(tokens)
print(f"forward {time.time() - t0:.1f} s")
print("logit max |.|", np.abs(logits).max(), "std", logits.std())
top2 = np.sort(logits, axis=1)[:, -2:]
print("argmax margins min", (top2[:, 1] - top2[:, 0]).min())
print("selection margin", oracle.selection_margin)

# Layer influence: scale one layer's MoE weights to zero and compare.
for name in ["blk.0.ffn_down_exps.weight", "blk.3.ffn_down_exps.weight", "blk.7.ffn_down_exps.weight",
             "blk.5.attn_output.weight", "blk.4.loop_q_ctrl_gain.weight"]:
    saved = model.weights[name]
    model.weights[name] = saved * 0
    other = ref.Oracle(model.weights).forward(tokens)
    model.weights[name] = saved
    print(f"{name}: max change {np.abs(other - logits).max():.3g}")
