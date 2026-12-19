"""Tiny Inkling on the GPU with several ODANA_MAX_BATCH values: relative error
of each logit row against the oracle, to locate chunk-boundary bugs.
usage: inkling_chunks.py [batch ...]"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests import inkling_reference as ref  # noqa: E402
from tests import tiny_inkling as m  # noqa: E402
from tests.test_vk_quant_types import _windows_path  # noqa: E402
from tools import build  # noqa: E402

work = Path("/tmp/inkling_chunks")
work.mkdir(exist_ok=True)
exe = build.build_vulkan_win(work / "bin")["eval"]
model = m.write(work / "tiny.gguf")
prompt = [int(t) for t in np.random.default_rng(5).integers(0, m.VOCAB_UNPADDED, int(os.environ.get("PROMPT", "12")))]
steps = int(os.environ.get("STEPS", "6"))
for batch in sys.argv[1:] or ["512", "12", "6", "4", "2", "1"]:
    out = work / f"logits_{batch}.bin"
    env = {**os.environ, "ODANA_MAX_BATCH": batch, "WSLENV": "ODANA_MAX_BATCH:ODANA_VK_NO_INT_DOT"}
    r = subprocess.run([str(exe), _windows_path(model.path), ",".join(map(str, prompt)), str(steps),
                        _windows_path(out), "--vulkan", *os.environ.get("FLAGS", "").split()], capture_output=True, text=True, env=env)
    if r.returncode:
        print(batch, "failed", r.stdout, r.stderr)
        continue
    tokens = [int(t) for t in r.stdout.split("tokens:")[1].split()[0].split(",")]
    got = np.fromfile(out, dtype="<f4").reshape(steps + 1, -1)
    want = ref.Oracle(model.weights).forward(prompt + tokens[:steps])[len(prompt) - 1:]
    rows = np.abs(got - want).max(axis=1) / np.abs(want).max()
    print(f"batch {batch:>4}: {np.array2string(rows, precision=2)}")
