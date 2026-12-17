"""KL(exact || fast) for the real Qwen4 model on the RX 6700 XT (CLAUDE.md
precision policy: --fast becomes default after KL < 0.01). Runs odana_eval
(Windows build) on the same prompt ids in exact and fast mode, then compares
the logit rows: step 0 (after the prompt) always; decode steps while the two
greedy paths agree. Prompt: the long needle prompt (E:\\odana_tmp\\needle.txt
cut to CHARS characters), so QSA selection, the expert prompt GEMMs and the
gathered decode attention all run.
Usage (WSL): qwen4_kl.py CLI_EXE_WIN MODEL_WIN [CHARS] [STEPS]"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import build  # noqa: E402
from tests.test_vk_quant_types import _windows_path  # noqa: E402

cli, model = sys.argv[1], sys.argv[2]
chars = int(sys.argv[3]) if len(sys.argv) > 3 else 6800
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 16
q8_fast = len(sys.argv) > 5 and sys.argv[5] == "q8"
text = Path("/mnt/e/odana_tmp/needle.txt").read_text(encoding="utf-8-sig")[:chars]
text += " Question: what is the secret access code for the vault? Answer with the code only."

with tempfile.TemporaryDirectory(dir="/mnt/e/odana_tmp") as d:
    root = Path(d)
    ids = subprocess.run([cli, model, text, "--ids"], capture_output=True, text=True).stdout.strip()
    print("prompt tokens:", len(ids.split(",")))
    exe = str(build.build_vulkan_win(root / "b")["eval"])
    env = {**os.environ, "ODANA_MAX_CONTEXT": os.environ.get("KL_CONTEXT", "8192"), "WSLENV": os.environ.get("WSLENV", "") + ":ODANA_MAX_CONTEXT"}
    rows = {}
    for mode in ("exact", "fast"):
        out = root / f"{mode}.bin"
        flags = ["--vulkan"] + (["--fast"] if mode == "fast" else [])
        run_env = dict(env)
        if mode == "fast" and q8_fast:  # 5th argument "q8": fast with the Q8 KV cache
            run_env["ODANA_KV_Q8"] = "1"
            run_env["WSLENV"] += ":ODANA_KV_Q8"
        r = subprocess.run([exe, model, ids, str(steps), _windows_path(out), *flags],
                           capture_output=True, text=True, env=run_env)
        log = r.stdout + r.stderr
        assert r.returncode == 0, log
        tokens = [int(t) for t in log.split("tokens:")[1].split()[0].split(",")]
        logits = np.fromfile(out, dtype="<f4").reshape(steps + 1, -1).astype(np.float64)
        rows[mode] = (tokens, logits)
        print(mode, "tokens:", tokens)
    (te, le), (tf, lf) = rows["exact"], rows["fast"]
    kls = []
    for s in range(steps + 1):
        if s > 0 and te[s - 1] != tf[s - 1]:
            break  # paths diverged: later rows see different tokens
        p = np.exp(le[s] - le[s].max()); p /= p.sum()
        q = np.exp(lf[s] - lf[s].max()); q /= q.sum()
        kls.append(float(np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30)))))
    print("KL per row:", " ".join(f"{k:.4f}" for k in kls))
    match = sum(a == b for a, b in zip(te, tf))
    print(f"greedy match {match}/{len(te)}; KL step0 {kls[0]:.6f}, mean {np.mean(kls):.6f}, "
          f"max {np.max(kls):.6f} over {len(kls)} rows")
