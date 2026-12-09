#!/usr/bin/env bash
# Counts skippable barriers for tiny Inkling decode on Lavapipe (see
# scratch/barrier_count_patch.py). Restores the sources afterwards.
# usage: bash scratch/barrier_count_run.sh
set -euo pipefail
cd ~/claude_zone/odana
cp native/vulkan/vk_backend.cpp /tmp/bc_backend.cpp
cp native/vulkan/vk_backend.h /tmp/bc_backend.h
restore() { cp /tmp/bc_backend.cpp native/vulkan/vk_backend.cpp; cp /tmp/bc_backend.h native/vulkan/vk_backend.h; }
trap restore EXIT
python3 scratch/barrier_count_patch.py
out=$(mktemp -d)
PYTHONPATH=. .venv/bin/python - "$out" <<'PY'
import subprocess, sys, os
from pathlib import Path
from tools import build
from tests import tiny_inkling as m
out = Path(sys.argv[1])
ev = build.build_vulkan(out)["eval"]
model = m.write(out / "tiny.gguf")
prompt = ",".join(str(t) for t in range(1, 13))
for steps in ("1", "41"):
    for extra in ([], ["--fast"]):
        r = subprocess.run([str(ev), str(model.path), prompt, steps, str(out / "l.bin"), "--vulkan", *extra],
                           capture_output=True, text=True, env={**os.environ, "ODANA_VK_DEVICE": "cpu"})
        line = [l for l in (r.stdout + r.stderr).splitlines() if "BARRIERS" in l][-1:]
        print("steps", steps, extra, line)
PY
