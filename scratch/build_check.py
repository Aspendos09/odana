"""Compile-only check of this branch: native CPU engine, core (WASM +
Linux), Linux Vulkan engine. Runs nothing. usage: python scratch/build_check.py"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import build  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    for name, fn in [("native", build.build_native), ("core", build.build_core),
                     ("vulkan", build.build_vulkan)]:
        try:
            fn(Path(d) / name)
            print(name, "ok")
        except RuntimeError as e:
            print(name, "FAILED")
            print(str(e)[:3000])
