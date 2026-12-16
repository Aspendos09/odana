"""Measures the Vulkan engine's relative error against the qwen4 oracle on
the tiny model per case (records the number behind tests/test_vk_qwen4.py
TOLERANCE). Runs on the real GPU (Windows build) unless
ODANA_TEST_DEVICE=lavapipe."""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import test_vk_qwen4 as t  # noqa: E402
from tests import tiny_qwen4  # noqa: E402
from tests.qwen4_reference import Qwen4Reference  # noqa: E402
from tests.test_qwen4 import PROMPT  # noqa: E402
from tests.test_vk_quant_types import _device, _windows_path  # noqa: E402
from tools import build  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    if _device() == "gpu":
        evaluator = [str(build.build_vulkan_win(root / "b")["eval"])], _windows_path, {}
    else:
        evaluator = [str(build.build_vulkan(root / "b")["eval"])], str, {"ODANA_VK_DEVICE": "cpu"}
    tiny = tiny_qwen4.write(root / "tiny.gguf")
    (root / "s").mkdir()
    split = tiny_qwen4.write(root / "s" / "tiny.gguf", split=True)
    cases = [("one-chunk", tiny, {}), ("chunks-of-5", tiny, {"ODANA_MAX_BATCH": "5"}),
             ("split", split, {}), ("host-experts", tiny, {"ODANA_MOE_GPU_LAYERS": "2", "ODANA_MAX_BATCH": "5"})]
    cases += [("fast-f16", tiny, {}, ["--fast"]), ("fast-kv-q8", tiny, {"ODANA_KV_Q8": "1"}, ["--fast"])]
    for case in cases:
        name, model, env = case[:3]
        flags = case[3] if len(case) > 3 else []
        out = root / f"{name}.bin"
        tokens, _ = t.run_eval(evaluator, model.path, out, env, flags)
        got = np.fromfile(out, dtype="<f4").reshape(t.STEPS + 1, tiny_qwen4.VOCAB)
        oracle = Qwen4Reference(model.path, model.extra)
        rows = list(oracle.run(PROMPT))[-1:]
        for token in tokens[: t.STEPS]:
            rows.append(oracle.step(token))
        expected = np.stack(rows)
        error = np.abs(got - expected).max(axis=1) / np.abs(expected).max()
        print(name, "relative errors:", np.array2string(error, precision=2))
        if name == "fast-f16":
            fast_f16 = got
        if name == "fast-kv-q8":
            diff = np.abs(got - fast_f16).max(axis=1) / np.abs(fast_f16).max()
            print("kv-q8 vs f16 KV (same tokens:", tokens == list(fast_f16.argmax(axis=1)), "):",
                  np.array2string(diff, precision=2))
