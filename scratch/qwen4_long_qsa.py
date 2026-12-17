"""Reproduces the real-model QSA failure past the dense limit on the tiny
model: top_k 1024 (256 blocks) and a 1100-token prompt, so selection rows see
more blocks than one workgroup has threads. Prints the relative error per row
against the oracle (or the hang / NaN). Real GPU unless
ODANA_TEST_DEVICE=lavapipe. Usage: qwen4_long_qsa.py [--fast]."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import tiny_qwen4  # noqa: E402
from tests.qwen4_reference import Qwen4Reference  # noqa: E402
from tests.test_vk_quant_types import _device, _windows_path  # noqa: E402
from tools import build  # noqa: E402

TOP_K, PROMPT_LEN, STEPS = 1024, 1700, 2  # chunk 1024..1535: a full QSA chunk
tiny_qwen4.INDEX_TOP_K = TOP_K
flags = sys.argv[1:]
rng = np.random.default_rng(5)
prompt = [int(t) for t in rng.integers(10, tiny_qwen4.VOCAB, PROMPT_LEN)]

with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    gpu = _device() == "gpu"
    exe = build.build_vulkan_win(root / "b")["eval"] if gpu else build.build_vulkan(root / "b")["eval"]
    conv = _windows_path if gpu else str
    model = tiny_qwen4.write(root / "tiny.gguf")
    out = root / "o.bin"
    cmd = [str(exe), conv(model.path), ",".join(map(str, prompt)), str(STEPS), conv(out), "--vulkan", *flags]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        print("HANG (timeout 120 s)")
        sys.exit(1)
    log = r.stdout + r.stderr
    print("rc", r.returncode, log[-400:])
    tokens = [int(t) for t in log.split("tokens:")[1].split()[0].split(",")]
    got = np.fromfile(out, dtype="<f4").reshape(STEPS + 1, tiny_qwen4.VOCAB)
    print("nan:", np.isnan(got).any())
    oracle = Qwen4Reference(model.path, model.extra)
    rows = list(oracle.run(prompt))[-1:]
    for token in tokens[:STEPS]:
        rows.append(oracle.step(token))
    expected = np.stack(rows)
    error = np.abs(got - expected).max(axis=1) / np.abs(expected).max()
    print("relative errors:", np.array2string(error, precision=2))
