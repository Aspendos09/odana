"""The qwen3 graph on the WebGL2 backend equals the native CPU backend.

What it checks (docs/ARCHITECTURE.md section 4.4): a tiny random qwen3 model
(tests/tiny_qwen3.py) is run token by token
  - natively (core/models/qwen3 + native CpuBackend, via ctypes), and
  - in Chromium with web/engine.js: the same C++ graph compiled to WASM, with
    every matrix-vector product done by WebGL2 fragment shaders on Q4_K/Q6_K
    textures. The GPU is SwiftShader (software), never the real GPU.
Logits must agree within GPU_TOLERANCE of their largest magnitude, and the
greedy next tokens must be identical.

Extending: a new backend (WebGPU, Vulkan) runs the same comparison; a new
architecture needs its own tiny writer.
"""

import base64
import ctypes
from pathlib import Path

import numpy as np
import pytest

from tests import tiny_qwen3

REPO = Path(__file__).resolve().parent.parent
PROMPT = [1, 2, 3, 4, 5]
GENERATED = 3  # greedy steps after the prompt
GPU_TOLERANCE = 1e-3  # float order differs between shader and CPU loops
MAX_CONTEXT = 64


@pytest.fixture(scope="module")
def model_path(tmp_path_factory) -> Path:
    return tiny_qwen3.write(tmp_path_factory.mktemp("tiny") / "tiny-qwen3.gguf")


@pytest.fixture(scope="module")
def builds(tmp_path_factory) -> dict:
    from tools import build

    out = tmp_path_factory.mktemp("gpu")
    try:
        return {**build.build_native(out), **build.build_web(out)}
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")


def native_run(lib_path: Path, model: Path) -> tuple[list[int], list[np.ndarray]]:
    """Greedy tokens and logits per step from the native engine."""
    lib = ctypes.CDLL(str(lib_path))
    lib.odana_model_load.argtypes = [ctypes.c_char_p]
    lib.odana_model_step.restype = ctypes.c_int32
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
    assert lib.odana_model_load(str(model).encode()) == 0
    tokens, logits = [], []
    token, position = PROMPT[0], 0
    for step in range(len(PROMPT) + GENERATED):
        token = PROMPT[step] if step < len(PROMPT) else tokens[-1]
        tokens.append(lib.odana_model_step(token, position))
        out = np.zeros(tiny_qwen3.VOCAB, dtype=np.float32)
        assert lib.odana_model_logits(out.ctypes.data, out.size) == out.size
        logits.append(out)
        position += 1
    return tokens, logits


GPU_RUN_JS = """
async ({wasm, model, prompt, generated, maxContext}) => {
  const decode = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const bytes = decode(model);
  const source = {size: bytes.length, read: async (a, b) => bytes.slice(a, b)};
  const engine = await OdanaEngine.load({wasm: decode(wasm), source, maxContext});
  const tokens = [], logits = [];
  for (let step = 0; step < prompt.length + generated; ++step) {
    const token = step < prompt.length ? prompt[step] : tokens[tokens.length - 1];
    tokens.push(engine.step(token, step));
    logits.push(Array.from(engine.logits()));
  }
  return {tokens, logits, backend: engine.backendName};
}
"""


def test_webgl2_matches_native_cpu(builds, model_path, browser):
    want_tokens, want_logits = native_run(builds["lib"], model_path)
    page = browser.new_page()
    page.goto("about:blank")
    page.add_script_tag(content=(REPO / "web" / "engine.js").read_text())
    got = page.evaluate(
        GPU_RUN_JS,
        {
            "wasm": base64.b64encode(builds["wasm"].read_bytes()).decode(),
            "model": base64.b64encode(model_path.read_bytes()).decode(),
            "prompt": PROMPT,
            "generated": GENERATED,
            "maxContext": MAX_CONTEXT,
        },
    )
    page.close()

    assert got["backend"] == "webgl2"
    for step, (gpu, cpu) in enumerate(zip(got["logits"], want_logits)):
        scale = float(np.max(np.abs(cpu)))
        error = float(np.max(np.abs(np.array(gpu, dtype=np.float32) - cpu)))
        assert error <= GPU_TOLERANCE * scale, f"step {step}: {error} vs {scale}"
    assert got["tokens"] == want_tokens


PROGRESS_JS = """
async ({wasm, model, maxContext}) => {
  const decode = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const bytes = decode(model);
  const source = {size: bytes.length, read: async (a, b) => bytes.slice(a, b)};
  const events = [];
  await OdanaEngine.load({wasm: decode(wasm), source, maxContext,
                          onProgress: (e) => events.push({...e})});
  return {events, size: bytes.length};
}
"""


def test_load_reports_weight_progress(builds, model_path, browser):
    """load() calls onProgress({stage: 'weights', done, total, tensor}) after
    every tensor: done grows to total (bytes of all tensors), so pages and
    scripts can show how far loading is."""
    page = browser.new_page()
    page.goto("about:blank")
    page.add_script_tag(content=(REPO / "web" / "engine.js").read_text())
    got = page.evaluate(
        PROGRESS_JS,
        {
            "wasm": base64.b64encode(builds["wasm"].read_bytes()).decode(),
            "model": base64.b64encode(model_path.read_bytes()).decode(),
            "maxContext": MAX_CONTEXT,
        },
    )
    page.close()

    weights = [e for e in got["events"] if e["stage"] == "weights"]
    tensors = 2 + 11 * tiny_qwen3.LAYERS  # token_embd, output_norm + 11 per layer
    assert len(weights) == tensors
    done = [e["done"] for e in weights]
    assert done == sorted(done) and done[0] > 0
    total = weights[0]["total"]
    assert all(e["total"] == total for e in weights)
    assert done[-1] == total and 0 < total < got["size"]
    assert all(isinstance(e["tensor"], str) and e["tensor"] for e in weights)


HEADER_PADDING = 300_000  # strings: a ~7 MB header, like Qwen3's vocabulary
MAX_HEADER_READS = 8  # doubling from 1 MiB reaches 7 MB in 4 reads

HEADER_READS_JS = """
async ({wasm, model, maxContext, maxReads}) => {
  const decode = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const bytes = decode(model);
  let headerReads = 0;
  const source = {size: bytes.length, read: async (a, b) => {
    if (a === 0 && ++headerReads > maxReads) throw new Error('too many header reads');
    return bytes.slice(a, b);
  }};
  await OdanaEngine.load({wasm: decode(wasm), source, maxContext});
  return {headerReads, size: bytes.length};
}
"""


def test_large_header_is_read_in_few_requests(builds, tmp_path, browser):
    """A header larger than the first read is fetched with growing reads, not
    once per extra item: a real model's header (MBs of vocabulary) must not
    take thousands of re-reads (each re-read copies the whole prefix)."""
    model = tiny_qwen3.write(tmp_path / "padded.gguf", padding=HEADER_PADDING)
    page = browser.new_page()
    page.goto("about:blank")
    page.add_script_tag(content=(REPO / "web" / "engine.js").read_text())
    got = page.evaluate(
        HEADER_READS_JS,
        {
            "wasm": base64.b64encode(builds["wasm"].read_bytes()).decode(),
            "model": base64.b64encode(model.read_bytes()).decode(),
            "maxContext": MAX_CONTEXT,
            "maxReads": MAX_HEADER_READS,
        },
    )
    page.close()
    assert got["size"] > 4 << 20  # the header really is larger than one read
    assert 2 <= got["headerReads"] <= MAX_HEADER_READS
