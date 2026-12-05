"""Tests for the measurement page (probe/ -> dist/probe.html), in quick mode.

What it checks (docs/ARCHITECTURE.md section 10):
  1. Environment: cores, crossOriginIsolated false on file://, WebGL2 through
     SwiftShader, WebGPU through the software adapter (a guard: anything else
     fails), a fake adapter with shader-f16, and no WebGPU at all.
  2. CPU self-test: both WASM builds agree with the page's scalar JS reference,
     and that JS reference agrees with the numpy one (tests/q4_reference.py).
  3. Worker pool: 1 and N workers give numbers > 0; splitting by output rows
     gives the single-worker result exactly, splitting the reduction within
     float32 summation error.
  4. Sync simulation: a 32-layer token time is reported.
  5. WebGL2 self-test: the Q4 shaders match the CPU kernel (relative 1e-4).
  6. WebGPU self-test on the software adapter, same tolerance.
  7. The "copy JSON" output parses, matches probe/result.schema.json and the
     page's result object; the built page is one self-contained file.

How it runs: the page is built once into a temporary folder and opened from
file:// with #quick (small sizes) in the GPU-free Chromium of tests/conftest.py.

Extending: a new measurement gets a field in probe/result.schema.json, a line in
ARCHITECTURE.md section 10.3 and a test here reading it from probe_result.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from tests import q4_reference as ref

REPO = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO / "probe" / "result.schema.json"
PROBE_TIMEOUT_MS = 180_000  # quick mode takes seconds; SwiftShader can be slow
CPU_TOLERANCE = 1e-5  # float32 summation error relative to sum |terms|
GPU_TOLERANCE = 1e-4  # shader float order and dequantized x
SYNC_LAYERS = 32  # Qwen3.5-4B layers (ARCHITECTURE.md section 2.1)
SYNCS_PER_LAYER = 2  # after the mixer and after the FFN (section 5.1)
SEED = 20261204

FAKE_F16_ADAPTER_JS = """
Object.defineProperty(Navigator.prototype, 'gpu', {configurable: true, get: () => ({
  requestAdapter: async () => ({
    features: new Set(['shader-f16']),
    info: {vendor: 'fake-vendor', architecture: 'fake-arch',
           description: 'fake adapter', isFallbackAdapter: false},
    limits: {},
    requestDevice: async () => { throw new Error('fake adapter has no device'); },
  }),
})});
"""
NO_WEBGPU_JS = """
Object.defineProperty(Navigator.prototype, 'gpu', {configurable: true, get: () => undefined});
"""


@pytest.fixture(scope="session")
def probe_html(tmp_path_factory) -> Path:
    """Builds dist/probe.html into a temporary folder; skips without Zig."""
    from tools import build

    try:
        return build.build_probe(tmp_path_factory.mktemp("probe"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")


def open_probe(browser, probe_html: Path, hash_part: str, init_script: str = ""):
    """Opens the probe page from file:// and waits until it is done.

    Returns (page, result dict). The caller closes the page.
    """
    probe_page = browser.new_page()
    if init_script:
        probe_page.add_init_script(init_script)
    errors = []
    probe_page.on("pageerror", lambda error: errors.append(str(error)))
    probe_page.goto(f"{probe_html.as_uri()}#{hash_part}")
    probe_page.wait_for_function(
        "document.body.dataset.state === 'done'", timeout=PROBE_TIMEOUT_MS
    )
    assert errors == [], f"uncaught page errors: {errors}"
    return probe_page, probe_page.evaluate("window.OdanaProbe.result")


@pytest.fixture(scope="module")
def probe_run(browser, probe_html):
    """One full quick run: (page, result)."""
    probe_page, result = open_probe(browser, probe_html, "quick")
    yield probe_page, result
    probe_page.close()


@pytest.fixture(scope="module")
def probe_result(probe_run) -> dict:
    """The result object of the quick run."""
    return probe_run[1]


def assert_self_test_ok(self_test: dict, tolerance: float) -> None:
    """A self-test entry passed with an error within tolerance."""
    assert self_test["error"] is None
    assert self_test["ok"] is True
    assert 0 <= self_test["max_rel_error"] <= tolerance


# 1. Environment ------------------------------------------------------------


def test_env_reports_cpu_and_isolation(probe_result):
    env = probe_result["env"]
    assert isinstance(env["cores"], int) and env["cores"] > 0
    assert env["cross_origin_isolated"] is False  # file:// is never isolated
    assert env["shared_array_buffer"] is False
    assert env["relaxed_simd"] is True  # Chromium 153 ships relaxed SIMD


def test_env_reports_webgl2_on_swiftshader(probe_result):
    webgl2 = probe_result["env"]["webgl2"]
    assert webgl2["available"] is True
    assert "SwiftShader" in webgl2["renderer"]
    assert webgl2["color_buffer_float"] is True
    assert webgl2["max_texture_size"] >= 4096


def test_webgpu_adapter_is_the_software_one(probe_result):
    # Guard: tests must never run shaders on the owner's GPU.
    webgpu = probe_result["env"]["webgpu"]
    assert webgpu["available"] is True
    assert webgpu["architecture"] == "swiftshader"
    assert webgpu["is_fallback"] is True
    assert webgpu["shader_f16"] is False


def test_fake_adapter_with_shader_f16_is_reported_and_page_survives(
    browser, probe_html
):
    probe_page, result = open_probe(
        browser, probe_html, "quick&sections=webgpu", FAKE_F16_ADAPTER_JS
    )
    probe_page.close()

    env_gpu = result["env"]["webgpu"]
    assert env_gpu["available"] is True
    assert env_gpu["shader_f16"] is True
    assert env_gpu["description"] == "fake adapter"
    assert result["webgpu"]["available"] is True
    assert "fake adapter has no device" in result["webgpu"]["error"]
    assert result["cpu"] is None and result["webgl2"] is None  # not selected


def test_missing_webgpu_is_reported(browser, probe_html):
    probe_page, result = open_probe(
        browser, probe_html, "quick&sections=webgpu", NO_WEBGPU_JS
    )
    probe_page.close()

    assert result["env"]["webgpu"]["available"] is False
    assert result["webgpu"]["available"] is False
    assert result["webgpu"]["matvec_f32_gbps"] is None


# 2. CPU self-test ----------------------------------------------------------


@pytest.mark.parametrize("build", ["simd", "relaxed"])
def test_cpu_self_test_passes(probe_result, build):
    assert_self_test_ok(probe_result["cpu"]["self_test"][build], CPU_TOLERANCE)


def test_js_reference_quantize_matches_numpy(probe_run):
    probe_page, _ = probe_run
    rng = np.random.default_rng(SEED)
    x = (rng.standard_normal(8 * ref.BLOCK) * 3).astype(np.float32)
    x[: ref.BLOCK] = 0.0

    got = probe_page.evaluate(
        """(x) => { const r = OdanaProbe.reference.quantizeQ8(new Float32Array(x));
                    return {q: Array.from(r.q), d: Array.from(r.d)}; }""",
        x.tolist(),
    )

    expected_q, expected_d = ref.quantize_q8(x)
    np.testing.assert_array_equal(np.array(got["q"], dtype=np.int8), expected_q)
    np.testing.assert_array_equal(np.array(got["d"], dtype=np.float32), expected_d)


def test_js_reference_matvec_matches_numpy(probe_run):
    probe_page, _ = probe_run
    rng = np.random.default_rng(SEED)
    rows, blocks = 9, 4
    weights = rng.integers(-8, 8, size=(rows, blocks * ref.BLOCK))
    wd = rng.uniform(1e-3, 1e-1, size=(rows, blocks)).astype(np.float32)
    xq = rng.integers(-127, 128, size=blocks * ref.BLOCK).astype(np.int8)
    xd = rng.uniform(1e-3, 1.0, size=blocks).astype(np.float32)

    got = probe_page.evaluate(
        """([wq, wd, xq, xd, rows, blocks]) => {
             const r = OdanaProbe.reference.matvecQ4(new Uint8Array(wq),
                 new Float32Array(wd), new Int8Array(xq), new Float32Array(xd),
                 rows, blocks);
             return {out: Array.from(r.out), magnitude: Array.from(r.magnitude)}; }""",
        [
            ref.pack_q4(weights).tolist(),
            wd.reshape(-1).tolist(),
            xq.tolist(),
            xd.tolist(),
            rows,
            blocks,
        ],
    )

    expected, magnitude = ref.matvec(weights, wd, xq, xd)
    np.testing.assert_allclose(got["magnitude"], magnitude, rtol=1e-12)
    assert np.all(np.abs(np.array(got["out"]) - expected) <= 1e-12 * magnitude)


# 3. Worker pool ------------------------------------------------------------


def test_cpu_runs_with_one_and_many_workers(probe_result):
    runs = probe_result["cpu"]["runs"]
    worker_counts = {run["workers"] for run in runs}
    assert 1 in worker_counts and max(worker_counts) > 1
    assert {run["build"] for run in runs if run["workers"] == 1} == {"simd", "relaxed"}
    for run in runs:
        assert run["matvec_gbps"] > 0 and run["matmul_gflops"] > 0


def test_split_across_workers_matches_single_worker(probe_result):
    split = probe_result["cpu"]["split_check"]
    assert split["workers"] > 1
    assert split["column_split_equal"] is True
    assert 0 <= split["row_split_max_rel_error"] <= CPU_TOLERANCE
    assert split["ok"] is True


# 4. Sync simulation --------------------------------------------------------


def test_sync_simulation_reports_token_time(probe_result):
    sync = probe_result["cpu"]["sync_sim"]
    assert sync["layers"] == SYNC_LAYERS
    assert sync["syncs_per_token"] == SYNC_LAYERS * SYNCS_PER_LAYER
    assert sync["workers"] > 1
    assert sync["token_ms"] > 0 and sync["compute_ms"] > 0
    assert sync["sync_roundtrip_us"] > 0
    # Main-thread reduction is timed on its own, inside the token time.
    assert 0 <= sync["reduce_ms"] <= sync["token_ms"]


# 5. WebGL2 -----------------------------------------------------------------


def test_webgl2_shaders_match_cpu_kernel(probe_result):
    webgl2 = probe_result["webgl2"]
    assert webgl2["error"] is None
    assert_self_test_ok(webgl2["self_test"], GPU_TOLERANCE)


def test_webgl2_reports_numbers(probe_result):
    webgl2 = probe_result["webgl2"]
    assert webgl2["matvec_gbps"] > 0
    assert webgl2["matmul4_gflops"] > 0
    assert webgl2["draw_us"] > 0


# 6. WebGPU -----------------------------------------------------------------


def test_webgpu_f32_kernel_matches_cpu_kernel(probe_result):
    webgpu = probe_result["webgpu"]
    assert webgpu["error"] is None
    assert_self_test_ok(webgpu["self_test"], GPU_TOLERANCE)
    assert webgpu["matvec_f32_gbps"] > 0


# 7. JSON output and packaging ----------------------------------------------


def test_copied_json_matches_schema_and_result(probe_run):
    probe_page, result = probe_run
    copied = json.loads(probe_page.inner_text("#result-json"))
    schema = json.loads(SCHEMA_PATH.read_text())

    Draft202012Validator.check_schema(schema)
    errors = sorted(Draft202012Validator(schema).iter_errors(copied), key=str)
    assert errors == [], "\n".join(e.message for e in errors[:10])
    assert copied == result
    assert copied["mode"] == "quick"
    assert probe_page.is_visible("#copy-json")


def test_estimates_are_derived_from_measurements(probe_result):
    estimates = probe_result["estimates"]
    for key in ["decode_tok_s_cpu", "prompt_6k_s_cpu", "decode_tok_s_webgl2"]:
        assert estimates[key] > 0, key
    assert estimates["prompt_6k_s_webgl2"] > 0


def test_probe_is_one_self_contained_file(probe_html):
    html = probe_html.read_text()
    assert not re.search(r"<script[^>]*\ssrc=", html), "external script left"
    assert not re.search(r"<link[^>]*\shref=", html), "external stylesheet left"
    assert len(html) > 2 * 10_000  # both WASM builds are embedded (base64)
