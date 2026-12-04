"""Shared pytest fixtures: built WASM kernels and a GPU-free Chromium.

What it provides:
  - kernel_wasm: {"simd": bytes, "relaxed": bytes}, built once per session by
    tools/build.py into a temporary folder. Skips with "Zig not found" when the
    compiler is missing.
  - browser: one Chromium for the session. It runs with the GPU disabled: WebGL2
    goes through SwiftShader and WebGPU through SwiftShader's software adapter,
    so tests never touch the real GPU. tests/test_probe.py checks
    that the WebGPU adapter really is the software one.
  - page: one page of that browser on about:blank.

What it leaves to others: per-module fixtures live next to their tests.

Extending: a new build target gets a new key from tools/build.py; a new browser
flag goes into CHROMIUM_ARGS with the reason next to it.
"""

import pytest
from playwright.sync_api import sync_playwright

CHROMIUM_ARGS = [
    "--disable-gpu",  # never use the owner's GPU
    "--use-angle=swiftshader",  # software WebGL2 for shader tests
    "--enable-unsafe-swiftshader",  # allow SwiftShader WebGL without a GPU
    "--enable-unsafe-webgpu",  # expose WebGPU although the GPU is disabled ...
    "--use-webgpu-adapter=swiftshader",  # ... through the software adapter only
]


@pytest.fixture(scope="session")
def kernel_wasm(tmp_path_factory) -> dict[str, bytes]:
    """Builds the probe kernels (kernels/q4.cpp) and returns their bytes by variant."""
    from tools import build

    try:
        paths = build.build_kernels(tmp_path_factory.mktemp("dist"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    return {variant: path.read_bytes() for variant, path in paths.items()}


@pytest.fixture(scope="session")
def browser():
    """A GPU-free Chromium shared by the whole session."""
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(args=CHROMIUM_ARGS)
        yield chromium
        chromium.close()


@pytest.fixture(scope="session")
def page(browser):
    """A page on about:blank, shared by tests that load WASM into it."""
    browser_page = browser.new_page()
    browser_page.goto("about:blank")
    yield browser_page
    browser_page.close()
