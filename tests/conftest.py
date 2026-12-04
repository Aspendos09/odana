"""Shared pytest fixtures: built WASM kernels and a GPU-free Chromium page.

What it provides:
  - kernel_wasm: {"simd": bytes, "relaxed": bytes}, built once per session by
    tools/build.py into a temporary folder. Skips with "Zig not found" when the
    compiler is missing.
  - page: one Chromium page on about:blank for the session. Chromium runs with
    the GPU disabled (WebGL through SwiftShader), so tests never touch the real
    GPU.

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
def page():
    """A Chromium page on about:blank with the GPU disabled."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=CHROMIUM_ARGS)
        browser_page = browser.new_page()
        browser_page.goto("about:blank")
        yield browser_page
        browser.close()
