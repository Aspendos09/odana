"""Two Vulkan backends in one process (ARCHITECTURE 5.3): the language model
and the vision encoder (--mmproj) each open their own VkInstance/VkDevice.

What it checks: odana_kernel_check --two-backends runs Linear on a first
VkBackend, opens a second one on the same file, runs it there (must match),
destroys the second, and runs the first again: the result equals W . X. Each
backend must call Vulkan through its own function table; with one shared
table the second Init replaced the first's device functions. On a machine
with one Vulkan driver both tables hold the same addresses, so this checks
the lifecycle (create, interleave, destroy) rather than catching a mixed-
driver mismatch directly.

Where it runs: as tests/test_vk_quant_types.py (real GPU through the Windows
build when WSL interop exists, else Lavapipe; ODANA_TEST_DEVICE overrides).

Extending: another operation is one more flag in FLAGS.
"""

import numpy as np

from tests.test_vk_quant_types import (  # noqa: F401 (checker is a fixture)
    F32,
    TOKENS,
    TOLERANCE,
    checker,
    reference_weight,
    run_check,
    weight_bytes,
)

SEED = 3


def test_second_backend_lifecycle_keeps_first_correct(checker, tmp_path):
    rng = np.random.default_rng(SEED)
    raw = weight_bytes(rng, F32)
    x = rng.standard_normal((TOKENS, reference_weight(F32, raw).shape[1]))
    y, log = run_check(checker, tmp_path, F32, raw, x.astype(np.float32),
                       "--two-backends")
    assert y is not None, log
    want = x.astype(np.float32).astype(np.float64) @ reference_weight(F32, raw).T
    err = np.max(np.abs(y - want)) / np.max(np.abs(want))
    assert err < TOLERANCE, f"{err:.3g}\n{log}"
