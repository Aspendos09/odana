"""Vulkan device profile and tuning (ARCHITECTURE 5.3.11).

What it checks: `odana_kernel_check --device-profile` initializes the backend
and prints one profile line (family, subgroup sizes, features, tuning). On the
real GPU of this machine (RX 6700 XT) the family is amd-rdna and wave is 32,
the value every kernel was tuned with; on Lavapipe it is software. ODANA_VK_TUNE
changes the tuning, and a misspelled key or an impossible value (element_threads
not a power of two) is an Init error instead of being ignored. That a tuned
element_threads really reaches the shader (specialization constant) is checked
by running tests/test_qwen35_vision.py with ODANA_VK_TUNE=element_threads=64. The pure rules (classification, tuning table, override parsing,
subgroup choice) are static_asserts in native/vulkan/vk_device_profile.cpp.

Where it runs: like tests/test_vk_quant_types.py. No kernel runs, so it is
cheap on Lavapipe too.

Extending: a new tunable gets one more override case here.
"""

import os
import re
import subprocess

import pytest

from tests import gguf_builder as gb
from tests.test_vk_quant_types import (  # noqa: F401 (checker is a fixture)
    _device,
    checker,
)

RUN_TIMEOUT_S = 120
PROFILE = re.compile(r"^profile: family=(\S+) .* wave=(\d+)$", re.MULTILINE)


def _run(checker, tmp_path, extra_env: dict[str, str]):
    g = gb.GgufBytes()
    g.kv("general.architecture", gb.STRING, "kernel_check")
    w_path = tmp_path / "w.gguf"
    w_path.write_bytes(g.build(data=b""))
    command, convert, env = checker
    # WSL passes ODANA_* to Windows programs only through WSLENV.
    names = ":".join(extra_env)
    wslenv = ":".join(x for x in (os.environ.get("WSLENV", ""), names) if x)
    result = subprocess.run(
        [*command, convert(w_path), "-", "1", "-", "--vulkan", "--device-profile"],
        capture_output=True, text=True, timeout=RUN_TIMEOUT_S,
        env={**os.environ, **env, **extra_env, "WSLENV": wslenv},
    )
    return result.returncode, result.stdout + result.stderr


def test_device_profile_reports_family_and_tuning(checker, tmp_path):
    code, log = _run(checker, tmp_path, {})
    assert code == 0, log
    m = PROFILE.search(log)
    assert m, log
    family, wave = m.group(1), int(m.group(2))
    if _device() == "gpu":
        assert (family, wave) == ("amd-rdna", 32), log
    else:
        assert family == "software", log


def test_tune_override_applies_and_typos_fail(checker, tmp_path):
    code, log = _run(checker, tmp_path, {"ODANA_VK_TUNE": "wave=16"})
    assert code == 0, log
    assert PROFILE.search(log).group(2) == "16", log
    code, log = _run(checker, tmp_path, {"ODANA_VK_TUNE": "wav=16"})
    assert code != 0 and "ODANA_VK_TUNE" in log, log


def test_element_threads_default_override_and_limits(checker, tmp_path):
    code, log = _run(checker, tmp_path, {})
    assert code == 0 and "element_threads=256" in log, log
    code, log = _run(checker, tmp_path, {"ODANA_VK_TUNE": "element_threads=64"})
    assert code == 0 and "element_threads=64" in log, log
    # Not a power of two: refused at Init, not built into a pipeline.
    code, log = _run(checker, tmp_path, {"ODANA_VK_TUNE": "element_threads=96"})
    assert code != 0 and "element_threads" in log, log


def test_device_profile_reports_hw_queues_and_tmu_formats(checker, tmp_path):
    code, log = _run(checker, tmp_path, {})
    assert code == 0, log
    m = re.search(
        r"sdma=(\d+) ace=(\d+) tmu_rgba8=([01]) tmu_bc4=([01])", log
    )
    assert m, log
    sdma, ace, tmu_rgba8, tmu_bc4 = (int(m.group(i)) for i in range(1, 5))
    if _device() == "gpu":
        assert sdma >= 1 and ace >= 1, log
        assert tmu_rgba8 == 1 and tmu_bc4 == 1, log
    else:
        assert tmu_rgba8 in (0, 1) and tmu_bc4 in (0, 1), log
