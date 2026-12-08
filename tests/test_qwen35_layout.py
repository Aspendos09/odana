"""Qwen3.5 GGUF packing variants load and compute the same model
(ARCHITECTURE 4.6.1, RESEARCH 27).

What it checks: the tiny Qwen3.5 (tests/tiny_qwen35.py) is written three times
with the same weights:
  - "split": separate attn_qkv / attn_gate / ssm_alpha / ssm_beta;
  - "fused": attn_qkv_gate = [attn_qkv | attn_gate] and
    ssm_beta_alpha = [ssm_beta | ssm_alpha] (newer llama.cpp / Unsloth
    converters, e.g. Qwen3.5-4B-FT-v3);
  - "fused + MTP": also block_count + 1 with nextn_predict_layers = 1 and a
    blk.N MTP block holding nextn.* tensors.
All three must load (the fused and MTP files used to fail with
kMissingTensor) and give bit-identical logits after a prompt and after greedy
decode steps, since the rewrite only renames row slices of the same bytes and
skips the MTP block. "split" itself matches the numpy oracle (the oracle reads
the separate names), so all three are right, not only equal.

How it runs: the native shared library through ctypes, CPU only (no GPU).

Extending: another converter variant is one more layout in
tests/tiny_qwen35.py LAYOUTS and one more case here.
"""

import numpy as np
import pytest

from tests import tiny_qwen35
from tests.qwen35_reference import Qwen35Reference
from tests.test_qwen35 import DECODE_STEPS, PROMPT, TOLERANCE, forward, load, logits

VARIANTS = {
    "split": {"layout": "split"},
    "fused": {"layout": "fused"},
    "fused_mtp": {"layout": "fused", "mtp": True},
}


def _run(lib) -> np.ndarray:
    """Logits after PROMPT and after each greedy decode step."""
    assert forward(lib, PROMPT, 0) == 0
    out = [logits(lib)]
    position = len(PROMPT)
    for _ in range(DECODE_STEPS):
        token = int(np.argmax(out[-1]))
        assert forward(lib, [token], position) == 0
        position += 1
        out.append(logits(lib))
    return np.stack(out)


@pytest.fixture(scope="module")
def variant_logits(tmp_path_factory) -> dict[str, np.ndarray]:
    result = {}
    for name, options in VARIANTS.items():
        path = tiny_qwen35.write(
            tmp_path_factory.mktemp(f"tiny35_{name}") / f"tiny-qwen35-{name}.gguf",
            **options,
        )
        result[name] = _run(load(tmp_path_factory, path))
        if name == "split":
            result["oracle_path"] = path
    return result


def test_split_layout_matches_oracle(variant_logits):
    oracle = Qwen35Reference(variant_logits["oracle_path"])
    expected = [oracle.run(PROMPT)[-1]]
    for _ in range(DECODE_STEPS):
        expected.append(oracle.step(int(np.argmax(expected[-1]))))
    got = variant_logits["split"]
    expected = np.stack(expected)
    err = np.abs(got - expected).max() / np.abs(expected).max()
    assert err < TOLERANCE, f"relative error {err:.3g}"


@pytest.mark.parametrize("name", ["fused", "fused_mtp"])
def test_fused_and_mtp_layouts_equal_split(variant_logits, name):
    assert np.array_equal(variant_logits[name], variant_logits["split"]), (
        f"{name}: max |diff| "
        f"{np.abs(variant_logits[name] - variant_logits['split']).max():.3g}"
    )
