"""Layer T3 of the large-model test strategy for Qwen3.5 (ARCHITECTURE 8.0.1).

What it checks: the full Qwen3.5-4B-Q4_K_M on our engine against llama.cpp's
golden output (tests/golden/qwen35-4b-q4km.json, written once by
scratch/qwen35_golden.py). For each golden prompt the engine is fed the same
prompt token ids, then teacher-forced with llama.cpp's greedy tokens, so every
position is compared even after a near-tie flip:
  - at every position, KL(llama.cpp || ours) over llama.cpp's top-20
    candidates (both renormalized over those 20) is below KL_TOLERANCE, the
    main check: it weighs each difference by how likely the token is;
  - at every position, for each of llama.cpp's top-20 candidates, our
    probability (softmax of our logits) is within PROB_TOLERANCE of llama.cpp's;
  - our greedy token equals llama.cpp's, except where llama.cpp's top two
    candidates are a near tie (gap < TIE_MARGIN = 2 * PROB_TOLERANCE: with both
    probabilities within PROB_TOLERANCE the order may legitimately flip).
Logits never match bit for bit: llama.cpp quantizes activations to Q8_K for
k-quant dot products, we do not.

Backend: Vulkan exact by default (the fast backend, ARCHITECTURE 8.0.1), on
whatever device ODANA_VK_DEVICE selects; until the Vulkan backend accepts
qwen35 the test skips with the load error. ODANA_GOLDEN_BACKEND=cpu runs the
CPU reference engine instead, to validate this harness (slow: ~3.5 s per 4B
token), usually with ODANA_GOLDEN_PROMPTS=en_capital ODANA_GOLDEN_TOKENS=8.

Marked real_models: needs the model file in ~/models; skipped when the
file's size or SHA-256 prefix differs from the one the golden file was made
from.

Extending: another model is another golden file and a parametrize entry; the
`fast` path gets its own, looser tolerance once measured (ARCHITECTURE 8.0).
"""

import ctypes
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

REAL_MODEL = Path.home() / "models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf"
GOLDEN = Path(__file__).parent / "golden/qwen35-4b-q4km.json"
# Set from the CPU-engine measurement against this golden file.
# While None (uncalibrated), the test skips instead of silently passing.
KL_TOLERANCE: float | None = None
PROB_TOLERANCE: float | None = None
TIE_MARGIN: float | None = None
INIT_UNSUPPORTED_BACKEND = 4  # models::InitStatus::kUnsupportedBackend


def golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def selected_prompts() -> list[str]:
    if not GOLDEN.exists():
        return []
    names = list(golden()["prompts"])
    wanted = os.environ.get("ODANA_GOLDEN_PROMPTS")
    return [n for n in names if wanted is None or n in wanted.split(",")]


def sha256_prefix(path: Path, chars: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()[:chars]


def build_library(tmp_path_factory, use_vulkan: bool):
    from tools import build

    out = tmp_path_factory.mktemp("golden35")
    try:
        lib_path = (build.build_vulkan(out) if use_vulkan else build.build_native(out))[
            "lib"
        ]
    except (build.ZigNotFoundError, build.GlslangNotFoundError) as error:
        pytest.skip(f"toolchain missing: {error}")
    lib = ctypes.CDLL(str(lib_path))
    lib.odana_model_load_override.restype = ctypes.c_int32
    lib.odana_model_load_override.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
    ]
    lib.odana_model_error.restype = ctypes.c_double
    lib.odana_model_error.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.odana_model_forward.restype = ctypes.c_int32
    lib.odana_model_forward.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_step.restype = ctypes.c_int32
    lib.odana_model_step.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.odana_model_logits.restype = ctypes.c_double
    lib.odana_model_logits.argtypes = [ctypes.c_void_p, ctypes.c_double]
    return lib


def error_text(lib) -> str:
    buffer = ctypes.create_string_buffer(512)
    n = int(lib.odana_model_error(buffer, 512))
    return buffer.raw[:n].decode()


def is_unsupported(error: str) -> bool:
    """The Vulkan backend does not run qwen35 yet (as opposed to a real bug)."""
    return error == f"model init failed ({INIT_UNSUPPORTED_BACKEND})" or (
        error.startswith("Vulkan:") and "unsupported" in error.lower()
    )


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    if not REAL_MODEL.exists():
        pytest.skip(f"no {REAL_MODEL}")
    if not GOLDEN.exists():
        pytest.skip(f"no {GOLDEN}; run scratch/qwen35_golden.py")
    meta = golden()
    if (
        REAL_MODEL.stat().st_size != meta["model_size"]
        or sha256_prefix(REAL_MODEL, len(meta["model_sha256_prefix"]))
        != meta["model_sha256_prefix"]
    ):
        pytest.skip(f"{REAL_MODEL.name} is not the file the golden output came from")
    use_vulkan = os.environ.get("ODANA_GOLDEN_BACKEND", "vulkan") != "cpu"
    lib = build_library(tmp_path_factory, use_vulkan)
    if lib.odana_model_load_override(str(REAL_MODEL).encode(), b"", int(use_vulkan)):
        error = error_text(lib)
        if use_vulkan and is_unsupported(error):
            pytest.skip(f"Vulkan backend does not run qwen35 yet: {error}")
        pytest.fail(f"load failed: {error}")
    return lib


def probabilities(lib) -> np.ndarray:
    size = int(lib.odana_model_logits(None, 0))
    logits = np.zeros(size, dtype=np.float32)
    assert lib.odana_model_logits(logits.ctypes.data, size) == size
    z = logits.astype(np.float64) - logits.max()
    p = np.exp(z)
    return p / p.sum()


def top_kl(theirs: np.ndarray, ours: np.ndarray) -> float:
    """KL(theirs || ours) over the same candidates, each renormalized to sum 1
    (the golden file keeps only llama.cpp's top 20)."""
    t, o = theirs / theirs.sum(), ours / ours.sum()
    return float(np.sum(t * np.log(t / o)))


@pytest.mark.real_models
@pytest.mark.parametrize("name", selected_prompts())
def test_matches_llama_cpp_golden(engine, name):
    if (
        KL_TOLERANCE is None
        or PROB_TOLERANCE is None
        or TIE_MARGIN is None
        or not all(math.isfinite(x) for x in (KL_TOLERANCE, PROB_TOLERANCE, TIE_MARGIN))
    ):
        pytest.skip("golden tolerances are not yet calibrated from measurement")
    case = golden()["prompts"][name]
    positions = case["positions"]
    limit = os.environ.get("ODANA_GOLDEN_TOKENS")
    if limit is not None:
        positions = positions[: int(limit)]
    prompt = case["prompt_ids"]
    ids = (ctypes.c_int32 * len(prompt))(*prompt)
    assert engine.odana_model_forward(ids, len(prompt), 0) >= 0

    worst, worst_kl = 0.0, 0.0
    flips = []
    for i, gold in enumerate(positions):
        p = probabilities(engine)
        ours = p[gold["top_ids"]]
        theirs = np.array(gold["top_probs"])
        kl = top_kl(theirs, ours)
        diff = float(np.max(np.abs(ours - theirs)))
        worst, worst_kl = max(worst, diff), max(worst_kl, kl)
        assert kl <= KL_TOLERANCE, (
            f"{name} position {i}: KL over llama.cpp's top-20 {kl:.5f}"
        )
        assert diff <= PROB_TOLERANCE, (
            f"{name} position {i}: max |p diff| {diff:.4f} over llama.cpp's top-20"
        )
        if int(np.argmax(p)) != gold["token"]:
            gap = gold["top_probs"][0] - gold["top_probs"][1]
            assert gap < TIE_MARGIN, (
                f"{name} position {i}: we pick {int(np.argmax(p))}, llama.cpp "
                f"{gold['token']} with a clear gap {gap:.4f}"
            )
            flips.append(i)
        # Teacher forcing: continue with llama.cpp's token.
        assert engine.odana_model_step(gold["token"], len(prompt) + i) >= 0
    print(
        f"{name}: {len(positions)} positions, max KL20 {worst_kl:.5f}, "
        f"max |p diff| {worst:.4f}, near-tie flips at {flips}"
    )
