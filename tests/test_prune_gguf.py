"""tools/prune_gguf.py removes experts by copying bytes, and changes nothing else
(ARCHITECTURE 19.4).

What it checks, on the tiny Inkling and Qwen4 files of tests/tiny_*.py (their
expert tensors cover IQ, NVFP4, Q2_0, K-quant and F32 types):
  - every per-expert tensor holds exactly the bytes of the kept experts, in the
    original order; every other tensor and metadata value is unchanged;
  - the engine computes the same logits from the pruned file as from the
    original when the router never selects the removed experts;
  - bad requests (fewer experts than the router uses, missing or non-finite
    scores, an existing output, a split file) are refused, and leave no file.

Inputs: none (files are written to tmp_path). The engine test runs on
Vulkan (the CPU backend has no Inkling): like tests/test_vk_inkling.py, or on
Lavapipe with a prebuilt Linux odana_eval named by ODANA_TEST_EVAL.

Extending: a model family with other per-expert tensors gets its tiny file in
MODELS.
"""

import json
import os
import struct
import subprocess

import numpy as np
import pytest

from tests import gguf_builder as gb
from tests import tiny_inkling, tiny_qwen4
from tests.test_vk_inkling import evaluator  # noqa: F401
from tools import prune_gguf as pg

KEEP = 10
PROMPT = "3,17,40,9,120,77,5,31,200,8,64,11"
STEPS = 4
RUN_TIMEOUT_S = 300
# Added to the router bias of removed experts: probabilities are in 0 .. 1, so
# the router can never pick them.
NEVER = -1e3
MODELS = {"inkling": tiny_inkling, "qwen4": tiny_qwen4}


@pytest.fixture(scope="module")
def inkling(tmp_path_factory):
    """The tiny Inkling file; tests only read it."""
    return tiny_inkling.write(tmp_path_factory.mktemp("inkling") / "tiny.gguf").path


@pytest.fixture(scope="module", params=list(MODELS))
def source(request, tmp_path_factory):
    """(module, path) of a tiny MoE file; tests only read it."""
    if request.param == "inkling":
        return tiny_inkling, request.getfixturevalue("inkling")
    module = MODELS[request.param]
    path = tmp_path_factory.mktemp(request.param) / "tiny.gguf"
    return module, module.write(path).path


def _scores(module, seed: int = 3) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    return rng.random((module.LAYERS, module.EXPERTS)).tolist()


def _saliency(tmp_path, scores):
    path = tmp_path / "saliency.json"
    path.write_text(
        json.dumps({"expert_count": len(scores[0]), "scores": scores}), encoding="utf-8"
    )
    return path


def _tensor_bytes(header, name: str) -> bytes:
    tensor = next(t for t in header.tensors if t.name == name)
    with open(header.path, "rb") as f:
        f.seek(header.data_start + tensor.offset)
        return f.read(tensor.nbytes)


def _kept(scores, layer: int, keep: int) -> list[int]:
    return sorted(np.argsort(-np.array(scores[layer]), kind="stable")[:keep].tolist())


def test_kept_experts_are_copied_byte_for_byte(source, tmp_path):
    module, path = source
    scores = _scores(module)
    out = tmp_path / "pruned.gguf"
    pg.prune(path, _saliency(tmp_path, scores), KEEP, out)
    before, after = pg.read_header(path), pg.read_header(out)

    assert [t.name for t in after.tensors] == [t.name for t in before.tensors]
    sliced = 0
    for old, new in zip(before.tensors, after.tensors):
        raw = _tensor_bytes(before, old.name)
        assert new.type == old.type
        if "_exps." in old.name or old.name.endswith(
            ("ffn_gate_inp.weight", "exp_probs_b.bias")
        ):
            sliced += 1
            assert new.dims == [*old.dims[:-1], KEEP]
            size = len(raw) // module.EXPERTS
            layer = int(old.name.split(".")[1])
            raw = b"".join(
                raw[e * size : (e + 1) * size] for e in _kept(scores, layer, KEEP)
            )
        else:
            assert new.dims == old.dims
        assert _tensor_bytes(after, new.name) == raw, old.name
    assert sliced >= 3 * module.LAYERS


def test_metadata_changes_only_the_expert_count(source, tmp_path):
    module, path = source
    out = tmp_path / "pruned.gguf"
    scores = _scores(module)
    pg.prune(path, _saliency(tmp_path, scores), KEEP, out)
    before, after = pg.read_header(path), pg.read_header(out)
    added = after.kvs[len(before.kvs) :]
    assert [kv.key for kv in added] == [pg.KEPT_KEY]
    changed = [old.key for old, new in zip(before.kvs, after.kvs) if old.raw != new.raw]
    assert changed == [f"{module.ARCH}.expert_count"]
    assert after.integer(f"{module.ARCH}.expert_count") == KEEP
    # The ids of the kept experts, layer after layer, for later comparison
    # with a masked run of the original.
    kept = [e for layer in range(module.LAYERS) for e in _kept(scores, layer, KEEP)]
    count = len(kept)
    assert added[0].payload[-4 * count :] == struct.pack(f"<{count}i", *kept)


def _logits(eval_command, model, out) -> np.ndarray:
    """Logit rows of PROMPT and STEPS greedy tokens."""
    command, convert, env = eval_command
    result = subprocess.run(
        [*command, convert(model), PROMPT, str(STEPS), convert(out), "--vulkan"],
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_S,
        env={**os.environ, **env},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return np.fromfile(out, dtype="<f4").reshape(STEPS + 1, -1)


@pytest.fixture(scope="module")
def eval_command(request):
    """(command prefix, path converter, extra env) of an odana_eval."""
    prebuilt = os.environ.get("ODANA_TEST_EVAL")
    if prebuilt:
        return [prebuilt], str, {"ODANA_VK_DEVICE": "cpu"}
    return request.getfixturevalue("evaluator")


def test_engine_gives_the_logits_of_the_masked_original(
    eval_command, inkling, tmp_path
):
    m, path = tiny_inkling, inkling
    scores = _scores(m)
    header = pg.read_header(path)
    data = bytearray(path.read_bytes())
    for layer in range(m.LAYERS):  # mask the experts that pruning removes
        bias = next(
            t for t in header.tensors if t.name == f"blk.{layer}.exp_probs_b.bias"
        )
        for e in set(range(m.EXPERTS)) - set(_kept(scores, layer, KEEP)):
            at = header.data_start + bias.offset + 4 * e
            data[at : at + 4] = struct.pack("<f", NEVER)
    masked = tmp_path / "masked.gguf"
    masked.write_bytes(data)
    pruned = tmp_path / "pruned.gguf"
    pg.prune(path, _saliency(tmp_path, scores), KEEP, pruned)

    expected = _logits(eval_command, masked, tmp_path / "masked.bin")
    np.testing.assert_array_equal(
        _logits(eval_command, pruned, tmp_path / "pruned.bin"), expected
    )
    # The mask matters: the unmasked model gives other logits.
    assert not np.array_equal(
        _logits(eval_command, path, tmp_path / "full.bin"), expected
    )


@pytest.mark.parametrize(
    "keep, edit, message",
    [
        (tiny_inkling.USED - 1, None, "expert_used_count"),
        (tiny_inkling.EXPERTS, None, "expert_count"),
        (KEEP, lambda s: s.pop(), "layer 7"),
        (KEEP, lambda s: s.__setitem__(2, None), "layer 2"),
        (KEEP, lambda s: s[1].pop(), "layer 1"),
        (KEEP, lambda s: s[3].__setitem__(0, float("nan")), "layer 3"),
    ],
    ids=["too-few", "nothing-removed", "missing", "null", "short", "nan"],
)
def test_bad_requests_are_refused(inkling, tmp_path, keep, edit, message):
    path = inkling
    scores = _scores(tiny_inkling)
    if edit is not None:
        edit(scores)
    out = tmp_path / "out" / "pruned.gguf"
    with pytest.raises(pg.PruneError, match=message):
        pg.prune(path, _saliency(tmp_path, scores), keep, out)
    assert not out.parent.exists() or not list(out.parent.iterdir())


def test_existing_output_is_kept(inkling, tmp_path):
    path = inkling
    saliency = _saliency(tmp_path, _scores(tiny_inkling))
    out = tmp_path / "pruned.gguf"
    out.write_bytes(b"mine")
    with pytest.raises(pg.PruneError, match="exists"):
        pg.prune(path, saliency, KEEP, out)
    assert out.read_bytes() == b"mine"


def test_trailing_dimensions_of_one_are_not_the_expert_axis(tmp_path):
    """Cascade-3's file stores the router bias as [experts, 1]."""
    g = gb.GgufBytes().kv("general.architecture", gb.STRING, "x")
    g.kv("x.expert_count", gb.U32, 4)
    g.tensor(b"blk.0.exp_probs_b.bias", [4, 1], 0, 0)
    path = tmp_path / "bias.gguf"
    path.write_bytes(g.build(data=struct.pack("<4f", 0, 1, 2, 3)))
    saliency = {"expert_count": 4, "scores": [[5, 1, 0, 9]]}
    out = tmp_path / "out.gguf"
    pg.prune(path, saliency, 2, out)
    after = pg.read_header(out)
    assert after.tensors[0].dims == [2, 1]
    assert _tensor_bytes(after, "blk.0.exp_probs_b.bias") == struct.pack("<2f", 0, 3)


def test_files_without_experts_and_split_files_are_refused(tmp_path):
    saliency = _saliency(tmp_path, _scores(tiny_inkling))
    dense = tmp_path / "dense.gguf"
    g = gb.GgufBytes().kv("general.architecture", gb.STRING, "qwen3")
    dense.write_bytes(g.build())
    with pytest.raises(pg.PruneError, match="expert_count"):
        pg.prune(dense, saliency, KEEP, tmp_path / "a.gguf")
    split = tiny_qwen4.write(tmp_path / "s.gguf", split=True).path
    with pytest.raises(pg.PruneError, match="split"):
        pg.prune(
            split, _saliency(tmp_path, _scores(tiny_qwen4)), KEEP, tmp_path / "b.gguf"
        )


def test_cli_dry_run_reports_the_size_and_writes_nothing(inkling, tmp_path, capsys):
    path = inkling
    saliency = _saliency(tmp_path, _scores(tiny_inkling))
    out_dir = tmp_path / "pruned"
    args = [str(path), "--saliency", str(saliency), "--keep", str(KEEP)]
    args += ["--out-dir", str(out_dir)]
    assert pg.main([*args, "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert not out_dir.exists()
    assert pg.main(args) == 0
    out = out_dir / f"tiny-moe{KEEP}.gguf"
    assert out.stat().st_size == report["out_bytes"] < path.stat().st_size


def test_type_table_equals_the_core_table():
    """The tool's block sizes are the ones core/gguf/ggml_types.h uses."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    text = (root / "core/gguf/ggml_types.h").read_text(encoding="utf-8")
    table = text.split("kGgmlTypes[kGgmlTypeCount] = {")[1].split("\n};")[0]
    rows = re.findall(r'^    (?:\{"\w+", (\d+), (\d+)\}|(kRemoved)),', table, re.M)
    expected = {
        i: (int(block), int(size))
        for i, (block, size, removed) in enumerate(rows)
        if not removed
    }
    assert pg.TYPE_BLOCKS == expected
