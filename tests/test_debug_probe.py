"""Engine DebugProbe and `dbg_*` session command tests (ARCHITECTURE 19.2).

What it checks, on real `odana_eval --session` binaries and tiny models:
  - dbg_topology returns valid arch, dim, n_loops, experts, used and layers for
    GraphModel (qwen35), Inkling2 (inkling), Qwen4 (qwen4), and Dory2 (dory2).
  - Inactive probe (never calling dbg_*) and scale alpha=1.0 produce
    bit-identical logits.
  - Scale bypass (alpha=0) safely alters logits (including Inkling block
    boundary kAttn and loop pass kLoopCtrl), and clearing rules restores exact
    baseline logits.
  - 256-bit mask_experts matches tools/prune_gguf.py byte-sliced models on both
    Inkling (sigmoid gating, Vulkan/Lavapipe) and Qwen4 (softmax gating, CPU &
    Vulkan/Lavapipe).
  - dbg_watch + dbg_report return finite norm_x, norm_dx, block_influence,
    cos_pass_delta (None on pass 0, finite on pass > 0), logit lens top-5 with
    valid probabilities/entropy/text, and MoE top-k expert ids/weights.
  - dbg_dump + patch rule transfer an activation slot across prompts and
    mix=0.0 restores baseline logits.
  - dbg_saliency accumulates positive scores and dbg_clear(what="saliency")
    resets them to zero.

Where it runs: CPU tests run directly with native/vulkan odana_eval; Vulkan
tests respect ODANA_TEST_DEVICE=lavapipe like tests/test_vk_inkling.py.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from tests import test_dory2, tiny_inkling, tiny_qwen35, tiny_qwen4
from tests.test_vk_inkling import evaluator  # noqa: F401
from tools import prune_gguf as pg
from tools.thinking_notes.session import Session, SessionError

PROMPT_A = [3, 17, 40, 9, 12, 7, 5, 19]
PROMPT_B = [11, 2, 15, 6, 1, 14, 8, 4]
INKLING_PROMPT = [3, 17, 40, 9, 120, 77, 5, 31]
INKLING_PROMPT_B = [12, 44, 88, 7, 91, 23, 60, 15]
KEEP = 10


@pytest.fixture(scope="module")
def eval_cmd(request):
    prebuilt = os.environ.get("ODANA_TEST_EVAL")
    if prebuilt:
        return [prebuilt], str, {"ODANA_VK_DEVICE": "cpu"}
    return request.getfixturevalue("evaluator")


def _open_session(evaluator, model_path: Path, vulkan: bool = True, fast: bool = False):
    command, convert, env = evaluator
    args = [*command, convert(model_path), "--session"]
    if vulkan:
        args.append("--vulkan")
        if fast:
            args.append("--fast")
    return Session(args, env=dict(env), convert=convert)


def _logits(session: Session, tmp_path: Path, name: str = "logits.bin") -> np.ndarray:
    return session.logits(tmp_path / name).copy()


def _masked_saliency_for_scores(scores: list[list[float]], keep: int):
    experts = len(scores[0])
    masks = []
    for layer, row in enumerate(scores):
        kept = set(pg.select_experts(row, layer, experts, keep))
        masks.append((layer, [e for e in range(experts) if e not in kept]))
    return masks


@pytest.fixture(scope="module")
def tiny_models(tmp_path_factory):
    root = tmp_path_factory.mktemp("ndbg_models")
    inkling = tiny_inkling.write(root / "inkling.gguf").path
    qwen4 = tiny_qwen4.write(root / "qwen4.gguf").path
    qwen35 = tiny_qwen35.write(root / "qwen35.gguf")
    dory_path = root / "dory2.gguf"
    dory_meta, dory_weights = test_dory2._build_dory2_spec(seed=11)
    test_dory2._write_dory2_gguf(dory_path, dory_meta, dory_weights)
    return {
        "inkling": inkling,
        "qwen4": qwen4,
        "qwen35": qwen35,
        "dory2": dory_path,
    }


def _check_topology(topo: dict, expect_loops_gt_1: bool, expect_moe: bool) -> None:
    assert isinstance(topo["arch"], str) and topo["arch"]
    assert topo["dim"] > 0
    assert topo["n_loops"] >= (2 if expect_loops_gt_1 else 1)
    assert isinstance(topo["layers"], list) and len(topo["layers"]) > 0
    for row in topo["layers"]:
        assert row["region"] in ("prologue", "loop", "epilogue")
        assert isinstance(row["subs"], list) and row["subs"]
        for s in row["subs"]:
            assert s in ("attn", "ffn", "gdp", "adapter", "loop_ctrl")
        assert isinstance(row["moe"], bool)
    if expect_moe:
        assert topo["experts"] > 0 and topo["used"] > 0
        assert any(r["moe"] for r in topo["layers"])
    else:
        assert topo["experts"] == 0 and topo["used"] == 0


def test_topology_all_architectures(eval_cmd, tiny_models):
    cases = [
        ("qwen35", False, False, False),
        ("dory2", False, True, False),
        ("inkling", True, True, True),
        ("qwen4", True, False, True),
    ]
    for name, use_vk, loops_gt_1, is_moe in cases:
        with _open_session(eval_cmd, tiny_models[name], vulkan=use_vk) as s:
            topo = s._call("dbg_topology")
            _check_topology(topo, loops_gt_1, is_moe)
            if name == "inkling":
                assert topo["experts"] == tiny_inkling.EXPERTS
                assert topo["used"] == tiny_inkling.USED
                assert topo["n_loops"] == tiny_inkling.LOOP_COUNT
                assert any(
                    r["region"] == "loop" and "loop_ctrl" in r["subs"]
                    for r in topo["layers"]
                )
            elif name == "qwen4":
                assert topo["experts"] == tiny_qwen4.EXPERTS
                assert topo["used"] == tiny_qwen4.USED


def test_probe_inactive_and_alpha_one_bit_identical(
    eval_cmd, tiny_models, tmp_path
):
    for name, use_vk, prompt in [
        ("qwen35", False, PROMPT_A),
        ("inkling", True, INKLING_PROMPT),
    ]:
        with _open_session(eval_cmd, tiny_models[name], vulkan=use_vk) as base:
            base.feed(prompt, restart=True)
            expected = _logits(base, tmp_path, f"{name}_base.bin")
        with _open_session(eval_cmd, tiny_models[name], vulkan=use_vk) as dbg:
            dbg._call("dbg_topology")
            dbg._call(
                "dbg_rule", kind="scale", **{"pass": -1}, layer=-1, sub="all", alpha=1.0
            )
            dbg.feed(prompt, restart=True)
            got = _logits(dbg, tmp_path, f"{name}_one.bin")
        np.testing.assert_array_equal(got, expected)


def test_scale_bypass_changes_logits_safely(
    eval_cmd, tiny_models, tmp_path
):
    # GraphModel (qwen35, CPU): FFN bypass alters logits, clear restores exact match.
    with _open_session(eval_cmd, tiny_models["qwen35"], vulkan=False) as s:
        s._call("dbg_topology")
        s.feed(PROMPT_A, restart=True)
        base = _logits(s, tmp_path, "q35_base.bin")
        s._call("dbg_rule", kind="scale", **{"pass": -1}, layer=0, sub="ffn", alpha=0.0)
        s.feed(PROMPT_A, restart=True)
        cut = _logits(s, tmp_path, "q35_cut.bin")
        assert np.all(np.isfinite(cut))
        assert float(np.max(np.abs(cut - base))) > 1e-3
        s._call("dbg_clear", what="rules")
        s.feed(PROMPT_A, restart=True)
        restored = _logits(s, tmp_path, "q35_restored.bin")
        np.testing.assert_array_equal(restored, base)

    # Inkling2 (Vulkan/Lavapipe): FFN bypass, block-boundary kAttn bypass, kLoopCtrl bypass.
    with _open_session(eval_cmd, tiny_models["inkling"], vulkan=True) as s:
        topo = s._call("dbg_topology")
        s.feed(INKLING_PROMPT, restart=True)
        base = _logits(s, tmp_path, "ink_base.bin")

        # 1. FFN bypass (true MoE skip)
        s._call("dbg_rule", kind="scale", **{"pass": -1}, layer=0, sub="ffn", alpha=0.0)
        s.feed(INKLING_PROMPT, restart=True)
        ffn_cut = _logits(s, tmp_path, "ink_ffn.bin")
        assert np.all(np.isfinite(ffn_cut))
        assert float(np.max(np.abs(ffn_cut - base))) > 1e-3

        # 2. Block-boundary kAttn bypass (layer 0 % block_size == 0 must keep PushBlock!)
        s._call("dbg_clear", what="rules")
        s._call("dbg_rule", kind="scale", **{"pass": 0}, layer=0, sub="attn", alpha=0.0)
        s.feed(INKLING_PROMPT, restart=True)
        attn_cut = _logits(s, tmp_path, "ink_attn.bin")
        assert np.all(np.isfinite(attn_cut))
        assert float(np.max(np.abs(attn_cut - base))) > 1e-3

        # 3. kLoopCtrl bypass on pass 1
        loop_layer = next(
            r["layer"] for r in topo["layers"] if r["region"] == "loop"
        )
        s._call("dbg_clear", what="rules")
        s._call(
            "dbg_rule",
            kind="scale",
            **{"pass": 1},
            layer=loop_layer,
            sub="loop_ctrl",
            alpha=0.0,
        )
        s.feed(INKLING_PROMPT, restart=True)
        ctrl_cut = _logits(s, tmp_path, "ink_ctrl.bin")
        assert np.all(np.isfinite(ctrl_cut))
        assert float(np.max(np.abs(ctrl_cut - base))) > 1e-3

        # Restore exact baseline
        s._call("dbg_clear", what="rules")
        s.feed(INKLING_PROMPT, restart=True)
        restored = _logits(s, tmp_path, "ink_restored.bin")
        np.testing.assert_array_equal(restored, base)


@pytest.mark.parametrize(
    "name, use_vk, prompt, tol",
    [
        ("inkling", True, INKLING_PROMPT, 1e-5),
        ("qwen4", False, PROMPT_A, 1e-5),
        ("qwen4", True, PROMPT_A, 1e-4),
    ],
)
def test_mask_experts_matches_pruned_gguf(
    eval_cmd, tiny_models, tmp_path, name, use_vk, prompt, tol
):
    src = tiny_models[name]
    mod = tiny_inkling if name == "inkling" else tiny_qwen4
    rng = np.random.default_rng(19)
    scores = rng.random((mod.LAYERS, mod.EXPERTS)).tolist()
    sal_path = tmp_path / f"{name}_sal.json"
    sal_path.write_text(
        json.dumps({"expert_count": mod.EXPERTS, "scores": scores}), encoding="utf-8"
    )
    pruned = tmp_path / f"{name}_pruned.gguf"
    pg.prune(src, sal_path, KEEP, pruned)

    with _open_session(eval_cmd, pruned, vulkan=use_vk) as sp:
        sp.feed(prompt, restart=True)
        expected = _logits(sp, tmp_path, f"{name}_pruned.bin")

    with _open_session(eval_cmd, src, vulkan=use_vk) as sm:
        sm._call("dbg_topology")
        for layer, off in _masked_saliency_for_scores(scores, KEEP):
            sm._call(
                "dbg_rule",
                kind="mask_experts",
                **{"pass": -1},
                layer=layer,
                off=off,
            )
        sm.feed(prompt, restart=True)
        got = _logits(sm, tmp_path, f"{name}_masked.bin")

    assert np.all(np.isfinite(got))
    diff = float(np.max(np.abs(got - expected)))
    assert diff <= tol, f"{name} (vk={use_vk}) max diff {diff} > {tol}"
    assert int(np.argmax(got)) == int(np.argmax(expected))


def test_watch_report_metrics_lens_and_experts(
    eval_cmd, tiny_models
):
    with _open_session(eval_cmd, tiny_models["inkling"], vulkan=True) as s:
        topo = s._call("dbg_topology")
        s._call(
            "dbg_watch",
            **{"pass": -1},
            layer=-1,
            sub="all",
            logit_lens=True,
            experts=True,
        )
        s.feed(INKLING_PROMPT, restart=True)
        report = s._call("dbg_report")
        entries = report["entries"]
        assert entries, "expected watch entries"
        saw_pass_gt_0 = False
        saw_experts = False
        for e in entries:
            assert math.isfinite(e["norm_x"]) and e["norm_x"] > 0.0
            assert math.isfinite(e["norm_dx"]) and e["norm_dx"] >= 0.0
            assert math.isfinite(e["block_influence"])
            if e["pass"] == 0:
                assert e["cos_pass_delta"] is None
            else:
                saw_pass_gt_0 = True
                assert e["cos_pass_delta"] is None or math.isfinite(e["cos_pass_delta"])
            lens = e["lens"]
            assert math.isfinite(lens["entropy"]) and lens["entropy"] >= 0.0
            assert len(lens["top"]) == 5
            prob_sum = sum(item["prob"] for item in lens["top"])
            assert 0.0 < prob_sum <= 1.0001
            for item in lens["top"]:
                assert isinstance(item["id"], int) and item["id"] >= 0
                assert 0.0 <= item["prob"] <= 1.0001
                assert isinstance(item["text"], str)
            if "experts" in e:
                saw_experts = True
                ex = e["experts"]
                assert len(ex["ids"]) == topo["used"]
                assert len(ex["weights"]) == topo["used"]
                for eid, wt in zip(ex["ids"], ex["weights"]):
                    assert 0 <= eid < topo["experts"]
                    assert math.isfinite(wt) and wt >= 0.0
        assert saw_pass_gt_0 and saw_experts


@pytest.mark.parametrize(
    "name, use_vk, p_a, p_b",
    [
        ("qwen35", False, PROMPT_A, PROMPT_B),
        ("inkling", True, INKLING_PROMPT, INKLING_PROMPT_B),
    ],
)
def test_activation_dump_and_patch(
    eval_cmd, tiny_models, tmp_path, name, use_vk, p_a, p_b
):
    with _open_session(eval_cmd, tiny_models[name], vulkan=use_vk) as s:
        s._call("dbg_topology")
        # 1. Capture activation from prompt A
        s.feed(p_a[:-1], restart=True)
        s._call("dbg_dump", **{"pass": 0}, layer=1, sub="all", slot="src")
        s.feed([p_a[-1]])
        logits_a = _logits(s, tmp_path, f"{name}_pa.bin")

        # 2. Baseline prompt B
        s.feed(p_b[:-1], restart=True)
        s.feed([p_b[-1]])
        logits_b = _logits(s, tmp_path, f"{name}_pb.bin")
        assert float(np.max(np.abs(logits_a - logits_b))) > 1e-3

        # 3. Patch prompt B with slot "src" (mix=1.0)
        s._call(
            "dbg_rule",
            kind="patch",
            **{"pass": 0},
            layer=1,
            sub="all",
            slot="src",
            mix=1.0,
        )
        s.feed(p_b[:-1], restart=True)
        s.feed([p_b[-1]])
        patched = _logits(s, tmp_path, f"{name}_patched.bin")
        assert np.all(np.isfinite(patched))
        assert float(np.max(np.abs(patched - logits_b))) > 1e-3

        # 4. mix=0.0 restores exact baseline B
        s._call(
            "dbg_rule",
            kind="patch",
            **{"pass": 0},
            layer=1,
            sub="all",
            slot="src",
            mix=0.0,
        )
        s.feed(p_b[:-1], restart=True)
        s.feed([p_b[-1]])
        restored = _logits(s, tmp_path, f"{name}_unpatched.bin")
        np.testing.assert_array_equal(restored, logits_b)


def test_saliency_accumulates_and_resets(eval_cmd, tiny_models):
    with _open_session(eval_cmd, tiny_models["inkling"], vulkan=True) as s:
        s._call("dbg_topology")
        s.feed(INKLING_PROMPT, restart=True)
        sal = s._call("dbg_saliency")
        assert sal["expert_count"] == tiny_inkling.EXPERTS
        assert len(sal["scores"]) == tiny_inkling.LAYERS
        total = 0.0
        for row in sal["scores"]:
            assert row is not None and len(row) == tiny_inkling.EXPERTS
            for v in row:
                assert math.isfinite(v) and v >= 0.0
            total += sum(row)
        assert total > 0.0

        s._call("dbg_clear", what="saliency")
        sal_zero = s._call("dbg_saliency")
        assert all(v == 0.0 for row in sal_zero["scores"] for v in row)


def test_invalid_dbg_requests_refused(eval_cmd, tiny_models):
    with _open_session(eval_cmd, tiny_models["inkling"], vulkan=True) as s:
        s._call("dbg_topology")
        with pytest.raises(SessionError):
            s._call(
                "dbg_rule",
                kind="patch",
                **{"pass": 0},
                layer=0,
                sub="all",
                slot="missing_slot",
                mix=1.0,
            )
        with pytest.raises(SessionError):
            s._call(
                "dbg_rule",
                kind="mask_experts",
                **{"pass": -1},
                layer=0,
                off=[tiny_inkling.EXPERTS + 5],
            )
        with pytest.raises(SessionError):
            s._call("dbg_clear", what="bogus")
