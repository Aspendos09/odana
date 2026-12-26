"""Unit tests for the zero-cost local universal benchmark suite."""

import json

import numpy as np
import pytest

from tools.thinking_notes.benchmarks import judges, loader, metrics


def test_extract_boxed_nested_braces():
    text = r"First try \boxed{1}, wait no: final is \boxed{\frac{3 + \sqrt{2}}{4}}."
    assert judges.extract_boxed(text) == r"\frac{3 + \sqrt{2}}{4}"
    assert judges.extract_boxed("no box here") is None


def test_judge_aime_formats():
    assert judges.judge_aime(r"Therefore the answer is \boxed{042}.", 42) == ["correct"]
    assert judges.judge_aime("Final Answer: 7", 7) == ["correct"]
    assert judges.judge_aime("So we get 999.", 999) == ["correct"]
    assert judges.judge_aime(r"\boxed{123}", 124) == []
    # Invalid boxed answers must NOT fall through or strip sign/decimals.
    assert judges.extract_aime_int(r"\boxed{-42}") is None
    assert judges.extract_aime_int(r"\boxed{42.5}") is None
    assert judges.extract_aime_int(r"Step 7 gives \boxed{1024}.") is None
    assert judges.extract_aime_int("Final Answer: 42.5") is None


def test_judge_math_normalization():
    assert judges.judge_math(r"Result: \boxed{\dfrac{3}{4}}.", r"\frac{3}{4}") == ["correct"]
    assert judges.judge_math(r"Result: \boxed{3/4}.", r"\frac{3}{4}") == ["correct"]
    assert judges.judge_math(r"Result: \boxed{(3)/(4)}", r"\frac{3}{4}") == ["correct"]
    # Tuple/coordinate commas must be preserved while thousands commas are stripped.
    assert judges.judge_math(r"\boxed{(3, 12)}", r"(31, 2)") == []
    assert judges.judge_math(r"\boxed{1,234}", "1234") == ["correct"]
    assert judges.judge_math(r"Result: \boxed{2}", r"3") == []


def test_judge_mcq():
    assert judges.judge_mcq(r"Hence \boxed{C}.", "c") == ["correct"]
    assert judges.judge_mcq("Final Answer: (B)", "B") == ["correct"]
    assert judges.judge_mcq("Reasoning...\nD\n", "D") == ["correct"]
    assert judges.judge_mcq("Answer: A", "B") == []
    # Prose sentences beginning with A or I must NOT be extracted as option letters.
    assert judges.extract_mcq_letter("Answer: A ring homomorphism preserves multiplication.") is None
    assert judges.extract_mcq_letter("Answer: I think it is C") is None


def test_judge_code_pass_fail_timeout():
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    slow = "```python\nimport time\ntime.sleep(2)\ndef add(a, b): return a + b\n```"
    test_src = "assert add(2, 3) == 5\nassert add(-1, 1) == 0"
    assert judges.judge_code(good, test_src, timeout=3.0) == ["pass"]
    assert judges.judge_code(bad, test_src, timeout=3.0) == []
    assert judges.judge_code(slow, test_src, timeout=0.2) == []


def test_loaders_emit_compatible_tasks(tmp_path):
    aime_file = tmp_path / "aime24.jsonl"
    aime_file.write_text(json.dumps({"id": "2024-I-1", "problem": "Find x.", "answer": "042"}) + "\n", encoding="utf-8")
    aime_tasks = loader.load_aime(aime_file, prefix="aime24")
    assert len(aime_tasks) == 1
    assert aime_tasks[0].name == "aime24-2024-I-1"
    assert aime_tasks[0].judge(r"\boxed{42}") == ["correct"]

    math_file = tmp_path / "math500.jsonl"
    math_file.write_text(
        json.dumps({"id": 1, "problem": "Easy", "answer": "1", "level": "Level 2"}) + "\n"
        + json.dumps({"id": 2, "problem": "Hard", "answer": r"\frac{1}{2}", "level": "Level 5"}) + "\n",
        encoding="utf-8",
    )
    hard_tasks = loader.load_math(math_file, levels=(5,))
    assert len(hard_tasks) == 1 and hard_tasks[0].name == "math-2"
    assert hard_tasks[0].judge(r"\boxed{\dfrac{1}{2}}") == ["correct"]

    mcq_file = tmp_path / "gpqa.jsonl"
    mcq_file.write_text(
        json.dumps({"id": 9, "question": "Q?", "options": ["x", "y", "z", "w"], "answer": "C"}) + "\n",
        encoding="utf-8",
    )
    mcq_tasks = loader.load_mcq(mcq_file, prefix="gpqa")
    assert mcq_tasks[0].judge(r"\boxed{C}") == ["correct"]

    code_file = tmp_path / "code.jsonl"
    code_file.write_text(
        json.dumps({"id": "p1", "problem": "Write sq(n).", "tests": "assert sq(4) == 16"}) + "\n",
        encoding="utf-8",
    )
    code_tasks = loader.load_code(code_file)
    assert code_tasks[0].judge("```python\ndef sq(n): return n * n\n```") == ["pass"]


def test_metrics_summarize_and_paired_permutation():
    rows = []
    for i in range(10):
        rows.append({
            "task": f"aime-{i}", "arm": "full", "style": "",
            "answers": [{"solved": ["correct"], "finish": "stop", "tokens": 4000, "peak": 4200, "s": 60.0}],
        })
        rows.append({
            "task": f"aime-{i}", "arm": "splice", "style": "sleep",
            "answers": [{"solved": ["correct"] if i < 9 else [], "finish": "stop" if i < 9 else "max", "tokens": 3500, "peak": 1800, "s": 55.0}],
        })
    s = metrics.summarize(rows)
    assert s["full"]["avg_acc"] == pytest.approx(1.0)
    assert s["sleep:splice"]["avg_acc"] == pytest.approx(0.9)
    assert s["sleep:splice"]["non_term_rate"] == pytest.approx(0.1)
    assert s["sleep:splice"]["mean_peak"] == pytest.approx(1800.0)

    cmp = metrics.compare_arms(s, "full", "sleep:splice")
    assert cmp["common_tasks"] == 10
    assert cmp["diff_a_minus_b"] == pytest.approx(0.1)
    assert 0.0 <= cmp["p_value"] <= 1.0

    # Clearly different arms should have tiny p-value
    p_sig = metrics.paired_permutation_test(np.ones(20), np.zeros(20), n_perm=2000, seed=0)
    assert p_sig < 0.005


def test_metrics_supports_drive_schema_and_ignores_false_alarms():
    drive_rows = [
        {"task": "aime-1", "policy": "full", "seed": 0, "solved": ["correct"], "finish": "stop", "tokens": 3000, "asleep_tokens": 0, "peak": 3200, "seconds": 50.0},
        {"task": "aime-2", "policy": "full", "seed": 0, "solved": ["false E3"], "finish": "max", "tokens": 4000, "asleep_tokens": 100, "peak": 4100, "seconds": 70.0},
        {"task": "aime-1", "policy": "probe", "seed": 0, "solved": ["correct"], "finish": "stop", "tokens": 2000, "asleep_tokens": 50, "peak": 2100, "seconds": 35.0},
        {"task": "aime-2", "policy": "probe", "seed": 0, "solved": ["said S1 = 999"], "finish": "stop", "tokens": 2500, "asleep_tokens": 50, "peak": 2600, "seconds": 40.0},
    ]
    s = metrics.summarize(drive_rows)
    assert s["full"]["avg_acc"] == pytest.approx(0.5)
    assert s["full"]["mean_tokens"] == pytest.approx(3550.0)
    assert s["full"]["mean_wall_s"] == pytest.approx(60.0)
    assert s["full"]["non_term_rate"] == pytest.approx(0.5)
    assert s["probe"]["avg_acc"] == pytest.approx(0.5)
    assert s["probe"]["non_term_rate"] == pytest.approx(0.0)
