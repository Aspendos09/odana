"""Tasks of the replayed measurement: generated items have the values the text
describes, and answers are judged item by item. Pure Python.

Extending: a new task kind needs a solved, an unsolved and a refused answer.
"""

import re

from tools.thinking_notes import tasks


def _run(text: str) -> int:
    """An independent reading of one item's text."""
    x = int(re.search(r"start with (\d+)", text)[1])
    for step in text.split(": ", 1)[1].split("; ")[1:]:
        n = int(re.search(r"\d+", step)[0]) if re.search(r"\d+", step) else None
        if step.startswith("add"):
            x += n
        elif step.startswith("multiply"):
            x *= n
        elif step.startswith("take the remainder"):
            x %= n
        elif step.startswith("if even"):
            half, plus = x // 2, int(re.findall(r"\d+", step)[-1])
            x = half if x % 2 == 0 else x + plus
        else:
            raise AssertionError(step)
    return x


def test_items_have_the_described_values():
    task = tasks.registers(seed=3)
    lines = [x for x in task.prompt.splitlines() if re.match(r"R\d+: ", x)]
    assert len(lines) == tasks.ITEMS == task.total
    assert {x.split(":")[0]: _run(x.rstrip(".")) for x in lines} == task.values
    assert tasks.registers(seed=3).prompt == task.prompt != tasks.registers(seed=4).prompt


def test_registers_are_judged_item_by_item():
    task = tasks.registers(seed=3)
    r1, r2 = task.values["R1"], task.values["R2"]
    assert task.judge(f"R1 = {r1}\nR2 = {r2 + 1}\nR3 = ?") == ["R1"]
    assert task.judge(f"**R2**: {r2}") == ["R2"]
    assert task.judge("") == []


def test_a_bug_counts_as_one_item():
    task = tasks.planted_bug({"file": "a.py", "line": 9, "names": "zzz"}, "1 code")
    assert task.judge("LINE 9: x") == ["bug"] and task.judge("LINE 30: y") == [] and "1 code" in task.prompt
