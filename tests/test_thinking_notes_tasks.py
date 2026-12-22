"""Tasks of the replayed measurement: generated items have the values the text
describes, and answers are judged item by item. Pure Python.

Extending: a new task kind needs a solved, an unsolved and a refused answer.
"""

import re

import pytest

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


def test_chain_counts_the_steps_a_right_value_proves():
    task = tasks.chain(3)
    assert task.total == tasks.CHAIN_STEPS and f"S{tasks.CHAIN_STEPS}:" in task.prompt
    right, wrong = task.values["S5"], task.values["S5"] + 1
    assert task.judge(f"S5 = {right}") == ["S1", "S2", "S3", "S4", "S5", f"said S5 = {right}"]
    # A slip in the thinking is no loss of the note: what was said is an item.
    assert task.judge(f"S5 = {wrong}") == [f"said S5 = {wrong}"]
    assert tasks.right(task.judge(f"S5 = {wrong}")) == []
    assert task.judge(f"S4 = {task.values['S4']}\nS5 = {wrong}") == [f"said S5 = {wrong}"]  # the last claim counts


def test_audit_has_few_wrong_entries_and_names_false_alarms():
    task = tasks.audit(3)
    wrong = task.values
    assert len(wrong) == tasks.WRONG and any(int(name[1:]) <= tasks.EARLY for name in wrong)
    for name, right in wrong.items():
        line = next(x for x in task.prompt.split("\n") if x.startswith(f"{name}:"))
        said = int(line.rsplit("=", 1)[1])
        assert said != right == eval(line.split(":")[1].rsplit("=", 1)[0])
    name, right = next(iter(wrong.items()))
    fine = next(f"E{i}" for i in range(1, tasks.ENTRIES) if f"E{i}" not in wrong)
    assert task.judge(f"{name} = {right}\nCHECKED E23") == [name, "to E10", "to E20"]
    assert task.judge(f"{name} = {right + 1}\n{fine} = 5\nCHECKED none") == [f"false {name}", f"false {fine}"]


def test_humaneval_runs_both_test_sets():
    (task,) = tasks.humaneval([0])
    right = """```python
def has_close_elements(numbers, threshold):
    s = sorted(numbers)
    return any(b - a < threshold for a, b in zip(s, s[1:]))
```"""
    assert "has_close_elements" in task.prompt
    assert task.judge(right) == ["base", "plus"]
    assert task.judge("```python\ndef has_close_elements(numbers, threshold):\n    return True\n```") == []
    assert task.judge("") == []


def test_make_names_a_task():
    assert tasks.make("chain-3").prompt == tasks.chain(3).prompt
    assert {tasks.make(f"{kind}-1").name for kind in tasks.KINDS} == {f"{kind}-1" for kind in tasks.KINDS}


def test_linked_registers_need_earlier_results():
    task = tasks.linked(5)
    lines = [x for x in task.prompt.split("\n") if x.startswith("R")]
    late = [x for x in lines if "the result of R" in x]
    assert len(late) == tasks.LATE == task.total
    for line in late:
        name, other = line.split(":")[0], line.split("the result of ")[1].split(";")[0]
        assert int(other[1:]) <= tasks.ITEMS - tasks.LATE < int(name[1:])
        x = task.values[other]
        for step in line.split(";")[1:]:
            n = int(re.findall(r"\d+", step)[-1])
            if "remainder" in step:
                x %= n
            elif "halve" in step:
                x = x // 2 if x % 2 == 0 else x + n
            else:
                x = x + n if "add" in step else x * n
        assert x == task.values[name]
    asked = "\n".join(f"{n} = {v}" for n, v in task.values.items())
    assert len(task.judge(asked)) == tasks.LATE  # only the late ones are asked for


@pytest.mark.parametrize("shown", [False, True])
def test_modules_hide_the_definitions_a_wrong_call_needs(shown):
    task = tasks.package(5) if shown else tasks.modules(5)
    space = {}
    for _, source in task.library.values():
        exec(source, space)
    calls = re.findall(r"(C\d+) = (\w+)\((\d+)\)  # (\d+)", task.prompt)
    wrong = {name: space[f](int(x)) for name, f, x, said in calls if space[f](int(x)) != int(said)}
    assert len(calls) == tasks.CALLS and len(wrong) == tasks.WRONG_CALLS and wrong == task.values
    assert all((source in task.prompt) == shown for _, source in task.library.values())
    name = next(iter(wrong))
    fine = next(c[0] for c in calls if c[0] not in wrong)
    assert task.judge(f"{name} = {wrong[name]}\n{fine} = 3") == [name, f"false {fine}"]


def test_visible_examples_run_without_the_hidden_tests():
    (task,) = tasks.humaneval([0])
    good = "def has_close_elements(n, t):\n    s = sorted(n)\n    return any(b - a < t for a, b in zip(s, s[1:]))"
    assert task.visible(good) is True
    assert task.visible("def has_close_elements(n, t):\n    return True") is False
    assert task.visible("def has_close_elements(n, t):\n    while True: pass") is False
