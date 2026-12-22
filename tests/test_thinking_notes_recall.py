"""Recall while thinking and parallel branches (tools/thinking_notes/recall.py,
branches.py): what is fed, when, and what decides; no model, no GPU.

Extending: a new source of entries needs a case of test_refs_*.
"""

from tests.test_thinking_notes_drive import SAY, THINK, Model, _pad
from tools.thinking_notes import branches, drive, recall, tasks


def test_refs_come_once_per_part_and_only_for_whole_names():
    r = recall.Recall({"mix_1": ("a.py:L1-L2", "def mix_1(): ..."), "R4": ("", "R4 = 74")})
    assert r.refs("calls mix_12 and mix_") == ""
    assert r.refs("then mix_1(5)") == "\n[REF a.py:L1-L2]\ndef mix_1(): ...\n[/REF]\n"
    assert r.refs("mix_1 again") == ""
    assert r.refs("start with R4,") == "\n[NOTE] R4 = 74 [/NOTE]\n"
    r.forget()
    assert "def mix_1" in r.refs("mix_1 ")


def test_a_name_at_the_very_end_may_still_grow():
    r = recall.Recall({"mix_1": ("a.py:L1", "x")})
    assert r.refs("uses mix_1") == ""
    assert r.refs("uses mix_1(") != ""


def test_definitions_enter_the_thinking_and_leave_with_the_part(monkeypatch):
    monkeypatch.setattr(drive, "HEADER_TOKENS", len(THINK))
    task = tasks.Task("t", "TASK", 1, 10, lambda a: ["x"] if "yes" in a else [], library={"mix_1": ("a.py:L1", "BODY")})
    s = Model("see mix_1(3) so.\n\nmore|" + _pad(SAY) + "yes mix_1( #", asleep=["NOTE"])
    row = drive.solve(s, task, drive.Policy("sleep", "append", "keep-kv", chunk=15), limit=500, step=4)
    assert row["solved"] == ["x"] and row["folds"] == 1
    assert "BODY" in s.requests[-1]["messages"][0]["content"]  # the sleeper saw it
    assert "BODY" not in s.decode(s.context)  # folded away; the answer triggers nothing
    assert row["recalled"] == 1 and row["tokens"] < len(s.decode(s.context)) + 200


def test_archive_keeps_the_last_notes_and_brings_back_a_line():
    s = Model(asleep=["R1 = 5\nR2 = 6", "R3 = 7", "R4 = 8"])
    s.feed(s.tokenize("HEAD"), restart=True)
    folder = drive.Folder(s, 4, "TASK", drive.Policy("sleep", "archive2", "keep-kv", chunk=1))
    for part in ("AAA", "BBB", "CCC"):
        s.feed(s.tokenize(part))
        folder.fold(s.tokenize(part))
    context = s.decode(s.context)
    assert "R1 = 5" not in context and "R3 = 7" in context and "R4 = 8" in context
    assert len(s.context) == 4 + folder.held
    assert folder.recall.refs("needs R2 ") == "\n[NOTE] R2 = 6 [/NOTE]\n"
    assert folder.recall.refs("needs R3 ") == ""  # still in the context


def test_branches_share_the_prompt_and_the_judge_decides():
    s = Model("one|" + "two|" + "x" * 20, asleep=["yes"])
    task = tasks.Task("t", "TASK", 1, 5, lambda a: ["x"] if "yes" in a else [])
    row = branches.solve(s, task, count=3, each=4, seed=0, hints=["H1", "H2", "H3"], answer=False)
    asked = s.requests[-1]["messages"][0]["content"]
    assert all(f"H{i}" in asked for i in (1, 2, 3)) and "one" in asked and "two" in asked and "TASK" in asked
    assert row["solved"] == ["x"] and row["tokens"] == len("one") + len("two") + 4 and row["asleep_tokens"] == 3
    assert [b["finish"] for b in row["branches"]] == ["stop", "stop", "max"]


def test_the_first_branch_whose_visible_examples_pass_is_taken():
    tried = [{"answer": "bad", "solved": []}, {"answer": "good", "solved": ["x"]}, {"answer": "good", "solved": ["x"]}]
    task = tasks.Task("t", "", 1, 5, lambda a: [], visible=lambda a: a == "good")
    assert branches.verified(task, tried) == 1
    task.visible = lambda a: None  # the prompt shows no runnable example
    assert branches.verified(task, tried) is None
