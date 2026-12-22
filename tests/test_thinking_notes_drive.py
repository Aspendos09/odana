"""Whole runs with folding (tools/thinking_notes/drive.py) keep the intended
context, never fold the visible answer and count what they cost; no model.

Extending: a new way of accumulating notes is a case of test_folder_contexts.
"""

from argparse import Namespace

import pytest

from tests.test_thinking_notes import FakeSession
from tools.thinking_notes import drive, notes, tasks
from tools.thinking_notes import experiment as ex

EM, ER = ord("|"), ord("#")
THINK, SAY = "<|message_model|><|content_thinking|>", "<|message_model|>" + ex.TEXT_OPEN


class Model(FakeSession):
    """One id per character; "|" stands for the message end, "#" for the end
    of the reply. generate plays one endless script, stopping as asked."""

    def __init__(self, script="", asleep=()):
        super().__init__()
        self.info = {"max_context": 10**6}
        self.script, self.asleep, self.requests, self.calls, self.sleeping = script, iter(asleep), [], [], False

    def tokenize(self, text):
        return [ord(c) for c in text.replace(ex.END_MESSAGE, "|").replace(ex.END_REPLY, "#")]

    def decode(self, ids):
        return "".join(map(chr, ids))

    def render(self, request):
        self.requests.append(request)
        self.sleeping = request["reasoning_effort"] == "none"
        return "P"

    def restore(self, slot):
        self.sleeping = False
        return super().restore(slot)

    def drop(self, first, count, window_from=""):
        # The engine refuses any other slot.
        assert not window_from or len(self.slots[window_from]) == first
        return super().drop(first, count, window_from)

    def generate(self, max_tokens, stop_ids=(), break_after=0, break_on="\n\n", **options):
        self.calls.append({"max_tokens": max_tokens, **options})
        if self.sleeping:
            text = next(self.asleep)
            self.feed(self.tokenize(text))
            return {"ids": self.tokenize(text), "text": text, "finish": "stop", "stop_id": EM, "position": len(self.context), "ms": 0}
        out, finish, stop_id = "", "max", -1
        while len(out) < max_tokens:
            if ord(self.script[0]) in stop_ids:
                finish, stop_id, self.script = "stop", ord(self.script[0]), self.script[1:]
                break
            if self.script[0] == "@":  # the engine's loop detector
                finish, self.script = "loop", self.script[1:]
                break
            out, self.script = out + self.script[0], self.script[1:]
            if break_after and len(out) >= break_after and out.endswith(break_on):
                finish = "break"
                break
        self.feed(self.tokenize(out))
        return {"ids": self.tokenize(out), "text": out, "finish": finish, "stop_id": stop_id, "position": len(self.context), "ms": 0}


TASK = tasks.Task("t", "TASK", 1, 10, lambda answer: ["x"] if "yes" in answer else [])


@pytest.fixture(autouse=True)
def short_headers(monkeypatch):
    """The header after a message end is read as fixed tokens; one id per
    character here."""
    monkeypatch.setattr(drive, "HEADER_TOKENS", len(THINK))


def _pad(text):
    return text.ljust(len(THINK), "_")


def test_a_run_without_folding_answers_from_the_visible_text_only():
    s = Model("yes in thought|" + _pad(SAY) + "no#")
    row = drive.solve(s, TASK, None, limit=500)
    assert (row["solved"], row["finish"], row["answer"], row["folds"]) == ([], "stop", "no", 0)
    assert row["tokens"] == len("yes in thought|" + _pad(SAY) + "no") and row["peak"] == len(s.context)


def test_thinking_is_folded_but_the_answer_is_not():
    s = Model("aaaaaaa\n\nbbb|" + _pad(SAY) + "yes\n\nlong long answer\n\nend#", asleep=["NOTE1"])
    row = drive.solve(s, TASK, drive.Policy("sleep", "append", "keep-kv", chunk=6), limit=500)
    context = s.decode(s.context)
    assert row["folds"] == 1 and row["solved"] == ["x"] and "NOTE1" in context
    assert "aaaaaaa" not in context and "bbb" in context and "long long answer\n\nend" in context
    assert "aaaaaaa" in s.requests[-1]["messages"][0]["content"]  # what the sleeper read
    assert row["asleep_tokens"] == len("NOTE1") and len(row["notes"]) == 1


def test_a_loop_is_folded_with_a_clean_window_and_only_so_often():
    s = Model("zzz@" * (drive.MAX_LOOPS + 1), asleep=["N"] * drive.MAX_LOOPS)
    row = drive.solve(s, TASK, drive.Policy("sleep", "append", "keep-kv", chunk=50), limit=500)
    assert (row["finish"], row["loops"], row["folds"]) == ("loop", drive.MAX_LOOPS + 1, drive.MAX_LOOPS)
    assert all(window for _, _, window in s.drops)  # splice
    assert drive.solve(Model("zzz@"), TASK, None, limit=500)["finish"] == "loop"


def test_the_limit_counts_all_thinking_and_ends_the_run():
    s = Model("a" * 6 + "\n\n" + "b" * 100, asleep=["N"] * 20)
    row = drive.solve(s, TASK, drive.Policy("sleep", "append", "keep-kv", chunk=6), limit=20)
    assert (row["finish"], row["tokens"], row["solved"]) == ("max", 20, [])


@pytest.mark.parametrize("arm", ["keep-kv", "splice"])
@pytest.mark.parametrize(
    "mode, asleep, left, read",
    [
        ("append", ["ONE", "TWO"], ["ONE", "TWO"], "BBB"),
        ("overwrite", ["ONE", "TWO"], ["TWO"], "ONE"),  # the second sleeper also reads the first note
        ("table", ["+R1 = 5\n+R2 = 6", "+R1 = 7\n-R2"], ["R1 = 7"], "R1 = 5"),
    ],
)
def test_folder_contexts(mode, arm, asleep, left, read):
    s = Model(asleep=asleep)
    s.feed(s.tokenize("HEAD"), restart=True)
    folder = drive.Folder(s, 4, "TASK", drive.Policy("sleep", mode, arm, chunk=1))
    for part in ("AAA", "BBB"):
        s.feed(s.tokenize(part))
        folder.fold(s.tokenize(part))
    context = s.decode(s.context)
    assert context.startswith("HEAD") and "AAA" not in context and "BBB" not in context
    assert all(x in context for x in left)
    assert ("ONE" in context) == (mode == "append") and "R2" not in context
    assert read in s.requests[-1]["messages"][0]["content"]
    assert len(s.context) == 4 + folder.held
    for _, _, window in s.drops:
        assert bool(window) == (arm == "splice")


def test_recomputed_results_are_counted():
    parts = ["R1: 5+6=11; *2=22; mod 7=1. R1 = 1", "R1 = 1 done. R2: 3+4=7; *2=14; mod 5=4", "R1: 5+6=11; *2=22; mod 7=1"]
    assert drive.worked_again(parts, ["R1 = 1", "R1 = 1, R2 = 4"]) == ["R1"]


def test_templates_name_their_fields():
    assert "EXPECTED" in notes.TEMPLATES["sleep-hunt"] and "Rejected" in notes.TEMPLATES["sleep-hunt"]
    assert all("{prompt}" in t and "{raw}" in t for t in notes.TEMPLATES.values())


def test_policies_share_the_first_part():
    """The same seed thinks the same first part, so it is generated once; its
    time is still charged to every policy."""
    s = Model("aaaaaaa\n\nbbb|" + _pad(SAY) + "yes#" + "ccc|" + _pad(SAY) + "no#", asleep=["NOTE"])
    shared = {}
    policy = drive.Policy("sleep", "append", "keep-kv", chunk=6)
    folded = drive.solve(s, TASK, policy, limit=500, shared=shared)
    shared["seconds"] = 100.0
    full = drive.solve(s, TASK, None, limit=500, shared=shared, first=6)
    assert folded["folds"] == 1 and folded["solved"] == ["x"]
    assert full["parts"] == ["aaaaaaa\n\nccc|" + _pad(SAY) + "no"] and full["seconds"] >= 100
    assert full["tokens"] == len(full["parts"][0]) and "NOTE" not in s.decode(s.context)


def test_an_unknown_file_is_refused(tmp_path):
    (tmp_path / "key.json").write_text('[{"file": "a.py", "line": 1, "names": "x"}]', encoding="utf-8")
    args = Namespace(generate=[], key=tmp_path / "key.json", tasks=tmp_path, files=["b.py"], humaneval=[], bench=[])
    with pytest.raises(SystemExit, match="b.py"):
        drive.chosen_tasks(args)


def test_a_style_keeps_its_own_closing_words_in_whole_runs():
    s = Model("aaaaaaa\n\nb|" + _pad(SAY) + "yes#", asleep=["NOTE"])
    drive.solve(s, TASK, drive.Policy("sleep-status", "append", "keep-kv", chunk=6), limit=500)
    assert notes.STATUS_CLOSE in s.decode(s.context)
