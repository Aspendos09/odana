"""Whole runs with folding (tools/thinking_notes/drive.py) keep the intended
context, never fold the visible answer and count what they cost; no model.

Extending: a new way of accumulating notes is a case of test_folder_contexts.
"""

import argparse
from argparse import Namespace
from dataclasses import replace

import numpy as np
import pytest

from tests.test_thinking_notes import FakeSession
from tools.thinking_notes import drive, notes, probes, replay, tasks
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


def test_refeed_needs_no_shift_of_positions():
    s = Model("aaaaaaa\n\nbbbbbbb\n\nccc|" + _pad(SAY) + "yes#", asleep=["NOTE1", "NOTE2"])
    row = drive.solve(s, TASK, drive.parse_policy("sleep:append:refeed:6"), limit=500)
    context = s.decode(s.context)
    assert row["folds"] == 2 and row["solved"] == ["x"] and s.drops == []
    assert "aaaaaaa" not in context and "bbbbbbb" not in context
    assert context.index("NOTE1") < context.index("NOTE2") < context.index("ccc")


def test_refeed_replaces_the_old_note_in_overwrite():
    s = Model("aaaaaaa\n\nbbbbbbb\n\nccc|" + _pad(SAY) + "yes#", asleep=["NOTE1", "NOTE2"])
    drive.solve(s, TASK, drive.parse_policy("sleep:overwrite:refeed:6"), limit=500)
    context = s.decode(s.context)
    assert s.drops == [] and "NOTE1" not in context and "NOTE2" in context


def test_refeed_refuses_what_only_dropping_can_do():
    with pytest.raises(argparse.ArgumentTypeError):
        drive.parse_policy("sleep:archive2:refeed:6")


class Tagged(Model):
    """A model of the <think> family: "|" is </think>, "#" is <|im_end|>."""

    def tokenize(self, text):
        return [ord(c) for c in text.replace("</think>", "|").replace("<|im_end|>", "#").replace("<think>", "~")]

    def render(self, request):
        raise AssertionError("the engine renders Inkling chats only")

    def feed(self, ids, restart=False):
        super().feed(ids, restart)
        if restart:
            self.sleeping = self.decode(ids).endswith("~\n\n|\n\n")


def test_a_think_tag_model_folds_and_answers():
    s = Tagged("aaaaaaa\n\nbbb|\n\nyes#", asleep=["NOTE1"])
    row = drive.solve(s, TASK, drive.parse_policy("sleep:append:refeed:6"), limit=500)
    context = s.decode(s.context)
    assert (row["solved"], row["finish"], row["folds"]) == (["x"], "stop", 1)
    assert context.startswith("<|im_start|>user\nTASK#\n<|im_start|>assistant\n~\n") and "NOTE1" in context
    assert "aaaaaaa" not in context


def test_close_ends_the_thinking_of_a_think_tag_model():
    s = Tagged("aaaaaaa\n\nyes#")
    row = drive.solve(s, TASK, drive.parse_policy("close:6"), limit=500)
    assert row["solved"] == ["x"] and s.decode(s.context).endswith("aaaaaaa\n\n\n|\n\nyes")


def test_a_dialect_without_efforts_refuses_them():
    with pytest.raises(ValueError):
        drive.solve(Tagged("a|yes#"), TASK, None, limit=50, effort="low")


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


def test_a_part_of_a_benchmark_can_be_chosen():
    loader = pytest.importorskip("tools.thinking_notes.benchmarks.loader")
    if not (loader.DEFAULT_DATA_DIR / "aime24.jsonl").exists():
        pytest.skip("the questions are not in the repository")

    def names(*bench):
        args = Namespace(generate=[], key=None, tasks=None, files=None, humaneval=[], bench=list(bench))
        return [t.name for t in drive.chosen_tasks(args)]

    everything = names("aime24")
    assert names("aime24:15") == everything[:15] and names("aime24:15-30") == everything[15:30] and len(everything) == 30


def test_a_style_keeps_its_own_closing_words_in_whole_runs():
    s = Model("aaaaaaa\n\nb|" + _pad(SAY) + "yes#", asleep=["NOTE"])
    drive.solve(s, TASK, drive.Policy("sleep-status", "append", "keep-kv", chunk=6), limit=500)
    assert notes.STATUS_CLOSE in s.decode(s.context)


def test_tail_keeps_the_newest_raw_tokens_until_the_next_fold():
    s = Model(asleep=["ONE", "TWO"])
    s.feed(s.tokenize("HEAD"), restart=True)
    folder = drive.Folder(s, 4, "TASK", drive.parse_policy("sleep:append:tail2:9"))
    contexts = []
    for part in ("AA~1", "BB~2"):
        s.feed(s.tokenize(part))
        folder.fold(s.tokenize(part))
        contexts.append(s.decode(s.context))
        assert len(s.context) == 4 + folder.held
    first, second = contexts
    assert first.startswith("HEAD~1") and "AA" not in first and "ONE" in first
    assert "~1" not in second and "BB" not in second
    assert second.index("ONE") < second.index("~2") < second.index("TWO")
    assert not any(window for _, _, window in s.drops)


def test_a_loop_leaves_no_tail():
    s = Model(asleep=["ONE"])
    s.feed(s.tokenize("HEAD"), restart=True)
    folder = drive.Folder(s, 4, "TASK", drive.parse_policy("sleep:append:tail2:9"))
    s.feed(s.tokenize("zz"))
    folder.fold(s.tokenize("zz"), looped=True)
    assert "zz" not in s.decode(s.context) and s.drops[-1][2]


def test_pause_only_adds_a_sentence():
    s = Model("aaaaaaa\n\nbbb|" + _pad(SAY) + "yes#")
    row = drive.solve(s, TASK, drive.parse_policy("pause:6"), limit=500)
    context = s.decode(s.context)
    assert row["policy"] == "pause:6" and row["solved"] == ["x"] and s.drops == []
    assert "aaaaaaa\n\n" + drive.PAUSE + "bbb" in context and row["folds"] == 1


def test_allergy_fades_a_penalty_on_the_looping_tokens():
    s = Model("ok xyxyxy@" + "c" * 200 + "|" + _pad(SAY) + "yes#", asleep=["N"])
    row = drive.solve(s, TASK, drive.parse_policy("sleep:append:allergy:5000"), limit=1000)
    calls = [c for c in s.calls if c.get("penalty")]
    assert row["solved"] == ["x"] and row["loops"] == 1
    assert [c["penalty"] for c in calls] == list(drive.PENALTIES)
    assert sum(c["max_tokens"] for c in calls) == drive.TONIC_TOKENS
    assert all(set(c["penalty_ids"]) == {ord("x"), ord("y")} for c in calls)
    assert all(c["temperature"] == 1.0 for c in calls)


def test_refs_offer_the_definitions_of_other_files(tmp_path):
    (tmp_path / "a.py").write_text("def here():\n    return 1\n")
    (tmp_path / "b.py").write_text("X = 1\n\n\ndef other_one(x):\n    return x\n\n\ndef twice_it():\n    pass\n\n\ndef read():\n    pass\n")
    (tmp_path / "c.py").write_text("def twice_it():\n    pass\n\n\ndef long_one():\n" + "    x = 1\n" * tasks.LIBRARY_LINES)
    (tmp_path / "bad.py").write_text("def (")
    library = tasks.project_library(tmp_path, "a.py")
    # Its own names, names with two definitions, long bodies and plain words are left out.
    assert library == {"other_one": ("b.py:L4-L5", "def other_one(x):\n    return x")}


def test_the_cursor_comes_before_the_anomalies():
    text = notes.TEMPLATES["sleep-cursor"]
    assert text.index("Cursor: checked_up_to = X, next = Y") < text.index("Anomalies") and "fine" in text
    assert drive.parse_policy("sleep-cursor:append:splice:3000")


class Sure(Model):
    """Trial answers are read token by token from the logits: "yes" and the end."""

    def __init__(self, script, strengths):
        super().__init__(script)
        self.strengths = iter(strengths)

    def restore(self, slot):
        self.trial = None
        return super().restore(slot)

    def logits(self, path):
        if getattr(self, "trial", None) is None:
            self.trial, self.strength = iter("yes#"), next(self.strengths)
        row = np.zeros(128, dtype=np.float32)
        row[ord(next(self.trial))] = self.strength
        return row


def test_check_stops_only_when_the_trial_answer_is_sure(tmp_path):
    s = Sure("aaaaaaa\n\nbbbbbbb\n\nyes#", [1.0, 50.0])
    row = drive.solve(s, TASK, drive.parse_policy("check:6"), limit=500, scratch=tmp_path / "row.bin")
    assert row["policy"] == "check:6" and row["solved"] == ["x"] and s.drops == []
    (at, low, text), (later, high, _) = row["checks"]
    assert low < 0.1 and high > drive.SURE and text == "yes" and at < later
    # The first trial left no trace; the second ended the thinking.
    assert s.decode(s.context).count(replay.ASK_NOW.replace(ex.END_MESSAGE, "|")) == 1
    assert row["asleep_tokens"] == 2 * len("yes")


SHORT = replace(TASK, judge=lambda answer: ["x"] if answer.startswith("{42}") else [], probe=("{", "}", r"\d+"))


class Probed(Sure):
    """Each trial is one text, read token by token and always sure."""

    def __init__(self, script, trials, asleep=()):
        Model.__init__(self, script, asleep)
        self.trials = iter(trials)

    def logits(self, path):
        if getattr(self, "trial", None) is None:
            self.trial = iter(next(self.trials))
        row = np.zeros(128, dtype=np.float32)
        row[ord(next(self.trial))] = 50.0
        return row


def test_probe_ends_the_thinking_once_two_short_answers_agree(tmp_path):
    s = Probed("aaaaaaa\n\nbbbbbbb\n\nccccccc\n\n} because#", ["7}", "42}", "42}"])
    row = drive.solve(s, SHORT, drive.parse_policy("probe:6:0.9:2"), limit=500, scratch=tmp_path / "row.bin")
    assert (row["policy"], row["solved"], row["finish"]) == ("probe:6:0.9:2", [], "stop")
    assert [text for _, _, text in row["checks"]] == ["7", "42", "42"] and s.drops == []
    # The thinking was closed with the words that lead to the short answer.
    assert row["answer"] == "{} because" and s.decode(s.context).count("{") == 1


def test_thinking_that_does_not_settle_starts_again(tmp_path):
    # Nothing agrees within 12 tokens, so the first thinking is thrown away.
    s = Probed("aaaaaaa\n\nbbbbbbb\n\nccccccc\n\nddddddd\n\n} so#", ["1}", "2}", "42}", "42}"])
    row = drive.solve(s, SHORT, drive.parse_policy("probe:6:0.9:2:12"), limit=500, scratch=tmp_path / "row.bin")
    assert (row["policy"], row["restarts"], row["answer"]) == ("probe:6:0.9:2:12", 1, "{} so")
    context = s.decode(s.context)
    assert "aaaaaaa" not in context and "bbbbbbb" not in context and "ccccccc\n\nddddddd\n\n" in context
    assert "aaaaaaa" in "".join(row["parts"])  # thrown away, but counted and recorded
    assert row["tokens"] == 4 * 9 + len("} so") and len({c["seed"] for c in s.calls}) == len(s.calls)


def test_answers_of_two_attempts_are_not_compared(tmp_path):
    s = Probed("aaaaaaa\n\nbbbbbbb\n\nccccccc\n\nddddddd\n\neeeeeee\n\n} so#", ["1}", "42}", "42}", "1}", "1}"])
    row = drive.solve(s, SHORT, drive.parse_policy("probe:6:0.9:2:15"), limit=50, scratch=tmp_path / "row.bin")
    # The third answer equals the second, but that one belongs to the thinking
    # thrown away. The last attempt goes on: too little is left for another.
    assert row["restarts"] == 1 and len(row["checks"]) == 5 and row["finish"] == "stop"


def test_a_loop_starts_again_too(tmp_path):
    s = Probed("aaaaaaa@" * 5 + "bbbbbbb\n\nccccccc\n\n} so#", ["42}", "42}"])
    row = drive.solve(s, SHORT, drive.parse_policy("probe:6:0.9:2:12"), limit=500, scratch=tmp_path / "row.bin")
    assert row["restarts"] == 5 and "aaaaaaa" not in s.decode(s.context) and row["answer"] == "{} so"


def test_unsettled_thinking_waits_for_its_next_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(drive, "TURNS", 2)
    # One paragraph a turn. The first thinking settles in its second turn: its
    # "42" from before still counts, the "7" of the other one does not.
    s = Probed("aaaaaaa\n\nbbbbbbb\n\nccccccc\n\n} so#", ["42}", "7}", "42}"])
    row = drive.solve(s, SHORT, drive.parse_policy("turns:6:0.9:2:6"), limit=500, scratch=tmp_path / "row.bin")
    assert (row["policy"], row["restarts"], row["answer"]) == ("turns:6:0.9:2:6", 1, "{} so")
    context = s.decode(s.context)
    assert "aaaaaaa\n\nccccccc\n\n" in context and "bbbbbbb" not in context


def test_thinking_that_loops_loses_its_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(drive, "TURNS", 2)
    s = Probed("aaaaaaa\n\nbbbbbbb@ccccccc\n\nddddddd\n\n} so#", ["42}", "7}", "42}"])
    row = drive.solve(s, SHORT, drive.parse_policy("turns:6:0.9:2:6"), limit=500, scratch=tmp_path / "row.bin")
    # b is gone, c begins in its place, then a goes on.
    assert row["restarts"] == 2 and row["answer"] == "{} so"
    assert "aaaaaaa\n\nddddddd\n\n" in s.decode(s.context)


@pytest.mark.parametrize("text", ["turns:6:0.9:2", "tell:6:0.9:2:12", "sleep:append:keep-kv:15+probe:6:0.9:2:12"])
def test_only_a_plain_probe_can_start_again(text):
    with pytest.raises(argparse.ArgumentTypeError):
        drive.parse_policy(text)


def test_an_answer_the_runtime_asked_for_has_a_guard(tmp_path):
    # Closed thinking goes on inside the answer (2609.03633): it may not eat the rest of the limit.
    s = Probed("aaaaaaa\n\nbbbbbbb\n\n} but wait" + "x" * 900 + "#", ["42}", "42}"])
    row = drive.solve(s, replace(SHORT, answer_max=20), drive.parse_policy("probe:6:0.9:2"), limit=500, scratch=tmp_path / "row.bin")
    assert row["finish"] == "answer" and row["tokens"] == 18 + 20 and row["answer"].startswith("{} but wait")


LOOKED = replace(SHORT, empty="NONE", look=lambda answer: f"is {answer} right?")


def test_a_settled_answer_needs_a_fresh_look(tmp_path):
    # 7 settles first, a look at it says no; the next thinking settles on 42.
    s = Probed("aaaaaaa\n\nbbbbbbb\n\nhm|ccccccc\n\nddddddd\n\noh|} so#", ["7}", "7}", "n", "42}", "42}", "y"])
    row = drive.solve(s, LOOKED, drive.parse_policy("look:6:0.9:2:500"), limit=2000, scratch=tmp_path / "row.bin")
    assert (row["policy"], row["restarts"], row["answer"]) == ("look:6:0.9:2:500", 1, "{} so")
    assert [(text, round(yes)) for _, text, yes in row["looks"]] == [("7", 0), ("42", 1)]
    asked = [r["messages"][0]["content"] for r in s.requests]
    assert "is 7 right?" in asked and "is 42 right?" in asked
    # The look left nothing behind in the thinking that goes on to answer.
    context = s.decode(s.context)
    ruled_out = probes.RULED_OUT.format(answers="{7}")
    assert ruled_out + "ccccccc\n\nddddddd\n\n" in context and "oh" not in context and "hm" not in context
    assert row["asleep_tokens"] >= len("hm") + len("oh")


def test_a_look_that_cannot_end_is_a_no(tmp_path, monkeypatch):
    # Inkling ends by itself when it found something, and not when it did not (log 10.13).
    monkeypatch.setattr(probes, "LOOK_TOKENS", 5)
    s = Probed("aaaaaaa\n\nbbbbbbb\n\nhmmmmccccccc\n\nddddddd\n\noh|} so#", ["7}", "7}", "42}", "42}", "y"])  # it is not even asked
    row = drive.solve(s, LOOKED, drive.parse_policy("look:6:0.9:2:500"), limit=2000, scratch=tmp_path / "row.bin")
    assert [(text, round(yes)) for _, text, yes in row["looks"]] == [("7", 0), ("42", 1)] and row["answer"] == "{} so"


def test_a_refuted_answer_is_not_looked_at_again(tmp_path):
    s = Probed("aaaaaaa\n\nbbbbbbb\n\nhm|" + "ccccccc\n\n" * 9, ["7}", "7}", "n"] + ["7}"] * 9)
    row = drive.solve(s, LOOKED, drive.parse_policy("look:6:0.9:2:500"), limit=54, scratch=tmp_path / "row.bin")
    assert len(row["looks"]) == 1
    # No answer passed: the runtime says so instead of the model.
    assert row["finish"] == "max" and row["answer"] == "NONE"


@pytest.mark.parametrize("text", ["look:6:0.9:2", "sleep:append:keep-kv:15+look:6:0.9:2:12"])
def test_a_look_needs_to_know_when_to_start_again(text):
    with pytest.raises(argparse.ArgumentTypeError):
        drive.parse_policy(text)


def test_a_planted_bug_is_looked_at_with_the_lines_around_it():
    body = "\n".join(f"{i} code{i}" for i in range(1, 200))
    task = tasks.planted_bug({"file": "a.py", "line": 100, "bug": "b", "code": "c", "names": "n"}, body)
    question = task.look("100")
    assert "100 code100" in question and f"{100 + tasks.LOOK_AROUND} " in question
    assert "\n1 code1\n" not in question and "199 code199" not in question
    assert task.look("4711") == ""  # no such line


def test_pressure_to_end_grows_with_the_thinking():
    s = Model("aaaaaaa\n\n" * 6 + "end|" + _pad(SAY) + "yes#")
    policy = drive.parse_policy("pressure:18:100")
    row = drive.solve(s, TASK, replace(policy, chunk=9), limit=500)
    assert row["policy"] == "pressure:18:100" and row["solved"] == ["x"] and s.drops == []
    pushed = [-c.get("penalty", 0) for c in s.calls]
    # Nothing for 18 tokens, then 100 logits per 1000 tokens, and nothing for the answer.
    assert pushed[:6] == pytest.approx([0, 0, 0, 0.9, 1.8, 2.7]) and pushed[-1] == 0
    assert all(c["penalty_ids"] == [EM] for c in s.calls if c.get("penalty"))


def test_pressure_has_a_ceiling():
    s = Model("aaaaaaa\n\n" * 9 + "|" + _pad(SAY) + "yes#")
    drive.solve(s, TASK, replace(drive.parse_policy("pressure:9:9000"), chunk=9), limit=500)
    assert max(-c.get("penalty", 0) for c in s.calls) == drive.PRESSURE_MAX


def test_tell_says_the_answer_once_before_it_closes(tmp_path):
    trials = ["42}"] * 4
    s = Probed("aaaaaaa\n\nbbbbbbb\n\nccc|" + _pad(SAY) + "{42}#", trials)
    row = drive.solve(s, SHORT, drive.parse_policy("tell:6:0.9:2"), limit=500, scratch=tmp_path / "row.bin")
    told = probes.TELL.format(answer="{42}")
    assert row["policy"] == "tell:6:0.9:2" and row["solved"] == ["x"] and row["answer"] == "{42}"  # it ended by itself
    assert s.decode(s.context).count(told) == 1 and "bbbbbbb\n\n" + told + "ccc" in s.decode(s.context)
    # A model that thinks on regardless is closed once the rule holds again.
    s = Probed("aaaaaaa\n\n" * 4 + "} so#", trials)
    row = drive.solve(s, SHORT, drive.parse_policy("tell:6:0.9:2"), limit=500, scratch=tmp_path / "row.bin")
    assert row["answer"] == "{} so" and s.decode(s.context).count(told) == 1 and len(row["checks"]) == 4


def test_probe_and_folding_keep_their_own_distances(tmp_path):
    s = Probed("aaaaaaa\n\nbbbbbbb\n\nccc|" + _pad(SAY) + "{42}#", ["1}", "2}"], asleep=["NOTE1"])
    row = drive.solve(s, SHORT, drive.parse_policy("sleep:append:keep-kv:15+probe:6:0.9:2"), limit=500, scratch=tmp_path / "row.bin")
    assert row["policy"] == "sleep:append:keep-kv:15+probe:6:0.9:2" and row["solved"] == ["x"]
    assert len(row["checks"]) == 2 and row["folds"] == 1
    context = s.decode(s.context)
    assert "aaaaaaa" not in context and "bbbbbbb" not in context and "NOTE1" in context


def test_probe_needs_a_task_with_a_short_answer():
    with pytest.raises(ValueError, match="short"):
        drive.solve(Model("a|yes#"), TASK, drive.parse_policy("probe:6:0.9:2"), limit=50)


@pytest.mark.parametrize(("note", "done"), [
    (" E90, next = none (all checked)\nAnomalies: E7", True),
    (" E43, next = E44\nAnomalies: next none", False),  # only the cursor line counts
])
def test_a_note_with_nothing_left_ends_the_thinking(note, done):
    s = Model("aaaaaaa\n\n" + ("yes#" if done else "bbb|" + _pad(SAY) + "yes#"), asleep=[note])
    row = drive.solve(s, TASK, drive.parse_policy("sleep-done:append:keep-kv:6"), limit=500)
    context = s.decode(s.context)
    assert row["solved"] == ["x"] and row["notes"] == [notes.OPENINGS["sleep-done"] + note]
    assert (notes.DONE_CLOSE in context) == done and (notes.SCAFFOLD_CLOSE in context) != done
    assert "aaaaaaa" not in context


def test_a_contrast_names_its_rows():
    assert drive.parse_contrast("logits:0.5") == ("logits", 0.5, 1.0)
    assert drive.parse_contrast("logits:0.5:0.9") == ("logits", 0.5, 0.9)
    assert drive.row_name(None, bare=False, contrast=("logits", 0.5, 1.0)) == "full+logits-0.5"
    assert drive.row_name(None, bare=False, contrast=("logits", 0.5, 0.9)) == "full+logits-0.5-0.9"
    close = drive.parse_policy("close:3000")
    assert drive.row_name(close, bare=True, contrast=None) == "close:3000-bare"
    for wrong in ("logits", "off:1", "hidden:x", "hidden:-1", "hidden:0.25:0.9", "logits:0.5:x"):
        with pytest.raises(argparse.ArgumentTypeError):
            drive.parse_contrast(wrong)
