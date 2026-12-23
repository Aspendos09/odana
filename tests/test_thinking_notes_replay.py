"""The scaffolded note and the replayed measurement (tools/thinking_notes/
notes.py, replay.py) feed exactly the intended tokens; no model, no GPU.

Extending: a new note style needs a case like test_scaffold_*.
"""

from argparse import Namespace

from tests.test_thinking_notes import FakeSession
from tools.thinking_notes import experiment as ex
from tools.thinking_notes import notes, replay, tasks


class Scripted(FakeSession):
    """One id per character; generate feeds the next scripted (text, finish)
    and records its arguments."""

    def __init__(self, replies=()):
        super().__init__()
        self.replies, self.calls, self.requests = iter(replies), [], []

    # Chat markers are one token each, as in a real vocabulary.
    MARKERS = {ex.END_MESSAGE: "\ue000", ex.END_REPLY: "\ue001", notes.TOOL_CALL: "\ue002"}

    def tokenize(self, text):
        for marker, one in self.MARKERS.items():
            text = text.replace(marker, one)
        return [ord(c) for c in text]

    def decode(self, ids):
        text = "".join(map(chr, ids))
        for marker, one in self.MARKERS.items():
            text = text.replace(one, marker)
        return text

    def render(self, request):
        self.requests.append(request)
        return "P"

    def generate(self, max_tokens, **options):
        text, finish = next(self.replies)
        self.calls.append({"max_tokens": max_tokens, **options})
        self.feed(self.tokenize(text))
        return {"ids": self.tokenize(text), "text": text, "finish": finish, "position": len(self.context), "ms": 0}


def _noted(replies):
    s = Scripted(replies)
    s.feed(s.tokenize("RAW"), restart=True)
    s.save("raw")
    return s, notes.scaffold(s, seed=0)


def test_scaffold_keeps_lines_and_supplies_the_headers():
    s, note = _noted([(" LINE 9: x\n", "break"), ("- LINE 12: y\n", "break"), ("\n", "break"), (" a, b\n", "break"), (" look at c\n", "break")])
    text = s.decode(note.ids)
    assert text == (
        notes.SCAFFOLD_CUE + notes.FINDINGS + " LINE 9: x\n- LINE 12: y\n" + notes.RULED_OUT + " a, b\n"
        + notes.NEXT + " look at c\n" + notes.SCAFFOLD_CLOSE
    )
    assert s.context == s.tokenize("RAW") + note.ids  # nothing of the discarded line is left
    assert note.cut == 0
    assert all(c["break_on"] == "\n" and c["ban_ids"] == s.tokenize(ex.END_MESSAGE) + s.tokenize(notes.TOOL_CALL) for c in s.calls)


def test_scaffold_marks_a_line_that_hit_its_limit():
    s, note = _noted([(" LINE 9: long", "max"), ("\n", "break"), (" a\n", "break"), (" b\n", "break")])
    assert " LINE 9: long …\n" + notes.RULED_OUT in s.decode(note.ids)
    assert note.cut == 1


def test_scaffold_without_findings_and_with_too_many():
    _, note = _noted([(" none\n", "break"), ("Wait, let me check\n", "break"), (" a\n", "break"), (" b\n", "break")])
    assert notes.FINDINGS + " none\n" + notes.RULED_OUT in "".join(map(chr, note.ids))
    lines = [(" 0\n", "break")] + [(f"- {i}\n", "break") for i in range(1, notes.MAX_FINDINGS)]
    s, note = _noted([*lines, (" a\n", "break"), (" b\n", "break")])
    assert len(s.calls) == notes.MAX_FINDINGS + 2
    assert notes.MAX_FINDINGS >= 2 * tasks.LONG_ITEMS and note.cut == 1  # a guard: long lists fit, reaching it is reported


def test_cuts_are_paragraph_ends_after_each_target():
    s = Scripted()
    ids = s.tokenize("aaaa\n\nbb\n\ncccc")
    assert replay.cuts(s, ids, [3, 7, 20]) == [6, 10]  # after the blank line; none beyond the end
    assert replay.cuts(s, ids, [3, 4]) == [6]


def test_thinking_ends_at_the_first_message_end():
    row = {"arm": "full", "raw_text": "ab", "answers": [{"text": f"cd{ex.END_MESSAGE}answer"}]}
    assert replay.recorded_thinking(row) == "abcd"
    assert replay.recorded_thinking({"arm": "keep-kv", "answers": []}) is None


def test_kept_counts_only_what_full_knew_at_that_cut():
    def row(arm, cut, *solved):
        return {"task": "t", "cut": cut, "arm": arm, "style": "", "note": 0, "answers": [{"solved": list(s)} for s in solved]}

    rows = [row("none", 0, "a", ""), row("full", 5, "abc", "ab"), row("tail", 5, "bd", "ab"), row("full", 9, "", "")]
    got = replay.kept(rows)
    assert got["full"] == (4, 4) and got["tail"] == (3, 4)  # known at 5: a, b (in every full answer)
    assert got["none"] == (1, 4)  # the prompt alone, against the same known items; the cut at 9 knows nothing


def test_replay_forces_an_answer_from_every_context(tmp_path):
    thinking = "x" * 5 + "\n\n" + "y" * 5
    s = Scripted([("LINE 9: a", "stop")] * 9)
    args = Namespace(effort="high", cuts=[4], tail=3, answers=1, styles=["fixed"], probe=0, note_temperature=0, go_on=0, arms=list(replay.ARMS))
    style = {"fixed": lambda session, seed, at: notes.fed(session, "NOTE")}
    task = tasks.planted_bug({"file": "a.py", "line": 9, "names": "zzz"}, "")
    rows = replay.run_task(s, task, thinking, args, tmp_path / "row.bin", style)
    head = "P" + ex.THINK_OPEN
    closes = {(r["arm"], r["style"]): r["seen"] for r in rows}
    assert closes == {
        ("none", ""): head,
        ("full", ""): head + "xxxxx\n\n",
        ("tail", ""): head + "x\n\n",
        ("keep-kv", "fixed"): head + "NOTE",
        ("splice", "fixed"): head + "NOTE",
        ("recompute", "fixed"): head + "NOTE",
    }
    assert all(r["answers"][0]["solved"] == ["bug"] and r["task"] == "a.py" for r in rows)
    assert all(c["stop_ids"][:1] == s.tokenize(ex.END_MESSAGE) for c in s.calls)


def test_going_on_thinks_until_the_final_answer():
    """No forced end: the thinking continues and only the visible text counts."""
    task = tasks.planted_bug({"file": "a.py", "line": 9, "names": "zzz"}, "")
    reply = f"LINE 3: no{ex.END_MESSAGE}<|message_model|>{ex.TEXT_OPEN}LINE 9: a"
    s = Scripted([(reply, "stop"), ("LINE 9: a", "max")])
    s.feed(s.tokenize("CONTEXT"), restart=True)
    s.save("arm")
    done, endless = replay.answers(s, "arm", 2, task, go_on=500)
    assert (done["solved"], done["finish"], done["answer"]) == (["bug"], "stop", "LINE 9: a")
    assert (endless["solved"], endless["finish"]) == ([], "max")  # said in the thinking only: no answer
    assert s.calls[0]["max_tokens"] == 500 and s.calls[0]["stop_ids"] == s.tokenize(ex.END_REPLY)
    assert s.decode(s.context).startswith("CONTEXTLINE 9")


def test_only_the_asked_arms_are_run(tmp_path):
    s = Scripted([("LINE 9: a", "stop")] * 2)
    args = Namespace(effort="high", cuts=[4], tail=3, answers=1, styles=["fixed"], probe=0, note_temperature=0, go_on=0, arms=["keep-kv"])
    style = {"fixed": lambda session, seed, at: notes.fed(session, "NOTE")}
    task = tasks.planted_bug({"file": "a.py", "line": 9, "names": "zzz"}, "")
    rows = replay.run_task(s, task, "xxxxx\n\nyyyyy", args, tmp_path / "row.bin", style)
    assert [r["arm"] for r in rows] == ["full", "keep-kv"]  # full is the reference of every figure
