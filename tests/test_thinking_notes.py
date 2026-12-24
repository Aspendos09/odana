"""The note-taking experiment builds each arm's context as designed
(ARCHITECTURE 4.12, RESEARCH 43.4) and measures it correctly.

A fake session keeps the context as a plain token list, so the tests check
exactly which tokens every arm sees; no model and no GPU.

Extending: a new arm gets one entry in EXPECTED.
"""

from argparse import Namespace

import numpy as np
import pytest

from tools.thinking_notes import experiment as ex

PROMPT, RAW, NOTE, PROBE = [1, 2, 3], [10, 11, 12, 13], [20, 21], [30, 31]
TAIL = 2
EXPECTED = {
    "full": PROMPT + RAW,
    "noted": PROMPT + RAW + NOTE,
    "keep-kv": PROMPT + NOTE,
    "splice": PROMPT + NOTE,
    "recompute": PROMPT + NOTE,
    "tail": PROMPT + RAW[-TAIL:],
    "none": PROMPT,
}


class FakeSession:
    """Context as a list; logits depend on the context's sum only."""

    def __init__(self):
        self.context, self.slots, self.drops, self.marks = [], {}, [], []

    def feed(self, ids, restart=False):
        self.context = ([] if restart else self.context) + list(ids)

    def save(self, slot):
        self.slots[slot] = list(self.context)

    def mark(self, within):
        self.marks.append((list(self.context), within))

    def rewind(self):
        # Subclasses keep per-trial state that going back resets.
        before, within = self.marks.pop()
        assert len(self.context) - len(before) <= within, "fed more than the mark allows"
        self.slots["mark"] = before
        self.restore("mark")

    def restore(self, slot):
        self.context = list(self.slots[slot])
        return len(self.context)

    def drop(self, first, count, window_from=""):
        self.drops.append((first, count, window_from))
        del self.context[first : first + count]
        return len(self.context)

    def logits(self, path):
        return np.array([sum(self.context) % 7, 1.0, 0.0], dtype=np.float32)


@pytest.fixture
def branched():
    """A session with the slots the experiment saves before its arms."""
    s = FakeSession()
    s.feed(PROMPT, restart=True)
    s.save("start")
    s.feed(RAW)
    s.save("raw")
    s.feed(NOTE)
    s.save("noted")
    return s


@pytest.mark.parametrize("arm", list(EXPECTED))
def test_arm_context(branched, arm):
    size = ex.enter_arm(branched, arm, ex.Branch(start=len(PROMPT), raw=RAW, note=NOTE), tail=TAIL)
    assert branched.context == EXPECTED[arm]
    assert size == len(EXPECTED[arm])
    window = {"keep-kv": "", "splice": "start"}
    assert branched.drops == ([(len(PROMPT), len(RAW), window[arm])] if arm in window else [])


class ScriptedSession(FakeSession):
    """One id per character; generate returns the scripted replies in order."""

    def __init__(self, replies):
        super().__init__()
        self.replies = iter(replies)

    def render(self, request):
        return "P"

    def tokenize(self, text):
        return [ord(c) for c in text]

    def generate(self, max_tokens, **_):
        text, finish = next(self.replies)
        self.feed(self.tokenize(text))
        return {"ids": self.tokenize(text), "text": text, "finish": finish, "position": len(self.context), "ms": 0}

    def decode(self, ids):
        return "".join(map(chr, ids))

    def forget(self, slot):
        del self.slots[slot]


@pytest.mark.parametrize("finish", ["break", "max"])
def test_note_is_closed_before_the_arms_start(finish):
    """The probe must continue the thinking, not a half-written note."""
    s = ScriptedSession([("raw", "break"), ("facts", finish)])
    branch = ex.cut_and_note(s, "task", "high", chunk=3, seed=0)
    text = "".join(map(chr, branch.note))
    assert text == ex.NOTE_CUE + "facts" + ex.NOTE_CLOSE
    assert branch.note_finish == finish
    assert s.slots["raw"] == s.slots["start"] + branch.raw
    assert s.slots["noted"] == s.slots["start"] + branch.raw + branch.note


def test_no_branch_when_the_thinking_ended_first():
    s = ScriptedSession([("raw", "stop")])
    assert ex.cut_and_note(s, "task", "high", chunk=3, seed=0) is None


def test_answers_are_scored_per_arm(tmp_path):
    """Without a probe there is no KL; a run cut by the guard is unfinished,
    and the row tells whether the planted line was already known at the cut."""
    good = f"{ex.END_MESSAGE}<|message_model|>{ex.TEXT_OPEN}LINE 9: x"
    s = ScriptedSession([("so line 9 is odd", "break"), ("facts", "break"), (good, "stop"), ("LINE 9 maybe", "max")])
    args = Namespace(effort="high", chunk=3, tail=TAIL, probe=0, answer_tokens=50, answer_seeds=1, arms=["full", "none"])
    full, none = ex.run_task(s, "task", 9, args, 0, tmp_path / "row.bin")
    assert (full["arm"], none["arm"]) == ("full", "none") and "kl" not in full
    assert full["raw_names"] and not full["note_names"]
    assert full["answers"][0]["found"] and full["answers"][0]["finish"] == "stop"
    assert not none["answers"][0]["found"] and none["answers"][0]["finish"] == "max"
    assert none["answers"][0]["tokens"] == len("LINE 9 maybe")


def test_every_arm_is_tested():
    assert set(ex.ARMS) == set(EXPECTED)


def test_forced_rows_are_the_logits_before_each_probe_token(branched, tmp_path):
    branched.restore("noted")
    rows = ex.forced_logits(branched, PROBE, tmp_path / "row.bin")
    base = sum(EXPECTED["noted"])
    assert [r[0] for r in rows] == [base % 7, (base + PROBE[0]) % 7]


def test_divergence():
    ref = np.log(np.array([[0.5, 0.25, 0.25], [0.8, 0.1, 0.1]]))
    same = ex.divergence(ref, ref + 3.0)  # logits: a constant shift is no change
    assert same["kl"] == pytest.approx(0, abs=1e-12) and same["top1"] == 1
    other = np.log(np.array([[0.25, 0.5, 0.25], [0.8, 0.1, 0.1]]))
    got = ex.divergence(ref, other)
    assert got["kl"] == pytest.approx(0.5 * (0.5 * np.log(2) - 0.25 * np.log(2)))
    assert got["top1"] == 0.5


def test_found_line_allows_slack_and_ignores_the_thought():
    answer = "LINE 41: wrong sign\nLINE 90: unit"
    assert ex.found_line(answer, 43) and not ex.found_line(answer, 50)
    assert ex.final_text("<|content_thinking|>LINE 7<|end_message|><|message_model|><|content_text|>LINE 9: x") == "LINE 9: x"
    assert ex.final_text("LINE 7 still thinking") == ""
