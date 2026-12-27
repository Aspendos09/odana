"""Short trial answers (tools/thinking_notes/probes.py): what is fed, which
tokens count, and when a history of them ends the thinking; no model.

Extending: a new stopping rule is a case of test_when_the_thinking_may_end.
"""

from dataclasses import replace

import numpy as np
import pytest

from tests.test_thinking_notes_drive import Model
from tools.thinking_notes import probes, tasks
from tools.thinking_notes import experiment as ex

TASK = tasks.Task("t", "TASK", 1, 10, lambda answer: ["x"] if "{42}" in answer else [], probe=("{", "}", r"\d+"))


class Scripted(Model):
    """logits: the next character of `trials` gets all but `rest` of the
    probability; every trial starts the next script."""

    def __init__(self, trials, rest=0.0):
        super().__init__("")
        self.trials, self.rest, self.now = iter(trials), rest, None

    def restore(self, slot):
        self.now = None
        return super().restore(slot)

    def logits(self, path):
        if self.now is None:
            self.now = iter(next(self.trials))
        row = np.full(128, np.log(max(self.rest, 1e-9) / 127), dtype=np.float32)
        row[ord(next(self.now))] = np.log(1 - self.rest)
        return row


def test_a_probe_asks_for_the_short_answer_only_and_leaves_no_trace(tmp_path):
    s = Scripted(["42} because of many words"], rest=0.25)
    s.feed(s.tokenize("HEAD thinking"), restart=True)
    before = list(s.context)
    probe = probes.ask(s, tmp_path / "row.bin", TASK, 7)
    assert (probe.at, probe.text, len(probe.sure)) == (7, "42", 3)  # "4", "2", "}"
    assert probe.mean == pytest.approx(0.75, abs=1e-3) and s.context == before
    assert probes.closing(s, TASK).endswith("{") and ex.TEXT_OPEN in probes.closing(s, TASK)


def test_a_probe_without_an_end_is_no_answer(tmp_path):
    s = Scripted(["1" * 500])
    s.feed(s.tokenize("HEAD"), restart=True)
    probe = probes.ask(s, tmp_path / "row.bin", TASK, 0)
    assert probe.text == "" and len(probe.sure) == probes.PROBE_TOKENS


def test_a_replay_first_asks_without_any_thinking(tmp_path):
    """An answer that is sure there was never found by thinking."""
    s = Scripted(["1}", "2}", "3}"])
    found = probes.replay(s, tmp_path / "row.bin", TASK, "aaaa\n\nbbbbbb\n\nc", every=8)
    assert [(p.at, p.text) for p in found] == [(0, "1"), (14, "2")]


def _history(*pairs):
    return [probes.Probe(i, text, [sure]) for i, (text, sure) in enumerate(pairs)]


@pytest.mark.parametrize(("history", "sure", "same", "ends"), [
    ([("42", 0.99)], 0.95, 1, True),
    ([("42", 0.90)], 0.95, 1, False),
    ([("42", 0.99)], 0.95, 2, False),
    ([("42", 0.99), ("42", 0.99)], 0.95, 2, True),
    ([("42", 0.99), ("41", 0.99)], 0.95, 2, False),
    ([("42", 0.50), ("42", 0.99)], 0.95, 2, False),
    ([("?", 0.99), ("?", 0.99)], 0.0, 2, False),  # a placeholder is no answer
    ([("", 0.99), ("", 0.99)], 0.0, 2, False),
    ([], 0.0, 1, False),
])
def test_when_the_thinking_may_end(history, sure, same, ends):
    assert probes.Rule(sure, same).ends(_history(*history), TASK) == ends


def test_rules_are_judged_by_what_closing_would_have_given():
    """A run is (its probes, whether each is right, right without closing, all tokens)."""
    right_early = probes.Run(_history(("42", 0.99), ("42", 0.99)), [True, True], False, 100)
    wrong_early = probes.Run(_history(("7", 0.99), ("42", 0.99)), [False, True], True, 100)
    never = probes.Run(_history(("?", 0.1)), [False], True, 100)
    result = probes.judge([right_early, wrong_early, never], probes.Rule(0.95, 1), TASK)
    assert result == {"right": 2, "without": 2, "won": 1, "lost": 1, "closed": 2, "tokens": 0 + 0 + 100, "of": 300}


def test_known_tasks_have_a_short_answer():
    bug = tasks.planted_bug({"file": "a.py", "line": 12, "names": "zzz"}, "1 x")
    lead, end, pattern = bug.probe
    assert bug.judge(lead + "12" + end) == ["bug"] and bug.judge(lead + "99" + end) == []


class Asked(Scripted):
    """Yes / no questions: the odds depend on what was fed last."""

    def __init__(self, trials, odds):
        super().__init__(trials)
        self.odds = odds

    def logits(self, path):
        text = self.decode(self.context)
        for question, yes in self.odds.items():
            if text.endswith(question):
                row = np.full(128, -30.0, dtype=np.float32)
                row[ord("Y")], row[ord("N")] = np.log(yes), np.log(1 - yes)
                return row
        return super().logits(path)


def test_a_yes_no_question_is_read_from_one_row(tmp_path):
    s = Asked([], {"Done?": 0.8})
    s.feed(s.tokenize("HEAD"), restart=True)
    before = list(s.context)
    assert probes.chance_of_yes(s, tmp_path / "row.bin", "\nDone?", yes=("Y",), no=("N",)) == pytest.approx(0.8, abs=1e-4)
    assert s.context == before


@pytest.mark.parametrize("sure", [0.95, 0.5])
def test_extra_questions_are_asked_at_the_same_places(tmp_path, monkeypatch, sure):
    asked = []
    monkeypatch.setattr(probes, "ask", lambda s, scratch, task, at: probes.Probe(at, "42", [sure]))
    monkeypatch.setattr(probes, "challenge", lambda s, scratch, task, p: probes.Probe(p.at, "41", [0.6]))
    monkeypatch.setattr(probes, "chance_of_yes", lambda s, scratch, question, yes=(), no=(): asked.append((question, yes, no)) or 0.7)
    monkeypatch.setattr(probes, "chance_of_end", lambda s, scratch: 0.01)
    s, more = Scripted([]), []
    task = replace(TASK, empty="NONE")
    found = probes.replay(s, tmp_path / "row.bin", task, "aaaa\n\nbbbb\n\n", every=8, more=more)
    assert [p.at for p in found] == [m["at"] for m in more] == [0, 12]
    # A doubt is only worth its time when the answer looked settled.
    assert more[1] == {"at": 12, "end": 0.01, "done": 0.7, "none": 0.7, "doubt": ["41", 0.6] if sure > probes.SETTLED else None}
    assert asked[0][0] == probes.DONE and asked[1][1:] == (("NONE",), ("{",)) and asked[1][0].endswith(ex.TEXT_OPEN)


def test_how_near_the_model_is_to_ending_by_itself(tmp_path):
    s = Scripted(["|"], rest=0.4)
    s.feed(s.tokenize("HEAD"), restart=True)
    assert probes.chance_of_end(s, tmp_path / "row.bin") == pytest.approx(0.6, abs=1e-3)


def test_an_answer_outside_the_contest_s_range_closes_nothing():
    loader = pytest.importorskip("tools.thinking_notes.benchmarks.loader")
    if not (loader.DEFAULT_DATA_DIR / "aime24.jsonl").exists():
        pytest.skip("the questions are not in the repository")
    task = loader.load_aime(loader.DEFAULT_DATA_DIR / "aime24.jsonl", prefix="aime24")[0]
    rule = probes.Rule(0.9, 2)
    assert not rule.ends([probes.Probe(500, "1023", [1.0]), probes.Probe(1000, "1023", [1.0])], task)  # 0 to 999
    assert rule.ends([probes.Probe(500, "023", [1.0]), probes.Probe(1000, "023", [1.0])], task)


def test_a_list_is_judged_by_its_whole_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(probes, "chance_of_yes", lambda *a, **k: 0.2)
    monkeypatch.setattr(probes, "chance_of_end", lambda *a: 0.0)
    s = Model("", asleep=[])
    s.script = "E1 yes#" * 2
    more = []
    task = tasks.Task("t", "TASK", 2, 20, lambda answer: ["E1"] if "yes" in answer else [])
    assert probes.replay(s, tmp_path / "row.bin", task, "aaaa\n\nbbbb\n\n", every=8, more=more) == []
    assert [(m["at"], m["done"], m["solved"]) for m in more] == [(0, 0.2, 1), (12, 0.2, 1)]


def test_a_challenge_asks_again_after_a_doubt(tmp_path):
    s = Scripted(["41}"])
    s.feed(s.tokenize("HEAD"), restart=True)
    first = probes.Probe(7, "42", [1.0])
    again = probes.challenge(s, tmp_path / "row.bin", TASK, first)
    assert (again.at, again.text) == (7, "41") and s.decode(s.context) == "HEAD"
    assert "42" in probes.DOUBT.format(answer=first.text)


def test_probe_answer_mean_excludes_closing_delimiter():
    p = probes.Probe(10, "42", [0.80, 1.00])
    assert p.mean == pytest.approx(0.90)
    assert p.answer_mean == pytest.approx(0.80)
    empty = probes.Probe(0, "", [])
    assert empty.mean == 0.0 and empty.answer_mean == 0.0


def test_yes_with_mass_ignores_shared_leading_token_and_zero_mass(tmp_path):
    class SharedPrefix(Scripted):
        def tokenize(self, text):
            if text in (" Yes", " No"):
                return [ord(" "), ord(text[1])]
            return [ord(c) for c in text]

        def logits(self, path):
            row = np.full(128, -50.0, dtype=np.float32)
            row[ord(" ")] = 10.0  # shared first token must be excluded
            row[ord("N")] = 9.0
            row[ord("Y")] = 0.0
            return row

    s = SharedPrefix([])
    prob, mass = probes._yes_with_mass(s, tmp_path / "row.bin", (" Yes", "Yes"), (" No", "No"))
    assert prob < 0.01 and mass > 0.0

    # Zero probability mass (e.g. NaN or only shared tokens) returns (0.0, 0.0) without dividing by zero.
    class OnlyShared(Scripted):
        def tokenize(self, text):
            return [ord(" ")]

    prob2, mass2 = probes._yes_with_mass(OnlyShared([]), tmp_path / "row.bin", (" Yes",), (" No",))
    assert (prob2, mass2) == (0.0, 0.0)


def test_fresh_look_ignores_end_reply_and_forgets_slot(tmp_path):
    class Tracking(Asked):
        def __init__(self, stop_id):
            super().__init__([], {"": 0.9})
            self.stop_id = stop_id
            self.forgotten = []

        def generate(self, max_tokens, **kwargs):
            return {"ids": [1, 2], "text": "ok", "finish": "stop", "stop_id": self.stop_id, "position": len(self.context) + 2}

        def forget(self, slot):
            self.forgotten.append(slot)
            self.slots.pop(slot, None)

        def logits(self, path):
            row = np.full(128, -30.0, dtype=np.float32)
            row[ord("Y")], row[ord("N")] = np.log(0.9), np.log(0.1)
            return row

    s_end_reply = Tracking(stop_id=ord("#"))  # end_reply, NOT end_thought
    s_end_reply.feed(s_end_reply.tokenize("HEAD"), restart=True)
    chance, toks = probes.fresh_look(s_end_reply, tmp_path / "row.bin", "Is line 1 a bug?")
    assert chance == 0.0 and toks == 2 and s_end_reply.forgotten == ["look"]

    s_end_thought = Tracking(stop_id=ord("|"))  # end_thought
    s_end_thought.feed(s_end_thought.tokenize("HEAD"), restart=True)
    chance2, _ = probes.fresh_look(s_end_thought, tmp_path / "row.bin", "Is line 1 a bug?")
    assert chance2 == pytest.approx(0.9, abs=1e-4) and s_end_thought.forgotten == ["look"]


def test_probes_use_in_process_ipc_without_disk_writes(tmp_path):
    class InProcessSession(Model):
        def __init__(self):
            super().__init__("")
            self.seq = iter("42}")
            self.topk_calls = 0
            self.choice_calls = 0

        def _dist(self):
            return {ord("4"): 0.8, ord("2"): 0.7, ord("}"): 0.9, ord("Y"): 0.85, ord("N"): 0.1, ord("|"): 0.25}

        def logits(self, path):
            raise AssertionError("probes must use in-process IPC, not disk logits()")

        def topk_logits(self, k=1):
            self.topk_calls += 1
            ch = next(self.seq)
            prob = self._dist()[ord(ch)]
            return {"ids": [ord(ch)], "values": [float(np.log(prob))], "probs": [prob], "position": len(self.context), "ms": 0.0}

        def choice_probs(self, ids):
            self.choice_calls += 1
            dist = self._dist()
            probs = [dist.get(i, 0.0) for i in ids]
            return {"probs": probs, "logprobs": [float(np.log(max(p, 1e-9))) for p in probs], "position": len(self.context), "ms": 0.0}

    s = InProcessSession()
    s.feed(s.tokenize("HEAD"), restart=True)
    scratch = tmp_path / "never_created.bin"

    probe = probes.ask(s, scratch, TASK, 5)
    assert (probe.at, probe.text) == (5, "42")
    assert probe.sure == pytest.approx([0.8, 0.7, 0.9], abs=1e-6)
    assert s.topk_calls == 3

    prob, mass = probes._yes_with_mass(s, scratch, ("Y",), ("N",))
    assert prob == pytest.approx(0.85 / 0.95, abs=1e-6)
    assert mass == pytest.approx(0.95, abs=1e-6)

    end_p = probes.chance_of_end(s, scratch)
    assert end_p == pytest.approx(0.25, abs=1e-6)
    assert s.choice_calls == 2
    assert not scratch.exists()
