"""The note style is chosen from what the model says it must not lose
(tools/thinking_notes/choose.py), without a letter bias; no model, no GPU.

Extending: a new kind needs an entry in choose.KINDS and in BEST.
"""

import numpy as np
import pytest

from tests.test_thinking_notes_replay import Scripted
from tools.thinking_notes import choose, notes


class Opinion(Scripted):
    """Prefers the option whose text contains `wanted`, plus a fixed liking for
    the letter A."""

    def __init__(self, wanted, strength, replies=()):
        super().__init__(replies)
        self.wanted, self.strength = wanted, strength

    def logits(self, path):
        row = np.zeros(128, dtype=np.float32)
        row[ord("A")] = 1.0
        asked = self.decode(self.context)
        for letter in "ABC":
            option = asked.split(f"({letter}) ")[-1].split("(")[0]
            row[ord(letter)] += self.strength * (self.wanted in option)
        return row


def _raw(session):
    session.feed(session.tokenize("RAW"), restart=True)
    session.save("raw")
    return session


@pytest.mark.parametrize("kind", list(choose.KINDS))
def test_every_kind_can_win_against_the_letter_bias(kind, tmp_path):
    s = _raw(Opinion(choose.KINDS[kind], 3.0))
    chosen, share = choose.kind_of(s, tmp_path / "row.bin")
    assert chosen == kind and share > choose.SURE
    assert s.decode(s.context) == "RAW"  # the question leaves no trace


def test_no_preference_is_not_sure(tmp_path):
    _, share = choose.kind_of(_raw(Opinion("nothing", 3.0)), tmp_path / "row.bin")
    assert share == pytest.approx(1 / 3)


def test_auto_uses_the_kinds_style_or_the_default(tmp_path):
    styles = {"x": lambda s, seed, at: notes.fed(s, "X"), "y": lambda s, seed, at: notes.fed(s, "Y")}
    best = {kind: "x" for kind in choose.KINDS}
    at = notes.Cut("P", "RAW", tmp_path / "row.bin")
    for strength, text in ((3.0, "X"), (0.0, "Y")):
        s = _raw(Opinion(choose.KINDS["chain"], strength))
        note = choose.auto(s, 0, at, styles, best, default="y")
        assert s.decode(note.ids) == text
        assert note.how.startswith("chain" if strength else "unsure")


def test_every_kind_has_a_known_style():
    assert set(choose.BEST) == set(choose.KINDS)
    assert {*choose.BEST.values(), choose.DEFAULT} <= set(notes.STYLES)


def test_many_results_keep_the_rule_that_makes_them():
    """In whole runs the plain scaffold never finished registers-41 and the one
    with the rule and a worked example did (RESEARCH 43.7)."""
    assert choose.BEST["registers"] == "scaffold-method"
