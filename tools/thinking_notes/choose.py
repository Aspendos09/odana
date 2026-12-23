"""Chooses the note style from what must not be lost, at the moment of folding
(ARCHITECTURE 4.12, "Görev türleri ve yöntem seçimi").

The model still sees its raw thinking and is asked which of three things it
must not lose. Nothing is generated: only the probabilities of the letters A, B
and C are read. Every option stands once at every letter, so a liking for a
letter cancels out.

Inputs: a session with the raw thinking in slot "raw". Output: a kind and its
share of the probability; auto() is a style of notes.py that writes the note
BEST names for the kind, or DEFAULT when the share is below SURE.
Leaves to others: how the notes are written (notes.py), what BEST should say
(measured by replay.py, RESEARCH 43.7).

Extending: a new kind is an option in KINDS, a measured entry in BEST and a
task in tasks.py that shows it.
"""

from pathlib import Path

import numpy as np

from tools.thinking_notes import experiment as ex
from tools.thinking_notes import notes

KINDS = {  # the generated task of tasks.py that shows it: what must not be lost
    "registers": "many separate results, all of them needed for the answer",
    "chain": "one running value or state, where only the latest one matters",
    "audit": "a few exceptions I found while most things turned out fine",
}
LETTERS = "ABC"
QUESTION = "\n\nWhat must I not lose from the thinking above?\n{options}\nMy answer: ("
SURE = 0.5  # share of the best kind below which DEFAULT is used
DEFAULT = "scaffold"
# Measured 2026-12-22/23 (RESEARCH 43.7): recall right after a fold on seeds
# 11-14 and 31-33, whole runs on 41-43. Plain scaffold recalls as much as
# scaffold-method but did not finish the whole run. chain did not separate the
# styles, so it takes the default.
BEST = {"registers": "scaffold-method", "chain": DEFAULT, "audit": "sleep-hunt"}


def kind_of(session, scratch: Path) -> tuple[str, float]:
    """The likeliest kind and its share; the session is back at "raw" after."""
    letters = [session.tokenize(x)[0] for x in LETTERS]
    kinds, total = list(KINDS), np.zeros(len(KINDS))
    for turn in range(len(kinds)):
        order = np.roll(np.arange(len(kinds)), turn)
        options = "\n".join(f"({x}) {KINDS[kinds[i]]}" for x, i in zip(LETTERS, order))
        session.restore("raw")
        session.feed(session.tokenize(QUESTION.format(options=options)))
        total[order] += ex.log_softmax(session.logits(scratch)[letters][None])[0]
    session.restore("raw")
    share = np.exp(ex.log_softmax(total[None] / len(kinds))[0])
    return kinds[int(share.argmax())], float(share.max())


def auto(session, seed: int, at: notes.Cut, styles=notes.STYLES, best=BEST, default: str = DEFAULT) -> notes.Note:
    """The note of the kind's style; Note.how says which and why."""
    kind, share = kind_of(session, at.scratch)
    style = best[kind] if share >= SURE else default
    note = styles[style](session, seed, at)
    note.how = f"{kind if share >= SURE else 'unsure'} {share:.2f} -> {style}"
    return note
