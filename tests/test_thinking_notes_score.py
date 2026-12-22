"""Scoring of the note-taking experiment's answers (tools/thinking_notes/score.py).

Pure Python: which claims count as the planted bug, and the per-arm numbers.

Extending: a new way to recognise a bug needs a claim that must and one that
must not match.
"""

import pytest

from tools.thinking_notes import score

BUG = {"file": "a.py", "line": 121, "names": r"RESTART_BACKSTEP_S"}


@pytest.mark.parametrize(
    ("answer", "how"),
    [
        ("LINE 120: wrong sign", "line"),
        ("LINE 148: `diff < RESTART_BACKSTEP_S` flags normal steps", "name"),
        ("LINE 148: something else\nLINE 30: other", None),
        ("RESTART_BACKSTEP_S is used, fine", None),  # not a claim
        ("\n".join(f"LINE {i}: x" for i in range(1, 6)) + "\nLINE 121: x", None),  # sixth claim
        ("NONE", None),
        ("", None),
    ],
)
def test_how_a_bug_is_found(answer, how):
    assert score.found(answer, BUG) == how


def test_summary_counts_total_tokens_and_unfinished_runs():
    def row(arm, context, tokens, finish, answer):  # a 10-token prompt
        return {"file": "a.py", "seed": 0, "arm": arm, "raw": 100, "note": 20, "context": context,
                "answers": [{"answer": answer, "finish": finish, "tokens": tokens, "peak": context + tokens, "s": 1.0}]}

    rows = [
        row("full", 110, 40, "stop", "LINE 121: x"),
        row("keep-kv", 30, 10, "loop", ""),
        row("tail", 60, 90, "stop", ""),
        row("none", 10, 30, "stop", "LINE 5: y"),
    ]
    got = score.summary(rows, [BUG])
    assert got["full"] == {"runs": 1, "line": 1, "found": 1, "unfinished": 0, "claims": 1, "after": 40, "total": 140, "peak": 140}
    assert got["keep-kv"]["unfinished"] == 1 and got["keep-kv"]["total"] == 130  # the note was generated too
    assert got["keep-kv"]["peak"] == 120  # raw + note were both in the context before the drop
    assert got["none"]["total"] == 130 and got["none"]["found"] == 0  # thinking was spent, no note asked for
    assert got["none"]["peak"] == 100 and got["tail"]["peak"] == 50 + 90  # kept tail + what followed
