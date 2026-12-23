"""The idea measurements (tools/thinking_notes/variants.py) and the note styles
taken from reasoning_context_ideas.md keep exactly what they claim to keep; no
model, no GPU.

Extending: a new style needs a case in test_styles_*; a new KV edit needs a
test on plain arrays.
"""

import re
from pathlib import Path

import numpy as np

from tests.test_thinking_notes_replay import Scripted
from tools.thinking_notes import experiment as ex
from tools.thinking_notes import notes, variants


def _write(style, replies, at=None):
    s = Scripted(replies)
    s.feed(s.tokenize("RAW"), restart=True)
    s.save("raw")
    note = notes.STYLES[style](s, 0, at)
    assert s.context == s.tokenize("RAW") + note.ids  # whatever it did meanwhile, only raw + note is left
    return s, s.decode(note.ids)


def test_styles_with_fixed_questions_cap_every_line():
    s, text = _write("questions", [(" R1 = 5\n", "break"), (" none\n", "break"), (" none\n", "break"), (" R2\n", "break")])
    assert [c["max_tokens"] for c in s.calls] == [notes.QUESTION_TOKENS] * 4
    assert all(q + " " in text for q in notes.QUESTIONS)


def test_note_temperature_reaches_every_line():
    replies = [(" R1 = 5\n", "break"), ("\n", "break"), (" a\n", "break"), (" b\n", "break")]
    for at, expected in ((None, 1.0), (notes.Cut("P", "RAW", temperature=0), 0)):
        s, _ = _write("scaffold", replies, at)
        assert {c["temperature"] for c in s.calls} == {expected}


def test_status_styles_say_what_is_checked_and_how_it_ends():
    replies = [(" R1 = 5 (once)\n", "break"), ("\n", "break"), (" to check R1.\n", "break")]
    _, text = _write("scaffold-status", replies)
    assert "R1 = 5 (once)" in text and "My next action is to check R1." in text and text.endswith(notes.STATUS_CLOSE)
    s, text = _write("sleep-status", [("R1 = 5 (checked)", "stop")], notes.Cut("TASK", "LOG"))
    assert text.endswith(notes.STATUS_CLOSE) and "(once)" in s.requests[-1]["messages"][0]["content"]


def test_final_scaffold_differs_only_in_its_last_words():
    replies = [(" R1 = 5\n", "break"), ("\n", "break"), (" a\n", "break"), (" b\n", "break")]
    _, plain = _write("scaffold", replies)
    _, final = _write("scaffold-final", replies)
    assert final == plain.removesuffix(notes.SCAFFOLD_CLOSE) + notes.FINAL_CLOSE


def test_method_note_keeps_how_the_work_is_done():
    replies = [(" ", "max"), ("halve if even, else add\n", "break"), (" ", "max"), ("R1: 5+6=11, odd, +2=13\n", "break"),
               (" R1 = 13\n", "break"), ("\n", "break"), (" ", "max"), ("R2\n", "break")]
    s, text = _write("scaffold-method", replies)
    order = [text.index(x) for x in ("halve if even", "5+6=11", "R1 = 13", "R2\n")]
    assert order == sorted(order) and [c["max_tokens"] for c in s.calls][:4] == [1, notes.METHOD_TOKENS] * 2
    # At temperature 0 the model left these fields empty: their first token may not end the line.
    newline = s.tokenize("\n")[0]
    assert [newline in c["ban_ids"] for c in s.calls] == [True, False, True, False, False, False, True, False]
    assert s.context == s.tokenize("RAW") + s.tokenize(text)


def test_styles_with_slots_never_exceed_four():
    s, text = _write("slots", [(" a", "max")] * 4)
    assert len(s.calls) == 4 and text.count("SLOT_") == 4
    assert all(c["max_tokens"] == notes.SLOT_TOKENS for c in s.calls)


def test_sponge_generates_nothing():
    s, text = _write("sponge", [])
    assert s.calls == [] and text == notes.SPONGE


def test_sleep_reads_the_thinking_as_a_text_of_somebody_else():
    s, text = _write("sleep", [("R1 = 5", "stop")], notes.Cut(prompt="TASK", raw="LOG"))
    assert "R1 = 5" in text and "LOG" not in text
    assert s.calls[0]["temperature"] == 0
    assert s.requests[-1]["reasoning_effort"] == "none"
    asked = s.requests[-1]["messages"][0]["content"]
    assert "TASK" in asked and "LOG" in asked


def test_sentences_cover_all_tokens_once():
    pieces = ["We", " add", " 1.", " Then", " R1", "=3.5", "\n\n", "end"]
    spans = variants.sentences(pieces)
    assert spans == [(0, 3), (3, 7), (7, 8)]  # a number's point does not end a sentence


def test_anchors_are_sentences_where_entropy_falls_within_the_budget():
    #                 0..2 flat low   | 3..6 high then low | 7..9 high, stays high
    entropy = np.array([0.1, 0.1, 0.1, 3.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0])
    spans = [(0, 3), (3, 7), (7, 11)]
    assert variants.anchors(entropy, spans, budget=4) == [(3, 7)]
    assert variants.anchors(entropy, spans, budget=8) == [(3, 7), (7, 11)]  # in text order
    assert variants.anchors(entropy, spans, budget=3) == [(0, 3)]  # what does not fit is passed over


def test_keep_only_drops_every_other_range():
    s = Scripted()
    s.feed(list(range(100, 110)), restart=True)
    variants.keep_only(s, first=2, count=6, spans=[(1, 2), (4, 6)])
    assert s.context == [100, 101, 103, 106, 107, 108, 109]


def test_pooling_averages_similar_rows_per_head_in_order():
    a, b = [1.0, 0.0], [0.0, 1.0]
    keys = np.array([[a, b], [a, a], [b, b], [b, a]])  # [rows, heads, head_dim]
    values = np.arange(16.0).reshape(4, 2, 2)
    k, v = variants.pool(keys, values, rows=2)
    np.testing.assert_allclose(k[:, 0], [a, b])  # head 0: rows 0,1 | 2,3
    np.testing.assert_allclose(v[:, 0], [values[:2, 0].mean(0), values[2:, 0].mean(0)])
    np.testing.assert_allclose(k[:, 1], [b, a])  # head 1: rows 0,2 | 1,3
    np.testing.assert_allclose(v[:, 1], [values[[0, 2], 1].mean(0), values[[1, 3], 1].mean(0)])


def test_weighted_pooling_equals_a_log_count_bias():
    rng = np.random.default_rng(3)
    keys, values = rng.normal(size=(12, 1, 4)), rng.normal(size=(12, 1, 4))
    few_k, few_v = variants.pool(keys, values, rows=3)
    all_k, all_v = variants.pool(keys, values, rows=3, weighted=True)
    assert all_k.shape == keys.shape
    sizes = np.array([(np.abs(all_k[:, 0] - c).max(1) < 1e-12).sum() for c in few_k[:, 0]])
    assert sizes.sum() == 12
    q = rng.normal(size=4)
    few, full = np.exp(few_k[:, 0] @ q + np.log(sizes)), np.exp(all_k[:, 0] @ q)
    np.testing.assert_allclose(few @ few_v[:, 0] / few.sum(), full @ all_v[:, 0] / full.sum())


def test_table_applies_patches():
    table = {}
    for line in ("+R1 = 5 (sure)", "+R2 = 7", "noise", "+R1 = 6", "-R2", "=next: R3"):
        variants.patch(table, line)
    assert variants.render(table) == "R1 = 6\nnext: R3\n"


def test_chain_contexts():
    """What is left of the thinking parts AAA, BB and the notes 1, 2."""
    fixed = iter("12")

    def note(session, seed, at=None):
        return notes.fed(session, next(fixed))

    for mode, left in (("append", "P12"), ("overwrite", "P2")):
        fixed = iter("12")
        s = Scripted()
        s.feed(s.tokenize("P"), restart=True)
        sizes = variants.chain(s, mode, 1, [s.tokenize("AAA"), s.tokenize("BB")], {"append": note, "overwrite": note})
        assert s.decode(s.context) == left and sizes == [1, 1]


def test_given_notes_are_fed_as_they_are():
    s = Scripted()
    s.feed(s.tokenize("RAW"), restart=True)
    note = notes.given("R1 = 5")(s, 0)
    assert "R1 = 5" in s.decode(note.ids) and s.decode(note.ids).endswith(notes.SCAFFOLD_CLOSE)
    assert ex.END_MESSAGE not in s.decode(note.ids)


def test_row_layout_matches_the_engine():
    """The byte layout is the engine's; wrong numbers would still reshape."""
    source = (Path(__file__).parents[1] / "core/models/inkling2.cpp").read_text(encoding="utf-8")
    assert int(re.search(r"kHeadDim = (\d+);", source)[1]) == variants.HEAD_DIM
    # Slots: the physical layers first, then the repeated passes of the loop.
    assert "s < c.layers ? s : c.loop_start + (s - c.layers) % core" in source
    layers, loop, passes = 24, range(6, 18), 3
    full = [n for n in [*range(layers), *[n for _ in range(passes - 1) for n in loop]] if n % 6 == 5]
    assert full == variants.SLOT_LAYERS and 2 * len(full) == variants.CACHES
    assert variants.SLOT_GROUPS["layer 11"] == [1, 4, 6] and variants.SLOT_GROUPS["pass 3"] == [6, 7]


def test_cases_note_shows_more_than_one_worked_piece():
    """One example showed one branch of the rule only (RESEARCH 43.7)."""
    replies = [(" ", "max"), ("halve if even, else add\n", "break"), (" R1: 13 odd\n", "break"), ("- R2: 8 even\n", "break"),
               (" R1 = 13\n", "break"), ("\n", "break"), (" ", "max"), ("R3\n", "break")]
    _, text = _write("scaffold-cases", replies)
    order = [text.index(x) for x in ("halve if even", notes.CASES, "13 odd", "8 even", "R1 = 13", "R3\n")]
    assert order == sorted(order) and text.endswith(notes.FINAL_CLOSE)
    assert notes.MAX_CASES == 2  # what two pieces cannot show is left to the written rule


def test_oracle_keeps_the_sentences_that_state_results():
    pieces = ["R1:", " 5+6=11", ".", " ", "Well", ".", " R1", " =", " 13", ".\n"]
    spans = [(0, 3), (3, 6), (6, 10)]
    judge = lambda text: ["R1"] if "R1 = 13" in text else []  # noqa: E731
    assert variants.stating(pieces, spans, judge, 100) == [(6, 10)]
    assert variants.stating(pieces, spans, judge, 3) == []
