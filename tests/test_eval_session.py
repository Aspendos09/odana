"""odana_eval --session and DropPositions equal the float64 Inkling oracle
(ARCHITECTURE 4.12).

What it checks, on the tiny model of tests/tiny_inkling.py:
  - feeding tokens, dropping a position range and feeding on gives the logits
    of an oracle whose full-attention layers forgot that range (moved
    positions, relative bias and tau included) and whose sliding layers kept
    their window, or (splice) forgot the range as well. Two batch sizes: the
    ring has window + batch rows, so ODANA_MAX_BATCH=4 makes it wrap and forces
    a real rotation;
  - a refused drop changes nothing;
  - save / restore brings back the exact state after a drop and more tokens;
  - generate is greedy at temperature 0 and stops at a stop id or max.

Where it runs: like tests/test_vk_inkling.py (real GPU by default, Lavapipe
with ODANA_TEST_DEVICE=lavapipe).

Extending: a model that gains Model::ShiftState needs its own oracle case.
"""

import os

import numpy as np
import pytest

from tests import inkling_reference as ref
from tests import tiny_inkling as m
from tests.test_vk_inkling import MIN_MARGIN, TOLERANCE, evaluator, model  # noqa: F401
from tools.thinking_notes.session import Session, SessionError

TOKENS = [int(t) for t in np.random.default_rng(7).integers(0, m.VOCAB_UNPADDED, 20)]
CUT = 13  # tokens fed before the drop: past the window, the extent and a 10-row ring
# The tail kept after the drop (2 tokens) is shorter than the window (6), so the
# next queries still look at what precedes it: that is where splice matters.
FIRST, COUNT = 6, 5


@pytest.fixture(params=[None, "4"], ids=["one-chunk", "chunks-of-4"])
def session(request, evaluator, model):  # noqa: F811
    command, convert, env = evaluator
    env = dict(env)
    if request.param is not None:
        env["ODANA_MAX_BATCH"] = request.param
        env["WSLENV"] = os.environ.get("WSLENV", "") + ":ODANA_MAX_BATCH"
    with Session([*command, convert(model.path), "--session", "--vulkan"], env=env, convert=convert) as s:
        yield s


def _feed_rows(session, tokens, tmp_path) -> np.ndarray:
    """Logits after each token, fed one at a time."""
    rows = []
    for token in tokens:
        session.feed([token])
        rows.append(session.logits(tmp_path / "row.bin"))
    return np.stack(rows)


def _error(got: np.ndarray, expected: np.ndarray) -> float:
    return float(np.abs(got - expected).max() / np.abs(expected).max())


@pytest.mark.parametrize("splice", [False, True], ids=["keep-window", "splice"])
def test_drop_matches_oracle(session, model, tmp_path, splice):  # noqa: F811
    session.feed(TOKENS[:FIRST])
    session.save("first")
    session.feed(TOKENS[FIRST:CUT])
    assert session.drop(FIRST, COUNT, "first" if splice else "") == CUT - COUNT
    got = _feed_rows(session, TOKENS[CUT:], tmp_path)

    oracle = ref.Oracle(model.weights)
    oracle.splice = splice
    expected = oracle.forward(TOKENS, drop=(CUT, FIRST, COUNT))[CUT:]
    assert oracle.selection_margin > MIN_MARGIN
    undropped = oracle.forward(TOKENS)[CUT:]
    assert _error(undropped, expected) > 100 * TOLERANCE, "the drop must matter for this test to mean anything"
    oracle.splice = not splice
    other = oracle.forward(TOKENS, drop=(CUT, FIRST, COUNT))[CUT:]
    assert _error(other, expected) > 100 * TOLERANCE, "keeping and splicing the window must differ here"
    assert _error(got, expected) < TOLERANCE


def test_refused_drop_changes_nothing(session, model, tmp_path):  # noqa: F811
    session.feed(TOKENS[:CUT])
    for first, count in [(-1, 2), (3, 0), (CUT - 2, 3)]:
        with pytest.raises(SessionError):
            session.drop(first, count)
    got = _feed_rows(session, TOKENS[CUT:], tmp_path)
    assert _error(got, ref.Oracle(model.weights).forward(TOKENS)[CUT:]) < TOLERANCE


def test_restore_after_drop_is_exact(session, tmp_path):
    session.feed(TOKENS[:CUT])
    session.save("cut")
    before = session.logits(tmp_path / "row.bin")
    first = _feed_rows(session, TOKENS[CUT:], tmp_path)
    session.restore("cut")
    session.drop(FIRST, COUNT)
    session.feed(TOKENS[CUT:])
    assert session.restore("cut") == CUT
    np.testing.assert_array_equal(session.logits(tmp_path / "row.bin"), before)
    np.testing.assert_array_equal(_feed_rows(session, TOKENS[CUT:], tmp_path), first)


@pytest.mark.parametrize("within", [4, len(TOKENS) - CUT, 4096], ids=["ring", "a-few", "copied"])
def test_rewind_brings_back_the_exact_state(session, tmp_path, within):
    """within: 4 fits behind the window of every ring here, 4096 of none (the
    session then keeps a copy). Marks nest."""
    after = TOKENS[CUT:][:within]
    session.feed(TOKENS[:CUT])
    before = session.logits(tmp_path / "row.bin")
    session.mark(within)
    first = _feed_rows(session, after, tmp_path)
    assert session.rewind() == CUT
    np.testing.assert_array_equal(session.logits(tmp_path / "row.bin"), before)
    session.mark(within)
    session.feed(after[:1])
    session.mark(within - 1)
    session.feed(after[1:3])
    assert session.rewind() == CUT + 1
    np.testing.assert_array_equal(_feed_rows(session, after[1:], tmp_path), first[1:])
    assert session.rewind() == CUT
    np.testing.assert_array_equal(_feed_rows(session, after, tmp_path), first)


@pytest.mark.parametrize("change", ["restart", "restore", "drop", "write_kv", "too far"])
def test_a_mark_ends_when_what_it_needs_is_gone(session, tmp_path, change):
    session.feed(TOKENS[:4])
    session.save("other")
    session.feed(TOKENS[4:CUT])
    session.save("full")
    session.mark(2)
    if change == "restart":
        session.feed(TOKENS[:2], restart=True)
    elif change == "drop":
        session.drop(FIRST, 2)
    elif change == "write_kv":
        session.read_kv(tmp_path / "kv.bin", 0, 2)
        session.write_kv(tmp_path / "kv.bin", 0, np.fromfile(tmp_path / "kv.bin", dtype=np.uint8))
    elif change == "restore":
        session.restore("other")
    else:
        session.feed(TOKENS[CUT : CUT + 3])
    with pytest.raises(SessionError, match="no mark"):
        session.rewind()
    assert session.restore("full") == CUT


def test_generate_is_greedy_and_stops(session, model):  # noqa: F811
    session.feed(TOKENS[:CUT])
    session.save("cut")
    reply = session.generate(max_tokens=4, temperature=0)
    ids = reply["ids"]
    assert reply["finish"] == "max" and len(ids) == 4
    expected = ref.Oracle(model.weights).forward(TOKENS[:CUT] + ids)[CUT - 1 : -1].argmax(axis=1)
    assert ids == list(expected)

    session.restore("cut")
    stopped = session.generate(max_tokens=4, temperature=0, stop_ids=[ids[2]])
    cut = ids.index(ids[2])  # the stop id may also occur earlier
    assert stopped["finish"] == "stop" and stopped["stop_id"] == ids[2]
    assert stopped["ids"] == ids[:cut] and stopped["position"] == CUT + cut


def test_banned_ids_are_never_chosen(session, tmp_path):
    session.feed(TOKENS[:CUT])
    session.save("cut")
    order = np.argsort(-session.logits(tmp_path / "row.bin"))
    best, second = int(order[0]), int(order[1])
    assert session.generate(max_tokens=1, temperature=0)["ids"] == [best]
    session.restore("cut")
    assert session.generate(max_tokens=1, temperature=0, ban_ids=[best])["ids"] == [second]
    session.restore("cut")
    sampled = {session.generate(max_tokens=1, seed=s, ban_ids=[best])["ids"][0] for s in range(8) if session.restore("cut")}
    assert best not in sampled
    session.restore("cut")  # the ban leaves the saved logits as they were
    assert session.generate(max_tokens=1, temperature=0)["ids"] == [best]


def test_a_penalty_is_taken_off_the_logits(session, tmp_path):
    session.feed(TOKENS[:CUT])
    session.save("cut")
    row = session.logits(tmp_path / "row.bin")
    best, second = (int(i) for i in np.argsort(-row)[:2])
    gap = float(row[best] - row[second])
    for penalty, chosen in ((gap / 2, best), (gap * 2, second)):
        session.restore("cut")
        assert session.generate(max_tokens=1, temperature=0, penalty=penalty, penalty_ids=[best])["ids"] == [chosen]
    session.restore("cut")
    with pytest.raises(SessionError):
        session.generate(max_tokens=1, penalty=1, penalty_ids=[-1])


def test_generate_breaks_on_the_given_text(session):
    session.feed(TOKENS[:CUT])
    session.save("cut")
    ids = session.generate(max_tokens=4, temperature=0)["ids"]
    text = session.decode([ids[1]])
    assert text
    session.restore("cut")
    reply = session.generate(max_tokens=4, temperature=0, break_after=2, break_on=text)
    assert (reply["finish"], reply["ids"]) == ("break", ids[:2])


def test_kv_rows_can_be_read_and_replaced(session, tmp_path):
    """Written rows are what the next token attends to; the original bytes
    bring back the exact logits; rows past the end are refused."""
    session.feed(TOKENS[:CUT])
    session.save("cut")
    rows = session.read_kv(tmp_path / "kv.bin", FIRST, COUNT)
    assert rows.size > 0 and rows.size % COUNT == 0
    session.feed([TOKENS[CUT]])
    expected = session.logits(tmp_path / "row.bin")

    session.restore("cut")
    session.write_kv(tmp_path / "kv.bin", FIRST, np.zeros_like(rows))
    assert not session.read_kv(tmp_path / "kv.bin", FIRST, COUNT).any()
    session.feed([TOKENS[CUT]])
    assert _error(session.logits(tmp_path / "row.bin"), expected) > 100 * TOLERANCE

    session.restore("cut")
    session.write_kv(tmp_path / "kv.bin", FIRST, rows)
    session.feed([TOKENS[CUT]])
    np.testing.assert_array_equal(session.logits(tmp_path / "row.bin"), expected)

    session.restore("cut")  # CUT rows again
    for first, count in [(-1, 2), (CUT - 1, 2), (0, 0)]:
        with pytest.raises(SessionError):
            session.read_kv(tmp_path / "kv.bin", first, count)
    with pytest.raises(SessionError):
        session.write_kv(tmp_path / "kv.bin", CUT, rows)


@pytest.mark.parametrize("mode", ["hidden", "logits"])
def test_loop_contrast_matches_oracle(session, model, tmp_path, mode):  # noqa: F811
    """Only single-token steps are contrasted; the prompt is read as always."""
    omega = 0.5
    session.contrast(mode, omega)
    session.feed(TOKENS[:CUT])
    session.save("cut")
    got = _feed_rows(session, TOKENS[CUT:], tmp_path)
    oracle = ref.Oracle(model.weights)
    expected = oracle.forward(TOKENS, contrast=(mode, omega, CUT))[CUT:]
    assert oracle.selection_margin > MIN_MARGIN
    plain = ref.Oracle(model.weights).forward(TOKENS)[CUT:]
    assert _error(plain, expected) > 100 * TOLERANCE, "the contrast must matter for this test to mean anything"
    assert _error(got, expected) < TOLERANCE

    # Greedy choices follow the contrasted row, and off is really off.
    session.restore("cut")
    session.feed(TOKENS[CUT : CUT + 1])
    row = session.logits(tmp_path / "row.bin")
    assert session.generate(max_tokens=1, temperature=0)["ids"] == [int(row.argmax())]
    session.contrast("off")
    session.restore("cut")
    assert _error(_feed_rows(session, TOKENS[CUT:], tmp_path), plain) < TOLERANCE


def test_sure_tokens_are_not_contrasted(session, model, tmp_path):  # noqa: F811
    """The gate splits the rows; those behind a contrasted one show that its
    second epilogue left no trace in the KV cache and the states."""
    omega = 0.5
    plain = ref.Oracle(model.weights).forward(TOKENS)[CUT:]
    leads = np.sort([ref.lead(row) for row in plain])
    middle = len(leads) // 2
    sure = float(leads[middle - 1 : middle + 1].mean())
    oracle = ref.Oracle(model.weights)
    expected = oracle.forward(TOKENS, contrast=("logits", omega, CUT, sure))[CUT:]
    assert oracle.selection_margin > MIN_MARGIN
    kept = [bool((a == b).all()) for a, b in zip(plain, expected)]
    assert any(kept) and not all(kept) and True in kept[kept.index(False) :], "a sure row must follow a contrasted one"
    session.contrast("logits", omega, sure)
    session.feed(TOKENS[:CUT])
    assert _error(_feed_rows(session, TOKENS[CUT:], tmp_path), expected) < TOLERANCE


def test_unknown_contrast_is_refused(session):
    for mode, omega, sure in [("sideways", 0.5, 1), ("logits", -1.0, 1), ("logits", 0.5, -0.1)]:
        with pytest.raises(SessionError):
            session.contrast(mode, omega, sure)
