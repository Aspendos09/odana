"""Ways to let the model write a note about its own thinking.

Each style is a function (session, seed) -> Note: called with the raw thinking
as the end of the context and the slot "raw" saved there; leaves the context
at raw + note. Styles:
  free      one cue, the model writes until a blank line (experiment.py's first
            note). Of 8 such notes 4 ended at a blank line after two fields and
            2 hit the token guard (2026-12-22), so it is only a baseline;
  scaffold  the runtime feeds the headers, the model fills lines. Limits are
            per line; it cannot think on inside the note, and the goal is left
            out because the task text stays in the context.

Leaves to others: what is dropped afterwards (experiment.enter_arm).

Extending: a new style is a function and an entry in STYLES.
"""

from dataclasses import dataclass

from tools.thinking_notes import experiment as ex

TOOL_CALL = "<|content_invoke_tool_json|>"  # never valid here: no tools are offered

SCAFFOLD_CUE = (
    "\n\nI stop to take notes. The thinking above will be gone, the task stays visible, and I continue from these lines "
    "alone. Only what I would have to work out again; never list what is fine under results. One short line each.\n"
)
FINDINGS = "Results so far, most certain first (exact name or place, value, reason):\n-"
RULED_OUT = "Tried or checked, leads nowhere (names only, one line):"
NEXT = "Still to do (names only, one line):"
SCAFFOLD_CLOSE = "End of notes. I go on from here.\n\n"
# A guard, not a target: with 8 lines the note of a 16-result task kept exactly
# 8 results (2026-12-22). What is worth a line is the model's decision.
MAX_FINDINGS = 64
FINDING_TOKENS, RULED_OUT_TOKENS, NEXT_TOKENS = 90, 120, 60  # limits per line


@dataclass
class Note:
    """ids: every token of the note, cue and close included; cut: lines (or,
    for free, the note) that hit their limit."""

    ids: list[int]
    cut: int


def fed(session, text: str, cut: int = 0) -> Note:
    """Feeds a finished note text."""
    ids = session.tokenize(text)
    session.feed(ids)
    return Note(ids, cut)


def free(session, seed: int) -> Note:
    """The first experiment's note."""
    cue, close = session.tokenize(ex.NOTE_CUE), session.tokenize(ex.NOTE_CLOSE)
    session.feed(cue)
    note = session.generate(ex.NOTE_MAX, seed=seed, stop_ids=session.tokenize(ex.END_MESSAGE), break_after=ex.NOTE_MIN)
    session.feed(close)
    return Note(cue + note["ids"] + close, int(note["finish"] == "max"))


def scaffold(session, seed: int) -> Note:
    """Headers from here, lines from the model; then the kept text is fed again
    after the raw thinking, so discarded lines leave no trace in the KV."""
    ban = session.tokenize(ex.END_MESSAGE) + session.tokenize(TOOL_CALL)
    cut = 0

    def line(limit: int) -> str:
        nonlocal cut
        reply = session.generate(limit, seed=seed, break_after=1, break_on="\n", ban_ids=ban)
        text = reply["text"]
        if reply["finish"] == "break":
            return text.split("\n")[0] + "\n"
        cut += 1
        session.feed(session.tokenize(" …\n"))
        return text + " …\n"

    text = SCAFFOLD_CUE + FINDINGS
    session.feed(session.tokenize(text))
    for i in range(MAX_FINDINGS):
        item = line(FINDING_TOKENS)
        if i > 0 and not item.startswith("-"):
            break  # the model left the list
        text += item
    else:
        cut += 1
    for header, limit in ((RULED_OUT, RULED_OUT_TOKENS), (NEXT, NEXT_TOKENS)):
        session.feed(session.tokenize(header))
        text += header + line(limit)
    session.restore("raw")
    return fed(session, text + SCAFFOLD_CLOSE, cut)


STYLES = {"free": free, "scaffold": scaffold}
