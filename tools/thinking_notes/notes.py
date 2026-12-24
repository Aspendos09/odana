"""Ways to let the model write a note about its own thinking.

Each style is a function (session, seed, at) -> Note: called with the raw thinking
as the end of the context and the slot "raw" saved there; leaves the context
at raw + note. Styles:
  free      one cue, the model writes until a blank line (experiment.py's first
            note). Of 8 such notes 4 ended at a blank line after two fields and
            2 hit the token guard (2026-12-22), so it is only a baseline;
  scaffold  the runtime feeds the headers, the model fills lines. Limits are
            per line; it cannot think on inside the note, and the goal is left
            out because the task text stays in the context;
  the others are the ideas of docs/research/reasoning_context_ideas.md.

Leaves to others: what is dropped afterwards (experiment.enter_arm).

Extending: a new style is a function and an entry in STYLES.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from tools.thinking_notes import dialect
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
# 8 results (2026-12-22), and with 64 every fold of a 100-result run stopped at
# the 64th and the model never got past it (2026-12-23). What is worth a line is
# the model's decision; reaching the guard is reported in Note.cut.
MAX_FINDINGS = 256
FINDING_TOKENS, RULED_OUT_TOKENS, NEXT_TOKENS = 90, 120, 60  # limits per line


@dataclass
class Cut:
    """What a style may need to know beyond the context: the task's text and
    the raw thinking up to the cut; scratch: a file for one row of logits;
    temperature: of note lines written inside the thinking (sleep is always 0)."""

    prompt: str
    raw: str
    scratch: Path | None = None
    temperature: float = 1.0


@dataclass
class Note:
    """ids: every token of the note, cue and close included; cut: lines (or,
    for free, the note) that hit their limit; how: why this style (choose.py)."""

    ids: list[int]
    cut: int
    how: str = ""


def fed(session, text: str, cut: int = 0) -> Note:
    """Feeds a finished note text."""
    ids = session.tokenize(text)
    session.feed(ids)
    return Note(ids, cut)


def free(session, seed: int, at: Cut | None = None) -> Note:
    """The first experiment's note."""
    cue, close = session.tokenize(ex.NOTE_CUE), session.tokenize(ex.NOTE_CLOSE)
    session.feed(cue)
    note = session.generate(ex.NOTE_MAX, seed=seed, stop_ids=dialect.of(session).stops(session)[:1], break_after=ex.NOTE_MIN)
    session.feed(close)
    return Note(cue + note["ids"] + close, int(note["finish"] == "max"))


LINE_BREAKS = ("\n", "\n\n", " \n", "\n\n\n")  # tokens that would leave a line empty


def fields(session, seed: int, cue: str, parts: list[tuple], close: str = SCAFFOLD_CLOSE,
           at: Cut | None = None) -> Note:
    """Headers from here, lines from the model; then the kept text is fed again
    after the raw thinking, so discarded lines leave no trace in the KV.
    parts: (header, tokens per line, most lines); a header with several lines
    ends in "\\n-", and its list ends at the first line without a dash. A fourth
    element, True, forbids leaving a single line empty."""
    speech = dialect.of(session)
    ban = speech.stops(session)[:1] + speech.banned(session)
    temperature = at.temperature if at else 1.0
    cut = 0

    def line(limit: int, must: bool = False) -> str:
        nonlocal cut
        if must:
            breaks = [i for x in LINE_BREAKS for i in session.tokenize(x)[:1]]
            opening = session.generate(1, seed=seed, temperature=temperature, ban_ids=ban + breaks)["text"]
            return opening + line(limit)
        reply = session.generate(limit, seed=seed, temperature=temperature, break_after=1, break_on="\n", ban_ids=ban)
        text = reply["text"]
        if reply["finish"] == "break":
            return text.split("\n")[0] + "\n"
        cut += 1
        session.feed(session.tokenize(" …\n"))
        return text + " …\n"

    session.feed(session.tokenize(cue))
    text = cue
    for header, limit, most, *must in parts:
        session.feed(session.tokenize(header))
        text += header + line(limit, any(must))
        for i in range(1, most):
            item = line(limit)
            if not item.startswith("-"):
                break  # the model left the list
            text += item
        else:
            cut += most > 1
    session.restore("raw")
    return fed(session, text + close, cut)


def scaffold(session, seed: int, at: Cut | None = None, close: str = SCAFFOLD_CLOSE) -> Note:
    """Results, dead ends, what is left."""
    return fields(session, seed, SCAFFOLD_CUE,
                  [(FINDINGS, FINDING_TOKENS, MAX_FINDINGS), (RULED_OUT, RULED_OUT_TOKENS, 1), (NEXT, NEXT_TOKENS, 1)], close, at)


# The styles below are the ideas of docs/research/reasoning_context_ideas.md,
# with the limits written there (section numbers in the names' comments).
SHORT_CUE = "\n\nI stop to take notes. The thinking above will be gone, the task stays visible, and I continue from these lines alone.\n"
QUESTIONS = ("Confirmed facts?", "Dead end just ruled out & why?", "Biggest contradiction left?", "Exact next thing to check?")
QUESTION_TOKENS, WIDE_TOKENS = 25, 600  # 3.4 as written; the first answer without its limit
SLOTS, SLOT_TOKENS = 4, 35  # 4.1
SPONGE = (  # 2.2: read by the model, never written by it
    "\n\nKey findings, exact values, line numbers, confirmed results, rejected hypotheses, and the exact next step are stored "
    "here. Everything worked out so far, item by item, with its final value, is stored here.\n\n"
)
SLEEP = (  # 3.2: a fresh request about somebody's log
    "Below are a task and the working log of somebody who has not finished it. Write down for them what the log has "
    "already settled, as they will lose the log: every result with its exact name and value, then what was tried and led "
    "nowhere, then the next step. At most 5 lines; a line may hold many results. Do not continue the work.\n\n"
    "=== TASK\n{prompt}\n=== LOG\n{raw}\n=== END OF LOG"
)
SLEEP_TOKENS = 800  # a guard


def questions(session, seed: int, at: Cut | None = None) -> Note:
    """3.4: four direct questions, one short line each."""
    return fields(session, seed, SHORT_CUE, [(q, QUESTION_TOKENS, 1) for q in QUESTIONS], at=at)


def questions_wide(session, seed: int, at: Cut | None = None) -> Note:
    """3.4 with room for every fact on the first line."""
    limits = (WIDE_TOKENS, *[QUESTION_TOKENS] * 3)
    return fields(session, seed, SHORT_CUE, [(q, n, 1) for q, n in zip(QUESTIONS, limits)], at=at)


def slots(session, seed: int, at: Cut | None = None) -> Note:
    """4.1: four fixed slots; what does not fit must be merged or left out."""
    cue = SHORT_CUE + f"There are only {SLOTS} short lines. I merge related facts so that nothing I need is lost.\n"
    return fields(session, seed, cue, [(f"SLOT_{i + 1}:", SLOT_TOKENS, 1) for i in range(SLOTS)], at=at)


def surprise(session, seed: int, at: Cut | None = None) -> Note:
    """4.2: only what differed from the expectation."""
    cue = SHORT_CUE + "What came out as expected gets no line of its own.\n"
    parts = [("scanned:", QUESTION_TOKENS * 2, 1), ("Surprises, each as EXPECTED X -> SAW Y:\n-", FINDING_TOKENS, MAX_FINDINGS)]
    return fields(session, seed, cue, parts, at=at)


def backward(session, seed: int, at: Cut | None = None) -> Note:
    """4.3: from where the thinking stands back to what it needed."""
    header = "From the point I have reached, going BACKWARDS, only the steps that were necessary to get here (at most 3):\n-"
    return fields(session, seed, SHORT_CUE, [(header, FINDING_TOKENS, 3)], at=at)


def wager(session, seed: int, at: Cut | None = None) -> Note:
    """2.6: everything goes except one hypothesis to be refuted."""
    return fields(session, seed, "\n\n", [("My strongest current hypothesis H1:", SLOT_TOKENS, 1)],
                  "Now I try to REFUTE H1 or to find something more certain.\n\n", at)


def sponge(session, seed: int, at: Cut | None = None) -> Note:
    """2.2: a fixed text whose keys and values may soak up the raw thinking."""
    return fed(session, SPONGE)


def given(text: str, close: str = SCAFFOLD_CLOSE):
    """A style that feeds a note written elsewhere (another model or mode)."""
    return lambda session, seed, at=None: fed(session, SHORT_CUE + text.strip() + "\n" + close)


def scaffold_final(session, seed: int, at: Cut | None = None) -> Note:
    """scaffold whose last words keep the model from checking everything again."""
    return scaffold(session, seed, at, FINAL_CLOSE)


# Before the first fold 16 of 16 and 37 of 37 results were right; after it up to
# a third of the new ones were wrong, the same wrong values under every policy:
# the notes kept what was found, not how the model had read the rules.
METHOD = "How I do each piece of work, the exact rule as I have understood it:"
EXAMPLE = "One finished piece, every step written out, as the pattern to follow:"
METHOD_TOKENS = 150


def scaffold_method(session, seed: int, at: Cut | None = None) -> Note:
    """scaffold that first says how the work is done, with one worked example."""
    parts = [(METHOD, METHOD_TOKENS, 1, True), (EXAMPLE, METHOD_TOKENS, 1, True), (FINDINGS, FINDING_TOKENS, MAX_FINDINGS), (NEXT, NEXT_TOKENS, 1, True)]
    return fields(session, seed, SCAFFOLD_CUE, parts, FINAL_CLOSE, at)


# With one example the model lost the branch the example did not show: 35 of 35
# wrong values of a 100-result run (2026-12-23).
CASES = "Finished pieces, one or two that between them show every condition of the rule both true and false, every step written out:"
MAX_CASES = 2  # enough for a rule with one condition; more only lengthens every note


def scaffold_cases(session, seed: int, at: Cut | None = None) -> Note:
    """scaffold_method whose worked pieces cover every case of the rule."""
    parts = [(METHOD, METHOD_TOKENS, 1, True), (CASES + "\n-", METHOD_TOKENS, MAX_CASES), (FINDINGS, FINDING_TOKENS, MAX_FINDINGS), (NEXT, NEXT_TOKENS, 1, True)]
    return fields(session, seed, SCAFFOLD_CUE, parts, FINAL_CLOSE, at)


def scaffold_status(session, seed: int, at: Cut | None = None) -> Note:
    """scaffold that also says what is checked and what comes next."""
    parts = [(STATUS_FINDINGS, FINDING_TOKENS, MAX_FINDINGS), ("My next action is", NEXT_TOKENS, 1)]
    return fields(session, seed, SCAFFOLD_CUE, parts, STATUS_CLOSE, at)


SLEEP_HUNT = (  # 4.2 and NoGo's reasons, for tasks with one goal and many dead ends
    "Below are a task and the working log of somebody who has not finished it. Most of the log is dead ends. Write down for "
    "them what they must keep, as they will lose the log. Three fields, one short line per entry, exact names, line numbers "
    "and values; write none under an empty field. Do not continue the work.\n"
    "Anomalies (EXPECTED x -> SAW y, where):\nRejected (hypothesis | the reason it cannot be):\nNext step (one line):\n\n"
    "=== TASK\n{prompt}\n=== LOG\n{raw}\n=== END OF LOG"
)
# sleep-hunt forgot how far a long list had been read and started over; a note
# that lists what is fine grows with the list. One line keeps the place.
SLEEP_CURSOR = SLEEP_HUNT.replace("Three fields", "Four fields").replace("Anomalies (", (
    "Cursor: checked_up_to = X, next = Y (one line, the last entry looked at and the one to go on with; do not list what was fine):\nAnomalies ("))
SLEEP_DIFF = (  # 3.6 written asleep; the runtime keeps the table
    "Below are a task, a table of what is settled, and a new part of somebody's working log. Write only the changes the new "
    "part makes to the table, one per line and nothing else:\n"
    "+name = value (a new or corrected result, exact name and value)\n+rejected <hypothesis> = <reason>\n"
    "-name (an entry that turned out wrong)\n=next: <the next step>\nDo not continue the work.\n\n"
    "=== TASK\n{prompt}\n=== LOG\n{raw}\n=== END OF LOG"
)
JUDGE = (  # branches.py
    "Below are a task and the working logs of several people who worked on it separately; some did not finish. Check their "
    "findings against the task itself, keep every finding that holds even if only one of them has it, and drop what the "
    "task contradicts. Then write the final answer exactly in the form the task asks for, and nothing else.\n\n"
    "=== TASK\n{prompt}\n=== LOGS\n{raw}\n=== END OF LOGS"
)
# In whole runs (2026-12-22) a note that did not say what had been checked made
# the model check everything again after every fold and never finish; one that
# called everything settled made it check nothing and keep its slips.
SLEEP_STATUS = (
    "Below are a task and the working log of somebody who has not finished it. Write down for them what the log has worked "
    "out, as they will lose the log. Every result with its exact name and value, marked (once) if the log worked it out one "
    "time or (checked) if the log worked it out again with the same outcome; many results may share a line. If the log "
    "corrected a result, only the corrected value. Then what led nowhere and why, then the next step. Do not continue the "
    "work.\n\n=== TASK\n{prompt}\n=== LOG\n{raw}\n=== END OF LOG"
)
STATUS_FINDINGS = "Results so far, exact name and value, each marked (once) if I worked it out one time or (checked) if I worked it out again:\n-"
STATUS_CLOSE = (
    "End of notes. What is marked (checked) is final. I finish what is missing, then work out each result marked (once) one "
    "more time, and when none is left I give the final answer.\n\n"
)
# The status notes above did not finish either: the steps behind a result are
# gone, so checking it means working it out again, for all of them, every time.
FINAL_CLOSE = (
    "End of notes. The results above are settled: I worked them out with the steps in front of me, and I do not work them out "
    "again. I finish only what is missing, and then I give the final answer.\n\n"
)
SLEEP_METHOD = (  # sleep with what scaffold-method showed to be missing
    "Below are a task and the working log of somebody who has not finished it. Write down for them what they need to go on, as "
    "they will lose the log. Exact names and values. Do not continue the work.\n"
    "Rule: how each piece of work is done, every step and condition, as the log understood it.\n"
    "Example: one finished piece of the log with every step written out.\n"
    "Results: every result with its exact name and value; many may share a line.\n"
    "Dead ends: what was tried, and why it leads nowhere.\n"
    "Next step: one line.\n\n"
    "=== TASK\n{prompt}\n=== LOG\n{raw}\n=== END OF LOG"
)
SLEEP_DIFF_METHOD = SLEEP_DIFF.replace("-name (an entry", (
    "+how = <the exact rule by which each piece of work is done, one line> (only if the table has no how)\n"
    "+example = <one finished piece with every step, one line> (only if the table has no example)\n-name (an entry"))
SLEEP_SLOTS = (  # 4.1 with PBWM's gate; the runtime keeps the slots
    "Below are a task, a memory of exactly 4 slots, and a new part of somebody's working log. The log will be lost; only the "
    "slots stay. Decide for every slot and answer with 4 lines and nothing else, each one of:\n"
    "SLOT_n KEEP\nSLOT_n MERGE: <its text joined with what is new>\nSLOT_n OVERWRITE: <new text>\n"
    "At most 25 words per slot, exact names, line numbers and values. Findings and ruled out ideas matter, what is fine does "
    "not. Do not continue the work.\n\n=== TASK\n{prompt}\n=== LOG\n{raw}\n=== END OF LOG"
)
MERGE = (  # branches.midflight: a shared state, not an answer
    "Below are a task and the unfinished working logs of several people who started on it separately. One of them will go on "
    "alone and will see only what you write. Write at most 200 words, exact names, line numbers and values: every finding "
    "that holds, even if only one log has it; what was ruled out and why; where the logs contradict each other; the next "
    "step. Do not continue the work.\n\n=== TASK\n{prompt}\n=== LOGS\n{raw}\n=== END OF LOGS"
)
# audit-41's second note held all nine errors and "next none", and the model
# still started over: SCAFFOLD_CLOSE tells it to go on (2026-12-24).
DONE_CLOSE = "End of notes. Nothing is left to check, so I give the final answer now.\n\n"
# Words the reply starts with: left to itself the model wrote no cursor line in
# any bug hunt.
OPENINGS = {"sleep-done": "Cursor: checked_up_to ="}
NOTHING_LEFT = re.compile(r"\bnext\s*[:=]?\s*none\b", re.I)
CLOSES = {"sleep-status": STATUS_CLOSE, "sleep-method": FINAL_CLOSE}  # templates that do not end with SCAFFOLD_CLOSE
TEMPLATES = {"sleep-done": SLEEP_CURSOR, "sleep-status": SLEEP_STATUS, "sleep": SLEEP, "sleep-hunt": SLEEP_HUNT, "sleep-cursor": SLEEP_CURSOR, "sleep-diff": SLEEP_DIFF, "judge": JUDGE,
             "sleep-method": SLEEP_METHOD, "sleep-diff-method": SLEEP_DIFF_METHOD, "sleep-slots": SLEEP_SLOTS, "merge": MERGE}


def finished(style: str, text: str) -> bool:
    """Whether a note with a cursor line (OPENINGS) says that nothing is left."""
    return style in OPENINGS and bool(NOTHING_LEFT.search(text.split("\n")[0]))


def asleep(session, template: str, prompt: str, raw: str, limit: int = SLEEP_TOKENS) -> dict:
    """The same model, asked without thinking, reads a log (3.2). Leaves the
    session at slot "raw". {"text", "finish", "tokens", "peak" (its context)}"""
    content = TEMPLATES[template].format(prompt=prompt, raw=raw)
    speech = dialect.of(session)
    opening = OPENINGS.get(template, "")
    session.feed(session.tokenize(speech.plain(session, content) + opening), restart=True)
    reply = session.generate(limit, temperature=0, stop_ids=speech.stops(session), ban_ids=speech.banned(session))
    session.restore("raw")
    return {"text": opening + reply["text"], "finish": reply["finish"], "tokens": len(reply["ids"]), "peak": reply["position"]}


def _sleeper(template: str):
    """A style: the note is what the sleeping model writes."""

    def style(session, seed: int, at: Cut) -> Note:
        reply = asleep(session, template, at.prompt, at.raw)
        note = given(reply["text"], CLOSES.get(template, SCAFFOLD_CLOSE))(session, seed)
        note.cut = int(reply["finish"] == "max")
        return note

    return style


STYLES = {
    "free": free, "scaffold": scaffold, "questions": questions, "questions-wide": questions_wide, "slots": slots,
    "surprise": surprise, "backward": backward, "wager": wager, "sponge": sponge,
    "sleep": _sleeper("sleep"), "sleep-hunt": _sleeper("sleep-hunt"), "sleep-cursor": _sleeper("sleep-cursor"), "sleep-done": _sleeper("sleep-done"),
    "sleep-status": _sleeper("sleep-status"), "scaffold-status": scaffold_status, "scaffold-final": scaffold_final,
    "scaffold-method": scaffold_method, "scaffold-cases": scaffold_cases, "sleep-method": _sleeper("sleep-method"),
}
