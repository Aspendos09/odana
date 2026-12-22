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

from dataclasses import dataclass
from pathlib import Path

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
    note = session.generate(ex.NOTE_MAX, seed=seed, stop_ids=session.tokenize(ex.END_MESSAGE), break_after=ex.NOTE_MIN)
    session.feed(close)
    return Note(cue + note["ids"] + close, int(note["finish"] == "max"))


def fields(session, seed: int, cue: str, parts: list[tuple[str, int, int]], close: str = SCAFFOLD_CLOSE,
           at: Cut | None = None) -> Note:
    """Headers from here, lines from the model; then the kept text is fed again
    after the raw thinking, so discarded lines leave no trace in the KV.
    parts: (header, tokens per line, most lines); a header with several lines
    ends in "\\n-", and its list ends at the first line without a dash."""
    ban = session.tokenize(ex.END_MESSAGE) + session.tokenize(TOOL_CALL)
    temperature = at.temperature if at else 1.0
    cut = 0

    def line(limit: int) -> str:
        nonlocal cut
        reply = session.generate(limit, seed=seed, temperature=temperature, break_after=1, break_on="\n", ban_ids=ban)
        text = reply["text"]
        if reply["finish"] == "break":
            return text.split("\n")[0] + "\n"
        cut += 1
        session.feed(session.tokenize(" …\n"))
        return text + " …\n"

    session.feed(session.tokenize(cue))
    text = cue
    for header, limit, most in parts:
        session.feed(session.tokenize(header))
        text += header + line(limit)
        for i in range(1, most):
            item = line(limit)
            if not item.startswith("-"):
                break  # the model left the list
            text += item
        else:
            cut += most > 1
    session.restore("raw")
    return fed(session, text + close, cut)


def scaffold(session, seed: int, at: Cut | None = None) -> Note:
    """Results, dead ends, what is left."""
    return fields(session, seed, SCAFFOLD_CUE,
                  [(FINDINGS, FINDING_TOKENS, MAX_FINDINGS), (RULED_OUT, RULED_OUT_TOKENS, 1), (NEXT, NEXT_TOKENS, 1)], at=at)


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


def given(text: str):
    """A style that feeds a note written elsewhere (another model or mode)."""
    return lambda session, seed, at=None: fed(session, SHORT_CUE + text.strip() + "\n" + SCAFFOLD_CLOSE)


SLEEP_HUNT = (  # 4.2 and NoGo's reasons, for tasks with one goal and many dead ends
    "Below are a task and the working log of somebody who has not finished it. Most of the log is dead ends. Write down for "
    "them what they must keep, as they will lose the log. Three fields, one short line per entry, exact names, line numbers "
    "and values; write none under an empty field. Do not continue the work.\n"
    "Anomalies (EXPECTED x -> SAW y, where):\nRejected (hypothesis | the reason it cannot be):\nNext step (one line):\n\n"
    "=== TASK\n{prompt}\n=== LOG\n{raw}\n=== END OF LOG"
)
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
TEMPLATES = {"sleep": SLEEP, "sleep-hunt": SLEEP_HUNT, "sleep-diff": SLEEP_DIFF, "judge": JUDGE}


def asleep(session, template: str, prompt: str, raw: str, limit: int = SLEEP_TOKENS) -> dict:
    """The same model, asked without thinking, reads a log (3.2). Leaves the
    session at slot "raw". {"text", "finish", "tokens", "peak" (its context)}"""
    content = TEMPLATES[template].format(prompt=prompt, raw=raw)
    request = {"messages": [{"role": "user", "content": content}], "reasoning_effort": "none"}
    session.feed(session.tokenize(session.render(request) + "<|message_model|>" + ex.TEXT_OPEN), restart=True)
    stop = session.tokenize(ex.END_MESSAGE) + session.tokenize(ex.END_REPLY)
    reply = session.generate(limit, temperature=0, stop_ids=stop, ban_ids=session.tokenize(TOOL_CALL))
    session.restore("raw")
    return {"text": reply["text"], "finish": reply["finish"], "tokens": len(reply["ids"]), "peak": reply["position"]}


def _sleeper(template: str):
    """A style: the note is what the sleeping model writes."""

    def style(session, seed: int, at: Cut) -> Note:
        reply = asleep(session, template, at.prompt, at.raw)
        note = given(reply["text"])(session, seed)
        note.cut = int(reply["finish"] == "max")
        return note

    return style


STYLES = {
    "free": free, "scaffold": scaffold, "questions": questions, "questions-wide": questions_wide, "slots": slots,
    "surprise": surprise, "backward": backward, "wager": wager, "sponge": sponge,
    "sleep": _sleeper("sleep"), "sleep-hunt": _sleeper("sleep-hunt"),
}
