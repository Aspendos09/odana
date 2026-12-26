"""Whole runs: the model thinks a task through to its own answer while its
thinking is folded as a server would do it (ARCHITECTURE 4.12, "Tam devam
sınavı"). replay.py asks whether a note holds what was known; this asks
whether the model still gets to the right answer, and at what cost.

For each task and policy:
  full      no folding: the reference;
  others    STYLE:MODE:ARM, folded after --chunk tokens at a paragraph end and
            whenever the engine's loop detector fires (then always spliced).
            STYLE: a template of notes.TEMPLATES (the model reads the part
            asleep) or a style of notes.py; MODE: append, overwrite, table or
            archiveK or pbwm (Folder); ARM: keep-kv or splice
            (experiment.py), or tonic: splice, and a loop is cut back to where
            it began, named in the note, and left with a few warmer tokens;
            tailN: keep-kv, and the newest N raw tokens stay until the next
            fold; allergy: tonic with a fading penalty on the loop's tokens
            instead of the warmth; refeed: back to where the part began and the
            note's text fed again, which every model can do (nothing is shifted);
  pause:N   nothing is dropped, only a sentence to take stock is added;
  check:N   a trial answer every N tokens ends the thinking once it is sure;
  probe:N:SURE:SAME  the short answer is asked for every N tokens; the last SAME
            being equal and each SURE ends the thinking (probes.py); also behind
            a folding policy: STYLE:MODE:ARM:CHUNK+probe:N:SURE:SAME;
  probe:N:SURE:SAME:AFTER  and thinking that has not settled AFTER tokens (or
            loops) is thrown away: the prompt is thought through again with
            another seed, as long as the limit leaves room for AFTER more;
  turns:N:SURE:SAME:TURN  thinking that has not settled is kept instead, and
            TURNS thoughts (seeds) go on by turns of TURN tokens until one settles;
  look:N:SURE:SAME:AFTER  as probe:...:AFTER, but a settled answer must also
            pass a fresh look (probes.fresh_look); one that does not is ruled out
            and the thinking starts again. No answer passed: Task.empty;
  tell:N:SURE:SAME  as probe, but the first time the model is only told what
            it already answers (probes.TELL) and may end by itself or object;
  pressure:N:SLOPE  after N tokens the marker that ends the thinking gets SLOPE
            logits more per 1000 tokens: the model still chooses where to end;
  close:N   the thinking is closed after N tokens and the answer asked for.
The style sleep-done ends the thinking when its note says that nothing is left.
A task's library and archived notes are fed into the thinking when a name comes
up (recall.py), unless --no-recall.

An answer the runtime asked for ends as "answer" after Task.answer_max tokens.
A run that takes longer than --seconds ends as "time"; an engine that stops
answering is killed, the run is written as "hang" and the next one gets a new
engine, so one question never blocks a night's queue.

Inputs: generated tasks by name, public questions (--bench), planted bugs (--key, --tasks), HumanEval+
(--humaneval). Output: one JSON line per task, policy and seed; lines already
in --out are skipped.
Figures: items solved in the visible answer, why the run ended, tokens (thought
and asleep), seconds, longest context, folds, loops, results worked out again
although a note already held them.
Leaves to others: note texts (notes.py), judges (tasks.py).

Extending: a new way of accumulating notes is a branch in Folder.fold.
"""

import argparse
import json
import re
import subprocess
import time
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from tools.thinking_notes import experiment as ex
from tools.thinking_notes import dialect, notes, probes, tasks, variants
from tools.thinking_notes.recall import Recall
from tools.thinking_notes.session import SessionError

HEADER_TOKENS = 2  # Inkling: <|message_model|> and the content type
STEP = 8  # tokens between two looks for names to recall
MAX_LOOPS = 3  # folds caused by a loop before the run counts as looping
CARRIED = "NOTES KEPT SO FAR (they will be gone too: repeat in your lines everything in them that still holds)\n{notes}\nNEW PART OF THE LOG\n{raw}"
KEPT = "NOTES ALREADY KEPT (they stay: do not repeat them)\n{notes}\nNEW PART OF THE LOG\n{raw}"
TONIC_TOKENS, TONIC_TEMPERATURE = 128, 1.05  # after a loop (reasoning_context_experiments.md, E2)
LOOPED = "My last line of thought went round in circles and is ruled out: {last}\nI try something else.\n\n"
LOOPED_TOKENS = 60  # of the repeated text, enough to recognise it
GATE = re.compile(r"SLOT_(\d+)\W+(KEEP|MERGE|OVERWRITE)\b[^\w\n]*(.*)")
SLOT_NOTE = "\n\nMy memory, {count} short lines:\n{slots}I go on from here.\n\n"
PENALTIES = (8.0, 6.0, 4.0, 2.0)  # logits off the loop's tokens, each for a quarter of TONIC_TOKENS (2.5)
PENALTY_IDS = 30  # of the loop's first tokens
PAUSE = "\n\nI stop for a moment and take stock of what I know and what is still missing. I go on only with what is missing.\n\n"
SURE = 0.95  # DEER (2504.15895): mean of the best token's probability over a trial answer
TRIAL_TOKENS = 80
PRESSURE_STEP = 250  # tokens between two rises of the pressure to end
PRESSURE_MAX = 20.0  # logits: the marker's probability at a paragraph end was about 1e-6, 14 logits below even (log 10.8)
TURNS = 3  # thoughts going on by turns: as many seeds as the offline calculation had (log 10.4, idea 6)
TABLE = "TABLE SO FAR\n{notes}\nNEW PART OF THE LOG\n{raw}"


@dataclass(frozen=True)
class Policy:
    """How thinking is folded; chunk: tokens before a fold; every: tokens
    before a short trial answer (0: none), whose history `rule` judges."""

    style: str
    mode: str
    arm: str
    chunk: int
    every: int = 0
    rule: probes.Rule | None = None
    tells: bool = False  # the rule first tells, then closes
    after: int = 0  # tokens an attempt may think without settling (0: no limit)
    looks: bool = False  # a settled answer needs a fresh look
    slope: float = 0  # pressure: logits per 1000 tokens
    keeps: bool = False  # such an attempt waits for its next turn instead of being thrown away

    @property
    def name(self) -> str:
        if self.style == "pressure":
            return f"pressure:{self.after}:{self.slope:g}"
        folding = f"{self.style}:{self.mode}:{self.arm}:{self.chunk}" if self.folds else f"{self.style}:{self.chunk}"
        probing = f"{'tell' if self.tells else 'look' if self.looks else 'turns' if self.keeps else 'probe'}:{self.every}:{self.rule.sure:g}:{self.rule.same}" + f":{self.after}" * bool(self.after) if self.every else ""
        return probing if self.style == "probe" else folding + f"+{probing}" * bool(probing)

    @property
    def folds(self) -> bool:
        """False for the policies without notes: close, pause, check and probe."""
        return bool(self.mode)

    @property
    def rewinds(self) -> bool:
        return self.arm in ("tonic", "allergy")

    @property
    def tail(self) -> int:
        """Raw tokens that outlive a fold."""
        return int(self.arm.removeprefix("tail")) if self.arm.startswith("tail") else 0


def loop_start(ids: list[int]) -> tuple[int, int]:
    """Length of ids up to and with the first copy of what the end repeats at
    least three times, and that copy's length; (len(ids), 0) if nothing does."""
    best = len(ids), 0
    for period in range(1, len(ids) // 3 + 1):
        first = len(ids) - period
        while first > 0 and ids[first - 1] == ids[first - 1 + period]:
            first -= 1
        if len(ids) - first >= 3 * period:
            best = min(best, (first + period, period))
    return best


@dataclass
class Folder:
    """Replaces parts of the thinking by notes. The context is always `head`
    prompt tokens, then `held` tokens of notes, then the present part.
    Modes: append keeps every note; overwrite writes one note from the old one
    and the part; table lets the model write changes only; archiveK keeps the
    last K notes and moves older ones to `recall`; pbwm keeps notes.SLOTS short
    slots and the model says for each: keep, merge or overwrite."""

    session: object
    head: int
    prompt: str
    policy: Policy
    held: int = 0
    asleep_tokens: int = 0
    asleep_peak: int = 0
    written: list[str] = field(default_factory=list)
    table: dict[str, str] = field(default_factory=dict)  # results, or the slots of pbwm
    recall: Recall = field(default_factory=Recall)
    sizes: list[int] = field(default_factory=list)  # tokens of the notes still in the context
    tail: tuple[int, int] = (0, 0)  # the raw tokens kept by the last fold: offset behind the prompt, count
    circle: list[int] = field(default_factory=list)  # what the last loop repeated
    done: bool = False  # the last note says that nothing is left (notes.finished)

    def __post_init__(self) -> None:
        self.session.save("start")
        self.session.save("part")  # where the present part begins

    def _asleep(self, template: str, raw: str) -> str:
        reply = notes.asleep(self.session, template, self.prompt, raw)
        self.asleep_tokens += reply["tokens"]
        self.asleep_peak = max(self.asleep_peak, reply["peak"])
        return reply["text"]

    def _slots(self) -> str:
        return "".join(f"SLOT_{i}: {self.table.get(f'SLOT_{i}', '(empty)')}\n" for i in range(1, notes.SLOTS + 1))

    def _write(self, raw: str) -> notes.Note:
        """The note about the present part, fed behind it."""
        session, mode = self.session, self.policy.mode
        if mode == "pbwm":
            for number, gate, new in GATE.findall(self._asleep("sleep-slots", TABLE.format(notes=self._slots(), raw=raw))):
                if gate != "KEEP" and 1 <= int(number) <= notes.SLOTS:
                    self.table[f"SLOT_{number}"] = session.decode(session.tokenize(new.strip())[: notes.SLOT_TOKENS])
            return notes.fed(session, SLOT_NOTE.format(count=notes.SLOTS, slots=self._slots()))
        if mode == "table":
            method = self.policy.style == "sleep-method"
            text = self._asleep("sleep-diff-method" if method else "sleep-diff", TABLE.format(notes=variants.render(self.table), raw=raw))
            for line in text.split("\n"):
                variants.patch(self.table, line.strip())
            return notes.fed(session, variants.TABLE_NOTE.format(table=variants.render(self.table)) + notes.FINAL_CLOSE * method)
        if self.policy.style not in notes.TEMPLATES:
            return notes.STYLES[self.policy.style](session, len(self.written), notes.Cut(self.prompt, raw, temperature=0))
        if self.written:
            past = self.written[-1] if mode == "overwrite" else "\n".join(self.written)
            raw = (CARRIED if mode == "overwrite" else KEPT).format(notes=past, raw=raw)
        text = self._asleep(self.policy.style, raw)
        self.written.append(text)
        self.done = notes.finished(self.policy.style, text)
        close = notes.DONE_CLOSE if self.done else notes.CLOSES.get(self.policy.style, notes.SCAFFOLD_CLOSE)
        return notes.given(text, close)(session, 0)

    def fold(self, part: list[int], looped: bool = False) -> int:
        """Folds the present part (the last len(part) tokens of the context);
        returns the size of the note. looped: the part ends in a loop."""
        session, tonic = self.session, self.policy.rewinds
        circle = part[-LOOPED_TOKENS:]
        if looped and tonic:
            sound, period = loop_start(part)
            if period:
                session.drop(self.head + self.held + sound, len(part) - sound)
                part = part[:sound]
                circle = part[-min(period, LOOPED_TOKENS) :]
        self.circle = circle
        session.save("raw")
        note = self._write(session.decode(part))
        if looped and tonic:
            note.ids += notes.fed(session, LOOPED.format(last=session.decode(circle).strip())).ids
        if self.policy.mode in ("table", "pbwm") or self.policy.style not in notes.TEMPLATES:
            self.written.append(session.decode(note.ids))
        if self.policy.arm == "refeed":
            grows = self.policy.mode == "append"
            session.restore("part" if grows else "start")
            session.feed(note.ids)
            self.held = self.held * grows + len(note.ids)
            self.recall.forget()
            session.save("part")
            return len(note.ids)
        splice = looped or self.policy.arm == "splice" or tonic
        if self.policy.mode == "append" or self.policy.mode.startswith("archive"):
            tail = 0 if looped else min(self.policy.tail, len(part))
            session.drop(self.head + self.held, len(part) - tail, "part" if splice else "")
            old_at, old = self.tail
            if old:
                session.drop(self.head + old_at, old)
                self.held -= old
            self.tail = self.held, tail
            self.held += tail + len(note.ids)
            self.sizes.append(len(note.ids))
            if self.policy.mode != "append" and len(self.sizes) > int(self.policy.mode.removeprefix("archive")):
                self.recall.add_note(self.written[len(self.written) - len(self.sizes)])
                session.drop(self.head, self.sizes[0])
                self.held -= self.sizes.pop(0)
        else:
            session.drop(self.head, self.held + len(part), "start" if splice else "")
            self.held = len(note.ids)
        self.recall.forget()
        session.save("part")
        return len(note.ids)


def trial(session, scratch: Path, ask: str, stop: list[int]) -> tuple[float, str]:
    """The answer the model would give now, greedily, and how sure it is: the
    mean probability of its tokens. The session is back where it was after."""
    session.save("check")
    session.feed(session.tokenize(ask))
    sure, ids = [], []
    while len(ids) < TRIAL_TOKENS:
        row = ex.log_softmax(session.logits(scratch)[None])[0]
        best = int(row.argmax())
        sure.append(float(np.exp(row[best])))
        if best in stop:
            break
        session.feed([best])
        ids.append(best)
    text = session.decode(ids)
    session.restore("check")
    return sum(sure) / len(sure), text


def solve(session, task: tasks.Task, policy: Policy | None, limit: int, effort: str = "high", seed: int = 0, temperature: float = 1.0,
          recall: bool = True, step: int = STEP,
          shared: dict | None = None, first: int = 0, opening: str = "", seconds: float = float("inf"), scratch: Path | None = None) -> dict:
    """One run to the end of the reply or `limit` generated tokens. shared: a
    dict kept by the caller for one task and seed: the first part of the
    thinking is the same for every policy, so it is generated once (slot
    "shared") and charged to each. first: where a run without folding pauses
    once, to have that part in common with policies of this chunk. opening: text
    the thinking starts from; it is never folded and not counted as tokens.
    scratch: a file for one row of logits (check, probe)."""
    if policy and policy.every and not task.probe:
        raise ValueError(f"{task.name} has no short answer to probe for")
    if policy and policy.looks and not task.look:
        raise ValueError(f"{task.name} says nothing to look at")
    speech = dialect.of(session)
    end_thought, end_reply = speech.stops(session)
    ban = speech.banned(session)
    head = session.tokenize(speech.thinking(session, task.prompt, effort)) + session.tokenize(opening)
    start = time.monotonic()
    session.feed(head, restart=True)
    folder = Folder(session, len(head), task.prompt, policy) if policy else None
    # What the prompt already shows needs no recall.
    library = Recall({k: v for k, v in task.library.items() if v[1] not in task.prompt})
    sources = [r for r in (library, folder and folder.recall) if r] if recall else []
    part, parts, sizes = [], [], []
    checks = []  # (tokens so far, how sure, the trial answer)
    short: list[probes.Probe] = []
    told: list[int] = []  # what "tell" fed
    since = 0  # tokens thought since the last short answer
    restarts = begun = 0  # begun: the total at which the present attempt, or its turn, began
    looks: list[tuple[int, str, float]] = []  # tokens so far, a settled answer, P(yes) of the fresh look at it
    now, waiting = 0, {}  # turns: the present attempt, and the short answers of those that wait
    said, recalled, recalled_tokens = "", 0, 0  # said: the part without what was fed into it
    total = loops = turn = hot = 0  # hot: tokens still to be drawn warmer
    peak, answer, thinking, finish = len(head), "", True, ""
    guard = limit  # where an answer that close() asked for ends at the latest: some go on thinking in it

    def close(short_form: bool = False) -> None:
        """Ends the thinking; short_form: with the words that lead to the result."""
        nonlocal thinking, answer, guard
        ids = session.tokenize(probes.closing(session, task) if short_form else speech.answer_open)
        session.feed(ids)
        part.extend(ids)
        thinking = False
        answer = task.probe[0] if short_form else ""
        guard = total + task.answer_max

    def again(looped: bool = False) -> bool:
        """Leaves the present thinking for another attempt: the next one that
        waits, or a new one. False if there is no room for that."""
        nonlocal restarts, begun, said, now
        if not policy.after or not policy.keeps and limit - total < policy.after:
            return False
        parts.append(session.decode(part))
        part.clear()
        if policy.keeps and not looped:
            session.save(f"turn{now}")
            waiting[now] = list(short)
            now = (now + 1) % TURNS
        short.clear()
        library.forget()
        said, begun = "", total
        if now in waiting:
            session.restore(f"turn{now}")
            short.extend(waiting.pop(now))
        else:
            lead, end, _ = task.probe
            out = [f"{lead}{text}{end}".rstrip(":") for _, text, yes in looks if yes < 0.5]
            session.feed(head + (session.tokenize(probes.RULED_OUT.format(answers=", ".join(out))) if out else []), restart=True)
            restarts += 1
        return True

    def passes(text: str) -> bool:
        """Whether a settled answer survives a fresh look; each is looked at once."""
        if text not in [seen for _, seen, _ in looks]:
            yes, tokens = probes.fresh_look(session, scratch, task.look(text))
            looks.append((total, text, round(yes, 4)))
            folder.asleep_tokens += tokens
        return next(yes for _, seen, yes in looks if seen == text) >= 0.5

    def probe() -> None:
        nonlocal since
        since = 0
        short.append(probes.ask(session, scratch, task, total))
        checks.append((total, round(short[-1].mean, 4), short[-1].text))
        folder.asleep_tokens += len(short[-1].sure)
        if policy.rule.ends(short, task):
            if policy.looks and not passes(short[-1].text):
                again()
            elif policy.tells and not told:
                lead, end, _ = task.probe
                told.extend(session.tokenize(probes.TELL.format(answer=f"{lead}{short[-1].text}{end}".rstrip(":"))))
                session.feed(told)
                part.extend(told)
                short.clear()
            else:
                close(short_form=True)
        elif total - begun >= policy.after:
            again()

    def fold(looped: bool = False) -> None:
        nonlocal said, hot
        if policy.style == "probe" and looped:
            if not again(looped=True):
                close(short_form=True)
            return
        if policy.style == "check":
            sure, text = trial(session, scratch, speech.answer_open, [end_thought, end_reply])
            checks.append((total, round(sure, 4), text))
            folder.asleep_tokens += len(session.tokenize(text))
        if policy.style == "close" or policy.style == "check" and (looped or checks[-1][1] >= SURE):
            close()
            return
        if not policy.folds:
            parts.append(session.decode(part))
            part.clear()
            if policy.style == "pause":
                ids = session.tokenize(PAUSE)
                session.feed(ids)
                sizes.append(len(ids))
            return
        hot = TONIC_TOKENS if looped and policy.rewinds else 0
        parts.append(session.decode(part))
        sizes.append(folder.fold(part, looped))
        part.clear()
        library.forget()
        said = ""
        if folder.done:
            close()

    while not finish:
        folding = folder is not None and thinking
        room = min(limit, guard) - total
        if room <= 0:
            finish = "max" if total >= limit else "answer"
            break
        if time.monotonic() - start > seconds:
            finish = "time"
            break
        looking = thinking and any(r.entries for r in sources)
        chunk = policy.chunk if folding else first if turn == 0 else 0
        left = chunk - len(part)  # tokens to the next fold or probe
        if folding and policy.every:
            left = min(left, policy.every - since)
        most = min(room, max(1, left + ex.CHUNK_SLACK)) if chunk else room
        drawn: dict = {"temperature": temperature}
        if hot and policy.arm == "allergy":
            stage = TONIC_TOKENS // len(PENALTIES)
            used = TONIC_TOKENS - hot
            most = min(most, stage - used % stage)
            drawn |= {"penalty": PENALTIES[used // stage], "penalty_ids": sorted(set(folder.circle[:PENALTY_IDS]))}
        elif folding and policy.style == "pressure" and total > policy.after:
            drawn |= {"penalty": -min(PRESSURE_MAX, policy.slope * (total - policy.after) / 1000), "penalty_ids": [end_thought]}
        elif hot:
            most = min(most, hot)
            drawn = {"temperature": TONIC_TEMPERATURE}
        asked = {"max_tokens": min(most, step) if looking else most, "break_after": max(1, left) if chunk else 0}
        if turn == 0 and shared and shared["asked"] == asked and shared.get("drawn") == drawn:
            session.restore("shared")
            reply = shared["reply"]
            start -= shared["seconds"]
        else:
            began = time.monotonic()
            reply = session.generate(**asked, **drawn, seed=seed * 1000 + turn, stop_ids=[end_thought, end_reply], ban_ids=ban)
            if turn == 0 and shared is not None and not looking:
                shared |= {"asked": asked, "drawn": dict(drawn), "reply": reply, "seconds": time.monotonic() - began}
                session.save("shared")
        turn += 1
        hot = max(0, hot - len(reply["ids"]))
        total += len(reply["ids"])
        since += len(reply["ids"])
        left -= len(reply["ids"])
        part += reply["ids"]
        peak = max(peak, reply["position"])
        if thinking:
            said += reply["text"]
        else:
            answer += reply["text"]
        if reply["finish"] == "stop" and reply["stop_id"] == end_thought:
            session.feed([end_thought])
            if not speech.headed:
                part.append(end_thought)
                total += 1
                thinking = False
                continue
            header = session.generate(HEADER_TOKENS, temperature=temperature, seed=seed, stop_ids=[end_reply], ban_ids=ban)
            part += [end_thought, *header["ids"]]
            total += 1 + len(header["ids"])
            thinking = "content_thinking" in header["text"]
            if header["finish"] == "stop":
                finish = "stop"
        elif reply["finish"] == "stop":
            finish = "stop"
        elif reply["finish"] == "loop":
            loops += 1
            restarts_on_loop = policy is not None and policy.style == "probe" and bool(policy.after)
            if not folding or policy.style == "pressure" or (loops > MAX_LOOPS and not restarts_on_loop):
                finish = "loop"
            else:
                fold(looped=True)
        elif reply["finish"] == "context":
            finish = "context"
        elif folding and total < limit and (reply["finish"] == "break" or left <= -ex.CHUNK_SLACK):
            if policy.every and since >= policy.every:
                probe()
            if thinking and len(part) >= policy.chunk:
                fold()
        elif looking and (block := "".join(r.refs(said[-4 * step - 200 :]) for r in sources)):
            ids = session.tokenize(block)
            if reply["position"] + len(ids) >= session.info["max_context"]:
                finish = "context"
                break
            session.feed(ids)
            part += ids
            recalled += 1
            recalled_tokens += len(ids)
            peak = max(peak, reply["position"] + len(ids))
    if policy and policy.looks and thinking and finish == "max":
        answer = task.empty
    took = time.monotonic() - start
    parts.append(session.decode(part))
    row = {"task": task.name, "policy": policy.name if policy else "full", "seed": seed, "solved": task.judge(answer), "total": task.total,
           "finish": finish, "tokens": total, "seconds": round(took, 1), "peak": peak, "folds": len(sizes), "loops": loops,
           "sizes": sizes, "answer": answer, "parts": parts, "notes": folder.written if folder else [], "recalled": recalled, "recalled_tokens": recalled_tokens}
    if folder:
        row |= {"asleep_tokens": folder.asleep_tokens, "asleep_peak": folder.asleep_peak, "again": worked_again(parts, folder.written)}
    if checks:
        row["checks"] = checks
    if policy and policy.after and policy.every:
        row["restarts"] = restarts
    if looks:
        row["looks"] = looks
    return row


def worked_again(parts: list[str], written: list[str]) -> list[str]:
    """Labelled results (R5, E12, ...) that a note held and a later part worked
    out once more: three or more "=" behind the label before the next one."""
    out = []
    for i, part in enumerate(parts[1:], 1):
        held = set(re.findall(r"\b([A-Z]\d+)\s*[=:]\s*-?\d", "\n".join(written[:i])))
        for m in re.finditer(r"\b([A-Z]\d+)\b((?:(?!\b[A-Z]\d+\b).)*)", part, re.S):
            if m[1] in held and m[2].count("=") >= 3:
                out.append(m[1])
    return sorted(set(out), key=lambda x: (x[0], int(x[1:])))


class Engine:
    """A session that is replaced when it dies. open: () -> session."""

    def __init__(self, open_new):
        self.open, self.session = open_new, open_new()

    def solve(self, task: tasks.Task, policy: Policy | None, name: str, seed: int, shared: dict | None = None, **options) -> dict:
        """solve() as a row called `name`; a dead session gives the row "hang"."""
        began = time.monotonic()
        try:
            return solve(self.session, task, policy, seed=seed, shared=shared, **options) | {"policy": name}
        except SessionError as error:
            print(f"  {task.name} {name}: {error}; new session", flush=True)
            self.close()
            self.session = self.open()
            if shared is not None:
                shared.clear()  # its slot died with the session
            return {"task": task.name, "policy": name, "seed": seed, "solved": [], "total": task.total, "finish": "hang", "tokens": 0,
                    "seconds": round(time.monotonic() - began, 1), "peak": 0, "folds": 0, "loops": 0, "sizes": [], "answer": "", "parts": [],
                    "notes": [], "error": str(error)}

    def close(self) -> None:
        if close := getattr(self.session, "close", None):
            close()


def end_leftovers(evaluator: Path) -> None:
    """Killing a Windows program from WSL ends only its relay; this ends the
    program itself, so that its GPU memory is free. Matches the full path."""
    if evaluator.suffix == ".exe":
        path = ex.windows_path(evaluator)
        subprocess.run(["powershell.exe", "-NoProfile", "-Command", f"Get-Process | Where-Object Path -eq '{path}' | Stop-Process -Force"], check=False)


def table(rows: list[dict]) -> str:
    """Per kind of task and policy: means over the runs."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((re.split(r"[-/]", r["task"])[0], r["policy"]), []).append(r)
    lines = []
    for (kind, policy), own in sorted(groups.items()):
        def mean(key: str) -> float:
            return sum(r.get(key, 0) for r in own) / len(own)

        solved = sum(len(tasks.right(r["solved"])) for r in own)
        lines.append(f"{kind:12s} {policy:36s} solved {solved:4d}/{sum(r['total'] for r in own):4d}  ended {sum(r['finish'] == 'stop' for r in own)}/{len(own)}"
                     f"  tokens {mean('tokens'):6.0f}  asleep {mean('asleep_tokens'):5.0f}  s {mean('seconds'):5.0f}  peak {mean('peak'):6.0f}"
                     f"  folds {mean('folds'):4.1f}  loops {mean('loops'):3.1f}  again {sum(len(r.get('again', [])) for r in own)}")
    return "\n".join(lines)


def parse_policy(text: str) -> Policy | None:
    """"full", close:TOKENS, pause:TOKENS, check:TOKENS, pressure:TOKENS:SLOPE, probe:TOKENS:SURE:SAME[:AFTER],
    turns:TOKENS:SURE:SAME:TURN, look:TOKENS:SURE:SAME:AFTER, tell:TOKENS:SURE:SAME or
    STYLE:MODE:ARM:CHUNK, this one also with "+probe:..." behind it."""
    if text == "full":
        return None
    if plain := re.fullmatch(r"(close|pause|check):(\d+)", text):
        return Policy(plain[1], "", "", int(plain[2]))
    if pressed := re.fullmatch(r"pressure:([1-9]\d*):(\d+(?:\.\d+)?)", text):
        return Policy("pressure", "", "", PRESSURE_STEP, after=int(pressed[1]), slope=float(pressed[2]))
    text, _, probing = text.partition("+") if not text.startswith(("probe:", "tell:", "turns:", "look:")) else ("", "", text)
    if probing:
        if not (asked := re.fullmatch(r"(?:probe|tell|turns|look):([1-9]\d*):([01](?:\.0+)?|0\.\d+):([1-9])(?::([1-9]\d*))?", probing)):
            raise argparse.ArgumentTypeError(f"{probing}: want probe:TOKENS:SURE:SAME[:AFTER], turns:TOKENS:SURE:SAME:TURN or tell:TOKENS:SURE:SAME")
        if asked[4] and (text or probing.startswith("tell")):
            raise argparse.ArgumentTypeError(f"{probing}: only a plain probe can start again")
        if probing.startswith(("turns", "look")) and not asked[4]:
            raise argparse.ArgumentTypeError(f"{probing}: after how many tokens does another thinking begin?")
        every, rule = int(asked[1]), probes.Rule(float(asked[2]), int(asked[3]))
        folding = parse_policy(text) if text else Policy("probe", "", "", every)
        return replace(folding, every=every, rule=rule, tells=probing.startswith("tell"), after=int(asked[4] or 0), keeps=probing.startswith("turns"), looks=probing.startswith("look"))
    style, mode, arm, chunk = text.split(":")
    if arm.startswith("tail") and mode != "append":
        raise argparse.ArgumentTypeError(f"{text}: a tail needs the mode append")
    if arm == "refeed" and mode.startswith("archive"):
        raise argparse.ArgumentTypeError(f"{text}: an archive drops old notes, refeed cannot")
    if (style not in notes.TEMPLATES and style not in notes.STYLES) or not re.fullmatch(r"append|overwrite|table|pbwm|archive[1-9]", mode) or not re.fullmatch(r"keep-kv|splice|refeed|tonic|allergy|tail[1-9]\d*", arm):
        raise argparse.ArgumentTypeError(f"unknown policy {text}")
    return Policy(style, mode, arm, int(chunk))


def parse_contrast(text: str) -> tuple[str, float, float]:
    """"hidden:OMEGA" or "logits:OMEGA[:SURE]", LoopCD for a model with a loop
    (Session.contrast)."""
    number = r"(\d+(?:\.\d+)?)"
    if not (found := re.fullmatch(rf"hidden:{number}|logits:{number}(?::{number})?", text)):
        raise argparse.ArgumentTypeError(f"{text}: want hidden:OMEGA or logits:OMEGA[:SURE]")
    return text.split(":")[0], float(found[1] or found[2]), float(found[3] or 1)


def row_name(policy: Policy | None, bare: bool, contrast: tuple[str, float, float] | None) -> str:
    """The policy as rows call it: options that change a run are part of it."""
    return (policy.name if policy else "full") + "-bare" * bare + (f"+{contrast[0]}-{contrast[1]:g}" + f"-{contrast[2]:g}" * (contrast[2] != 1) if contrast else "")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def append_row(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")


def add_task_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--generate", nargs="*", default=[], help="generated tasks by name, e.g. registers-41")
    ap.add_argument("--tasks", type=Path, help="directory of the files with planted bugs")
    ap.add_argument("--key", type=Path)
    ap.add_argument("--files", nargs="*", help="only these files of the key")
    ap.add_argument("--refs", action="store_true", help='planted bugs: definitions of the other files are fed when named; task names end in "+refs"')
    ap.add_argument("--humaneval", nargs="*", default=[], help='task numbers, or "all"')
    ap.add_argument("--bench", nargs="*", default=[], help="NAME, NAME:COUNT or NAME:FROM-TO of benchmarks/data, e.g. aime24:15 or aime24:15-30")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=12000, help="generated tokens; a guard, reaching it is reported")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--context", type=int, default=32768)


def chosen_tasks(args) -> list[tasks.Task]:
    todo = [tasks.make(name) for name in args.generate]
    for name in args.bench:
        from tools.thinking_notes.benchmarks import loader  # only needed here

        name, _, count = name.partition(":")
        if "-" in count:
            since, _, until = count.partition("-")
            since_s, until_s = since or "0", until or "0"
        else:
            since_s, until_s = "0", count or "0"
        load = {"aime24": loader.load_aime, "aime25": loader.load_aime, "math500": loader.load_math, "mmlu_pro_stem": loader.load_mcq}[name]
        prefix = {} if name == "math500" else {"prefix": name}
        todo += load(loader.DEFAULT_DATA_DIR / f"{name}.jsonl", limit=int(until_s), **prefix)[int(since_s) :]
    if args.key:
        bugs = json.loads(args.key.read_text(encoding="utf-8"))
        if unknown := set(args.files or ()) - {b["file"] for b in bugs}:
            raise SystemExit(f"not in {args.key}: {', '.join(sorted(unknown))}")
        found = [tasks.planted_bug(b, ex.numbered(args.tasks / b["file"])) for b in bugs if not args.files or b["file"] in args.files]
        if getattr(args, "refs", False):
            found = [replace(t, name=t.name + "+refs", library=tasks.project_library(args.tasks, t.name)) for t in found]
        todo += found
    if args.humaneval:
        todo += tasks.humaneval(None if args.humaneval == ["all"] else [int(n) for n in args.humaneval])
    return todo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_task_arguments(ap)
    ap.add_argument("--policies", nargs="+", type=parse_policy, required=True, help="full and / or STYLE:MODE:ARM:CHUNK")
    ap.add_argument("--no-recall", action="store_true", help='nothing is fed into the thinking; policy names end in "-bare"')
    ap.add_argument("--contrast", type=parse_contrast, metavar="MODE:OMEGA[:SURE]", help='LoopCD in every generated token; policy names end in "+MODE-OMEGA"')
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--seconds", type=float, default=1200, help="wall time of one run, and of one reply of the engine")
    ap.add_argument("--enough", type=int, nargs=2, metavar=("RUNS", "TOKENS"), help="stop once RUNS runs of TOKENS or more tokens are there")
    args = ap.parse_args()
    first = next((p.chunk for p in args.policies if p), 0)

    rows = read_rows(args.out)
    done = {(r["task"], r["policy"], r["seed"]) for r in rows}

    def fresh():
        end_leftovers(args.eval)
        session = ex.open_session(args.eval, args.model, args.context, patience=args.seconds)
        if args.contrast:
            session.contrast(*args.contrast)
        return session

    with closing(Engine(fresh)) as engine:
        for seed in args.seeds:
            for task in chosen_tasks(args):
                if args.enough and sum(r["tokens"] >= args.enough[1] for r in rows) >= args.enough[0]:
                    break
                shared: dict = {}
                for policy in args.policies:
                    name = row_name(policy, args.no_recall, args.contrast)
                    if (task.name, name, seed) in done:
                        continue
                    row = engine.solve(task, policy, name, seed, shared, limit=args.limit, effort=args.effort,
                                       temperature=args.temperature, recall=not args.no_recall, first=first, seconds=args.seconds,
                                       scratch=args.eval.parent / "check.bin")
                    append_row(args.out, row)
                    rows.append(row)
                    print(f"  {row['task']} {row['policy']} solved {len(tasks.right(row['solved']))}/{row['total']} {row['finish']} tokens {row['tokens']}"
                          f" s {row['seconds']} peak {row['peak']} folds {row['folds']} loops {row['loops']}", flush=True)
    print(table(rows))


if __name__ == "__main__":
    main()
