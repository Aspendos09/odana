"""Short trial answers while a model thinks: is the answer already there, and
may the thinking end? (ARCHITECTURE 4.12, "Kısa deneme cevabı")

DEER (2504.15895) scores the tokens of a trial answer. A free answer mixes them
with prose, whose wording is never sure, and an answer that derives first does
not even reach its result within the guard: 2026-12-24, reasoning_context_log 10.
So the runtime feeds the words that lead to the result (Task.probe: lead, end,
pattern; e.g. "\\boxed{", "}", digits) and only what follows is read.

  ask    one trial answer; the session is back where it was after it;
  Rule   ends the thinking when the last `same` trial answers agree, are real
         answers (the pattern) and are each at least `sure` on average.
As a program it replays recorded thinking of drive.py's rows (prefill is ~10
times faster than thinking again), asks every --every tokens at a paragraph end,
and says for each rule what closing there would have given. The recorded
thinking is the same up to that point, so nothing but the answer's wording is
left out.

Inputs: drive.py's task options, --rows (its results), --policy (which rows).
Output: one JSON line per run in --out; runs already there are only reported.
Leaves to others: whole runs under a rule (drive.py, probe:N).
Limits: a task needs a short form of its answer. A list answer has none, and
there being sure of what is written does not mean that the list is complete.

Extending: a task type gets a Task.probe where it is made (tasks.py, loader.py).
"""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.thinking_notes import dialect, tasks
from tools.thinking_notes import experiment as ex

# Fed inside the thinking, in the model's own voice, before the short answer:
# does it survive a doubt? (reasoning_context_log 10.4, idea 2)
DOUBT = "\n\nWait, {answer} may be wrong. Let me take the strongest objection to it seriously.\n\n"
# Said to a model whose short answer has settled, instead of closing (idea 4).
TELL = "\n\nI am sure enough now: {answer}. More thinking would only check it again, so I stop here and write the final answer.\n\n"
# Needs no short form of the answer, so it also fits lists (idea 1). Closed
# questions are read from one row of logits.
DONE = "\n\nHave I now finished everything the task asks for, with nothing left to check? Yes or no:"
YES, NO = (" Yes", " yes", "Yes", "yes"), (" No", " no", "No", "no")
# Opens the next thinking after fresh looks said no.
RULED_OUT = "I already checked {answers} separately and ruled it out, so I look for something else.\n\n"
LOOK_TOKENS = 3000  # thinking of a fresh look; the true ones of log 10.13 ended after 58 to 2807
SETTLED = 0.8  # below this an answer is not worth a doubt: no wrong one was above 0.87 (log 10.2)
MARK = 512  # tokens a question and its answer may take (Session.mark); Inkling's rings give this many for free
PROBE_TOKENS = 16  # guard: a line number or an integer takes 1 to 4
RULES = [(sure, same) for same in (1, 2, 3) for sure in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99)]  # what the report compares


@dataclass(frozen=True)
class Probe:
    """at: tokens thought so far; text: the answer without lead and end, ""
    if the end never came; sure: the probability of each of its tokens, the end
    included (it says that a number is complete)."""

    at: int
    text: str
    sure: list[float]

    @property
    def mean(self) -> float:
        return sum(self.sure) / len(self.sure) if self.sure else 0.0

    @property
    def answer_mean(self) -> float:
        """Mean probability of answer tokens without the closing delimiter
        (e.g. ':' or '}'), whose near-1.0 probability inflates `mean` on
        short single-token answers."""
        if self.text and len(self.sure) > 1:
            body = self.sure[:-1]
            return sum(body) / len(body)
        return self.mean


def closing(session, task: tasks.Task) -> str:
    """What ends the thinking and leads to the short answer."""
    return dialect.of(session).answer_open + task.probe[0]


def ask(session, scratch: Path, task: tasks.Task, at: int) -> Probe:
    """The short answer the model would give now, greedily."""
    session.mark(MARK)
    session.feed(session.tokenize(closing(session, task)))
    end, ids, sure, text = task.probe[1], [], [], ""
    while len(ids) < PROBE_TOKENS and end not in text:
        if hasattr(session, "topk_logits"):
            top = session.topk_logits(1)
            ids.append(int(top["ids"][0]))
            sure.append(float(top["probs"][0]))
        else:
            row = ex.log_softmax(session.logits(scratch)[None])[0]
            ids.append(int(row.argmax()))
            sure.append(float(np.exp(row[ids[-1]])))
        text = session.decode(ids)
        if end not in text and len(ids) < PROBE_TOKENS:
            session.feed(ids[-1:])
    session.rewind()
    return Probe(at, text.split(end)[0].strip() if end in text else "", sure)


def chance_of_yes(session, scratch: Path, question: str, yes: tuple[str, ...] = YES, no: tuple[str, ...] = NO) -> float:
    """P(yes) / (P(yes) + P(no)) of the next token after `question`; the session
    is back where it was after it."""
    session.mark(MARK)
    session.feed(session.tokenize(question))
    chance = _yes(session, scratch, yes, no)
    session.rewind()
    return chance


def _first_ids(session, words: tuple[str, ...]) -> set[int]:
    out = set()
    for w in words:
        toks = session.tokenize(w)
        if toks:
            out.add(toks[0])
    return out


def _yes_with_mass(session, scratch: Path, yes: tuple[str, ...] = YES, no: tuple[str, ...] = NO) -> tuple[float, float]:
    """(P(yes) / (P(yes) + P(no)), P(yes) + P(no)). Drops any token ID shared by
    both sides (e.g. a leading space when a tokenizer splits ' Yes' and ' No')
    and guards against zero probability mass."""
    yes_ids = _first_ids(session, yes)
    no_ids = _first_ids(session, no)
    shared = yes_ids & no_ids
    yes_ids -= shared
    no_ids -= shared
    if not yes_ids and not no_ids:
        return 0.0, 0.0
    if hasattr(session, "choice_probs"):
        asked = sorted(yes_ids | no_ids)
        got = dict(zip(asked, (float(p) for p in session.choice_probs(asked)["probs"])))
        told = float(sum(got.get(i, 0.0) for i in yes_ids))
        denied = float(sum(got.get(i, 0.0) for i in no_ids))
    else:
        row = np.exp(ex.log_softmax(session.logits(scratch)[None])[0])
        told = float(sum(row[i] for i in yes_ids))
        denied = float(sum(row[i] for i in no_ids))
    mass = told + denied
    if not np.isfinite(mass) or mass <= 0.0:
        return 0.0, 0.0
    return told / mass, mass


def _yes(session, scratch: Path, yes: tuple[str, ...] = YES, no: tuple[str, ...] = NO) -> float:
    return _yes_with_mass(session, scratch, yes, no)[0]


def chance_of_end(session, scratch: Path) -> float:
    """The probability that the model ends its thinking right here."""
    end_id = session.tokenize(dialect.of(session).end_thought)[0]
    if hasattr(session, "choice_probs"):
        return float(session.choice_probs([end_id])["probs"][0])
    row = ex.log_softmax(session.logits(scratch)[None])[0]
    return float(np.exp(row[end_id]))


def challenge(session, scratch: Path, task: tasks.Task, probe: Probe, think_tokens: int = 0) -> Probe:
    """The short answer again after a doubt about `probe`'s. think_tokens > 0
    lets the model actually reason through the objection before answering."""
    session.mark(MARK + think_tokens)
    session.feed(session.tokenize(DOUBT.format(answer=probe.text)))
    if think_tokens > 0:
        speech = dialect.of(session)
        session.generate(think_tokens, temperature=0, stop_ids=speech.stops(session), ban_ids=speech.banned(session))
    again = ask(session, scratch, task, probe.at)
    session.rewind()
    return again


def fresh_look(session, scratch: Path, question: str) -> tuple[float, int]:
    """P(yes) of a question of Task.look, thought about briefly in a context of
    its own, and the tokens that took. 0 when that thinking did not end by
    itself (on `end_thought`, not `end_reply`): on lines held out, yes alone let
    4 of 8 wrong claims pass, yes from a thinking that ended none, and 9 of 10
    true ones (log 10.15). What a long thinking has written makes every
    question inside it agree (log 10.5, 10.9), so this one does not see it.
    The session is back where it was and the temporary KV slot is freed."""
    if not question:
        return 0.0, 0
    speech = dialect.of(session)
    stops = speech.stops(session)
    end_thought = stops[0]
    session.save("look")
    try:
        session.feed(session.tokenize(speech.thinking(session, question)), restart=True)
        reply = session.generate(LOOK_TOKENS, temperature=0, stop_ids=stops, ban_ids=speech.banned(session))
        chance = 0.0
        if reply["finish"] == "stop" and reply["stop_id"] == end_thought:
            session.feed(session.tokenize(speech.answer_open))
            chance = _yes(session, scratch)
        return chance, len(reply["ids"])
    finally:
        session.restore("look")
        if hasattr(session, "forget"):
            session.forget("look")


@dataclass(frozen=True)
class Rule:
    sure: float
    same: int

    def ends(self, history: list[Probe], task: tasks.Task) -> bool:
        last = history[-self.same :]
        return (len(last) == self.same and len({p.text for p in last}) == 1 and bool(re.fullmatch(task.probe[2], last[-1].text))
                and min(p.answer_mean for p in last) >= self.sure)


@dataclass(frozen=True)
class Run:
    """One recorded run. right: per probe; solved: without any closing;
    tokens: the whole run."""

    probes: list[Probe]
    right: list[bool]
    solved: bool
    tokens: int


def judge(runs: list[Run], rule: Rule, task: tasks.Task) -> dict[str, int]:
    """Sums over runs: right with the rule and without it, won and lost against
    without, runs closed, and tokens thought with it, of all."""
    out = dict.fromkeys(("right", "without", "won", "lost", "closed", "tokens", "of"), 0)
    for run in runs:
        at = next((i for i in range(len(run.probes)) if rule.ends(run.probes[: i + 1], task)), None)
        good = run.solved if at is None else run.right[at]
        for key, value in (("right", good), ("without", run.solved), ("won", good and not run.solved), ("lost", run.solved and not good),
                           ("closed", at is not None), ("tokens", run.tokens if at is None else run.probes[at].at), ("of", run.tokens)):
            out[key] += int(value)
    return out


def look_closer(session, scratch: Path, task: tasks.Task, at: int, probe: Probe | None) -> dict:
    """The questions still being tried out, at one place. end: chance_of_end; done: chance_of_yes of
    DONE; none: of "nothing to report" against the lead; doubt: text and mean
    of the answer after a challenge. For a task without a short answer: solved,
    the items right in a whole answer given now."""
    out = {"at": at, "end": round(chance_of_end(session, scratch), 6), "done": round(chance_of_yes(session, scratch, DONE), 4)}
    speech = dialect.of(session)
    if probe is None:
        session.mark(MARK + task.answer_max)
        session.feed(session.tokenize(speech.answer_open))
        text = session.generate(task.answer_max, temperature=0, stop_ids=speech.stops(session), ban_ids=speech.banned(session))["text"]
        session.rewind()
        return out | {"solved": len(tasks.right(task.judge(text))), "text": text}
    if task.empty:
        out["none"] = round(chance_of_yes(session, scratch, speech.answer_open, (task.empty,), (task.probe[0].strip(),)), 4)
    out["doubt"] = None
    if probe.text and probe.mean > SETTLED:
        again = challenge(session, scratch, task, probe)
        out["doubt"] = [again.text, round(again.mean, 4)]
    return out


def replay(session, scratch: Path, task: tasks.Task, thinking: str, every: int, effort: str = "high", more: list | None = None) -> list[Probe]:
    """Feeds recorded thinking and asks before it, then at the first paragraph
    end after every `every` tokens. The first answer (at 0) is a control, not a
    place to stop: what the prompt alone already gives. more: filled with
    look_closer at the same places; a task without a short answer has only
    those."""
    session.feed(session.tokenize(dialect.of(session).thinking(session, task.prompt, effort)), restart=True)
    out, at, asked = [], 0, 0

    def look() -> None:
        if task.probe:
            out.append(ask(session, scratch, task, at))
        if more is not None:
            more.append(look_closer(session, scratch, task, at, out[-1] if task.probe else None))

    look()
    waiting: list[int] = []
    for paragraph in re.findall(r".*?\n\n+|.+\Z", thinking, re.S):
        ids = session.tokenize(paragraph)
        waiting += ids
        at += len(ids)
        if at - asked >= every and paragraph.endswith("\n\n"):
            session.feed(waiting)
            waiting, asked = [], at
            look()
    return out


def report(rows: list[dict], known: dict[str, tasks.Task]) -> str:
    """Per kind of task (full Task.probe tuple): every rule of RULES."""
    lines = []
    for key in sorted({known[r["task"]].probe for r in rows}):
        own = [r for r in rows if known[r["task"]].probe == key]
        lead = key[0]
        runs, early = [], []
        for r in own:
            asked = [(Probe(*p), ok) for p, ok in zip(r["probes"], r["right"])]
            early += [(p, ok) for p, ok in asked if p.at == 0]
            asked = [(p, ok) for p, ok in asked if p.at > 0]
            runs.append(Run([p for p, _ in asked], [ok for _, ok in asked], bool(r["solved"]), r["tokens"]))
        lines.append(f"{lead!r}, {len(runs)} runs; without thinking right {sum(ok for _, ok in early)} of {len(early)},"
                     f" sure (0.9) and right {sum(ok and p.mean >= 0.9 for p, ok in early)}, sure and wrong {sum(not ok and p.mean >= 0.9 for p, ok in early)}")
        for sure, same in RULES:
            s = judge(runs, Rule(sure, same), known[own[0]["task"]])
            lines.append(f"  sure {sure:4.2f} same {same}: right {s['right']:3d} (without {s['without']}), won {s['won']} lost {s['lost']},"
                         f" closed {s['closed']}, tokens {s['tokens'] / max(s['of'], 1):4.0%}")
    return "\n".join(lines)


def main() -> None:
    from tools.thinking_notes import drive  # it uses this module

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    drive.add_task_arguments(ap)
    ap.add_argument("--rows", type=Path, nargs="+", required=True)
    ap.add_argument("--policy", default="full")
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--more", action="store_true", help="also ask the questions of look_closer; takes tasks without a short answer too")
    args = ap.parse_args()
    known = {t.name: t for t in drive.chosen_tasks(args) if t.probe or args.more}
    rows = drive.read_rows(args.out)
    done = {(r["task"], r["policy"], r["seed"]) for r in rows}
    recorded = [r for path in args.rows for r in drive.read_rows(path) if r["policy"] == args.policy and r["task"] in known]
    todo = [r for r in recorded if (r["task"], r["policy"], r["seed"]) not in done]
    if todo:
        with ex.open_session(args.eval, args.model, args.context) as session:
            end = dialect.of(session).end_thought
            for r in todo:
                task = known[r["task"]]
                more = [] if args.more else None
                found = replay(session, args.eval.parent / "probe.bin", task, "".join(r["parts"]).split(end)[0], args.every, args.effort, more)
                lead, stop, _ = task.probe or ("", "", "")
                row = {k: r[k] for k in ("task", "policy", "seed", "solved", "finish", "tokens", "seconds")}
                row |= {"every": args.every, "probes": [[p.at, p.text, [round(x, 4) for x in p.sure]] for p in found],
                        "right": [bool(p.text) and bool(tasks.right(task.judge(lead + p.text + stop))) for p in found]}
                if more is not None:
                    row["more"] = more
                drive.append_row(args.out, row)
                rows.append(row)
                print(f"  {r['task']} s{r['seed']} {r['finish']} solved {bool(r['solved'])}: "
                      + " ".join(f"{p.text or '-'}{'+' if ok else ''}/{p.mean:.2f}" for p, ok in zip(found, row["right"])), flush=True)
    print(report([r for r in rows if r["task"] in known and known[r["task"]].probe], known))


if __name__ == "__main__":
    main()
