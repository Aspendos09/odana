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
            archiveK (Folder); ARM: keep-kv or splice (experiment.py).
A task's library and archived notes are fed into the thinking when a name comes
up (recall.py), unless --no-recall.

Inputs: generated tasks by name, planted bugs (--key, --tasks), HumanEval+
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
import time
from dataclasses import dataclass, field
from pathlib import Path

from tools.thinking_notes import experiment as ex
from tools.thinking_notes import notes, tasks, variants
from tools.thinking_notes.recall import Recall

HEADER_TOKENS = 2  # Inkling: <|message_model|> and the content type
STEP = 8  # tokens between two looks for names to recall
MAX_LOOPS = 3  # folds caused by a loop before the run counts as looping
CARRIED = "NOTES KEPT SO FAR (they will be gone too: repeat in your lines everything in them that still holds)\n{notes}\nNEW PART OF THE LOG\n{raw}"
KEPT = "NOTES ALREADY KEPT (they stay: do not repeat them)\n{notes}\nNEW PART OF THE LOG\n{raw}"
TABLE = "TABLE SO FAR\n{notes}\nNEW PART OF THE LOG\n{raw}"


@dataclass(frozen=True)
class Policy:
    """How thinking is folded; chunk: tokens before a fold."""

    style: str
    mode: str
    arm: str
    chunk: int

    @property
    def name(self) -> str:
        return f"{self.style}:{self.mode}:{self.arm}:{self.chunk}"


@dataclass
class Folder:
    """Replaces parts of the thinking by notes. The context is always `head`
    prompt tokens, then `held` tokens of notes, then the present part.
    Modes: append keeps every note; overwrite writes one note from the old one
    and the part; table lets the model write changes only; archiveK keeps the
    last K notes and moves older ones to `recall`."""

    session: object
    head: int
    prompt: str
    policy: Policy
    held: int = 0
    asleep_tokens: int = 0
    asleep_peak: int = 0
    written: list[str] = field(default_factory=list)
    table: dict[str, str] = field(default_factory=dict)
    recall: Recall = field(default_factory=Recall)
    sizes: list[int] = field(default_factory=list)  # tokens of the notes still in the context

    def __post_init__(self) -> None:
        self.session.save("start")
        self.session.save("part")  # where the present part begins

    def _asleep(self, template: str, raw: str) -> str:
        reply = notes.asleep(self.session, template, self.prompt, raw)
        self.asleep_tokens += reply["tokens"]
        self.asleep_peak = max(self.asleep_peak, reply["peak"])
        return reply["text"]

    def _write(self, raw: str) -> notes.Note:
        """The note about the present part, fed behind it."""
        session, mode = self.session, self.policy.mode
        if mode == "table":
            text = self._asleep("sleep-diff", TABLE.format(notes=variants.render(self.table), raw=raw))
            for line in text.split("\n"):
                variants.patch(self.table, line.strip())
            return notes.fed(session, variants.TABLE_NOTE.format(table=variants.render(self.table)))
        if self.policy.style not in notes.TEMPLATES:
            return notes.STYLES[self.policy.style](session, len(self.written), notes.Cut(self.prompt, raw, temperature=0))
        if self.written:
            past = self.written[-1] if mode == "overwrite" else "\n".join(self.written)
            raw = (CARRIED if mode == "overwrite" else KEPT).format(notes=past, raw=raw)
        text = self._asleep(self.policy.style, raw)
        self.written.append(text)
        return notes.given(text)(session, 0)

    def fold(self, part: list[int], splice: bool = False) -> int:
        """Folds the present part (the last len(part) tokens of the context);
        returns the size of the note."""
        session = self.session
        session.save("raw")
        note = self._write(session.decode(part))
        if self.policy.mode == "table" or self.policy.style not in notes.TEMPLATES:
            self.written.append(session.decode(note.ids))
        splice = splice or self.policy.arm == "splice"
        if self.policy.mode == "append" or self.policy.mode.startswith("archive"):
            session.drop(self.head + self.held, len(part), "part" if splice else "")
            self.held += len(note.ids)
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


def solve(session, task: tasks.Task, policy: Policy | None, limit: int, effort: str = "high", seed: int = 0, temperature: float = 1.0,
          recall: bool = True, step: int = STEP) -> dict:
    """One run to the end of the reply or `limit` generated tokens."""
    end_message, end_reply = session.tokenize(ex.END_MESSAGE)[0], session.tokenize(ex.END_REPLY)[0]
    ban = session.tokenize(notes.TOOL_CALL)
    request = {"messages": [{"role": "user", "content": task.prompt}], "reasoning_effort": effort}
    head = session.tokenize(session.render(request) + ex.THINK_OPEN)
    start = time.monotonic()
    session.feed(head, restart=True)
    folder = Folder(session, len(head), task.prompt, policy) if policy else None
    # What the prompt already shows needs no recall.
    library = Recall({k: v for k, v in task.library.items() if v[1] not in task.prompt})
    sources = [r for r in (library, folder and folder.recall) if r] if recall else []
    part, parts, sizes = [], [], []
    said, recalled, recalled_tokens = "", 0, 0  # said: the part without what was fed into it
    total = loops = turn = 0
    peak, answer, thinking, finish = len(head), "", True, ""

    def fold(splice: bool = False) -> None:
        nonlocal said
        parts.append(session.decode(part))
        sizes.append(folder.fold(part, splice))
        part.clear()
        library.forget()
        said = ""

    while not finish:
        folding = folder is not None and thinking
        room = limit - total
        if room <= 0:
            finish = "max"
            break
        looking = thinking and any(r.entries for r in sources)
        most = min(room, max(1, policy.chunk + ex.CHUNK_SLACK - len(part))) if folding else room
        reply = session.generate(
            min(most, step) if looking else most,
            temperature=temperature, seed=seed * 1000 + turn, stop_ids=[end_message, end_reply], ban_ids=ban,
            break_after=max(1, policy.chunk - len(part)) if folding else 0)
        turn += 1
        total += len(reply["ids"])
        part += reply["ids"]
        peak = max(peak, reply["position"])
        if thinking:
            said += reply["text"]
        else:
            answer += reply["text"]
        if reply["finish"] == "stop" and reply["stop_id"] == end_message:
            session.feed([end_message])
            header = session.generate(HEADER_TOKENS, temperature=temperature, seed=seed, stop_ids=[end_reply], ban_ids=ban)
            part += [end_message, *header["ids"]]
            total += 1 + len(header["ids"])
            thinking = "content_thinking" in header["text"]
            if header["finish"] == "stop":
                finish = "stop"
        elif reply["finish"] == "stop":
            finish = "stop"
        elif reply["finish"] == "loop":
            loops += 1
            if not folding or loops > MAX_LOOPS:
                finish = "loop"
            else:
                fold(splice=True)
        elif reply["finish"] == "context":
            finish = "context"
        elif folding and total < limit and (reply["finish"] == "break" or len(part) >= policy.chunk + ex.CHUNK_SLACK):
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
    seconds = time.monotonic() - start
    parts.append(session.decode(part))
    row = {"task": task.name, "policy": policy.name if policy else "full", "seed": seed, "solved": task.judge(answer), "total": task.total,
           "finish": finish, "tokens": total, "seconds": round(seconds, 1), "peak": peak, "folds": len(sizes), "loops": loops,
           "sizes": sizes, "answer": answer, "parts": parts, "notes": folder.written if folder else [], "recalled": recalled, "recalled_tokens": recalled_tokens}
    if folder:
        row |= {"asleep_tokens": folder.asleep_tokens, "asleep_peak": folder.asleep_peak, "again": worked_again(parts, folder.written)}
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


def table(rows: list[dict]) -> str:
    """Per kind of task and policy: means over the runs."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((re.split(r"[-/]", r["task"])[0], r["policy"]), []).append(r)
    lines = []
    for (kind, policy), own in sorted(groups.items()):
        def mean(key: str) -> float:
            return sum(r.get(key, 0) for r in own) / len(own)

        solved = sum(len([s for s in r["solved"] if not s.startswith("false ")]) for r in own)
        lines.append(f"{kind:12s} {policy:36s} solved {solved:4d}/{sum(r['total'] for r in own):4d}  ended {sum(r['finish'] == 'stop' for r in own)}/{len(own)}"
                     f"  tokens {mean('tokens'):6.0f}  asleep {mean('asleep_tokens'):5.0f}  s {mean('seconds'):5.0f}  peak {mean('peak'):6.0f}"
                     f"  folds {mean('folds'):4.1f}  loops {mean('loops'):3.1f}  again {sum(len(r.get('again', [])) for r in own)}")
    return "\n".join(lines)


def parse_policy(text: str) -> Policy | None:
    """"full" or STYLE:MODE:ARM:CHUNK."""
    if text == "full":
        return None
    style, mode, arm, chunk = text.split(":")
    if (style not in notes.TEMPLATES and style not in notes.STYLES) or not re.fullmatch(r"append|overwrite|table|archive[1-9]", mode) or arm not in ("keep-kv", "splice"):
        raise argparse.ArgumentTypeError(f"unknown policy {text}")
    return Policy(style, mode, arm, int(chunk))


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
    ap.add_argument("--humaneval", nargs="*", default=[], help='task numbers, or "all"')
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=12000, help="generated tokens; a guard, reaching it is reported")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--context", type=int, default=32768)


def chosen_tasks(args) -> list[tasks.Task]:
    todo = [tasks.make(name) for name in args.generate]
    if args.key:
        bugs = json.loads(args.key.read_text(encoding="utf-8"))
        todo += [tasks.planted_bug(b, ex.numbered(args.tasks / b["file"])) for b in bugs if not args.files or b["file"] in args.files]
    if args.humaneval:
        todo += tasks.humaneval(None if args.humaneval == ["all"] else [int(n) for n in args.humaneval])
    return todo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_task_arguments(ap)
    ap.add_argument("--policies", nargs="+", type=parse_policy, required=True, help="full and / or STYLE:MODE:ARM:CHUNK")
    ap.add_argument("--no-recall", action="store_true", help='nothing is fed into the thinking; policy names end in "-bare"')
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()

    bare = "-bare" if args.no_recall else ""
    rows = read_rows(args.out)
    done = {(r["task"], r["policy"], r["seed"]) for r in rows}
    with ex.open_session(args.eval, args.model, args.context) as session:
        for seed in args.seeds:
            for task in chosen_tasks(args):
                for policy in args.policies:
                    if (task.name, (policy.name if policy else "full") + bare, seed) in done:
                        continue
                    row = solve(session, task, policy, args.limit, args.effort, seed, args.temperature, not args.no_recall)
                    row["policy"] += bare
                    append_row(args.out, row)
                    rows.append(row)
                    print(f"  {row['task']} {row['policy']} solved {len(row['solved'])}/{row['total']} {row['finish']} tokens {row['tokens']}"
                          f" s {row['seconds']} peak {row['peak']} folds {row['folds']} loops {row['loops']}", flush=True)
    print(table(rows))


if __name__ == "__main__":
    main()
