"""Fast check of a note: does the context after folding still hold what the
model knew at the cut? (ARCHITECTURE 4.12, "Hızlı ölçüm")

For each task (tasks.py): one recorded thinking is fed again (prefill) and cut at the
paragraph ends after each --cuts target. At every cut the thinking is closed at
once and the answer asked for, from these contexts:
  full       all thinking so far: what the model knew
  tail       its last --tail tokens
  <style>    each note of notes.py, as keep-kv, splice and recompute. Up to
             1024 raw tokens stay visible to keep-kv's sliding layers; only
             splice against recompute shows the worth of the note's own KV
  none       the prompt alone (once per task): must be near zero, or the task
             can be answered without the thinking and proves nothing
The figure is "kept": of the items every `full` answer at a cut gets right, the
share an arm still gets right there.
--go-on instead lets every context think on to its own answer (the final exam
of a note: does the model continue, or start over, or stop early?).
A few hundred tokens per answer instead of up to 12 000. It does not show what
goes wrong later (endless thinking, invented tool calls): a style that passes
here still needs experiment.py.

Inputs: --registers seeds and / or --key with --tasks (planted bugs, "names" as
in score.py); --thinking: experiment.py results or files written here; missing
thinking is generated once and appended to --record. Output: one JSON line per
task, cut and context.

Extending: a new context is a `record` call in run_task.
"""

import argparse
import json
import tempfile
from pathlib import Path

from tools.thinking_notes import experiment as ex
from tools.thinking_notes import choose, notes, tasks

STYLES = {**notes.STYLES, "auto": choose.auto}

ARMS = ("none", "tail", "keep-kv", "splice", "recompute")  # besides full, the reference
ASK_NOW = f"\n\n{ex.END_MESSAGE}<|message_model|>{ex.TEXT_OPEN}"


def cuts(session, ids: list[int], targets: list[int]) -> list[int]:
    """Lengths of ids that end with the first blank line at or after each
    target; targets past the last blank line are left out."""
    ends = []
    for target in targets:
        at = next((i for i in range(target, len(ids) + 1) if "\n\n" in session.decode(ids[max(0, i - 2) : i])), None)
        if at is not None and at not in ends:
            ends.append(at)
    return ends


def recorded_thinking(row: dict) -> str | None:
    """The thinking text of a result row, if it holds a complete one."""
    if "thinking" in row:
        return row["thinking"]
    if row.get("arm") != "full" or "raw_text" not in row or not row["answers"]:
        return None
    return row["raw_text"] + row["answers"][0]["text"].split(ex.END_MESSAGE)[0]


def answers(session, slot: str, count: int, task: tasks.Task, go_on: int = 0) -> list[dict]:
    """Closes the thinking of the slot's context and collects answers; go_on:
    leaves it open and lets the model finish within that many tokens."""
    if go_on:
        return [_finished(session, slot, 1000 + i, task, go_on) for i in range(count)]
    stop = session.tokenize(ex.END_MESSAGE) + session.tokenize(ex.END_REPLY)
    out = []
    for i in range(count):
        session.restore(slot)
        session.feed(session.tokenize(ASK_NOW))
        reply = session.generate(task.answer_max, seed=1000 + i, stop_ids=stop, ban_ids=session.tokenize(notes.TOOL_CALL))
        out.append({"solved": task.judge(reply["text"]), "finish": reply["finish"], "tokens": len(reply["ids"]),
                    "answer": reply["text"]})
    return out


def _finished(session, slot: str, seed: int, task: tasks.Task, limit: int) -> dict:
    """One continuation to the end of the reply; an answer counts only when it
    is visible text, not when the thinking mentions it."""
    session.restore(slot)
    reply = session.generate(limit, seed=seed, stop_ids=session.tokenize(ex.END_REPLY), ban_ids=session.tokenize(notes.TOOL_CALL))
    text = ex.final_text(reply["text"])
    return {"solved": task.judge(text), "finish": reply["finish"], "tokens": len(reply["ids"]), "answer": text, "text": reply["text"]}


def run_task(session, task: tasks.Task, thinking: str, args, scratch: Path, styles=STYLES) -> list[dict]:
    """Every context of one task at every cut."""
    request = {"messages": [{"role": "user", "content": task.prompt}], "reasoning_effort": args.effort}
    head = session.tokenize(session.render(request) + ex.THINK_OPEN)
    ids = session.tokenize(thinking)
    rows = []

    def record(arm: str, style: str, cut: int, context: list[int], note: notes.Note | None = None, **more) -> None:
        session.save("arm")
        rows.append({"task": task.name, "cut": cut, "arm": arm, "style": style, "context": len(context),
                     "note": len(note.ids) if note else 0, "note_cut": note.cut if note else 0, "how": note.how if note else "", **more,
                     "answers": answers(session, "arm", args.answers, task, args.go_on), "seen": session.decode(context)})

    session.feed(head, restart=True)
    session.save("start")
    session.save("raw")
    if "none" in args.arms:
        record("none", "", 0, head)
    done = 0
    for cut in cuts(session, ids, args.cuts):
        session.restore("raw")
        session.feed(ids[done:cut])
        session.save("raw")
        done, raw = cut, ids[:cut]
        record("full", "", cut, head + raw)
        if "tail" in args.arms:
            ex.enter_arm(session, "tail", ex.Branch(len(head), raw, []), args.tail)
            record("tail", "", cut, head + raw[-args.tail :])
        for style in args.styles:
            session.restore("raw")
            note = styles[style](session, cut, notes.Cut(task.prompt, session.decode(raw), scratch, args.note_temperature))
            session.save("noted")
            branch = ex.Branch(len(head), raw, note.ids)
            kl = {}
            if args.probe:
                probe = session.generate(args.probe, seed=cut)["ids"]
                reference = ex.forced_logits_from(session, "noted", probe, scratch)
            for arm in [a for a in ("keep-kv", "splice", "recompute") if a in args.arms]:
                ex.enter_arm(session, arm, branch, args.tail)
                if args.probe:
                    session.save("arm")
                    other = ex.forced_logits_from(session, "arm", probe, scratch)
                    kl = {"kl": [round(ex.divergence(reference[i : i + 1], other[i : i + 1])["kl"], 5) for i in range(len(probe))]}
                    session.restore("arm")
                record(arm, style, cut, head + note.ids, note, **kl)
    return rows


def think(session, prompt: str, effort: str, tokens: int, seed: int) -> str:
    """Generates thinking of up to `tokens` tokens."""
    request = {"messages": [{"role": "user", "content": prompt}], "reasoning_effort": effort}
    session.feed(session.tokenize(session.render(request) + ex.THINK_OPEN), restart=True)
    reply = session.generate(tokens, seed=seed, stop_ids=session.tokenize(ex.END_MESSAGE), ban_ids=session.tokenize(notes.TOOL_CALL))
    return reply["text"]


def read_thinking(paths: list[Path]) -> dict[str, str]:
    """The recorded thinking of each task; the first file that has it wins."""
    known: dict[str, str] = {}
    for path in paths:
        for row in map(json.loads, path.read_text(encoding="utf-8").splitlines() if path.exists() else []):
            if (text := recorded_thinking(row)) is not None:
                known.setdefault(row.get("task") or row["file"], text)
    return known


def thinking_for(session, task: tasks.Task, known: dict[str, str], args) -> str:
    """The task's thinking; generated and appended to args.record if missing."""
    if task.name not in known:
        known[task.name] = think(session, task.prompt, args.effort, max(args.cuts) + ex.CHUNK_SLACK, seed=0)
        with args.record.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"task": task.name, "thinking": known[task.name]}, ensure_ascii=False) + "\n")
    return known[task.name]


def _name(row: dict) -> str:
    return f"{row['style']}:{row['arm']}" if row["style"] else row["arm"]


def kept(rows: list[dict]) -> dict[str, tuple[int, int]]:
    """Per context: (known items answered right, known items asked), summed over
    answers and cuts; known: right in every `full` answer at that cut."""
    known = {(r["task"], r["cut"]): set.intersection(*(set(a["solved"]) for a in r["answers"]))
             for r in rows if r["arm"] == "full" and r.get("answers")}
    out: dict[str, tuple[int, int]] = {}
    for r in rows:
        # The prompt alone does not depend on the cut: compare it at every cut.
        sets = [k for (task, cut), k in known.items() if (task == r["task"] and r["arm"] == "none") or (task, cut) == (r["task"], r["cut"])]
        right, asked = out.get(_name(r), (0, 0))
        for k in sets:
            right += sum(len(k & set(a["solved"])) for a in r["answers"])
            asked += len(k) * len(r["answers"])
        out[_name(r)] = (right, asked)
    return out


def table(rows: list[dict]) -> str:
    """One line per context: what it kept, items right in total, note size."""
    lines = []
    for name, (right, asked) in kept(rows).items():
        own = [r for r in rows if _name(r) == name]
        count = [len(a["solved"]) for r in own for a in r["answers"]]
        if not own or not count:
            continue
        lines.append(f"{name:20s} kept {right:3d}/{asked:3d} = {right / max(asked, 1):4.0%}  right/answer {sum(count) / len(count):5.2f}"
                     f"  note {sum(r['note'] for r in own) / len(own):5.0f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--registers", type=int, nargs="*", default=[], help="seeds of generated register tasks")
    ap.add_argument("--generate", nargs="*", default=[], help="generated tasks by name, e.g. chain-31 audit-31")
    ap.add_argument("--tasks", type=Path, help="directory of the files with planted bugs")
    ap.add_argument("--key", type=Path)
    ap.add_argument("--thinking", type=Path, nargs="*", default=[])
    ap.add_argument("--record", type=Path, required=True, help="generated thinking is appended here (and read)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--styles", nargs="+", choices=list(STYLES), default=["free", "scaffold"])
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--cuts", type=int, nargs="+", default=[2048, 4096, 8192])
    ap.add_argument("--answers", type=int, default=2, help="answers per context")
    ap.add_argument("--tail", type=int, default=1024)
    ap.add_argument("--probe", type=int, default=32, help="tokens with per-token KL; 0 = none")
    ap.add_argument("--note-temperature", type=float, default=1.0, help="of lines written inside the thinking")
    ap.add_argument("--go-on", type=int, default=0, help="tokens to finish thinking and answer; 0 = answer at once")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--context", type=int, default=32768)
    args = ap.parse_args()

    known = read_thinking([*args.thinking, args.record])
    rows = [json.loads(x) for x in args.out.read_text(encoding="utf-8").splitlines()] if args.out.exists() else []
    todo = [tasks.registers(seed) for seed in args.registers] + [tasks.make(name) for name in args.generate]
    if args.key:
        bugs = json.loads(args.key.read_text(encoding="utf-8"))
        todo += [tasks.planted_bug(b, ex.numbered(args.tasks / b["file"])) for b in bugs if not args.files or b["file"] in args.files]
    done = {r["task"] for r in rows}
    with tempfile.TemporaryDirectory(dir=args.eval.parent) as folder, ex.open_session(args.eval, args.model, args.context) as session:
        for task in todo:
            if task.name in done:
                continue
            new = run_task(session, task, thinking_for(session, task, known, args), args, Path(folder) / "row.bin")
            with args.out.open("a", encoding="utf-8") as out:
                out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
            rows += new
            cut_sizes = [r["cut"] for r in new if r["arm"] == "full"]
            print(f"== {task.name}, cuts {cut_sizes}\n{table(new)}", flush=True)
    print(f"== all\n{table(rows)}")


if __name__ == "__main__":
    main()
