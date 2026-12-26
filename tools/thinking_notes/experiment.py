"""Stage 0 of note-taking while thinking (RESEARCH 43.4, ARCHITECTURE 4.12):
what does a model lose when its raw thinking is replaced by its own note?

For each task: feed the prompt, let the model think for about CHUNK tokens (to
a paragraph end), let it write a note while it still sees the raw thinking,
then continue from the same point in seven ways (ARMS):
  noted      raw thinking + note, nothing dropped: the reference
  full       raw thinking only, the note never asked for
  keep-kv    raw thinking dropped from the KV cache, note keys/values kept
             (sliding layers still see the raw thinking's last tokens)
  splice     keep-kv, with the sliding layers' window rebuilt without them
  recompute  back to the start of the thinking, the note fed again
  tail       back to the start, the last TAIL raw tokens fed (Delethink)
  none       back to the start, nothing kept
Two measurements:
  - probe: the reference's own next PROBE tokens are forced through every arm;
    mean KL(reference || arm) and top-1 agreement of the next-token
    distributions. Cheap and needs no scoring, but says how different an arm
    is, not whether it is worse. tail and none never saw the note, so their KL
    also contains the note itself;
  - answers (--answer-tokens > 0): each arm thinks on to its final answer; a
    planted bug counts as found when the answer names its line. What forgetting
    costs also shows as extra tokens, so read both. Several --seeds, each with
    its own thinking and note: one note's luck must not decide.
    The token limit only guards against endless runs: a run that reaches it is
    reported as unfinished, not as wrong.

Inputs: an odana_eval command, a GGUF model, a directory of files with planted
bugs and its key (JSON list of {"file", "line"}). Output: one JSON line per
task and arm in OUT, with the note and answers; tasks already in OUT are
skipped (per seed).

Extending: a new arm is a branch in enter_arm and an entry in ARMS; other tasks
only need a prompt and a scoring function.
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.thinking_notes.session import Session

ARMS = ("noted", "full", "keep-kv", "splice", "recompute", "tail", "none")

THINK_OPEN = "<|message_model|><|content_thinking|>"
END_MESSAGE = "<|end_message|>"
END_REPLY = "<|content_model_end_sampling|>"
TEXT_OPEN = "<|content_text|>"

# Said by the model to itself, inside its thinking. Fields: RESEARCH 43.4.
NOTE_CUE = (
    "\n\nI have been thinking for a while. Before I go on I write down everything I need, because I will "
    "continue from these notes alone. Short: only what I would have to work out again. Five fields, one line per "
    "item, no blank lines, exact names, line numbers and values: Goal; Established; Tried and rejected (with the "
    "reason); Open questions; Next step.\nNOTES\nGoal:"
)
# Fed after the note, also when it was cut off: what follows is thinking again.
NOTE_CLOSE = "\n\nEnd of notes. I go on with the next step.\n\n"
NOTE_MIN = 60  # tokens before a blank line may end the note (all fields have a chance)
NOTE_MAX = 1500  # tokens; a guard, not a target: a note that reaches it is reported as cut off
CHUNK_SLACK = 600  # tokens past CHUNK to wait for a paragraph end
LINE_SLACK = 3  # lines a named line may be off (as scratch/review_probe.py)

TASK = """You review one Python file of a flight-log analysis package. Find real bugs: code that contradicts its
docstring, comment, message or units, inverted conditions, wrong constants, crashes. Ignore style and missing modules.
Answer with one line per bug and nothing else, most certain first, at most 5:
LINE <number>: <what is wrong>
If there is none, answer: NONE

File app/{name}:
{body}"""


@dataclass
class Branch:
    """One task cut in the middle of its thinking. start: position where the
    thinking begins; raw: thinking tokens; note: cue + note + close tokens;
    note_finish: why the note ended ("max" = cut off)."""

    start: int
    raw: list[int]
    note: list[int]
    note_finish: str = "break"


def enter_arm(session, arm: str, branch: Branch, tail: int) -> int:
    """Puts the session into the arm's context (slots "start", "raw" and "noted"
    are saved); returns its length in tokens."""
    if arm in ("noted", "full"):
        return session.restore("noted" if arm == "noted" else "raw")
    if arm in ("keep-kv", "splice"):
        session.restore("noted")
        return session.drop(branch.start, len(branch.raw), "start" if arm == "splice" else "")
    size = session.restore("start")
    kept = {"recompute": branch.note, "tail": branch.raw[-tail:], "none": []}[arm]
    if kept:
        session.feed(kept)
    return size + len(kept)


def forced_logits(session, probe: list[int], scratch: Path) -> np.ndarray:
    """[len(probe), vocab]: the logits that predict each probe token when the
    probe is fed token by token."""
    rows = []
    for i, _ in enumerate(probe):
        if i > 0:
            session.feed([probe[i - 1]])
        rows.append(session.logits(scratch))
    return np.stack(rows)


def forced_logits_from(session, slot: str, probe: list[int], scratch: Path) -> np.ndarray:
    session.restore(slot)
    return forced_logits(session, probe, scratch)


def log_softmax(rows: np.ndarray) -> np.ndarray:
    rows = rows.astype(np.float64)
    rows = rows - rows.max(axis=-1, keepdims=True)
    return rows - np.log(np.exp(rows).sum(axis=-1, keepdims=True))


def divergence(reference: np.ndarray, other: np.ndarray) -> dict:
    """Mean KL(reference || other) in nats and top-1 agreement over rows."""
    p, q = log_softmax(reference), log_softmax(other)
    kl = (np.exp(p) * (p - q)).sum(axis=-1)
    return {"kl": float(kl.mean()), "top1": float((p.argmax(-1) == q.argmax(-1)).mean())}


def final_text(reply: str) -> str:
    """The visible answer of raw Inkling output: its text messages."""
    return "".join(part.split(END_MESSAGE)[0] for part in reply.split(TEXT_OPEN)[1:])


def found_line(answer: str, line: int) -> bool:
    named = [int(n) for n in re.findall(r"LINES?\D{0,4}(\d+)", answer)]
    return any(abs(n - line) <= LINE_SLACK for n in named)


def cut_and_note(session, prompt: str, effort: str, chunk: int, seed: int) -> Branch | None:
    """Thinks ~chunk tokens and writes the note; saves "start", "raw" and
    "noted".
    None when the thinking ended (or looped) before the cut."""
    request = {"messages": [{"role": "user", "content": prompt}], "reasoning_effort": effort}
    end_message = session.tokenize(END_MESSAGE)
    head = session.tokenize(session.render(request) + THINK_OPEN)
    session.feed(head, restart=True)
    session.save("start")
    raw = session.generate(chunk + CHUNK_SLACK, seed=seed, stop_ids=end_message, break_after=chunk)
    if raw["finish"] not in ("break", "max"):
        return None
    session.save("raw")
    cue = session.tokenize(NOTE_CUE)
    session.feed(cue)
    note = session.generate(NOTE_MAX, seed=seed, stop_ids=end_message, break_after=NOTE_MIN)
    close = session.tokenize(NOTE_CLOSE)
    session.feed(close)
    session.save("noted")
    return Branch(len(head), raw["ids"], cue + note["ids"] + close, note["finish"])


def names_line(text: str, line: int) -> bool:
    """Whether free text mentions the line number (within LINE_SLACK)."""
    return any(abs(int(n) - line) <= LINE_SLACK for n in re.findall(r"\b\d+\b", text))


def run_task(session, prompt: str, line: int, args, seed: int, scratch: Path) -> list[dict]:
    """The chosen arms of one task at one seed; one result row per arm."""
    branch = cut_and_note(session, prompt, args.effort, args.chunk, seed)
    if branch is None:
        return [{"arm": None, "reason": "thinking ended before the cut"}]
    end = session.tokenize(END_REPLY)
    note_text, raw_text = session.decode(branch.note), session.decode(branch.raw)
    reference, probe, rows = None, [], []
    if args.probe:
        session.restore("noted")
        probe = session.generate(args.probe, seed=seed + 1, stop_ids=end)["ids"]
        reference = forced_logits_from(session, "noted", probe, scratch)
    for arm in args.arms:
        start = time.monotonic()
        size = enter_arm(session, arm, branch, args.tail)
        entered = time.monotonic() - start
        session.save("arm")
        row = {"arm": arm, "context": size, "raw": len(branch.raw), "note": len(branch.note),
               "enter_s": round(entered, 2), "raw_names": names_line(raw_text, line),
               "note_names": names_line(note_text, line), "answers": []}
        if probe:
            row |= divergence(reference, forced_logits_from(session, "arm", probe, scratch))
        for i in range(args.answer_seeds if args.answer_tokens else 0):
            session.restore("arm")
            reply = session.generate(args.answer_tokens, seed=1000 * (seed + 1) + i, stop_ids=end)
            answer = final_text(reply["text"])
            row["answers"].append({
                "finish": reply["finish"], "tokens": len(reply["ids"]), "peak": reply["position"],
                "found": found_line(answer, line), "answer": answer, "text": reply["text"], "s": round(reply["ms"] / 1000, 1)})
        if not rows:  # once per task: the shared texts
            row |= {"raw_text": raw_text, "note_text": note_text, "note_finish": branch.note_finish,
                    "probe_text": session.decode(probe)}
        rows.append(row)
    session.forget("arm")
    return rows


def numbered(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(f"{i} {line}" for i, line in enumerate(lines, 1))


def windows_path(path: Path | str) -> str:
    return subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()


PATIENCE = 1200.0  # seconds for one reply; 32 000 tokens take about 550 s


def open_session(evaluator: Path, model: Path, context: int, kv_q8: bool = True, patience: float = PATIENCE) -> Session:
    """odana_eval --session on the GPU with room for `context` tokens; KV rows
    in Q8 blocks or, for experiments that compute with them, plain FP16."""
    convert = windows_path if evaluator.suffix == ".exe" else str
    prev_wslenv = os.environ.get("WSLENV", "")
    wslenv_parts = [p for p in prev_wslenv.split(":") if p]
    for name in ("ODANA_MAX_CONTEXT", "ODANA_KV_Q8"):
        if name not in wslenv_parts:
            wslenv_parts.append(name)
    env = {
        "ODANA_MAX_CONTEXT": str(context),
        "ODANA_KV_Q8": str(int(kv_q8)),
        "WSLENV": ":".join(wslenv_parts),
    }
    return Session([str(evaluator), convert(model), "--session", "--vulkan", "--fast"], env, convert, patience)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eval", type=Path, required=True, help="odana_eval or odana_eval.exe")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True, help="directory of the files under review")
    ap.add_argument("--key", type=Path, required=True, help='JSON list of {"file", "line"}')
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--files", nargs="*", help="only these files of the key")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--context", type=int, default=32768, help="KV rows to allocate")
    ap.add_argument("--chunk", type=int, default=4096, help="thinking tokens before the note")
    ap.add_argument("--tail", type=int, default=1024, help="raw tokens the tail arm keeps")
    ap.add_argument("--probe", type=int, default=128, help="forced tokens for the KL; 0 = no KL")
    ap.add_argument("--answer-tokens", type=int, default=0, help="guard per answer; 0 = no answers")
    ap.add_argument("--answer-seeds", type=int, default=1, help="answers per arm from one note")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="each has its own thinking and note")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = ap.parse_args()

    done = set()
    if args.out.exists():
        rows = map(json.loads, args.out.read_text(encoding="utf-8").splitlines())
        done = {(row["file"], row["seed"]) for row in rows}
    tasks = [(seed, t) for seed in args.seeds for t in json.loads(args.key.read_text(encoding="utf-8"))
             if (t["file"], seed) not in done and (not args.files or t["file"] in args.files)]
    # The exe cannot write to /tmp of WSL reliably fast; next to it is a drive.
    with tempfile.TemporaryDirectory(dir=args.eval.parent) as folder, open_session(args.eval, args.model, args.context) as session:
        print("backend:", session.info["backend"], flush=True)
        for seed, task in tasks:
            prompt = TASK.format(name=task["file"], body=numbered(args.tasks / task["file"]))
            rows = run_task(session, prompt, task["line"], args, seed, Path(folder) / "row.bin")
            with args.out.open("a", encoding="utf-8") as out:
                for row in rows:
                    out.write(json.dumps({"file": task["file"], "seed": seed, **row}, ensure_ascii=False) + "\n")
            for row in rows:
                if row["arm"] is None:
                    print(f"{seed} {task['file']:28s} {row['reason']}", flush=True)
                    continue
                kl = f" kl={row['kl']:.4f} top1={row['top1']:.2f}" if "kl" in row else ""
                answers = "".join(f" {'FOUND' if a['found'] else 'missed'}/{a['finish']}/{a['tokens']}" for a in row["answers"])
                print(f"{seed} {task['file']:28s} {row['arm']:10s} note={row['note']:4d} ctx={row['context']:6d} "
                      f"enter={row['enter_s']:5.2f}s{kl}{answers}", flush=True)


if __name__ == "__main__":
    main()
