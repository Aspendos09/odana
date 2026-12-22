"""Stage 0 of note-taking while thinking (RESEARCH 43.4, ARCHITECTURE 4.12):
what does a model lose when its raw thinking is replaced by its own note?

For each task: feed the prompt, let the model think for about CHUNK tokens (to
a paragraph end), let it write a note while it still sees the raw thinking,
then continue from the same point in six ways (ARMS):
  noted      raw thinking + note, nothing dropped: the reference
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
  - answers (--answer-tokens > 0): each arm thinks on to its final answer, at
    several seeds; a planted bug counts as found when the answer names its line.
    The token limit only guards against endless runs: a run that reaches it is
    reported as unfinished, not as wrong.

Inputs: an odana_eval command, a GGUF model, a directory of files with planted
bugs and its key (JSON list of {"file", "line"}). Output: one JSON line per
task and arm in OUT, with the note and answers; tasks already in OUT are
skipped.

Extending: a new arm is a branch in enter_arm and an entry in ARMS; other tasks
only need a prompt and a scoring function.
"""

import argparse
import json
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.thinking_notes.session import Session

ARMS = ("noted", "keep-kv", "splice", "recompute", "tail", "none")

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
    """Puts the session into the arm's context (slots "start" and "noted" are
    saved); returns its length in tokens."""
    if arm == "noted":
        return session.restore("noted")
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


def _log_softmax(rows: np.ndarray) -> np.ndarray:
    rows = rows.astype(np.float64)
    rows = rows - rows.max(axis=-1, keepdims=True)
    return rows - np.log(np.exp(rows).sum(axis=-1, keepdims=True))


def divergence(reference: np.ndarray, other: np.ndarray) -> dict:
    """Mean KL(reference || other) in nats and top-1 agreement over rows."""
    p, q = _log_softmax(reference), _log_softmax(other)
    kl = (np.exp(p) * (p - q)).sum(axis=-1)
    return {"kl": float(kl.mean()), "top1": float((p.argmax(-1) == q.argmax(-1)).mean())}


def final_text(reply: str) -> str:
    """The visible answer of raw Inkling output: its text messages."""
    return "".join(part.split(END_MESSAGE)[0] for part in reply.split(TEXT_OPEN)[1:])


def found_line(answer: str, line: int) -> bool:
    named = [int(n) for n in re.findall(r"LINES?\D{0,4}(\d+)", answer)]
    return any(abs(n - line) <= LINE_SLACK for n in named)


def cut_and_note(session, prompt: str, effort: str, chunk: int, seed: int) -> Branch | None:
    """Thinks ~chunk tokens and writes the note; saves "start" and "noted".
    None when the thinking ended (or looped) before the cut."""
    request = {"messages": [{"role": "user", "content": prompt}], "reasoning_effort": effort}
    end_message = session.tokenize(END_MESSAGE)
    head = session.tokenize(session.render(request) + THINK_OPEN)
    session.feed(head, restart=True)
    session.save("start")
    raw = session.generate(chunk + CHUNK_SLACK, seed=seed, stop_ids=end_message, break_after=chunk)
    if raw["finish"] not in ("break", "max"):
        return None
    cue = session.tokenize(NOTE_CUE)
    session.feed(cue)
    note = session.generate(NOTE_MAX, seed=seed, stop_ids=end_message, break_after=NOTE_MIN)
    close = session.tokenize(NOTE_CLOSE)
    session.feed(close)
    session.save("noted")
    return Branch(len(head), raw["ids"], cue + note["ids"] + close, note["finish"])


def run_task(session, prompt: str, line: int, args, scratch: Path) -> list[dict]:
    """All arms of one task; one result row per arm."""
    branch = cut_and_note(session, prompt, args.effort, args.chunk, args.seed)
    if branch is None:
        return [{"arm": None, "reason": "thinking ended before the cut"}]
    session.restore("noted")
    end = session.tokenize(END_REPLY)
    probe = session.generate(args.probe, seed=args.seed + 1, stop_ids=end)["ids"]
    note_text = session.decode(branch.note)
    reference, rows = None, []
    for arm in ARMS:
        start = time.monotonic()
        size = enter_arm(session, arm, branch, args.tail)
        entered = time.monotonic() - start
        session.save("arm")
        logits = forced_logits(session, probe, scratch)
        reference = logits if reference is None else reference
        row = {"arm": arm, "context": size, "raw": len(branch.raw), "note": len(branch.note),
               "enter_s": round(entered, 2), **divergence(reference, logits), "answers": []}
        for seed in range(args.answer_seeds if args.answer_tokens else 0):
            session.restore("arm")
            reply = session.generate(args.answer_tokens, seed=1000 + seed, stop_ids=end)
            answer = final_text(reply["text"])
            row["answers"].append({
                "finish": reply["finish"], "tokens": len(reply["ids"]), "peak": reply["position"],
                "found": found_line(answer, line), "answer": answer, "s": round(reply["ms"] / 1000, 1)})
        if arm == "noted":
            row["note_text"], row["note_finish"] = note_text, branch.note_finish
            row["probe_text"] = session.decode(probe)
        rows.append(row)
    session.forget("arm")
    return rows


def numbered(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(f"{i} {line}" for i, line in enumerate(lines, 1))


def windows_path(path: Path | str) -> str:
    return subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()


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
    ap.add_argument("--probe", type=int, default=128, help="forced tokens for the KL")
    ap.add_argument("--answer-tokens", type=int, default=0, help="guard per answer; 0 = no answers")
    ap.add_argument("--answer-seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    windows = args.eval.suffix == ".exe"
    convert = windows_path if windows else str
    env = {"ODANA_MAX_CONTEXT": str(args.context), "ODANA_KV_Q8": "1",
           "WSLENV": "ODANA_MAX_CONTEXT:ODANA_KV_Q8"}
    done = set()
    if args.out.exists():
        done = {json.loads(x)["file"] for x in args.out.read_text(encoding="utf-8").splitlines()}
    tasks = [t for t in json.loads(args.key.read_text(encoding="utf-8"))
             if t["file"] not in done and (not args.files or t["file"] in args.files)]
    command = [str(args.eval), convert(args.model), "--session", "--vulkan", "--fast"]
    # The exe cannot write to /tmp of WSL reliably fast; next to it is a drive.
    with tempfile.TemporaryDirectory(dir=args.eval.parent) as folder, Session(command, env, convert) as session:
        print("backend:", session.info["backend"], flush=True)
        for task in tasks:
            prompt = TASK.format(name=task["file"], body=numbered(args.tasks / task["file"]))
            rows = run_task(session, prompt, task["line"], args, Path(folder) / "row.bin")
            with args.out.open("a", encoding="utf-8") as out:
                for row in rows:
                    out.write(json.dumps({"file": task["file"], **row}, ensure_ascii=False) + "\n")
            for row in rows:
                if row["arm"] is None:
                    print(f"{task['file']:28s} {row['reason']}", flush=True)
                    continue
                found = sum(a["found"] for a in row["answers"])
                print(f"{task['file']:28s} {row['arm']:10s} note={row['note']:4d} ctx={row['context']:6d} enter={row['enter_s']:5.2f}s "
                      f"kl={row['kl']:.4f} top1={row['top1']:.2f} found={found}/{len(row['answers'])}", flush=True)


if __name__ == "__main__":
    main()
