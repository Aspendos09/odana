"""Scores the answers of tools/thinking_notes/experiment.py, one line per arm.

Inputs: a key (JSON list of {"file", "line", "names"}; names: regular
expression that only a claim about the planted bug matches) and result files.
A bug counts as found when one of the first MAX_CLAIMS "LINE n:" claims is
within LINE_SLACK of the planted line, or matches names: Inkling often
describes the bug correctly under a wrong line number. Name-only finds are
listed with --show, to be read by a person.

Prints per arm: runs, found (by line only / all), unfinished runs (guard,
context or loop), claims, and means: tokens after the cut, tokens generated in
total (thinking before the cut and the note included), and peak context
beyond the prompt.

Extending: another task type needs its own `found`.
"""

import argparse
import json
import re
from pathlib import Path

LINE_SLACK, MAX_CLAIMS = 3, 5  # as scratch/review_score.py
CLAIM = re.compile(r"^\W*LINES?\D{0,4}(\d+)(.*)$", re.MULTILINE)
WITHOUT_NOTE = ("full", "tail", "none")  # arms that did not pay for the note


def claims(answer: str) -> list[tuple[int, str]]:
    """(line, text) of the claims that count."""
    return [(int(n), text) for n, text in CLAIM.findall(answer)[:MAX_CLAIMS]]


def found(answer: str, bug: dict) -> str | None:
    """ "line", "name" (right bug, wrong line number) or None."""
    named = claims(answer)
    if any(abs(n - bug["line"]) <= LINE_SLACK for n, _ in named):
        return "line"
    return "name" if any(re.search(bug["names"], text) for _, text in named) else None


def summary(rows: list[dict], key: list[dict]) -> dict[str, dict]:
    """Per arm: counts, and means over its answers."""
    bugs = {bug["file"]: bug for bug in key}
    # What an arm's context holds at the cut beyond the prompt; the prompt's size
    # follows from any arm that is not "tail" (its length is not in the row).
    beyond = {"full": ("raw",), "noted": ("raw", "note"), "none": ()}
    prompt = {(r["file"], r["seed"]): r["context"] - sum(r[x] for x in beyond.get(r["arm"], ("note",)))
              for r in rows if r["arm"] not in (None, "tail")}
    arms: dict[str, dict] = {}
    for row in rows:
        if row["arm"] is None:
            continue
        noted = 0 if row["arm"] in WITHOUT_NOTE else row["note"]
        base_prompt = prompt.get((row["file"], row["seed"]))
        if base_prompt is None or row["file"] not in bugs:
            continue
        kept = row["context"] - base_prompt
        for a in row["answers"]:
            how = found(a["answer"], bugs[row["file"]])
            s = arms.setdefault(row["arm"], dict.fromkeys(
                ("runs", "line", "found", "unfinished", "claims", "after", "total", "peak"), 0))
            s["runs"] += 1
            s["line"] += how == "line"
            s["found"] += how is not None
            s["unfinished"] += a["finish"] != "stop"
            s["claims"] += len(claims(a["answer"]))
            s["after"] += a["tokens"]
            s["total"] += row["raw"] + noted + a["tokens"]
            s["peak"] += max(row["raw"] + noted, kept + a["tokens"])
    for s in arms.values():
        for name in ("after", "total", "peak"):
            s[name] = round(s[name] / s["runs"])
    return arms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("key", type=Path)
    ap.add_argument("results", type=Path, nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", help="only these seeds")
    ap.add_argument("--show", action="store_true", help="print the claims of name-only finds and misses")
    args = ap.parse_args()
    key = json.loads(args.key.read_text(encoding="utf-8"))
    rows = [json.loads(x) for p in args.results for x in p.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if not args.seeds or r["seed"] in args.seeds]
    for arm, s in summary(rows, key).items():
        print(f"{arm:10s} " + " ".join(f"{k}={v}" for k, v in s.items()))
    if args.show:
        bugs = {bug["file"]: bug for bug in key}
        for r in rows:
            for a in r["answers"] if r["arm"] else []:
                how = found(a["answer"], bugs[r["file"]])
                if how != "line":
                    print(f"\n## {r['seed']} {r['file']} {r['arm']} {how} {a['finish']}\n{a['answer'][:1500]}")


if __name__ == "__main__":
    main()
