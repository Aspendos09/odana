"""Several short thoughts instead of one long one, at the same number of tokens
(ARCHITECTURE 4.12, "Paralel dallar"): does 3 x 4K with a judge beat 1 x 12K
(drive.py's `full`)?

The prompt is processed once; every branch starts from the same saved state
with its own seed and a sentence about where to look first. Then
  judge     the same model, asked without thinking, reads the task and all
            branches' logs and writes the final answer ("solved");
  verified  the first branch whose code passes the examples visible in the
            prompt; judged with the hidden tests only afterwards;
  any       whether any branch was right: a ceiling, not a method.

Inputs and output: as drive.py (the same task arguments, one JSON line per task
and seed). tokens: thought by all branches; answers: tokens of the branches'
forced answers, needed only by verified and any.

Extending: another way of choosing is a function (task, branches) -> index.
"""

import argparse
import time

from tools.thinking_notes import drive, notes, replay, tasks
from tools.thinking_notes import experiment as ex

HINTS = [
    "I look first at boundary conditions, empty inputs and off-by-one errors.",
    "I look first at signs, units, constants and the direction of comparisons.",
    "I look first at the control flow: what runs in which order and what is skipped.",
]
JUDGE_TOKENS = 1500  # a guard: a HumanEval solution fits


def verified(task: tasks.Task, tried: list[dict]) -> int | None:
    """Index of the first branch whose answer passes the visible examples; None
    when there are none or no branch passes."""
    if task.visible is None:
        return None
    return next((i for i, b in enumerate(tried) if task.visible(b["answer"])), None)


def solve(session, task: tasks.Task, count: int, each: int, seed: int, hints=HINTS, effort: str = "high", temperature: float = 1.0, answer: bool = True) -> dict:
    """`count` branches of at most `each` tokens, then the judge."""
    stop = session.tokenize(ex.END_MESSAGE) + session.tokenize(ex.END_REPLY)
    ban = session.tokenize(notes.TOOL_CALL)
    request = {"messages": [{"role": "user", "content": task.prompt}], "reasoning_effort": effort}
    start = time.monotonic()
    session.feed(session.tokenize(session.render(request) + ex.THINK_OPEN), restart=True)
    session.save("raw")
    tried, logs, peak = [], [], 0
    for i in range(count):
        session.restore("raw")
        hint = hints[i % len(hints)] + "\n"
        session.feed(session.tokenize(hint))
        reply = session.generate(each, seed=seed * 1000 + i, temperature=temperature, stop_ids=stop, ban_ids=ban)
        peak = max(peak, reply["position"])
        logs.append(f"--- LOG {i + 1}\n{hint}{reply['text']}")
        tried.append({"finish": reply["finish"], "tokens": len(reply["ids"]), "answer": "", "solved": []})
        if answer:
            session.save("branch")
            tried[-1] |= {k: v for k, v in replay.answers(session, "branch", 1, task)[0].items() if k in ("answer", "solved")}
    judged = notes.asleep(session, "judge", task.prompt, "\n".join(logs), JUDGE_TOKENS)
    chosen = verified(task, tried)
    return {"task": task.name, "policy": f"branches:{count}x{each}", "seed": seed, "solved": task.judge(judged["text"]), "total": task.total,
            "finish": judged["finish"], "tokens": sum(b["tokens"] for b in tried), "seconds": round(time.monotonic() - start, 1),
            "peak": max(peak, judged["peak"]), "asleep_tokens": judged["tokens"], "answer": judged["text"], "branches": tried, "logs": logs,
            "verified": chosen, "any": sorted(set().union(*(b["solved"] for b in tried)))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    drive.add_task_arguments(ap)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--each", type=int, default=4000, help="tokens per branch")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    rows = drive.read_rows(args.out)
    done = {(r["task"], r["policy"], r["seed"]) for r in rows}
    with ex.open_session(args.eval, args.model, args.context) as session:
        for seed in args.seeds:
            for task in drive.chosen_tasks(args):
                if (task.name, f"branches:{args.count}x{args.each}", seed) in done:
                    continue
                row = solve(session, task, args.count, args.each, seed, effort=args.effort, temperature=args.temperature)
                drive.append_row(args.out, row)
                rows.append(row)
                print(f"  {row['task']} judge {len(row['solved'])}/{row['total']} each {[len(b['solved']) for b in row['branches']]}"
                      f" verified {row['verified']} tokens {row['tokens']} s {row['seconds']}", flush=True)
    print(drive.table(rows))


if __name__ == "__main__":
    main()
