"""Compares two HumanEval+ runs on the tasks both finished (RESEARCH 31).

EvalPlus refuses a samples file with missing tasks, so the partial run is
padded with empty solutions (they fail), scored, and both runs' per-task
statuses (`*_eval_results.json`) are compared on the common task set only.

usage: humaneval_subset_compare.py FULL_eval_results.json PARTIAL.jsonl
  (run where evalplus is installed: the repo .venv, Linux; writes
  PARTIAL_padded.jsonl and its eval results next to PARTIAL)
"""

import json
import subprocess
import sys
from pathlib import Path


def statuses(results_path: Path) -> dict[str, tuple[bool, bool]]:
    """task_id -> (base passed, plus passed) from an EvalPlus results file."""
    evals = json.loads(results_path.read_text())["eval"]
    return {
        task: (r[0]["base_status"] == "pass", r[0]["plus_status"] == "pass")
        for task, r in evals.items()
    }


def main() -> None:
    full_results, partial = Path(sys.argv[1]), Path(sys.argv[2])
    done = [json.loads(line) for line in partial.read_text().splitlines() if line]
    done_ids = {s["task_id"] for s in done}
    padded = partial.with_name(partial.stem + "_padded.jsonl")
    with padded.open("w") as out:
        for s in done:
            out.write(json.dumps(s) + "\n")
        for task in statuses(full_results):
            if task not in done_ids:
                out.write(json.dumps({"task_id": task, "solution": ""}) + "\n")
    evaluate = Path(sys.executable).with_name("evalplus.evaluate")
    subprocess.run(
        [str(evaluate), "--dataset", "humaneval", "--samples", str(padded)],
        check=True,
        capture_output=True,
    )
    a = statuses(full_results)
    b = statuses(padded.with_name(padded.stem + "_eval_results.json"))
    common = sorted(done_ids)
    for name, run in (("full run", a), ("partial run", b)):
        base = sum(run[t][0] for t in common) / len(common)
        plus = sum(run[t][1] for t in common) / len(common)
        print(f"{name}: {len(common)} tasks  base {base:.3f}  plus {plus:.3f}")


if __name__ == "__main__":
    main()
