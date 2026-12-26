"""Universal publication-grade metrics and paired statistical tests.

Reads JSONL rows from replay.py / experiment.py (or any compatible runner)
and reports:
  - avg@k / accuracy with 95% bootstrap CI
  - paired permutation p-value between two arms
  - peak KV context, total tokens, wall-clock seconds, non-termination rate
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.thinking_notes import tasks


def _is_correct(ans: dict) -> float:
    if "solved" in ans:
        return float(len(tasks.right(ans["solved"])) > 0)
    if "found" in ans:
        return float(bool(ans["found"]))
    return 0.0


def _is_unfinished(ans: dict) -> float:
    return float(ans.get("finish", "stop") != "stop")


def paired_permutation_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 0) -> float:
    """Two-sided exact/Monte-Carlo paired sign-flip permutation p-value."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = abs(diff.mean())
    if obs == 0.0 or len(diff) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(diff)))
    null_means = np.abs((signs * diff).mean(axis=1))
    return float((np.sum(null_means >= obs - 1e-12) + 1) / (n_perm + 1))


def bootstrap_ci(values: np.ndarray, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return (lo, hi)


def arm_key(row: dict) -> str:
    style = row.get("style", "")
    arm = row.get("arm", "")
    return f"{style}:{arm}" if style else str(arm)


def summarize(rows: list[dict]) -> dict[str, dict]:
    """Aggregates per-arm metrics across tasks and seeds.

    Supports both:
      - nested experiment.py/replay.py rows: {"arm", "style", "answers": [...]}
      - flat drive.py rows: {"policy", "solved", "tokens", "asleep_tokens", "peak", "seconds", "finish"}
    """
    by_arm_task: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        task = r.get("task") or r.get("file") or "unknown"
        if r.get("arm") and "answers" in r:
            by_arm_task[arm_key(r)][task].extend(r.get("answers", []))
        elif r.get("policy") and "answers" not in r:
            total_tokens = float(r.get("tokens", 0)) + float(r.get("asleep_tokens", 0))
            wall = r.get("seconds", r.get("s"))
            entry = {
                "solved": r.get("solved", []),
                "finish": r.get("finish", "stop"),
                "tokens": total_tokens,
                "peak": r.get("peak", 0),
            }
            if wall is not None:
                entry["s"] = float(wall)
            by_arm_task[str(r["policy"])][task].append(entry)

    out: dict[str, dict] = {}
    for arm, tasks_map in sorted(by_arm_task.items()):
        task_accs = []
        tokens_list, peak_list, wall_list, unfin_list = [], [], [], []
        n_runs = 0
        for task, answers in sorted(tasks_map.items()):
            if not answers:
                continue
            task_accs.append(float(np.mean([_is_correct(a) for a in answers])))
            for a in answers:
                n_runs += 1
                unfin_list.append(_is_unfinished(a))
                if "tokens" in a:
                    tokens_list.append(float(a["tokens"]))
                if "peak" in a:
                    peak_list.append(float(a["peak"]))
                if "s" in a:
                    wall_list.append(float(a["s"]))
        acc_arr = np.array(task_accs, dtype=np.float64)
        lo, hi = bootstrap_ci(acc_arr)
        out[arm] = {
            "tasks": len(task_accs),
            "runs": n_runs,
            "avg_acc": round(float(acc_arr.mean()) if len(acc_arr) else 0.0, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "non_term_rate": round(float(np.mean(unfin_list)) if unfin_list else 0.0, 4),
            "mean_tokens": round(float(np.mean(tokens_list)), 1) if tokens_list else 0.0,
            "mean_peak": round(float(np.mean(peak_list)), 1) if peak_list else 0.0,
            "mean_wall_s": round(float(np.mean(wall_list)), 2) if wall_list else 0.0,
            "_task_scores": {t: float(np.mean([_is_correct(a) for a in ans])) for t, ans in tasks_map.items() if ans},
        }
    return out


def compare_arms(summary: dict[str, dict], arm_a: str, arm_b: str) -> dict:
    """Paired statistical comparison on the intersection of tasks."""
    sa = summary[arm_a]["_task_scores"]
    sb = summary[arm_b]["_task_scores"]
    common = sorted(set(sa) & set(sb))
    a = np.array([sa[t] for t in common], dtype=np.float64)
    b = np.array([sb[t] for t in common], dtype=np.float64)
    diff = float((a - b).mean()) if len(common) else 0.0
    p = paired_permutation_test(a, b) if len(common) else 1.0
    return {"arm_a": arm_a, "arm_b": arm_b, "common_tasks": len(common), "diff_a_minus_b": round(diff, 4), "p_value": round(p, 5)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize universal benchmark JSONL outputs.")
    ap.add_argument("results", type=Path, nargs="+")
    ap.add_argument("--compare", nargs=2, metavar=("ARM_A", "ARM_B"), help="paired permutation test between two arms")
    args = ap.parse_args()
    rows = [json.loads(line) for p in args.results for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    s = summarize(rows)
    for arm, m in s.items():
        shown = {k: v for k, v in m.items() if not k.startswith("_")}
        print(f"{arm:24s} " + " ".join(f"{k}={v}" for k, v in shown.items()))
    if args.compare:
        print("\nPaired comparison:", compare_arms(s, args.compare[0], args.compare[1]))


if __name__ == "__main__":
    main()
