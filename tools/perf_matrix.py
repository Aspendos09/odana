"""Cross-model performance matrix runner and regression gate (ARCHITECTURE 16.7).

Runs supported models through `odana_vk --vulkan --fast --bench` (or CPU
`odana --fast --bench`) across {pp512, tg128} x {d0, d4096}, records structured
JSONL rows to `reports/perf/history.jsonl` (or --history), and optionally runs
alternating A/B comparisons (--compare BASELINE CANDIDATE) failing with exit
code 1 if any model/metric regresses beyond --threshold (default 0.01 = 1%).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

BENCH_ROW_RE = re.compile(
    r"^\|\s*(pp\d+|tg\d+)(?:\s*@\s*d(\d+))?\s*\|\s*([0-9.]+)\s*(?:\+/-\s*([0-9.]+))?\s*\|",
    re.MULTILINE,
)


def parse_bench_output(text: str) -> list[dict[str, float | str | int]]:
    """Parses --bench markdown table rows into metric records."""
    rows: list[dict[str, float | str | int]] = []
    for match in BENCH_ROW_RE.finditer(text):
        op = match.group(1)
        depth = int(match.group(2)) if match.group(2) else 0
        metric = f"{op}@d{depth}" if depth > 0 else op
        tok_s = float(match.group(3))
        sd = float(match.group(4)) if match.group(4) else 0.0
        rows.append({"metric": metric, "depth": depth, "tok_s": tok_s, "sd": sd})
    return rows


def detect_regressions(
    baseline: dict[tuple[str, str], float],
    candidate: dict[tuple[str, str], float],
    threshold: float = 0.01,
) -> list[dict[str, object]]:
    """Returns regressions where (candidate - baseline) / baseline < -threshold
    or a baseline metric is missing from candidate."""
    regressions: list[dict[str, object]] = []
    for key, base_tps in sorted(baseline.items()):
        if base_tps <= 0:
            continue
        if key not in candidate:
            regressions.append(
                {
                    "model": key[0],
                    "metric": key[1],
                    "baseline": base_tps,
                    "candidate": 0.0,
                    "rel_change": -1.0,
                }
            )
            continue
        cand_tps = candidate[key]
        rel = (cand_tps - base_tps) / base_tps
        if rel < -threshold:
            regressions.append(
                {
                    "model": key[0],
                    "metric": key[1],
                    "baseline": base_tps,
                    "candidate": cand_tps,
                    "rel_change": rel,
                }
            )
    return regressions


def _git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def run_bench(
    exe: Path,
    model: Path,
    depth: int,
    vulkan: bool,
    timeout_s: int = 300,
) -> list[dict[str, float | str | int]]:
    cmd = [str(exe), str(model), "x"]
    if vulkan:
        cmd.append("--vulkan")
    cmd.extend(["--fast", "--bench", "--depth", str(depth)])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"bench timed out after {timeout_s}s: {cmd}") from exc
    if res.returncode != 0:
        raise RuntimeError(f"bench failed ({res.returncode}): {res.stderr}")
    return parse_bench_output(res.stdout + "\n" + res.stderr)


def append_jsonl(history_path: Path, records: list[dict[str, object]]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run cross-model perf matrix.")
    parser.add_argument("--exe", type=Path, help="Single executable to benchmark.")
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BASELINE", "CANDIDATE"),
        help="Run alternating A/B comparison between two executables.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=Path,
        required=True,
        help="Model GGUF files to benchmark.",
    )
    parser.add_argument("--depth", type=int, default=4096)
    parser.add_argument("--cpu", action="store_true", help="Benchmark CPU --fast mode.")
    parser.add_argument("--device", default="default")
    parser.add_argument("--driver", default="unknown")
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument(
        "--history",
        type=Path,
        default=Path("reports/perf/history.jsonl"),
    )
    args = parser.parse_args(argv)

    vulkan = not args.cpu
    commit = _git_commit()
    stamp = datetime.now(timezone.utc).isoformat()

    if args.compare:
        base_exe, cand_exe = args.compare
        base_map: dict[tuple[str, str], float] = {}
        cand_map: dict[tuple[str, str], float] = {}
        records: list[dict[str, object]] = []
        for idx, model in enumerate(args.models):
            # Alternating A/B order across models reduces thermal drift bias.
            if idx % 2 == 0:
                b_rows = run_bench(base_exe, model, args.depth, vulkan)
                c_rows = run_bench(cand_exe, model, args.depth, vulkan)
            else:
                c_rows = run_bench(cand_exe, model, args.depth, vulkan)
                b_rows = run_bench(base_exe, model, args.depth, vulkan)
            for row in b_rows:
                metric = str(row["metric"])
                base_map[(model.name, metric)] = float(row["tok_s"])
            for row in c_rows:
                metric = str(row["metric"])
                cand_map[(model.name, metric)] = float(row["tok_s"])
                records.append(
                    {
                        "timestamp": stamp,
                        "commit": commit,
                        "device": args.device,
                        "driver": args.driver,
                        "model": model.name,
                        **row,
                    }
                )
        append_jsonl(args.history, records)
        regs = detect_regressions(base_map, cand_map, args.threshold)
        if regs:
            for reg in regs:
                print(
                    f"REGRESSION {reg['model']} {reg['metric']}: "
                    f"{reg['baseline']:.2f} -> {reg['candidate']:.2f} "
                    f"({reg['rel_change'] * 100:.2f}%)",
                    file=sys.stderr,
                )
            return 1
        print(f"perf matrix OK (threshold {args.threshold * 100:.1f}%)")
        return 0

    if not args.exe:
        parser.error("either --exe or --compare is required")
    records = []
    for model in args.models:
        for row in run_bench(args.exe, model, args.depth, vulkan):
            records.append(
                {
                    "timestamp": stamp,
                    "commit": commit,
                    "device": args.device,
                    "driver": args.driver,
                    "model": model.name,
                    **row,
                }
            )
    append_jsonl(args.history, records)
    print(f"recorded {len(records)} rows to {args.history}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
