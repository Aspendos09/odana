"""Summarizes the OpenCode JSONL logs of one benchmark run directory.

Per session log: steps, tool calls by tool, failed tool calls, peak input
context (input + cache read tokens of one step), output and reasoning tokens,
compaction events, repeated identical reads, and whether it ended with text.
"""

import collections
import glob
import json
import os
import sys


def session_stats(path: str) -> dict:
    """Reads one JSONL log and returns counters (see module doc)."""
    s = dict(steps=0, tools=collections.Counter(), errors=0, peak_ctx=0, out=0, reasoning=0,
             compactions=0, repeat_reads=0, ended_with_text=False, other_types=collections.Counter())
    seen_reads = collections.Counter()
    last = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = ev.get("type")
            part = ev.get("part", {})
            if t == "step_finish":
                s["steps"] += 1
                tok = part.get("tokens", {})
                ctx = tok.get("input", 0) + tok.get("cache", {}).get("read", 0)
                s["peak_ctx"] = max(s["peak_ctx"], ctx)
                s["out"] += tok.get("output", 0)
                s["reasoning"] += tok.get("reasoning", 0)
            elif t == "tool_use":
                s["tools"][part.get("tool", "?")] += 1
                state = part.get("state", {})
                if state.get("status") == "error":
                    s["errors"] += 1
                if part.get("tool") == "read":
                    key = json.dumps(state.get("input", {}), sort_keys=True)
                    seen_reads[key] += 1
            elif t not in ("step_start", "text", "reasoning"):
                s["other_types"][t] += 1
            if t in ("text", "tool_use"):
                last = t
            if "compact" in json.dumps(part)[:400].lower() and t != "tool_use":
                s["compactions"] += 1
    s["repeat_reads"] = sum(c - 1 for c in seen_reads.values() if c > 1)
    s["ended_with_text"] = last == "text"
    return s


def main(run_dir: str) -> None:
    """Prints one line per session log in RUN_DIR."""
    for path in sorted(glob.glob(os.path.join(run_dir, "*.jsonl"))):
        s = session_stats(path)
        tools = ",".join(f"{k}:{v}" for k, v in s["tools"].most_common())
        other = ",".join(f"{k}:{v}" for k, v in s["other_types"].items())
        print(f"{os.path.basename(path)[:-6]:34s} steps={s['steps']:3d} peak_ctx={s['peak_ctx']:6d} "
              f"out={s['out']:6d} reas={s['reasoning']:6d} tool_err={s['errors']} rep_reads={s['repeat_reads']} "
              f"compact={s['compactions']} text_end={s['ended_with_text']} tools=[{tools}] other=[{other}]")


if __name__ == "__main__":
    main(sys.argv[1])
