"""Prints the last N tool calls (tool, short input, output size) of an OpenCode JSONL log."""

import json
import sys


def main(path: str, n: int) -> None:
    """Prints the last N tool calls of the log at PATH."""
    calls = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "tool_use":
                part = ev["part"]
                st = part.get("state", {})
                calls.append((part.get("tool"), json.dumps(st.get("input", {}), ensure_ascii=False)[:160],
                              len(str(st.get("output", "")))))
    for i, (tool, inp, size) in enumerate(calls[-n:], start=max(1, len(calls) - n + 1)):
        print(f"{i:3d} {tool:6s} out={size:6d} {inp}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20)
