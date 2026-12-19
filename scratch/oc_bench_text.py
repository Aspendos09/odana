"""Prints the final assistant text of one `opencode run --format json` log.

Input: path to the JSONL event log. Output: the text parts of the last step
(the model's answer), or a marker when the session ended without text.
"""

import json
import sys


def final_text(path: str) -> str:
    """Returns the text parts written after the last tool call."""
    texts: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "tool_use":
                texts = []
            elif ev.get("type") == "text":
                texts.append(ev["part"].get("text", ""))
    return "\n".join(t.strip() for t in texts if t.strip()) or "- (no answer: session ended without text)"


if __name__ == "__main__":
    print(final_text(sys.argv[1]))
