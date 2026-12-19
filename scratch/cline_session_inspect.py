"""Summarizes a Cline session's messages.json: message roles, tool calls with
their arguments, tool results (sizes, first line). Usage:
python scratch/cline_session_inspect.py MESSAGES.json [--full N]"""

import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
data = json.loads(path.read_text(encoding="utf-8"))
msgs = data if isinstance(data, list) else data.get("messages", data)
if isinstance(data, dict):
    print("top-level keys:", list(data.keys())[:20])
print("messages:", len(msgs))


def short(x, n=160):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    s = s.replace("\n", "\\n")
    return s[:n] + ("…" if len(s) > n else "")


for i, m in enumerate(msgs):
    role = m.get("role")
    content = m.get("content")
    if isinstance(content, str):
        print(f"[{i}] {role} text({len(content)}): {short(content)}")
        continue
    for part in content or []:
        t = part.get("type")
        if t == "text":
            print(f"[{i}] {role} text({len(part['text'])}): {short(part['text'])}")
        elif t in ("tool_use", "tool-call", "tool_call"):
            print(f"[{i}] {role} CALL {part.get('name')} {short(part.get('input', part.get('arguments')), 300)}")
        elif t in ("tool_result", "tool-result"):
            c = part.get("content")
            text = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
            print(f"[{i}] {role} RESULT({len(text)}): {short(text, 200)}")
        elif t in ("thinking", "reasoning"):
            th = part.get("thinking") or part.get("text") or ""
            print(f"[{i}] {role} think({len(th)}): {short(th, 200)}")
        else:
            print(f"[{i}] {role} {t}: {short(part, 200)}")
