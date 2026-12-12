"""One-file reviews: which model / thinking level finds the 8 seeded bugs, how fast.

Each seeded file of ~/oc_bench/big_src is sent once, whole and with line
numbers, with the same short task a subagent would get. A bug counts as found
when the final answer (not the thinking) names a line within LINE_SLACK of the
seeded one. "claims" counts all reported items: high numbers mean false alarms
(the files may also hold real bugs nobody knows of). One run per file: a guide,
not a benchmark. No web, no tools.

usage: review_probe.py OUT.jsonl MODEL[:EFFORT] [MODEL[:EFFORT] ...]
  EFFORT is sent as reasoning_effort; without it the server's default applies.
"""

import json
import re
import sys
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8088/v1/chat/completions"
ROOT = Path.home() / "oc_bench"
MAX_TOKENS, LINE_SLACK, REQUEST_LIMIT_S = 12000, 3, 900
TASK = """You review one Python file of a flight-log analysis package. Find real bugs: code that contradicts its
docstring, comment, message or units, inverted conditions, wrong constants, crashes. Ignore style and missing modules.
Answer with one line per bug and nothing else, most certain first, at most 5:
LINE <number>: <what is wrong>
If there is none, answer: NONE

File app/{name}:
{body}"""


def ask(model, effort, prompt):
    """Streams one reply; returns text, thinking length, usage, seconds and time to the first token."""
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": MAX_TOKENS,
            "messages": [{"role": "user", "content": prompt}]}
    if effort == "off":  # Qwen: no thinking at all
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, text, thought, usage, finish = time.time(), None, "", "", {}, None
    with urllib.request.urlopen(req, timeout=REQUEST_LIMIT_S) as resp:
        for raw in resp:
            if not raw.startswith(b"data: {"):
                continue
            chunk = json.loads(raw[6:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                first = first or time.time()
                text += delta.get("content") or ""
                thought += delta.get("reasoning_content") or delta.get("reasoning") or ""
                finish = choice.get("finish_reason") or finish
    return text, thought, usage, time.time() - t0, (first or time.time()) - t0, finish


out = open(sys.argv[1], "a", encoding="utf-8")
bugs = json.loads((ROOT / "big_key.json").read_text())
for spec in sys.argv[2:]:
    model, _, effort = spec.partition(":")
    found, claims, tokens, seconds = 0, 0, 0, 0.0
    for bug in bugs:
        lines = (ROOT / "big_src/app" / bug["file"]).read_text(encoding="utf-8").splitlines()
        body = "\n".join(f"{i} {line}" for i, line in enumerate(lines, 1))
        try:
            text, thought, usage, took, ttft, finish = ask(model, effort, TASK.format(name=bug["file"], body=body))
        except OSError as e:
            print(f"  {spec} {bug['file']}: {e}", flush=True)
            continue
        named = [int(n) for n in re.findall(r"LINES?\D{0,4}(\d+)", text)]
        hit = any(abs(n - bug["line"]) <= LINE_SLACK for n in named)
        found, claims, seconds = found + hit, claims + len(named), seconds + took
        tokens += usage.get("completion_tokens", 0)
        row = {"spec": spec, "file": bug["file"], "line": bug["line"], "hit": hit, "named": named, "usage": usage,
               "seconds": round(took, 1), "ttft": round(ttft, 1), "finish": finish, "text": text, "thought": thought}
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        print(f"  {spec:26s} {bug['file']:30s} {'FOUND' if hit else 'missed':6s} named={named} "
              f"prompt={usage.get('prompt_tokens')} gen={usage.get('completion_tokens')} {took:.0f}s first={ttft:.0f}s {finish}", flush=True)
    print(f"{spec}: found {found}/{len(bugs)}, claims {claims}, generated {tokens}, {seconds:.0f} s", flush=True)
