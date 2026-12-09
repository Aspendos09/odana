"""HumanEval+ / MBPP+ (EvalPlus) generation against a local OpenAI-compatible
server, for thinking models: EvalPlus's own OpenAI client caps max_tokens at
768, which a reasoning model spends before it writes code.

Writes one JSON line per task ({"task_id", "solution"}) to OUT, resuming if
OUT exists; score afterwards with:
  evalplus.evaluate humaneval --samples OUT
Same instruction text as EvalPlus's chat prompt; the solution is the first
```python block of the reply's content (the whole content if none).

usage (Windows venv with evalplus):
  python humaneval_plus_run.py --base-url http://127.0.0.1:18095/v1
      --out samples.jsonl [--dataset humaneval] [--max-tokens 6144] [--limit N]
"""

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

from evalplus.data import get_human_eval_plus, get_mbpp_plus

# EvalPlus's chat instruction (evalplus/codegen.py, instruct models).
INSTRUCTION = (
    "Please provide a self-contained Python script that solves the following "
    "problem in a markdown code block:"
)
CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def ask(base_url: str, prompt: str, max_tokens: int) -> dict:
    """One greedy chat request; returns the parsed response JSON."""
    body = {
        "model": "local",
        "messages": [{"role": "user", "content": f"{INSTRUCTION}\n```python\n{prompt.strip()}\n```"}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.loads(resp.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="humaneval", choices=["humaneval", "mbpp"])
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    problems = get_human_eval_plus() if a.dataset == "humaneval" else get_mbpp_plus()
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["task_id"] for l in out.read_text().splitlines() if l.strip()}
    tasks = [t for t in problems if t not in done]
    if a.limit:
        tasks = tasks[: a.limit]
    for i, task_id in enumerate(tasks):
        start = time.time()
        r = ask(a.base_url, problems[task_id]["prompt"], a.max_tokens)
        msg = r["choices"][0]["message"]
        content = msg.get("content") or ""
        m = CODE_BLOCK.search(content)
        solution = m.group(1) if m else content
        rec = {
            "task_id": task_id,
            "solution": solution,
            "finish_reason": r["choices"][0]["finish_reason"],
            "completion_tokens": r["usage"]["completion_tokens"],
            "seconds": round(time.time() - start, 1),
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{len(done) + i + 1}/{len(problems)}] {task_id} {rec['finish_reason']} "
              f"{rec['completion_tokens']} tok {rec['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
