"""A minimal Cline-like agent loop against an OpenAI-compatible server, to
drive a local model through a task with Cline 4.1.28's tool names
(run_commands, read_files, search_codebase) and its stored system prompt.

Tools run for real on the workspace (WSL path through wsl.exe), read-only:
run_commands refuses commands that write, install, delete or reach the
network. read_files numbers lines like Cline ("  12 | text").
--max-read-lines N caps one file read (0 = no cap, Cline's behaviour); a cut
read says how to get the rest.

Usage (Windows Python):
  python -I cline_agent.py --session session.json --task "Bu repoda bir hata var mı"
      --workspace /home/aspendos/claude_zone/ocak [--max-read-lines 0]
      [--turns 30] [--temp T] [--min-p P] [--log out.jsonl]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I
from cline_replay import TOOLS  # noqa: E402

# Commands that change state or leave the machine: refused like a user would.
DENY = re.compile(
    r"\b(rm|mv|cp|dd|chmod|chown|sudo|apt|pip|npm|curl|wget|ssh|scp|rsync|"
    r"systemctl|kill|pkill|git\s+(commit|push|reset|checkout|clean|add)|"
    r"tee|truncate)\b|>\s*(?!/dev/null|&)\S|(?<![\w./])(bash|sh)\s+\S*(setup_rpi|"
    r"setup_pc|deploy_odana)|\./(setup_rpi|deploy_odana)"
)
OUTPUT_CAP = 30000  # chars per command result (Cline also caps terminal output)


def wsl(cmd: str, timeout: int = 120) -> tuple[int, str]:
    """Runs cmd with bash in WSL; (exit code, stdout+stderr)."""
    p = subprocess.run(["wsl.exe", "-d", "ubuntu", "-e", "bash", "-lc", cmd],
                       capture_output=True, timeout=timeout)
    out = (p.stdout + p.stderr).decode("utf-8", errors="replace")
    return p.returncode, out


def run_commands(args, ws):
    results = []
    for c in args.get("commands", []):
        if DENY.search(c):
            results.append({"query": c, "result": "The user denied this command."})
            continue
        try:
            code, out = wsl(f"cd {ws} && {c}")
        except subprocess.TimeoutExpired:
            code, out = 124, "[timed out after 120 s]"
        if len(out) > OUTPUT_CAP:
            out = out[:OUTPUT_CAP] + "\n[output truncated]"
        prefix = f"[Command exited with code {code}]\n" if code else ""
        results.append({"query": c, "result": prefix + out})
    return results


def read_files(args, ws, max_lines):
    results = []
    for f in args.get("files", []):
        path = f.get("path", "")
        if not path.startswith("/"):
            path = f"{ws}/{path}"
        code, text = wsl(f"cat -- '{path}'")
        if code:
            results.append({"query": path, "result": f"Error: {text.strip()}"})
            continue
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        start = int(f.get("start_line") or 1)
        end = int(f.get("end_line") or len(lines))
        start, end = max(1, start), min(len(lines), end)
        note = ""
        if max_lines and end - start + 1 > max_lines:
            end = start + max_lines - 1
            note = (f"\n[showing lines {start}-{end} of {len(lines)}; read further "
                    f"with start_line={end + 1}]")
        width = len(str(end))
        body = "\n".join(f"{i:>{width}} | {lines[i - 1]}" for i in range(start, end + 1))
        query = path if (start == 1 and end == len(lines)) else f"{path}:{start}-{end}"
        results.append({"query": query, "result": body + note})
    return results


def search_codebase(args, ws):
    results = []
    for q in args.get("queries", []):
        safe = q.replace("'", "'\\''")
        _, out = wsl(f"cd {ws} && grep -rnE --exclude-dir=.git --exclude-dir=__pycache__ "
                     f"-- '{safe}' . | head -200")
        results.append({"query": q, "result": out or "No matches."})
    return results


def call(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="Cline messages.json (system prompt)")
    ap.add_argument("--task", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--max-read-lines", type=int, default=0)
    ap.add_argument("--turns", type=int, default=30)
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--context", type=int, default=65536)
    ap.add_argument("--url", default="http://127.0.0.1:8088/v1")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--log", default="")
    args = ap.parse_args()

    system = json.load(open(args.session, encoding="utf-8"))["system_prompt"]
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": f'<user_input mode="act">{args.task}</user_input>'}]
    log = open(args.log, "w", encoding="utf-8") if args.log else None
    for turn in range(1, args.turns + 1):
        body = {"model": args.model, "messages": msgs, "tools": TOOLS,
                "max_tokens": 16384, "seed": turn}
        if args.temp is not None:
            body["temperature"] = args.temp
        if args.min_p is not None:
            body["min_p"] = args.min_p
        t0 = time.time()
        try:
            reply = call(args.url + "/chat/completions", body)
        except urllib.error.HTTPError as e:
            print(f"turn {turn}: HTTP {e.code} {e.read()[:300]!r}")
            break
        m = reply["choices"][0]["message"]
        u = reply.get("usage", {})
        calls = m.get("tool_calls") or []
        print(f"\n=== turn {turn} ({time.time() - t0:.0f}s, prompt={u.get('prompt_tokens')}, "
              f"gen={u.get('completion_tokens')}, finish={reply['choices'][0]['finish_reason']})")
        if m.get("reasoning_content"):
            print("think:", m["reasoning_content"][:400].replace("\n", " "))
        if m.get("content"):
            print("text :", m["content"][:3000])
        msgs.append({"role": "assistant", "content": m.get("content") or "",
                     **({"tool_calls": calls} if calls else {})})
        if log:
            log.write(json.dumps({"turn": turn, "usage": u, "message": m},
                                 ensure_ascii=False) + "\n")
            log.flush()
        if not calls:
            print("[no tool calls: final answer]")
            break
        for c in calls:
            name = c["function"]["name"]
            try:
                a = json.loads(c["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                a = {}
            print("CALL :", name, json.dumps(a, ensure_ascii=False)[:300])
            if name == "run_commands":
                res = run_commands(a, args.workspace)
            elif name == "read_files":
                res = read_files(a, args.workspace, args.max_read_lines)
            elif name == "search_codebase":
                res = search_codebase(a, args.workspace)
            else:
                res = [{"error": f"unknown tool {name}"}]
            print("  ->", sum(len(r.get("result", "")) for r in res), "chars")
            msgs.append({"role": "tool", "tool_call_id": c["id"],
                         "content": json.dumps(res, ensure_ascii=False)})
        if (u.get("prompt_tokens") or 0) > args.context - 16384:
            print("[context nearly full: Cline would truncate or compact here]")
            break


if __name__ == "__main__":
    main()
