"""Does OpenCode send reasoning_effort, for the main agent and for a subagent?

Starts a mock OpenAI server on 127.0.0.1, writes a config whose model entry has
settings.reasoningEffort, runs one `opencode run` in a throwaway home and
prints the reasoning_effort of every request. The mock's first answer calls the
subagent tool, so the subagent's request is seen too. No GPU, no network.

usage: oc_effort_mock.py LEVEL
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LEVEL = sys.argv[1]
RUN_LIMIT_S = 60
seen = []


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tools = [t["function"]["name"] for t in body.get("tools") or []]
        sub = "You are a subagent" in json.dumps(body["messages"])
        seen.append((body.get("reasoning_effort"), "subagent" if sub else "main", sorted(k for k in body if k != "messages"), tools))
        answered = any(m["role"] == "tool" for m in body["messages"])
        if "subagent" in tools and not answered and not sub:
            args = json.dumps({"agent": "general", "description": "look", "prompt": "Say ok."})
            delta = {"role": "assistant", "tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "subagent", "arguments": args}}]}
            finish = "tool_calls"
        else:
            delta, finish = {"role": "assistant", "content": "ok"}, "stop"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m"}
        usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        for part in ({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                     {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage}):
            self.wfile.write(f"data: {json.dumps({**base, **part})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


server = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
threading.Thread(target=server.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory(prefix="oc_effort_") as home:
    cfg = os.path.join(home, ".config/opencode")
    repo = os.path.join(home, "repo")
    os.makedirs(cfg)
    os.makedirs(repo)
    model = {"name": "m", "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
             "limit": {"context": 81920, "output": 4096}, "settings": {"reasoningEffort": LEVEL}}
    config = {"model": "pc/m", "update": "disable", "share": "disabled", "snapshots": False, "providers": {"pc": {
        "name": "pc", "package": "@opencode/ai/providers/openai-compatible",
        "settings": {"baseURL": f"http://127.0.0.1:{server.server_port}/v1", "apiKey": "noop"}, "models": {"m": model}}}}
    with open(os.path.join(cfg, "opencode.jsonc"), "w", encoding="utf-8") as f:
        json.dump(config, f)
    subprocess.run(["git", "init", "-q", repo], check=True)
    env = {**os.environ, "HOME": home, "OPENCODE_DISABLE_FREE_MODELS": "1"}
    try:
        r = subprocess.run(["/home/aspendos/.opencode/bin/opencode", "run", "--standalone", "--auto", "--format", "json", "-m", "pc/m", "hi"],
                           cwd=repo, env=env, capture_output=True, text=True, timeout=RUN_LIMIT_S)
        print("exit", r.returncode, r.stderr[-300:])
    except subprocess.TimeoutExpired:
        print("timeout")
for effort, who, keys, tools in seen:
    print(who, "reasoning_effort =", effort, "| keys:", keys, "| tools:", len(tools))
