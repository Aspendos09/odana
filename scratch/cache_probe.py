"""Prints usage.cached_tokens for a request sequence against the tiny model's
server (CPU), to see which prefix-cache path each turn takes.

usage: .venv/bin/python scratch/cache_probe.py
"""

import json
import socket
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import tiny_qwen35  # noqa: E402
from tools import build  # noqa: E402

tmp = Path(tempfile.mkdtemp())
native = build.build_native(tmp / "n")
model = tiny_qwen35.write(tmp / "m.gguf", byte_vocab=True)
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
proc = subprocess.Popen([str(native["server"]), str(model), "--port", str(port)],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    if "listening" in line:
        break

OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def post(messages):
    body = {"messages": messages, "max_tokens": 24, "temperature": 0, **OFF}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req).read())
    print(r["usage"], repr(r["choices"][0]["message"].get("content"))[:60])
    return r["choices"][0]["message"]


sys_a = {"role": "system", "content": "You are a helpful coding assistant."}
a1 = post([sys_a, {"role": "user", "content": "First question"}])
post([{"role": "system", "content": "Summarize the conversation as a short title. " * 4},
      {"role": "user", "content": "Something else entirely, long enough to cover."}])
post([sys_a, {"role": "user", "content": "First question"},
      {"role": "assistant", "content": a1.get("content") or "ok"},
      {"role": "user", "content": "Follow up question"}])
proc.kill()
