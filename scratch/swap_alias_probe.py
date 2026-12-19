"""Does llama-swap v277 serve several names from one process, with per-name
parameters? Runs a second llama-swap on another port with an echo upstream
(this script with --echo), no GPU. Usage: py swap_alias_probe.py
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 8097


class Echo(BaseHTTPRequestHandler):
    def _send(self, data):
        raw = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._send({"pid": os.getpid(), "got": body})

    def log_message(self, *args):
        pass


if sys.argv[1:2] == ["--echo"]:
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), Echo).serve_forever()

YAML = f"""
healthCheckTimeout: 30
includeAliasesInList: true
models:
  big:
    ttl: 60
    aliases: [big-128k]
    cmd: >
      "{sys.executable.replace(chr(92), "/")}" {Path(__file__).name} --echo ${{PORT}}
    filters:
      setParamsByID:
        big-fast:
          temperature: 0.3
          chat_template_kwargs:
            enable_thinking: false
"""


def call(path, body=None):
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"error": e.code, "text": e.read().decode()[:200]}


tmp = Path(tempfile.mkdtemp())
(tmp / Path(__file__).name).write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
(tmp / "c.yaml").write_text(YAML, encoding="utf-8")
swap = subprocess.Popen(
    [r"E:\local-llm\llama-swap.exe", "--config", str(tmp / "c.yaml"), "--listen", f"127.0.0.1:{PORT}"],
    cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
)
try:
    time.sleep(2)
    print("list:", [m["id"] for m in call("/v1/models").get("data", [])])
    for name, extra in (
        ("big", {}),
        ("big-fast", {"temperature": 1.0, "chat_template_kwargs": {"other": 1}}),
        ("big-128k", {}),
        ("big", {"chat_template_kwargs": {"enable_thinking": False}}),
    ):
        print(name, "->", json.dumps(call("/v1/chat/completions", {"model": name, "messages": [], **extra})))
    print("running:", [(m["model"], m["state"]) for m in call("/running").get("running", [])])
finally:
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(swap.pid)], capture_output=True)
    out = swap.communicate()[0]
    if "rror" in out:
        print(out[-600:])
