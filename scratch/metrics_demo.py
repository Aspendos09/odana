"""Prints the server's start/request lines and /metrics for a few tiny-model
requests (ARCHITECTURE 4.7.3), to eyeball the numbers. CPU only."""

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import test_server_http as t  # noqa: E402
from tests import tiny_qwen35  # noqa: E402
from tools import build  # noqa: E402

out_dir = Path("/tmp/odana_metrics_demo")
out_dir.mkdir(exist_ok=True)
native = build.build_native(out_dir)
model = tiny_qwen35.write(out_dir / "tiny.gguf", byte_vocab=True)
port = t._free_port()
proc = subprocess.Popen([str(native["server"]), str(model), "--port", str(port)],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="")
    if t.READY_LINE in line:
        break
url = f"http://127.0.0.1:{port}"
for messages, stream in ((t._MAIN1, True), (t._SIDE, False), (t._MAIN2, False)):
    t._post(url + "/v1/chat/completions", t._request(messages=messages, stream=stream, **t._KW))
print(urllib.request.urlopen(url + "/metrics").read().decode())
proc.terminate()
print(proc.communicate(timeout=10)[0])
