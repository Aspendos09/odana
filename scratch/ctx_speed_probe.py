"""Decode speed and video memory of Inkling per context size, with the desktop as
it is now. Starts its own odana_server (llama-swap must have no model loaded).
Windows Python 3.9. usage: python ctx_speed_probe.py CTX [CTX ...]"""

import json
import re
import subprocess
import sys
import threading
import time
import urllib.request

EXE = r"E:\local-llm\bin\odana_server.exe"
MODEL = r"E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-Q2_K_XL.gguf"
PORT, GEN = 18098, 500
PS = ("foreach ($k in 'Dedicated Usage','Shared Usage') { (Get-Counter \"\\GPU Process Memory(*)\\$k\" -ErrorAction SilentlyContinue).CounterSamples |"
      " Where-Object { $_.InstanceName -match 'pid_PID_' } | ForEach-Object { '{0}={1:f0}' -f $k.Substring(0,6), ($_.CookedValue/1MB) } }")

for ctx in sys.argv[1:]:
    server = subprocess.Popen([EXE, MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--vulkan", "--fast", "--kv-q8", "--ctx", ctx,
                               "--temp", "1.0", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace")
    try:
        for line in server.stdout:
            if "listening on http://" in line:
                break
        lines = []
        threading.Thread(target=lambda: [lines.append(x) for x in server.stdout], daemon=True).start()
        for n in (4, GEN):
            body = {"max_tokens": n, "seed": 1, "messages": [{"role": "user", "content": "Bana uzun bir hikaye yaz."}]}
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=120).read()
        time.sleep(0.5)
        speed = re.findall(r"^request .*? gen=(\d+) .*?decode_tps=([\d.]+)", "\n".join(lines), re.M)[-1]
        mem = subprocess.run(["powershell", "-NoProfile", "-Command", PS.replace("PID", str(server.pid))], capture_output=True, text=True).stdout.split()
        print(f"ctx={ctx} {speed[1]} t/s over {speed[0]} tokens, MB: {' '.join(mem)}", flush=True)
    finally:
        server.terminate()
        server.wait()
        time.sleep(3)
