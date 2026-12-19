"""Same server, same context: which difference of llama-swap's launch makes it
spill? Cases: plain flags; plus --cache-disk (an own, new folder); started
without a window; plus below-normal priority.
Windows Python 3.9. usage: python launch_probe.py (llama-swap must have no model loaded)"""

import json
import re
import subprocess
import tempfile
import threading
import time
import urllib.request

EXE = r"E:\local-llm\bin\odana_server.exe"
MODEL = r"E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-Q2_K_XL.gguf"
PORT = 18098
BASE = [EXE, MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--vulkan", "--fast", "--kv-q8", "--ctx", "65536", "--alias", "inkling-2-mini",
        "--max-tokens", "16384", "--temp", "1.0", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.0"]
PS = ("foreach ($k in 'Dedicated Usage','Shared Usage') { (Get-Counter \"\\GPU Process Memory(*)\\$k\" -ErrorAction SilentlyContinue).CounterSamples |"
      " Where-Object { $_.InstanceName -match 'pid_PID_' } | ForEach-Object { '{0}={1:f0}' -f $k.Substring(0,6), ($_.CookedValue/1MB) } }")
DISK = ["--cache-disk", tempfile.mkdtemp(dir=r"E:\odana_tmp"), "--cache-disk-mb", "1024"]
CASES = [("plain", [], 0), ("cache-disk", DISK, 0), ("no window", [], subprocess.CREATE_NO_WINDOW), ("below normal", [], subprocess.BELOW_NORMAL_PRIORITY_CLASS),
         ("plain again", [], 0)]

for name, extra, flags in CASES:
    server = subprocess.Popen(BASE + extra, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                              creationflags=flags)
    try:
        for line in server.stdout:
            if "listening on http://" in line:
                break
        lines = []
        threading.Thread(target=lambda: [lines.append(x) for x in server.stdout], daemon=True).start()
        body = {"max_tokens": 400, "seed": 1, "messages": [{"role": "user", "content": "Bana uzun bir hikaye yaz."}]}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=120).read()
        time.sleep(0.5)
        speed = re.findall(r"^request .*?decode_tps=([\d.]+)", "\n".join(lines), re.M)[-1]
        mem = subprocess.run(["powershell", "-NoProfile", "-Command", PS.replace("PID", str(server.pid))], capture_output=True, text=True).stdout.split()
        print(f"{name:14s} {speed} t/s  MB {' '.join(mem)}", flush=True)
    finally:
        server.terminate()
        server.wait()
        time.sleep(3)
