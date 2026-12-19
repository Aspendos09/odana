"""When does the served Inkling start to spill into shared video memory?

Through llama-swap: a fresh load, then long chats that displace each other (as
subagents do). After every step: the decode speed of a fixed reply and the
server's dedicated / shared video memory. Chats are synthetic and end up in the
chat cache like any other.
Windows Python 3.9. usage: python spill_probe.py [CHATS]"""

import json
import random
import subprocess
import sys
import time
import urllib.request

URL, MODEL, GEN = "http://127.0.0.1:8088/v1/chat/completions", "inkling-2-mini", 200
WORDS = "sensor battery motor window limit time flight value check error signal rate table column index margin".split()
PS = ("$p = (Get-Process odana_server).Id; foreach ($k in 'Dedicated Usage','Shared Usage') { (Get-Counter \"\\GPU Process Memory(*)\\$k\""
      " -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.InstanceName -match \"pid_${p}_\" } |"
      " ForEach-Object { '{0}={1:f0}' -f $k.Substring(0,6), ($_.CookedValue/1MB) } }")


def ask(messages, n):
    body = {"model": MODEL, "max_tokens": n, "seed": 1, "stream": True, "stream_options": {"include_usage": True}, "messages": messages}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    first = last = None
    usage = {}
    for raw in urllib.request.urlopen(req, timeout=600):
        if not raw.startswith(b"data: {"):
            continue
        event = json.loads(raw[6:])
        usage = event.get("usage") or usage
        last = time.time()
        first = first or last
    return usage.get("prompt_tokens"), usage.get("completion_tokens", 0) / max(last - first, 1e-3)


def report(step, prompt, speed):
    mem = subprocess.run(["powershell", "-NoProfile", "-Command", PS], capture_output=True, text=True).stdout.split()
    print(f"{time.strftime('%X')} {step:22s} prompt={prompt} {speed:5.1f} t/s  MB {' '.join(mem)}", flush=True)


report("fresh load", *ask([{"role": "user", "content": "Bana uzun bir hikaye yaz."}], GEN))
for chat in range(int(sys.argv[1]) if len(sys.argv) > 1 else 5):
    rng = random.Random(time.time() + chat)
    text = " ".join(rng.choice(WORDS) for _ in range(14000))
    report(f"long chat {chat + 1}", *ask([{"role": "user", "content": text + "\nBunu uzun uzun anlat."}], GEN))
report("short chat again", *ask([{"role": "user", "content": "Bana uzun bir hikaye yaz."}], GEN))
